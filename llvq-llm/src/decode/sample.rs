//! Speculative sampling: the engine's mode for a temperature above zero. The emitted tokens follow the plain
//! sampler's distribution `p` exactly, whatever is drafted, and several of them can come out of one rows pass. The
//! plain sampler's own draw follows `p` up to the f32 rounding of its running sum ([`Sampler::draw_bits`]: an f32
//! sum against an f32 uniform of 24 bits), so the two paths agree to that rounding, about 2^-24 of the kept mass a
//! token, and not to the bit of probability. A token the f32 sum absorbs is out of the nucleus, so out of `p` as well
//! (`an_absorbed_token_is_outside_p_as_outside_the_plain_draw`).
//!
//! The method (Leviathan et al. 2023; Chen et al. 2023). A source drafts `x_1..x_n`, each drawn from its own
//! distribution `q_i` given the text and the drafts before it ([`Draft`]). The target reads the anchor and the drafts
//! in one rows pass; row `i` gives `p_i`, the target's distribution of the token after the anchor and `x_1..x_i`.
//! For `i = 1..n` in order, draft `x_i` is accepted when `u < min(1, p_i(x_i) / q_i(x_i))`, `u` uniform on `[0, 1)`;
//! at the first rejection the token is drawn from `max(0, p_i - q_i)` normalised, and the pass ends; when every
//! draft is accepted, the next token is drawn from `p_{n+1}` ([`verdict`]). Each emitted token is then distributed as
//! `p` given the text before it, for any `q`: the method is lossless with respect to `p`.
//!
//! - `p` is the plain sampler's distribution, computed by the plain sampler's own function
//!   ([`crate::repl::Sampler::weights`]: the temperature, then the nucleus `top_p`). Those are every setting the plain
//!   sampler applies; `top_k` and the repetition penalties are not settings of it (the server lists them as ignored for
//!   both paths). The nucleus is applied to `p` only: `q` stays the source's own distribution at the temperature, which
//!   the method allows, so a token outside the nucleus is drafted, rejected, and never emitted.
//! - `q`: the head's softcapped softmax over the vocabulary at the temperature, DFlash2's selector softmax over its 16
//!   candidates ([`DraftQ`]). A source that does not sample (the copies of the context, any [`DraftSource`] that keeps
//!   the default [`DraftSource::next_sampled`]) proposes a point mass: `q = 1` on its token, accepted with
//!   probability `p(x)`. Its token must be a function of the text alone, as a greedy chain's is.
//! - How many drafts a pass verifies may depend on the text and on each draft's distribution before it is drawn
//!   ([`Draft::conf`], the largest probability of `q_i`), never on a drawn token's own probability or on the drafts
//!   after it: a count chosen after looking at `x_i` would bias the tokens. So the auto rule's sampled form decides
//!   draft by draft ([`super::auto::HeadPricer::before_draw`], from each draft's [`super::engine::PreDraw`] alone) where the greedy rule picks the best count of a whole chain.
//! - The randomness is one stream a request, the plain sampler's ([`crate::repl::Sampler::next_u64`], SplitMix64 from
//!   the request's seed). The plain loop reads one value a token; this mode reads one a drawn draft, one an
//!   acceptance test and one a final draw, so the same seed gives the two paths the same distribution and not the
//!   same tokens.
//! - The arithmetic runs on the host: each row of `p` is read to the host (200,058 f32 for Inkling, 0.8 MB) only when
//!   the verdict reaches it, as the plain sampler reads its one row a token. At temperature zero this mode is not
//!   used: the greedy loops ([`super::fixed`], [`super::auto`]) are unchanged, bit for bit.

use candle_core::Result;

use super::auto::{rows_to_commit, Admit, CalibratedRule, GenOut, HeadPricer};
use super::engine::{drive, Mode, PreDraw, Verified};
use super::fixed::{FixedRule, PlainRule};
use super::card::{self, CardMode};
use super::phases::{self, Phase};
use super::{AutoRule, Committed, DraftSource, Emit, Policy, RowSource, Target};
// The tests' names, which the loops here read before they became the engine's.
#[cfg(test)]
use super::{auto::Sources, Calibrated};
use crate::repl::Sampler;

/// A draft's distribution under its source: weights not normalised and their total, so a source whose weights are
/// the target's own has `p / q` exactly 1.
#[derive(Debug, Clone, PartialEq)]
pub enum DraftQ {
    /// `q = 1` on the draft: a token chosen without a draw.
    Point,
    /// Over the whole vocabulary, `w[token]`.
    Dense { w: Vec<f32>, total: f64 },
    /// On a few tokens, zero elsewhere.
    Sparse { w: Vec<(u32, f32)>, total: f64 },
    /// Integer weights over the whole vocabulary, drawn on the card ([`super::card`]): `q(y) = W_y / total`, exact.
    /// The drafted token's weight `wx` and the largest `wmax` are on the host; the whole row is read from the card only
    /// when a residual needs it.
    Fixed { wx: u64, total: u64, wmax: u64, row: super::card::FixedRow },
}

impl DraftQ {
    /// `q(x)`, `drafted` the token the draft holds (a point mass's).
    pub fn prob(&self, x: u32, drafted: u32) -> f64 {
        match self {
            DraftQ::Point => f64::from(u8::from(x == drafted)),
            DraftQ::Dense { w, total } => w.get(x as usize).map_or(0.0, |&v| f64::from(v) / total),
            DraftQ::Sparse { w, total } => w.iter().filter(|e| e.0 == x).map(|e| f64::from(e.1)).sum::<f64>() / total,
            // Every integer here is below 2^53, so each conversion is exact and `q` is one rounded division.
            DraftQ::Fixed { wx, total, .. } if x == drafted => *wx as f64 / *total as f64,
            DraftQ::Fixed { total, row, .. } => {
                let w = row.cached().expect("a card q's row is read (FixedRow::get) before q off its draft");
                w.get(x as usize).map_or(0.0, |&v| v as f64 / *total as f64)
            }
        }
    }

    /// The largest probability: what a rule may read before the draw.
    pub fn conf(&self) -> f32 {
        match self {
            DraftQ::Point => 1.0,
            DraftQ::Dense { w, total } => (f64::from(crate::nucleus::max_and_bad(w).0.max(0.0)) / total) as f32,
            DraftQ::Sparse { w, total } => (f64::from(w.iter().map(|e| e.1).fold(0.0f32, f32::max)) / total) as f32,
            DraftQ::Fixed { wmax, total, .. } => (*wmax as f64 / *total as f64) as f32,
        }
    }
}

/// A draft of sampled decoding: its token, the distribution it was drawn from, and the confidence a rule reads (the
/// largest probability of that distribution, known before the draw).
#[derive(Debug, Clone, PartialEq)]
pub struct Draft {
    pub token: u32,
    pub q: DraftQ,
    pub conf: f32,
}

impl Draft {
    /// A point mass on `token`, with the confidence `conf` a greedy source reports.
    pub fn point(token: u32, conf: f32) -> Self {
        Draft { token, q: DraftQ::Point, conf }
    }
}

/// Weights `exp((l - max) / temp)` of a row of logits, and their total in f64. Refuses NaN and `+inf`, and a row
/// with no finite logit, as the plain sampler does.
fn softmax_weights(l: &[f32], temp: f32) -> Result<(Vec<f32>, f64)> {
    if !(temp > 0.0 && temp.is_finite()) {
        candle_core::bail!("sample: a draft at temperature {temp}");
    }
    let (max, bad) = crate::nucleus::max_and_bad(l);
    if bad {
        let i = l.iter().position(|x| x.is_nan() || *x == f32::INFINITY).expect("a bad logit was seen");
        candle_core::bail!("sample: drafter logit {i} is {}", l[i]);
    }
    if !max.is_finite() {
        candle_core::bail!("sample: no finite drafter logit in a row of {}", l.len());
    }
    // One pass: the weights and their total, summed in token order as before (the same bits).
    let mut w = Vec::with_capacity(l.len());
    let mut total = 0.0f64;
    for &x in l {
        let e = ((x - max) / temp).exp();
        w.push(e);
        total += f64::from(e);
    }
    Ok((w, total))
}

/// The softmax of a row of logits over the whole vocabulary at `temp`: the head's `q`.
pub fn q_dense(logits: &[f32], temp: f32) -> Result<DraftQ> {
    let (w, total) = softmax_weights(logits, temp)?;
    Ok(DraftQ::Dense { w, total })
}

/// The softmax of `scores` at `temp` on the tokens `cands`, zero elsewhere: DFlash2's `q`.
pub fn q_sparse(cands: &[u32], scores: &[f32], temp: f32) -> Result<DraftQ> {
    let (w, total) = softmax_weights(scores, temp)?;
    Ok(DraftQ::Sparse { w: cands.iter().copied().zip(w).collect(), total })
}

/// A draft drawn from `q` with one value of the stream. `Point` has nothing to draw from and is refused.
pub fn draw_draft(q: DraftQ, s: &mut Sampler) -> Result<Draft> {
    let conf = q.conf();
    let r = s.uniform();
    let token = match &q {
        DraftQ::Point => candle_core::bail!("sample: a point mass is not drawn"),
        DraftQ::Dense { w, total } => scan(w.iter().enumerate().map(|(i, &v)| (i as u32, f64::from(v))), r * total),
        DraftQ::Sparse { w, total } => scan(w.iter().map(|&(i, v)| (i, f64::from(v))), r * total),
        DraftQ::Fixed { .. } => candle_core::bail!("sample: a card q is drawn on the card (decode::card::fixed_draft on the host)"),
    };
    let token = token.ok_or_else(|| candle_core::Error::msg("sample: a distribution of no weight"))?;
    Ok(Draft { token, q, conf })
}

/// The first entry whose running sum of weights exceeds `r`, the last of positive weight when rounding leaves `r`
/// past the sum.
fn scan(it: impl Iterator<Item = (u32, f64)>, r: f64) -> Option<u32> {
    let (mut acc, mut last) = (0.0f64, None);
    for (i, v) in it {
        if v <= 0.0 {
            continue;
        }
        acc += v;
        last = Some(i);
        if acc > r {
            return last;
        }
    }
    last
}

/// The target's distribution of a row: the plain sampler's nucleus ([`Sampler::weights`]), each kept token `y` of
/// weight `w_y` given `p(y) = w_y / M`, `M` the exact sum of the kept weights rounded once to f64
/// ([`crate::nucleus::ExactSum`]), and zero outside the nucleus.
///
/// [`Dist::of`] computes it from [`crate::nucleus::Row`], without the full sort; [`Dist::reference`] from the plain
/// sampler's own vector. Both give the same bits for every quantity below, and the same tokens for the same stream
/// (`fast_and_reference_verdicts_agree`). The order-free `M` is what lets the fast path skip the sort: before
/// 2026-12-13 `M` was the f64 sum in the sorted order, a value a few f64 ulps away.
pub struct Dist {
    imp: DistImp,
    mass: f64,
}

enum DistImp {
    Fast(crate::nucleus::Row),
    /// The plain sampler's vector, and its kept tokens sorted by id.
    Reference {
        sorted: Vec<(u32, f32)>,
        by_id: Vec<(u32, f32)>,
    },
}

impl Dist {
    pub fn of(s: &Sampler, row: &[f32]) -> Result<Self> {
        let r = s.row(row).map_err(|e| candle_core::Error::msg(format!("{e:#}")))?;
        let mass = r.kept_mass();
        Ok(Dist { imp: DistImp::Fast(r), mass })
    }

    /// The same distribution from the plain sampler's own vector, which sorts the whole row: the reference
    /// [`Dist::of`] is tested against.
    pub fn reference(s: &Sampler, row: &[f32]) -> Result<Self> {
        let sorted = s.weights(row).map_err(|e| candle_core::Error::msg(format!("{e:#}")))?;
        let mut acc = crate::nucleus::ExactSum::default();
        sorted.iter().for_each(|e| acc.add(e.1));
        let mut by_id = sorted.clone();
        by_id.sort_unstable_by_key(|e| e.0);
        Ok(Dist { imp: DistImp::Reference { sorted, by_id }, mass: acc.value() })
    }

    /// `p(x)`: zero outside the nucleus.
    pub fn p(&self, x: u32) -> f64 {
        let w = match &self.imp {
            DistImp::Fast(r) => r.kept(x).then(|| r.weight(x)),
            DistImp::Reference { by_id, .. } => by_id.binary_search_by_key(&x, |e| e.0).ok().map(|i| by_id[i].1),
        };
        w.map_or(0.0, |w| f64::from(w) / self.mass)
    }

    /// One draw, the plain sampler's ([`Sampler::draw`]): the same token for the same value of the stream.
    pub fn draw(&self, s: &mut Sampler) -> u32 {
        match &self.imp {
            DistImp::Fast(r) => r.draw(s.next_u64()),
            DistImp::Reference { sorted, .. } => s.draw(sorted),
        }
    }

    /// One draw from `max(0, p - q)` normalised, `d` the rejected draft, scanned in token order. When rounding
    /// leaves no mass (`p` equal to `q`, where a rejection has probability zero), a draw from `p`.
    fn residual(&self, d: &Draft, s: &mut Sampler) -> Result<u32> {
        // A card q's whole row, read now: the one read of it a rejection costs.
        if let DraftQ::Fixed { row, .. } = &d.q {
            row.get()?;
        }
        // q off its support is exactly zero; on it, `DraftQ::prob`'s own value.
        let support: Vec<(u32, f64)> = match &d.q {
            DraftQ::Dense { .. } | DraftQ::Fixed { .. } => vec![],
            DraftQ::Point => vec![(d.token, d.q.prob(d.token, d.token))],
            DraftQ::Sparse { w, .. } => {
                let mut ids: Vec<u32> = w.iter().map(|e| e.0).collect();
                ids.sort_unstable();
                ids.dedup();
                ids.into_iter().map(|y| (y, d.q.prob(y, d.token))).collect()
            }
        };
        let q = |y: u32| -> f64 {
            match &d.q {
                DraftQ::Dense { .. } | DraftQ::Fixed { .. } => d.q.prob(y, d.token),
                _ => support.binary_search_by_key(&y, |e| e.0).map_or(0.0, |i| support[i].1),
            }
        };
        let mut r: Vec<(u32, f64)> = vec![];
        let mut push = |y: u32, w: f32| {
            let v = (f64::from(w) / self.mass - q(y)).max(0.0);
            if v > 0.0 {
                r.push((y, v));
            }
        };
        match &self.imp {
            DistImp::Fast(row) => row.for_each_kept(&mut push),
            DistImp::Reference { by_id, .. } => by_id.iter().for_each(|&(y, w)| push(y, w)),
        }
        let total: f64 = r.iter().map(|e| e.1).sum();
        let u = s.uniform();
        if total <= 0.0 {
            return Ok(self.draw(s));
        }
        Ok(scan(r.into_iter(), u * total).expect("a residual of positive mass"))
    }
}

/// The acceptance test of a draft: `u < min(1, p / q)`.
fn accept(u: f64, p: f64, q: f64) -> bool {
    u < (p / q).min(1.0)
}

/// Speculative sampling's verdict on one pass: `drafts` against the target's rows, `row(i)` the logits after the
/// anchor and the first `i` drafts. Returns the drafts accepted and the token after them (the residual's draw at a
/// rejection, `p`'s after a full acceptance). Reads row `i` only when draft `i` is reached.
pub fn verdict(drafts: &[Draft], row: &mut dyn FnMut(usize) -> Result<Vec<f32>>, s: &mut Sampler) -> Result<Verdict> {
    verdict_with(drafts, row, s, Dist::of)
}

/// [`verdict`] with the target's distribution of a row built by `dist`: [`Dist::of`] when serving,
/// [`Dist::reference`] in the tests that compare the two.
pub fn verdict_with(
    drafts: &[Draft],
    row: &mut dyn FnMut(usize) -> Result<Vec<f32>>,
    s: &mut Sampler,
    dist: fn(&Sampler, &[f32]) -> Result<Dist>,
) -> Result<Verdict> {
    let mut src = |i: usize| row(i);
    verdict_src(drafts, &mut src, s, dist)
}

/// Read row `i` of `src`, timed as [`Phase::RowsRead`].
fn read(src: &mut dyn RowSource, i: usize) -> Result<Vec<f32>> {
    phases::timed(Phase::RowsRead, || src.row(i))
}

/// The pass's end after draft `i` was rejected with `p` its row's distribution: the residual's draw and its `ln p`.
fn rejected(i: usize, d: &Draft, p: &Dist, s: &mut Sampler, mut logp: Vec<f64>) -> Result<Verdict> {
    let next = phases::timed(Phase::Residual, || p.residual(d, s))?;
    logp.push(p.p(next).ln());
    Ok(Verdict { accepted: i, next, logp })
}

/// [`verdict_with`] over a [`RowSource`]. Under [`CardMode::Host`] (every closure, and a card target with the lever
/// off) it is the host's verdict, read for read and draw for draw. Under [`CardMode::Card`] at `top_p >= 1` the card's
/// statistics of the drafted rows are read in one launch, and each acceptance test that the bounds of the kept mass
/// decide ([`card::decide`]) is decided without reading its row: the same uniform, the same answer as the host's, so
/// the same tokens and the same stream; the `ln p` of a draft so accepted is estimated from the bounds. A test the
/// bounds straddle, a rejection's residual and the final draw read their row. Under [`CardMode::Check`] every row is
/// read and decided on the host, and a test the bounds decided otherwise is refused by name.
///
/// Under the draws lever ([`RowSource::draws`] not `Host`) a pass at `top_p >= 1` whose drafts are all card-`q` or
/// point drafts is decided by [`verdict_card`] on the card's integer `p`, no row read; any other pass runs the path
/// above, counted by name (`draw_host`).
pub fn verdict_src(
    drafts: &[Draft],
    src: &mut dyn RowSource,
    s: &mut Sampler,
    dist: fn(&Sampler, &[f32]) -> Result<Dist>,
) -> Result<Verdict> {
    let dm = src.draws();
    if dm != CardMode::Host {
        if s.top_p >= 1.0 && drafts.iter().all(|d| matches!(d.q, DraftQ::Point | DraftQ::Fixed { .. })) {
            phases::count_rows(|c| c.drawn += 1);
            return verdict_card(drafts, src, s, dm == CardMode::Check);
        }
        phases::count_rows(|c| c.draw_host += 1);
    }
    let mode = src.row_p();
    let card = mode != CardMode::Host && !drafts.is_empty() && s.top_p >= 1.0;
    if !card {
        phases::count_rows(|c| c.host += drafts.len());
        return verdict_host(drafts, src, s, dist);
    }
    let xs: Vec<u32> = drafts.iter().map(|d| d.token).collect();
    let stats = phases::timed(Phase::RowsRead, || src.stats(&xs, s.temp))?;
    if stats.len() != drafts.len() {
        candle_core::bail!("sample: {} rows of statistics for {} drafts", stats.len(), drafts.len());
    }
    let mut logp = Vec::with_capacity(drafts.len() + 1);
    for (i, d) in drafts.iter().enumerate() {
        let q = d.q.prob(d.token, d.token);
        if q <= 0.0 {
            candle_core::bail!("sample: draft {i} ({}) has no probability under its own distribution", d.token);
        }
        let st = &stats[i];
        let wx = card::host_weight(st, s.temp);
        let b = card::bounds(st, st.n as usize, s.top_p, wx);
        let u = s.uniform();
        let pre = phases::timed(Phase::Accept, || b.as_ref().and_then(|b| card::decide(u, q, wx, b)));
        match (mode, pre, b) {
            (CardMode::Card, Some(true), Some(b)) => {
                phases::count_rows(|c| c.card_accept += 1);
                // The mass between its bounds: an estimate of ln p, the token itself the host's.
                logp.push((f64::from(wx) / (0.5 * (b.lo + b.hi))).ln());
                continue;
            }
            (CardMode::Card, Some(false), _) => {
                phases::count_rows(|c| c.card_reject += 1);
                let p = phases::timed(Phase::Accept, || dist(s, &read(src, i)?))?;
                return rejected(i, d, &p, s, logp);
            }
            _ => {}
        }
        // The host's test, with the uniform already drawn.
        let p = dist(s, &read(src, i)?)?;
        let pd = p.p(d.token);
        let ok = phases::timed(Phase::Accept, || accept(u, pd, q));
        match pre {
            Some(c) if c != ok => candle_core::bail!(
                "sample: the card's bounds decided draft {i} ({}) {}, the host {} (u {u}, q {q}, p {pd})",
                d.token,
                if c { "accepted" } else { "rejected" },
                if ok { "accepted" } else { "rejected" }
            ),
            Some(_) => phases::count_rows(|c| if ok { c.card_accept += 1 } else { c.card_reject += 1 }),
            None if b.is_some() => phases::count_rows(|c| c.straddled += 1),
            None => phases::count_rows(|c| c.host += 1),
        }
        if ok {
            logp.push(pd.ln());
            continue;
        }
        return rejected(i, d, &p, s, logp);
    }
    let p = dist(s, &read(src, drafts.len())?)?;
    let next = phases::timed(Phase::Residual, || p.draw(s));
    logp.push(p.p(next).ln());
    Ok(Verdict { accepted: drafts.len(), next, logp })
}

/// The verdict of a pass under the draws lever ([`card`], "the draws on the card"): `p` the card's integer weights of
/// each row, the statistics of every row in one launch, each test on the host from two integers, the residual or the
/// final draw on the card. No row is read. The stream is read as the host path reads it: one value a test, one a draw
/// (two when a residual has no mass). Under `check` every row's weights come back too and every statistic and draw is
/// replayed on the host from the card's own integers ([`card::pstat_of`], [`card::draw_twin`]); any difference is
/// refused by name.
fn verdict_card(drafts: &[Draft], src: &mut dyn RowSource, s: &mut Sampler, check: bool) -> Result<Verdict> {
    let mut xs: Vec<u32> = drafts.iter().map(|d| d.token).collect();
    xs.push(card::DRAW_NONE);
    let (st, all) = phases::timed(Phase::RowsRead, || src.pstats(&xs, s.temp, check))?;
    if st.len() != xs.len() {
        candle_core::bail!("sample: {} rows of statistics for {} rows", st.len(), xs.len());
    }
    if let Some(i) = st.iter().position(|p| p.flag != 0 || p.sp == 0) {
        // A row the card flags: the host's own refusal names the logit.
        Dist::of(s, &read(src, i)?)?;
        candle_core::bail!("sample: the card flagged row {i} ({:?}), the host read it as good", st[i]);
    }
    if let Some(all) = &all {
        for (i, w) in all.iter().enumerate().take(xs.len()) {
            let want = card::pstat_of(w, xs[i]);
            if want != st[i] {
                candle_core::bail!("sampled draw check: row {i}'s statistics {:?}, the host's replay of its weights {want:?}", st[i]);
            }
        }
    }
    let mut logp = Vec::with_capacity(drafts.len() + 1);
    for (i, d) in drafts.iter().enumerate() {
        let q = d.q.prob(d.token, d.token);
        if q <= 0.0 {
            candle_core::bail!("sample: draft {i} ({}) has no probability under its own distribution", d.token);
        }
        let p = st[i].px as f64 / st[i].sp as f64;
        let u = s.uniform();
        if phases::timed(Phase::Accept, || accept(u, p, q)) {
            logp.push(p.ln());
            continue;
        }
        let dq = match &d.q {
            DraftQ::Point => card::DrawQ::Point(d.token),
            DraftQ::Fixed { total, row, .. } => card::DrawQ::Fixed { total: *total, row },
            _ => candle_core::bail!("sample: draft {i} is drawn on the host, and its residual on the card"),
        };
        let (next, lp) = phases::timed(Phase::Residual, || draw_on_card(src, i, dq, st[i].sp, s, all.as_ref().map(|a| a[i].as_slice())))?;
        logp.push(lp);
        return Ok(Verdict { accepted: i, next, logp });
    }
    let n = drafts.len();
    let (next, lp) = phases::timed(Phase::Residual, || draw_on_card(src, n, card::DrawQ::None, st[n].sp, s, all.as_ref().map(|a| a[n].as_slice())))?;
    logp.push(lp);
    Ok(Verdict { accepted: n, next, logp })
}

/// One draw on the card from row `i` (`q` subtracted from its `p`), one value of the stream; at no residual mass,
/// `p`'s own draw with the next value. Returns the token and its `ln p` under the card's `p`. `replay`, under
/// `check`: the row's integer weights, against which the draw is replayed on the host.
fn draw_on_card(src: &mut dyn RowSource, i: usize, q: card::DrawQ, sp: u64, s: &mut Sampler, replay: Option<&[u64]>) -> Result<(u32, f64)> {
    let temp = s.temp;
    let mut go = |q: card::DrawQ, u53: u64| -> Result<card::CardDraw> {
        let d = src.card_draw(i, q, sp, temp, u53)?;
        if let Some(w) = replay {
            let qt = match q {
                card::DrawQ::None => card::DrawQTwin::None,
                card::DrawQ::Point(x) => card::DrawQTwin::Point(x),
                card::DrawQ::Fixed { total, row } => card::DrawQTwin::Fixed { w: row.get()?, total },
            };
            let want = card::draw_twin(w, sp, qt, u53);
            if want != d {
                candle_core::bail!("sampled draw check: row {i}: the card drew {d:?}, the host's replay of its weights {want:?}");
            }
        }
        Ok(d)
    };
    let mut d = go(q, s.next_u64() >> 11)?;
    if d.flag == 4 {
        d = go(card::DrawQ::None, s.next_u64() >> 11)?;
    }
    if d.flag != 0 || d.pw == 0 {
        candle_core::bail!("sample: the card's draw on row {i}: {d:?} (1 a NaN, 2 the row's total moved, 3 the draft's total moved)");
    }
    Ok((d.token, (d.pw as f64 / sp as f64).ln()))
}

/// The host's verdict: each row read when its draft is reached.
fn verdict_host(
    drafts: &[Draft],
    src: &mut dyn RowSource,
    s: &mut Sampler,
    dist: fn(&Sampler, &[f32]) -> Result<Dist>,
) -> Result<Verdict> {
    let mut logp = Vec::with_capacity(drafts.len() + 1);
    for (i, d) in drafts.iter().enumerate() {
        let l = read(src, i)?;
        let p = phases::timed(Phase::Accept, || dist(s, &l))?;
        let q = d.q.prob(d.token, d.token);
        if q <= 0.0 {
            candle_core::bail!("sample: draft {i} ({}) has no probability under its own distribution", d.token);
        }
        let pd = p.p(d.token);
        if phases::timed(Phase::Accept, || accept(s.uniform(), pd, q)) {
            logp.push(pd.ln());
            continue;
        }
        return rejected(i, d, &p, s, logp);
    }
    let p = dist(s, &read(src, drafts.len())?)?;
    let next = phases::timed(Phase::Residual, || p.draw(s));
    logp.push(p.p(next).ln());
    Ok(Verdict { accepted: drafts.len(), next, logp })
}

/// What [`verdict`] decided: the drafts accepted, the token drawn after them, and `ln p` of each of those
/// `accepted + 1` tokens under the target's distribution (the plain sampler's, nucleus included).
#[derive(Debug, Clone)]
pub struct Verdict {
    pub accepted: usize,
    pub next: u32,
    pub logp: Vec<f64>,
}

/// Why sampled speculative decoding refuses a sampler's settings, by name, or `None` when it decodes them exactly.
/// Temperature zero is the greedy loops'; a NaN or infinite setting is refused by the plain sampler too.
pub fn refusal(s: &Sampler) -> Option<String> {
    if !s.temp.is_finite() || !s.top_p.is_finite() {
        return Some(format!("temperature {} and top_p {} must both be finite", s.temp, s.top_p));
    }
    if s.temp <= 0.0 {
        return Some(format!("temperature {}: greedy decoding, not sampling", s.temp));
    }
    None
}

/// What sampled decoding refuses, by name: a target that hands no logits, settings of [`refusal`], a policy of
/// [`policy_refusal`].
fn check_sampled<T: Target>(t: &T, policy: Policy, s: &Sampler) -> Result<()> {
    if !t.hands_logits() {
        candle_core::bail!("sampled decoding: this target hands no logits");
    }
    if let Some(why) = refusal(s) {
        candle_core::bail!("sampled decoding: {why}");
    }
    if let Some(why) = policy_refusal(policy) {
        candle_core::bail!("sampled decoding: {why}");
    }
    Ok(())
}

/// Why sampled speculative decoding refuses a policy, by name, or `None`.
pub fn policy_refusal(p: Policy) -> Option<String> {
    match p {
        Policy::Auto(a, _) if matches!(a.rule, AutoRule::Buckets { .. }) => {
            Some("the bucket rule (the Mac's auto rule) has no sampled form: it truncates a chain after the drafts are drawn".into())
        }
        _ => None,
    }
}

/// Speculative sampling as a mode of the one decode loop ([`super::engine`]): a draft is drawn with its `q`, a row is
/// judged by [`verdict`] (the acceptance test, the residual draw at a rejection, `p`'s draw after a full acceptance),
/// and a head chain is priced draft by draft from each draft's [`PreDraw`] before the next is drawn. `s` is the
/// request's sampler: its settings define `p`, its stream every draw.
pub(crate) struct Sampled<'s> {
    pub(crate) s: &'s mut Sampler,
}

impl<T: Target> Mode<T> for Sampled<'_> {
    type D = Draft;
    type Note = Option<f64>;

    fn token(d: &Draft) -> u32 {
        d.token
    }

    fn point(x: u32) -> Draft {
        Draft::point(x, f32::NAN)
    }

    /// The first token was drawn before the decoding: its `ln p` is not known here.
    fn first_note(&self, _t: &T) -> Option<f64> {
        None
    }

    fn emit(out: &mut GenOut, x: u32, n: Option<f64>) {
        out.tokens.push(x);
        if let Some(l) = n {
            out.logp.push(l as f32);
        }
    }

    /// One served one-row step of `id` and the token drawn after it, the plain sampler's draw, with its `ln p`.
    fn step<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, id: u32, taps: bool, observe: bool) -> Result<(u32, Option<f64>)> {
        let (l, x) = t.step_logits(id, taps)?;
        if observe {
            src.observe(t, x, Committed::Step)?;
        }
        let s = &mut *self.s;
        phases::timed(Phase::Residual, || {
            let p = Dist::of(s, &l)?;
            let next = p.draw(s);
            Ok((next, Some(p.p(next).ln())))
        })
    }

    /// One rows pass of `anchor` and `drafts` judged by [`verdict`]. The rows committed are those plain decoding would
    /// have fed ([`super::auto::rows_to_commit`]).
    fn rows<S: DraftSource<T>>(
        &mut self,
        t: &mut T,
        src: &mut S,
        anchor: u32,
        drafts: &[Draft],
        taps: bool,
        observe: bool,
        stop: &[u32],
        room: usize,
    ) -> Result<Verified<Option<f64>>> {
        let mut all = Vec::with_capacity(drafts.len() + 1);
        all.push(anchor);
        all.extend(drafts.iter().map(|d| d.token));
        let mut got = None;
        let s = &mut *self.s;
        let mut judge = |row: super::RowLogits| -> Result<(usize, usize)> {
            let v = verdict_src(drafts, row, s, Dist::of)?;
            let a = v.accepted;
            got = Some(v);
            Ok((a, rows_to_commit(&all[1..], a, stop, room)))
        };
        let (a, x) = t.rows_logits(&all, taps, &mut judge)?;
        if observe {
            src.observe(t, x, Committed::Rows)?;
        }
        let v = got.ok_or_else(|| candle_core::Error::msg("sample: the target never judged its rows"))?;
        if v.accepted != a {
            candle_core::bail!("sample: the target kept {a} drafts, the verdict {}", v.accepted);
        }
        Ok(Verified { a, next: v.next, notes: v.logp.into_iter().map(Some).collect() })
    }

    fn block<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, text: &[u32], anchor: u32, k: usize, room: usize) -> Result<Vec<Draft>> {
        src.block_sampled(t, text, anchor, k, room, self.s)
    }

    /// Each draft drawn by [`DraftSource::next_sampled`], then admitted or not by the pricer from its [`PreDraw`]
    /// alone; the first draft not admitted is dropped and ends the chain.
    fn head_chain<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, kmax: usize, pricer: &mut HeadPricer) -> Result<(Vec<Draft>, Vec<f32>, usize)> {
        let (mut drafts, mut calls) = (vec![], 0usize);
        while drafts.len() < kmax {
            let d = src.next_sampled(t, self.s)?;
            calls += 1;
            match pricer.before_draw(PreDraw::of(&d)) {
                Admit::Drop => break,
                Admit::TakeLast => {
                    drafts.push(d);
                    break;
                }
                Admit::Take => drafts.push(d),
            }
        }
        let confs = drafts.iter().map(|d| d.conf).collect();
        Ok((drafts, confs, calls))
    }
}

/// Read `prompt` into the target and decode after it, sampling under `s`'s settings ([`decode_sampled`]). The first
/// token is drawn from the prompt's last row: the prompt but its last token goes through [`Target::feed`], the last
/// token through [`Target::step_logits`].
pub fn generate_sampled<T: Target, S: DraftSource<T>>(
    t: &mut T,
    src: &mut S,
    prompt: &[u32],
    max_new: usize,
    policy: Policy,
    s: &mut Sampler,
) -> Result<GenOut> {
    let Some((&last, head)) = prompt.split_last() else { candle_core::bail!("decode: an empty prompt") };
    // Refused before the prompt is read or the stream drawn (audit 2026-12-13 A5).
    check_sampled(t, policy, s)?;
    let reads = match policy {
        Policy::Plain => false,
        Policy::Fixed(_) => src.needs_taps(),
        Policy::Auto(_, so) => so.head && src.needs_taps(),
    };
    if !matches!(policy, Policy::Plain) {
        src.reset()?;
    }
    let t0 = t.now();
    if !head.is_empty() {
        let (_, taps) = t.feed(head, reads)?;
        if reads {
            for x in taps {
                src.observe(t, Some(x), Committed::Prompt)?;
            }
        }
    }
    let (l, x) = t.step_logits(last, reads)?;
    if reads {
        src.observe(t, x, Committed::Prompt)?;
    }
    let first = Dist::of(s, &l)?.draw(s);
    let first_s = t.now() - t0;
    let mut out = decode_sampled(t, src, first, prompt, max_new, policy, s, &mut |_| true)?;
    out.first_s = first_s;
    Ok(out)
}

/// Sampled decoding after a prompt the cache holds: `first` the token drawn after it (emitted first, not fed yet),
/// `s` the request's sampler (its settings define `p`, its stream every draw). The emitted tokens follow the plain
/// sampler's distribution whatever the policy and the source; each pass's tokens go to `sink` as
/// [`super::decode_stream`] hands them. Refused by name: a target that hands no logits, settings of [`refusal`], a
/// policy of [`policy_refusal`]. The loop is greedy decoding's ([`super::engine::drive`]) in the [`Sampled`] mode.
#[allow(clippy::too_many_arguments)]
pub fn decode_sampled<T: Target, S: DraftSource<T>>(
    t: &mut T,
    src: &mut S,
    first: u32,
    prompt: &[u32],
    max_new: usize,
    policy: Policy,
    s: &mut Sampler,
    sink: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<GenOut> {
    check_sampled(t, policy, s)?;
    let mut em = Emit::new(sink);
    let m = &mut Sampled { s };
    match policy {
        _ if t.max_rows() < 2 => drive(t, src, m, &mut PlainRule, first, prompt, max_new, &mut em),
        Policy::Plain => drive(t, src, m, &mut PlainRule, first, prompt, max_new, &mut em),
        Policy::Fixed(k) => drive(t, src, m, &mut FixedRule::new(t, k)?, first, prompt, max_new, &mut em),
        Policy::Auto(a, so) => match a.rule {
            AutoRule::Calibrated(c) => {
                let prior = super::auto::check(t, a, so, "sampled auto")?;
                // Priced from a fixed table, never a clock: the counts decide how much of the stream a pass reads.
                let table = super::auto::sampled_costs_set().unwrap_or_else(|| t.sampled_costs()).fit(t.max_rows()).map_err(candle_core::Error::msg)?;
                drive(t, src, m, &mut CalibratedRule::sampled(a.kmax, c, so, prior, table), first, prompt, max_new, &mut em)
            }
            AutoRule::Buckets { .. } => unreachable!("refused above"),
        },
    }
}

#[cfg(test)]
mod tests {
    //! The gate of sampled decoding, which replaces token identity above temperature zero: on a toy target of four
    //! tokens, the distribution of the last `K` tokens of a generation of `len` equals the plain sampler's, computed
    //! exactly by enumerating every sequence, by a chi-square test over `N` seeded generations. The false-alarm rate of each test is 1e-6
    //! (Wilson-Hilferty's approximation of the chi-square quantile); the seeds are fixed, so the suite is
    //! deterministic. A sequence of probability zero must never come out.
    use super::*;
    use crate::decode::copy::{CopyConfig, CopySource};
    use crate::decode::{AutoK, Exactness, NoDraft};

    const V: usize = 4;
    const K: usize = 3;

    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Logits after a history, a function of its last two tokens and its length, in [-1.5, 1.5], salted by `salt`.
    fn logits_of(h: &[u32], salt: u64) -> Vec<f32> {
        let n = h.len() as u64;
        let a = h.last().map_or(9, |&x| u64::from(x));
        let b = if h.len() > 1 { u64::from(h[h.len() - 2]) } else { 7 };
        (0..V as u64).map(|i| ((mix(salt ^ (n * 1_000_003 + a * 101 + b * 13 + i)) >> 40) as f32 / (1u64 << 24) as f32) * 3.0 - 1.5).collect()
    }

    /// The target's logits: token 3 masked (`-inf`) after a token 2, so `p` has zeros where a drafter's `q` does not.
    fn target_logits(h: &[u32]) -> Vec<f32> {
        let mut l = logits_of(h, 0xA5A5);
        if h.last() == Some(&2) {
            l[3] = f32::NEG_INFINITY;
        }
        l
    }

    /// The toy target: the cache is the history, a rows pass of up to 8 rows, a clock that moves by fixed costs.
    struct Toy {
        ctx: Vec<u32>,
        clock: f64,
        stop: Vec<u32>,
    }

    thread_local! {
        /// The toy clock's skew in this test's thread: 0 the fixed costs, else a seed that scales each cost by a factor
        /// in [0.5, 2), drawn from the seed and the clock's reading: another card, or the same card busier.
        static TOY_SKEW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    impl Toy {
        /// The clock moves by `cost`, scaled under [`TOY_SKEW`].
        fn tick(&mut self, cost: f64) {
            let k = TOY_SKEW.with(|c| c.get());
            let f = if k == 0 { 1.0 } else { 0.5 + 1.5 * (mix(k ^ self.clock.to_bits()) >> 11) as f64 / (1u64 << 53) as f64 };
            self.clock += cost * f;
        }
    }

    impl Target for Toy {
        type Taps = ();
        type Mark = usize;
        fn feed(&mut self, prompt: &[u32], _taps: bool) -> Result<(u32, Vec<()>)> {
            self.ctx.extend_from_slice(prompt);
            Ok((super::super::first_max(&target_logits(&self.ctx)), vec![]))
        }
        fn step(&mut self, id: u32, _taps: bool) -> Result<(u32, Option<()>)> {
            self.ctx.push(id);
            self.tick(1.0);
            Ok((super::super::first_max(&target_logits(&self.ctx)), None))
        }
        fn max_rows(&self) -> usize {
            8
        }
        /// The toy's own fixed costs as the sampled rule's table: a rows pass of T rows 1 + 0.1 T steps, a draft 0.01.
        fn sampled_costs(&self) -> crate::decode::auto::CostTable {
            let mut rows: Vec<f64> = (0..=8).map(|t| 1.0 + 0.1 * t as f64).collect();
            (rows[0], rows[1]) = (1.0, 1.0);
            crate::decode::auto::CostTable { rows, draft: 0.01 }
        }
        fn exactness(&self) -> Exactness {
            Exactness::BitIdentical
        }
        fn rows(&mut self, _rows: &[u32], _taps: bool, _gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize, Option<()>)> {
            candle_core::bail!("the toy target is sampled only")
        }
        fn hands_logits(&self) -> bool {
            true
        }
        fn step_logits(&mut self, id: u32, _taps: bool) -> Result<(Vec<f32>, Option<()>)> {
            self.ctx.push(id);
            self.tick(1.0);
            Ok((target_logits(&self.ctx), None))
        }
        fn rows_logits(&mut self, rows: &[u32], _taps: bool, judge: crate::decode::Judge) -> Result<(usize, Option<()>)> {
            let base = self.ctx.clone();
            let (a, c) = if TOY_ROW_P.with(|m| m.get()).0 == CardMode::Host && TOY_DRAW.with(|m| m.get()).0 == CardMode::Host {
                judge(&mut |i: usize| {
                    let mut h = base.clone();
                    h.extend_from_slice(&rows[..=i]);
                    Ok(target_logits(&h))
                })?
            } else {
                judge(&mut ToyRows { base: base.clone(), rows: rows.to_vec() })?
            };
            crate::decode::check_gate(a, c, rows.len())?;
            self.ctx.extend_from_slice(&rows[..c]);
            self.tick(1.0 + 0.1 * rows.len() as f64);
            Ok((a, None))
        }
        fn mark(&self) -> usize {
            self.ctx.len()
        }
        fn rollback(&mut self, m: &usize) -> Result<()> {
            self.ctx.truncate(*m);
            Ok(())
        }
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn stop_tokens(&self) -> &[u32] {
            &self.stop
        }
        fn now(&self) -> f64 {
            self.clock
        }
    }

    thread_local! {
        /// How the toy target's rows are judged in this test's thread ([`ToyRows`]): the mode, and the card's weights
        /// off the host's by up to this many ulp (0: the host's own).
        static TOY_ROW_P: std::cell::Cell<(CardMode, u32)> = const { std::cell::Cell::new((CardMode::Host, 0)) };
    }

    /// The card's weight of a token with exponent argument `a`, off the host's `exp(a)` by up to `ulps` ulp, the
    /// direction and size a function of the bits: the stand-in for CUDA's `expf` in the host twins.
    fn card_exp(a: f32, ulps: u32, salt: u64) -> f32 {
        let w = a.exp();
        if ulps == 0 || w == 0.0 || !w.is_finite() {
            return w;
        }
        let z = mix(u64::from(a.to_bits()) ^ salt);
        let k = (z % (2 * u64::from(ulps) + 1)) as i64 - i64::from(ulps);
        f32::from_bits((i64::from(w.to_bits()) + k).max(0) as u32)
    }

    /// The toy target's rows with the card's statistics of the rows, by the host twin of `hq_rowstats`.
    struct ToyRows {
        base: Vec<u32>,
        rows: Vec<u32>,
    }

    impl crate::decode::RowSource for ToyRows {
        fn row(&mut self, i: usize) -> Result<Vec<f32>> {
            let mut h = self.base.clone();
            h.extend_from_slice(&self.rows[..=i]);
            Ok(target_logits(&h))
        }
        fn row_p(&self) -> CardMode {
            TOY_ROW_P.with(|m| m.get()).0
        }
        fn stats(&mut self, xs: &[u32], temp: f32) -> Result<Vec<card::RowStats>> {
            let ulps = TOY_ROW_P.with(|m| m.get()).1;
            (0..xs.len()).map(|i| Ok(card::row_stats_twin(&self.row(i)?, xs[i], temp, &|j, a| card_exp(a, ulps, j as u64)))).collect()
        }
        fn draws(&self) -> CardMode {
            TOY_DRAW.with(|m| m.get()).0
        }
        fn pstats(&mut self, xs: &[u32], temp: f32, export: bool) -> Result<card::PStats> {
            let ulps = TOY_DRAW.with(|m| m.get()).1;
            twin_pstats(&mut |i| self.row(i), xs, temp, ulps, export)
        }
        fn card_draw(&mut self, i: usize, q: card::DrawQ, sp: u64, temp: f32, u53: u64) -> Result<card::CardDraw> {
            let ulps = TOY_DRAW.with(|m| m.get()).1;
            twin_draw(&self.row(i)?, q, sp, temp, u53, ulps)
        }
    }

    thread_local! {
        /// The draws lever of the toy target's rows in this test's thread ([`ToyRows`]): the mode, and the card's
        /// weights of `p` off the host's `exp` by up to this many ulp.
        static TOY_DRAW: std::cell::Cell<(CardMode, u32)> = const { std::cell::Cell::new((CardMode::Host, 0)) };
    }

    /// Run `f` with the toy target's passes judged under the draws lever `mode`, the card's `exp` `ulps` off the host's.
    fn with_draw<R>(mode: CardMode, ulps: u32, f: impl FnOnce() -> R) -> R {
        TOY_DRAW.with(|m| m.set((mode, ulps)));
        let r = f();
        TOY_DRAW.with(|m| m.set((CardMode::Host, 0)));
        r
    }

    /// The card's statistics of `p` of `rows` (`row(i)` each), by the host twin of `sd_pstats`, the card's `exp`
    /// `ulps` off the host's.
    fn twin_pstats(row: &mut dyn FnMut(usize) -> Result<Vec<f32>>, xs: &[u32], temp: f32, ulps: u32, export: bool) -> Result<card::PStats> {
        let (mut st, mut all) = (vec![], vec![]);
        for (i, &x) in xs.iter().enumerate() {
            match card::p_weights_twin(&row(i)?, temp, &|j, a| card_exp(a, ulps, j as u64)) {
                Some(w) => {
                    st.push(card::pstat_of(&w, x));
                    all.push(w);
                }
                None => {
                    st.push(card::PStat { flag: 1, ..card::PStat::default() });
                    all.push(vec![]);
                }
            }
        }
        Ok((st, export.then_some(all)))
    }

    /// One draw of `sd_draw` on row `l`, by its host twin, the card's `exp` `ulps` off the host's.
    fn twin_draw(l: &[f32], q: card::DrawQ, sp: u64, temp: f32, u53: u64, ulps: u32) -> Result<card::CardDraw> {
        let Some(w) = card::p_weights_twin(l, temp, &|j, a| card_exp(a, ulps, j as u64)) else {
            return Ok(card::CardDraw { token: card::DRAW_NONE, flag: 1, ..card::CardDraw::default() });
        };
        let qt = match q {
            card::DrawQ::None => card::DrawQTwin::None,
            card::DrawQ::Point(x) => card::DrawQTwin::Point(x),
            card::DrawQ::Fixed { total, row } => card::DrawQTwin::Fixed { w: row.get()?, total },
        };
        Ok(card::draw_twin(&w, sp, qt, u53))
    }

    /// Run `f` with the toy target's rows judged under `mode`, the card's weights `ulps` off the host's.
    fn with_row_p<R>(mode: CardMode, ulps: u32, f: impl FnOnce() -> R) -> R {
        TOY_ROW_P.with(|m| m.set((mode, ulps)));
        let r = f();
        TOY_ROW_P.with(|m| m.set((CardMode::Host, 0)));
        r
    }

    /// What a toy drafter's `q` is.
    #[derive(Clone, Copy, Debug)]
    enum Q {
        /// Its own logits (half the target's plus a salted noise), softmax over the vocabulary.
        Dense,
        /// The same, restricted to its two largest: `q` is zero where `p` is not.
        Sparse,
        /// The plain sampler's own weights of the target's row: `q = p`.
        Equal,
        /// [`Q::Dense`]'s logits as the card's integer weights, drawn as the card draws ([`card::fixed_draft`]): the
        /// host twin of `--sampled-head-q card`.
        Fixed,
    }

    /// A toy chain drafter: its chain is the history and every token it drew, so a draft depends on the drafts before
    /// it, as a recurrent drafter's does.
    struct ToyDraft {
        q: Q,
        chain: Vec<u32>,
    }

    fn draft_logits(h: &[u32]) -> Vec<f32> {
        let t = target_logits(h);
        let n = logits_of(h, 0x5A5A);
        t.iter().zip(n).map(|(&a, b)| if a.is_finite() { 0.5 * a + b } else { b }).collect()
    }

    impl ToyDraft {
        fn q(&self, s: &Sampler) -> DraftQ {
            match self.q {
                Q::Dense => q_dense(&draft_logits(&self.chain), s.temp).unwrap(),
                Q::Sparse => {
                    let l = draft_logits(&self.chain);
                    let mut idx: Vec<u32> = (0..V as u32).collect();
                    idx.sort_by(|&a, &b| l[b as usize].total_cmp(&l[a as usize]));
                    let c = &idx[..2];
                    q_sparse(c, &[l[c[0] as usize], l[c[1] as usize]], s.temp).unwrap()
                }
                Q::Equal => {
                    let w = s.weights(&target_logits(&self.chain)).unwrap();
                    let mut d = vec![0f32; V];
                    for (i, x) in &w {
                        d[*i as usize] = *x;
                    }
                    DraftQ::Dense { total: w.iter().map(|e| f64::from(e.1)).sum(), w: d }
                }
                Q::Fixed => unreachable!("a card q is drawn by card::fixed_draft"),
            }
        }

        /// The next draft: drawn from [`Self::q`], or as the card draws from its integer weights.
        fn draw(&self, s: &mut Sampler) -> Result<Draft> {
            match self.q {
                Q::Fixed => card::fixed_draft(card::fixed_weights_twin(&draft_logits(&self.chain), s.temp)?, s.next_u64()),
                _ => draw_draft(self.q(s), s),
            }
        }
    }

    impl DraftSource<Toy> for ToyDraft {
        fn needs_taps(&self) -> bool {
            true
        }
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn begin(&mut self, t: &mut Toy, anchor: u32) -> Result<()> {
            self.chain = t.ctx.clone();
            self.chain.push(anchor);
            t.clock += 0.01;
            Ok(())
        }
        fn next(&mut self, _t: &mut Toy) -> Result<(u32, f32)> {
            candle_core::bail!("the toy drafter samples")
        }
        fn next_sampled(&mut self, t: &mut Toy, s: &mut Sampler) -> Result<Draft> {
            let d = self.draw(s)?;
            self.chain.push(d.token);
            t.clock += 0.01;
            Ok(d)
        }
        fn block(&mut self, _t: &mut Toy, _text: &[u32], _anchor: u32, _k: usize, _room: usize) -> Result<Vec<u32>> {
            candle_core::bail!("the toy drafter samples")
        }
        fn block_sampled(&mut self, t: &mut Toy, _text: &[u32], anchor: u32, k: usize, _room: usize, s: &mut Sampler) -> Result<Vec<Draft>> {
            self.begin(t, anchor)?;
            (0..k).map(|_| self.next_sampled(t, s)).collect()
        }
    }

    /// A greedy chain drafter that knows nothing of sampling: [`DraftSource::next`] only, the argmax of its logits,
    /// so the engine's default makes it a point-mass source.
    struct GreedyDraft {
        chain: Vec<u32>,
    }

    impl DraftSource<Toy> for GreedyDraft {
        fn needs_taps(&self) -> bool {
            false
        }
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn begin(&mut self, t: &mut Toy, anchor: u32) -> Result<()> {
            self.chain = t.ctx.clone();
            self.chain.push(anchor);
            Ok(())
        }
        fn next(&mut self, _t: &mut Toy) -> Result<(u32, f32)> {
            let x = super::super::first_max(&draft_logits(&self.chain));
            self.chain.push(x);
            Ok((x, 0.9))
        }
        fn block(&mut self, t: &mut Toy, _text: &[u32], anchor: u32, k: usize, _room: usize) -> Result<Vec<u32>> {
            self.begin(t, anchor)?;
            (0..k).map(|_| self.next(t).map(|d| d.0)).collect()
        }
    }

    const PROMPT: [u32; 6] = [0, 1, 2, 0, 1, 2];

    /// The cell of a generation: its last `K` tokens, `Σ x_i V^i`.
    fn cell(tokens: &[u32]) -> usize {
        tokens[tokens.len() - K..].iter().enumerate().map(|(j, &x)| x as usize * V.pow(j as u32)).sum()
    }

    /// The plain sampler's exact probability of every cell after `PROMPT` in a generation of `len` tokens: every
    /// sequence enumerated, its probability the product of the plain sampler's `p` along it.
    fn exact(temp: f32, top_p: f32, len: usize) -> Vec<f64> {
        let s = Sampler { temp, top_p, state: 0 };
        let mut out = vec![0.0; V.pow(K as u32)];
        for seq in 0..V.pow(len as u32) {
            let mut h = PROMPT.to_vec();
            let mut pr = 1.0;
            for i in 0..len {
                let x = ((seq / V.pow(i as u32)) % V) as u32;
                pr *= Dist::of(&s, &target_logits(&h)).unwrap().p(x);
                h.push(x);
                if pr == 0.0 {
                    break;
                }
            }
            if pr > 0.0 {
                out[cell(&h[PROMPT.len()..])] += pr;
            }
        }
        out
    }

    /// The chi-square quantile of `df` degrees of freedom at an upper tail of 1e-6 (Wilson-Hilferty); with no degree
    /// of freedom (one cell), only a statistic of zero passes.
    fn chi2_crit(df: f64) -> f64 {
        if df < 1.0 {
            return 1e-9;
        }
        let z = 4.753_424; // the standard normal's upper 1e-6 quantile
        let a = 2.0 / (9.0 * df);
        df * (1.0 - a + z * a.sqrt()).powi(3)
    }

    /// What a run of generations gave: the counts per cell and the engine's totals.
    struct Counts {
        cells: Vec<u64>,
        drafted: usize,
        accepted: usize,
        passes: usize,
        len: usize,
    }

    /// `n` seeded generations of `len` tokens under `policy`, each from a fresh toy target and its own stream.
    #[allow(clippy::too_many_arguments)]
    fn run<S: DraftSource<Toy>>(mut src: impl FnMut() -> S, policy: Policy, temp: f32, top_p: f32, len: usize, n: usize, salt: u64) -> Counts {
        let mut c = Counts { cells: vec![0; V.pow(K as u32)], drafted: 0, accepted: 0, passes: 0, len };
        for i in 0..n {
            let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![] };
            let mut s = Sampler { temp, top_p, state: mix(salt ^ i as u64) };
            let g = generate_sampled(&mut t, &mut src(), &PROMPT, len, policy, &mut s).unwrap();
            assert_eq!(g.tokens.len(), len);
            // `ln p` of every token after the first, the plain sampler's distribution at its row.
            if i < 50 {
                assert_eq!(g.logp.len(), len - 1);
                let s0 = Sampler { temp, top_p, state: 0 };
                for j in 1..len {
                    let mut h = PROMPT.to_vec();
                    h.extend_from_slice(&g.tokens[..j]);
                    let want = Dist::of(&s0, &target_logits(&h)).unwrap().p(g.tokens[j]).ln();
                    assert!((f64::from(g.logp[j - 1]) - want).abs() < 1e-5, "token {j}: ln p {} against {want}", g.logp[j - 1]);
                }
            }
            assert_eq!(t.ctx.len(), PROMPT.len() + len - 1, "the cache holds what plain decoding fed");
            assert_eq!(&t.ctx[PROMPT.len()..], &g.tokens[..len - 1]);
            c.cells[cell(&g.tokens)] += 1;
            c.drafted += g.drafted;
            c.accepted += g.accepted;
            c.passes += g.passes;
        }
        c
    }

    /// The chi-square statistic of `c` against `exact`, its quantile at 1e-6, and the count that fell in cells of
    /// probability zero.
    fn chi2(c: &Counts, exact: &[f64]) -> (f64, f64, u64) {
        let n: u64 = c.cells.iter().sum();
        let (mut x, mut df, mut impossible) = (0.0, -1.0, 0);
        for (&o, &p) in c.cells.iter().zip(exact) {
            if p == 0.0 {
                impossible += o;
                continue;
            }
            let e = p * n as f64;
            x += (o as f64 - e).powi(2) / e;
            df += 1.0;
        }
        (x, chi2_crit(df), impossible)
    }

    fn assert_plain(name: &str, c: &Counts, temp: f32, top_p: f32) {
        let (x, crit, impossible) = chi2(c, &exact(temp, top_p, c.len));
        eprintln!("{name}: chi2 {x:.1} against {crit:.1}, drafted {}, accepted {}, passes {}", c.drafted, c.accepted, c.passes);
        assert_eq!(impossible, 0, "{name}: a sequence of probability zero came out");
        assert!(x < crit, "{name}: chi2 {x:.1} over its 1e-6 quantile {crit:.1}: not the plain sampler's distribution");
    }

    const N: usize = 40_000;

    /// The plain sampled loop of the engine is the plain sampler: one draw a token from the same weights.
    #[test]
    fn the_plain_sampled_loop_is_the_plain_sampler() {
        let c = run(|| NoDraft, Policy::Plain, 1.0, 1.0, 5, N, 1);
        assert_plain("plain", &c, 1.0, 1.0);
        // Token for token: the engine's plain loop reads the stream as the server's plain loop does.
        for seed in 0..50u64 {
            let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![] };
            let mut s = Sampler { temp: 0.8, top_p: 0.9, state: seed };
            let g = generate_sampled(&mut t, &mut NoDraft, &PROMPT, 6, Policy::Plain, &mut s).unwrap();
            let mut s = Sampler { temp: 0.8, top_p: 0.9, state: seed };
            let mut h = PROMPT.to_vec();
            let want: Vec<u32> = (0..6)
                .map(|_| {
                    let l = target_logits(&h);
                    let x = s.pick(&candle_core::Tensor::new(l.as_slice(), &candle_core::Device::Cpu).unwrap()).unwrap();
                    h.push(x);
                    x
                })
                .collect();
            assert_eq!(g.tokens, want, "seed {seed}");
        }
    }

    /// (a) A drafter that samples from its own `q`, fixed k of 1 to 3 and the auto rule's sampled form: the plain
    /// distribution, at T = 1 and T = 0.7 with a nucleus of 0.9 (`p` truncated, `q` not).
    #[test]
    fn sampled_drafts_give_the_plain_distribution() {
        for (temp, top_p) in [(1.0f32, 1.0f32), (0.7, 0.9)] {
            for k in 1..=3 {
                let c = run(|| ToyDraft { q: Q::Dense, chain: vec![] }, Policy::Fixed(k), temp, top_p, 5, N, 10 + k as u64);
                assert!(c.accepted > N / 4 && c.accepted < c.drafted, "k {k}: {} of {}", c.accepted, c.drafted);
                assert_plain(&format!("dense k{k} T{temp} top_p {top_p}"), &c, temp, top_p);
            }
            let auto = Policy::Auto(AutoK::TUNED, Sources::HEAD);
            let c = run(|| ToyDraft { q: Q::Dense, chain: vec![] }, auto, temp, top_p, 7, N, 20);
            assert!(c.drafted > N, "the auto rule drafted {} drafts", c.drafted);
            assert_plain(&format!("dense auto T{temp} top_p {top_p}"), &c, temp, top_p);
        }
        // The sources the server runs on CUDA: the copy gate in front of the head (audit 2026-12-13 F2).
        let served = Sources::parse("copy-gate+head").expect("the served sources");
        let c = run(|| ToyDraft { q: Q::Dense, chain: vec![] }, Policy::Auto(AutoK::TUNED, served), 1.0, 1.0, 7, N, 21);
        assert!(c.drafted > N, "copy-gate+head drafted {} drafts", c.drafted);
        assert_plain("dense auto copy-gate+head", &c, 1.0, 1.0);
    }

    /// A stop token inside a sampled generation (token 3, which the target masks after a 2): every policy ends at
    /// the stop without emitting it, the cache holds the prompt and every token emitted, nothing after the stop, and
    /// the plain policy is the plain sampler token for token up to the stop (audit 2026-12-13 F1).
    #[test]
    fn a_stop_token_ends_every_sampled_loop_at_the_stop() {
        let copy = Sources { copy: Some(CopyConfig { follow: true, ..CopyConfig::default() }), head: false, gate: None };
        let served = Sources::parse("copy-gate+head").unwrap();
        let mut stopped = 0;
        for seed in 0..300u64 {
            let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![3] };
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: seed };
            let plain = generate_sampled(&mut t, &mut NoDraft, &PROMPT, 12, Policy::Plain, &mut s).unwrap();
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: seed };
            let mut h = PROMPT.to_vec();
            let mut want = vec![];
            for _ in 0..12 {
                let x = s.pick(&candle_core::Tensor::new(target_logits(&h).as_slice(), &candle_core::Device::Cpu).unwrap()).unwrap();
                if x == 3 {
                    break;
                }
                want.push(x);
                h.push(x);
            }
            assert_eq!(plain.tokens, want, "seed {seed}: the plain policy");
            let policies = [
                Policy::Fixed(1),
                Policy::Fixed(3),
                Policy::Auto(AutoK::TUNED, Sources::HEAD),
                Policy::Auto(AutoK::TUNED, served),
                Policy::Auto(AutoK::TUNED, copy),
            ];
            for (i, policy) in policies.into_iter().enumerate() {
                let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![3] };
                let mut s = Sampler { temp: 1.0, top_p: 1.0, state: seed };
                let g = if i == 4 {
                    generate_sampled(&mut t, &mut NoDraft, &PROMPT, 12, policy, &mut s)
                } else {
                    generate_sampled(&mut t, &mut ToyDraft { q: Q::Dense, chain: vec![] }, &PROMPT, 12, policy, &mut s)
                }
                .unwrap();
                assert!(!g.tokens.contains(&3), "seed {seed} policy {i}: the stop emitted");
                assert_eq!(g.stopped, g.tokens.len() < 12, "seed {seed} policy {i}");
                let fed = if g.stopped { g.tokens.len() } else { g.tokens.len() - 1 };
                assert_eq!(&t.ctx[..PROMPT.len()], &PROMPT, "seed {seed} policy {i}");
                assert_eq!(&t.ctx[PROMPT.len()..], &g.tokens[..fed], "seed {seed} policy {i}: the cache past the stop");
                stopped += usize::from(g.stopped);
            }
        }
        assert!(stopped > 100, "the stop came out {stopped} times only");
    }

    /// (b) Point masses: a greedy drafter through the default [`DraftSource::next_sampled`], and the copies of the
    /// context (a prompt that repeats, so the matcher proposes).
    #[test]
    fn point_mass_sources_give_the_plain_distribution() {
        let c = run(|| GreedyDraft { chain: vec![] }, Policy::Fixed(2), 1.0, 1.0, 5, N, 30);
        assert!(c.drafted > 0 && c.accepted > 0);
        assert_plain("greedy point k2", &c, 1.0, 1.0);
        let auto = Policy::Auto(AutoK::TUNED, Sources::HEAD);
        let c = run(|| GreedyDraft { chain: vec![] }, auto, 1.0, 1.0, 7, N, 31);
        assert!(c.drafted > 0);
        assert_plain("greedy point auto", &c, 1.0, 1.0);
        let c = run(|| CopySource::new(CopyConfig::default(), 0), Policy::Fixed(3), 1.2, 1.0, 6, N, 32);
        assert!(c.drafted > N / 2, "copies verified: {}", c.drafted);
        assert_plain("copy k3", &c, 1.2, 1.0);
        let copy = Sources { copy: Some(CopyConfig { follow: true, ..CopyConfig::default() }), head: false, gate: None };
        let c = run(|| NoDraft, Policy::Auto(AutoK::TUNED, copy), 1.2, 1.0, 7, N, 33);
        assert!(c.drafted > N / 4, "copies verified: {}", c.drafted);
        assert_plain("copy auto", &c, 1.2, 1.0);
    }

    /// The sampled form of STEADY ([`Calibrated::steady_plain`]): the first plain step after the prompt is not priced,
    /// so the second step is plain too, where TUNED already asks the head. The choice reads the step's position only, never a
    /// drawn token, so the output keeps the plain sampler's distribution, with dense drafts and with copies.
    #[test]
    fn steady_sampled_gives_the_plain_distribution() {
        let first_two = |auto: AutoK| {
            let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![] };
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 5 };
            let g = generate_sampled(&mut t, &mut ToyDraft { q: Q::Dense, chain: vec![] }, &PROMPT, 7, Policy::Auto(auto, Sources::HEAD), &mut s)
                .unwrap();
            // (rows, accepted, whether the head drafted): a plain step of the rule's own drafts nothing.
            g.pass_log.iter().take(2).map(|p| (p.0, p.1, p.3 > 0.0)).collect::<Vec<_>>()
        };
        assert_eq!(first_two(AutoK::STEADY), vec![(1, 0, false), (1, 0, false)], "STEADY: two plain steps first");
        assert!(first_two(AutoK::TUNED)[1].2, "TUNED asks the head at its second pass");
        for (temp, top_p) in [(1.0f32, 1.0f32), (0.7, 0.9)] {
            let c = run(|| ToyDraft { q: Q::Dense, chain: vec![] }, Policy::Auto(AutoK::STEADY, Sources::HEAD), temp, top_p, 7, N, 70);
            assert!(c.drafted > N, "STEADY drafted {} drafts", c.drafted);
            assert_plain(&format!("dense STEADY T{temp} top_p {top_p}"), &c, temp, top_p);
        }
        let copy = Sources { copy: Some(CopyConfig { follow: true, ..CopyConfig::default() }), head: false, gate: None };
        let c = run(|| NoDraft, Policy::Auto(AutoK::STEADY, copy), 1.2, 1.0, 7, N, 71);
        assert!(c.drafted > N / 4, "copies verified: {}", c.drafted);
        assert_plain("copy STEADY", &c, 1.2, 1.0);
    }

    /// (c) A drafter whose `q` is the target's `p` accepts every draft, and the token after a full block is drawn
    /// from `p`.
    #[test]
    fn a_drafter_equal_to_the_target_accepts_everything() {
        for k in [1usize, 2] {
            let c = run(|| ToyDraft { q: Q::Equal, chain: vec![] }, Policy::Fixed(k), 1.0, 1.0, 5, N, 40 + k as u64);
            assert!(c.drafted > 0);
            assert_eq!(c.accepted, c.drafted, "k {k}: a draft of q = p was rejected");
            assert_plain(&format!("equal k{k}"), &c, 1.0, 1.0);
        }
    }

    /// (d) `q` zero where `p` is not (two candidates of four), and `p` zero where `q` is not (token 3 masked after a
    /// 2, and a nucleus of 0.5 that cuts most of the row).
    #[test]
    fn zeros_on_either_side_give_the_plain_distribution() {
        let c = run(|| ToyDraft { q: Q::Sparse, chain: vec![] }, Policy::Fixed(3), 1.0, 1.0, 5, N, 50);
        assert_plain("sparse k3", &c, 1.0, 1.0);
        let c = run(|| ToyDraft { q: Q::Sparse, chain: vec![] }, Policy::Fixed(2), 1.3, 0.5, 5, N, 51);
        assert_plain("sparse k2 top_p 0.5", &c, 1.3, 0.5);
        let c = run(|| ToyDraft { q: Q::Dense, chain: vec![] }, Policy::Fixed(3), 1.0, 0.5, 5, N, 52);
        assert_plain("dense k3 top_p 0.5", &c, 1.0, 0.5);
    }

    /// (e) The nucleus: `top_p` from a single token (0) to the whole row (1), the drafter's `q` left whole. `top_k`
    /// and the repetition penalties are not settings of the plain sampler (the server lists them as ignored for both
    /// paths), so there is no case of them.
    #[test]
    fn every_nucleus_gives_the_plain_distribution() {
        for (i, top_p) in [0.0f32, 0.3, 0.8, 0.95].into_iter().enumerate() {
            let c = run(|| ToyDraft { q: Q::Dense, chain: vec![] }, Policy::Fixed(2), 0.9, top_p, 5, N / 2, 60 + i as u64);
            assert_plain(&format!("dense k2 top_p {top_p}"), &c, 0.9, top_p);
        }
    }

    /// One draft against one row, enumerated where it can be: the token out of [`verdict`] has the target's
    /// distribution, for a dense, a sparse and a point-mass draft; every draft of `q = p` is accepted.
    #[test]
    fn the_verdict_of_one_draft_is_p() {
        let row = vec![0.9f32, -0.4, 1.7, 0.2];
        let s0 = Sampler { temp: 1.0, top_p: 1.0, state: 0 };
        let p = Dist::of(&s0, &row).unwrap();
        let ql = vec![1.5f32, 0.8, -1.0, 0.0];
        for (name, q) in [
            ("dense", q_dense(&ql, 1.0).unwrap()),
            ("sparse", q_sparse(&[0, 1], &[1.5, 0.8], 1.0).unwrap()),
            ("point", DraftQ::Point),
            ("equal", {
                let mut w = vec![0f32; V];
                for (i, x) in s0.weights(&row).unwrap() {
                    w[i as usize] = x;
                }
                DraftQ::Dense { w, total: p.mass }
            }),
        ] {
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 77 };
            let n = 200_000;
            let mut cells = [0u64; V];
            let mut rejected = 0;
            for _ in 0..n {
                let d = match q {
                    DraftQ::Point => Draft::point(0, 1.0),
                    _ => draw_draft(q.clone(), &mut s).unwrap(),
                };
                let v = verdict(std::slice::from_ref(&d), &mut |_| Ok(row.clone()), &mut s).unwrap();
                let (a, next) = (v.accepted, v.next);
                let emitted = if a == 1 { d.token } else { next };
                assert!((v.logp[0] - p.p(emitted).ln()).abs() < 1e-12);
                cells[(if a == 1 { d.token } else { next }) as usize] += 1;
                rejected += usize::from(a == 0);
            }
            let x: f64 = cells.iter().enumerate().map(|(y, &o)| (o as f64 - p.p(y as u32) * n as f64).powi(2) / (p.p(y as u32) * n as f64)).sum();
            eprintln!("verdict {name}: chi2 {x:.1} against {:.1}, rejected {rejected}", chi2_crit(3.0));
            assert!(x < chi2_crit(3.0), "{name}: chi2 {x:.1}");
            if name == "equal" {
                assert_eq!(rejected, 0);
            }
        }
    }

    /// The fast target distribution ([`Dist::of`]) and the reference built on the plain sampler's own sorted vector
    /// ([`Dist::reference`]) judge every pass alike: the same drafts accepted, the same token after them, the same
    /// `ln p` bits, the stream left in the same state. Rows of widths 4, 1,000 and 200,058, shaped as a softcapped
    /// model's, with f16 mantissas (equal weights), all equal, one dominant, a third masked; dense, sparse and point
    /// drafts; temperatures and nuclei from 0 to 1. A NaN is refused by both, with the same message.
    #[test]
    fn fast_and_reference_verdicts_agree() {
        let settings = [(1.0f32, 1.0f32), (1.0, 0.95), (0.7, 0.9), (1.0, 0.0), (0.7, 1.0), (1.3, 0.5)];
        let (mut passes, mut rejected) = (0usize, 0usize);
        for n in [4usize, 1000, 200_058] {
            let rows = crate::nucleus::tests::rows(n as u64 + 1, n);
            for (ri, (what, _)) in rows.iter().enumerate() {
                for (si, &(temp, top_p)) in settings.iter().enumerate() {
                    if n == 200_058 && si > 2 {
                        continue;
                    }
                    let k = 3usize;
                    // The target's rows: the row and three others of the set, so drafts meet rows they did not see.
                    let target: Vec<Vec<f32>> = (0..=k).map(|i| rows[(ri + i) % rows.len()].1.clone()).collect();
                    let drafter = &rows[(ri + 1) % rows.len()].1;
                    let reps = if n > 10_000 { 3 } else { 24 };
                    for rep in 0..reps {
                        let mut s =
                            Sampler { temp, top_p, state: mix(n as u64 ^ (ri as u64) << 8 ^ (si as u64) << 16 ^ rep) };
                        let kind = rep % 3;
                        let drafts: Vec<Draft> = (0..k)
                            .map(|i| match kind {
                                0 => draw_draft(q_dense(&target[(i + rep as usize) % (k + 1)], temp).unwrap(), &mut s)
                                    .unwrap(),
                                1 => {
                                    let c: Vec<u32> =
                                        (0..16.min(n) as u32).map(|j| (j * 7919 + i as u32) % n as u32).collect();
                                    let sc: Vec<f32> = c.iter().map(|&j| drafter[j as usize]).collect();
                                    draw_draft(q_sparse(&c, &sc, temp).unwrap(), &mut s).unwrap()
                                }
                                _ => Draft::point((s.next_u64() % n as u64) as u32, 1.0),
                            })
                            .collect();
                        let mut a = Sampler { temp, top_p, state: s.state };
                        let mut b = Sampler { temp, top_p, state: s.state };
                        let fast = verdict_with(&drafts, &mut |i| Ok(target[i].clone()), &mut a, Dist::of).unwrap();
                        let slow =
                            verdict_with(&drafts, &mut |i| Ok(target[i].clone()), &mut b, Dist::reference).unwrap();
                        let ctx = format!("{what}, n {n}, T {temp}, top_p {top_p}, rep {rep}");
                        assert_eq!((fast.accepted, fast.next), (slow.accepted, slow.next), "{ctx}");
                        let bits = |l: &[f64]| l.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&fast.logp), bits(&slow.logp), "{ctx}: ln p");
                        assert_eq!(a.state, b.state, "{ctx}: the stream");
                        passes += 1;
                        rejected += usize::from(fast.accepted < k);
                    }
                }
            }
        }
        eprintln!("{passes} passes, {rejected} with a rejection");
        assert!(rejected > passes / 4, "the residual was reached {rejected} times in {passes}");
        let mut bad = vec![0.5f32; 1000];
        bad[17] = f32::NAN;
        let s = Sampler { temp: 1.0, top_p: 0.9, state: 0 };
        let (e1, e2) =
            (Dist::of(&s, &bad).err().unwrap().to_string(), Dist::reference(&s, &bad).err().unwrap().to_string());
        assert!(e1.contains("logit 17 is NaN"), "{e1}");
        assert_eq!(e1, e2);
    }

    /// The draws of a draft read `q` and nothing else: over a sparse `q` only its candidates come out, in its
    /// proportions, and a point mass is never drawn.
    #[test]
    fn a_draft_is_drawn_from_its_own_q() {
        let q = q_sparse(&[5, 9, 2], &[0.0, 1.0, -1.0], 0.5).unwrap();
        let mut s = Sampler { temp: 0.5, top_p: 1.0, state: 3 };
        let mut c = [0u64; 10];
        for _ in 0..100_000 {
            let d = draw_draft(q.clone(), &mut s).unwrap();
            assert_eq!(d.conf, q.conf());
            c[d.token as usize] += 1;
        }
        let want = |x: u32| q.prob(x, x) * 100_000.0;
        let x: f64 = [5u32, 9, 2].iter().map(|&t| (c[t as usize] as f64 - want(t)).powi(2) / want(t)).sum();
        assert!(x < chi2_crit(2.0), "chi2 {x:.1}");
        assert_eq!(c.iter().sum::<u64>(), c[5] + c[9] + c[2]);
        assert!(draw_draft(DraftQ::Point, &mut s).is_err());
    }

    /// The settings and policies refused by name, and a target with no logits.
    #[test]
    fn what_sampled_decoding_refuses_is_named() {
        assert!(refusal(&Sampler { temp: 0.0, top_p: 1.0, state: 0 }).unwrap().contains("greedy"));
        assert!(refusal(&Sampler { temp: f32::NAN, top_p: 1.0, state: 0 }).unwrap().contains("finite"));
        assert!(refusal(&Sampler { temp: 0.7, top_p: f32::INFINITY, state: 0 }).unwrap().contains("finite"));
        assert_eq!(refusal(&Sampler { temp: 0.7, top_p: 0.9, state: 0 }), None);
        assert!(policy_refusal(Policy::Auto(AutoK::METAL, Sources::HEAD)).unwrap().contains("bucket rule"));
        assert_eq!(policy_refusal(Policy::Auto(AutoK::TUNED, Sources::HEAD)), None);
        let m = crate::model::tests_support::tiny_model_kernel();
        let mut cache = crate::lm::CausalLm::new_cache(&m);
        let mut t = crate::decode::lm::LmTarget::new(&m, &mut cache, 0, &[]);
        let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 0 };
        let e = decode_sampled(&mut t, &mut NoDraft, 1, &[1], 4, Policy::Auto(AutoK::METAL, Sources::HEAD), &mut s, &mut |_| true);
        assert!(e.unwrap_err().to_string().contains("bucket rule"));
    }

    /// The host's cost of the method on Inkling's vocabulary (200,058), measured where it runs: the target's `p` of
    /// one row (the plain sampler's own weights, whose nucleus sorts the whole row at `top_p` 1), a head draft's
    /// dense `q`, a DFlash2 draft's `q` of 16 candidates, a verdict of one draft. Timing only, so ignored by default:
    /// `cargo test --release -p llvq-llm --lib host_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn host_cost_of_the_method() {
        let n = 200_058;
        let mut x = 9u64;
        let row: Vec<f32> = (0..n)
            .map(|_| {
                x = mix(x);
                // A peaked row: a few tokens far above a long tail, as a language model's logits are.
                let u = (x >> 40) as f32 / (1u64 << 24) as f32;
                if x.is_multiple_of(997) { 12.0 + 4.0 * u } else { 6.0 * u - 3.0 }
            })
            .collect();
        let time = |what: &str, reps: usize, f: &mut dyn FnMut()| {
            f();
            let t = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            eprintln!("{what}: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
        };
        for (temp, top_p) in [(1.0f32, 1.0f32), (0.7, 0.9), (1.0, 0.95)] {
            let s = Sampler { temp, top_p, state: 1 };
            time(&format!("p of one row, T {temp} top_p {top_p}"), 20, &mut || {
                std::hint::black_box(Dist::of(&s, &row).unwrap());
            });
            time(&format!("head q of one draft, T {temp}"), 20, &mut || {
                std::hint::black_box(q_dense(&row, temp).unwrap());
            });
            let mut s2 = Sampler { temp, top_p, state: 2 };
            let q = q_dense(&row, temp).unwrap();
            time(&format!("head draw of one draft, T {temp}"), 20, &mut || {
                std::hint::black_box(draw_draft(q.clone(), &mut s2).unwrap());
            });
            let d = draw_draft(q.clone(), &mut s2).unwrap();
            time(&format!("verdict of one dense draft, T {temp} top_p {top_p}"), 20, &mut || {
                std::hint::black_box(verdict(std::slice::from_ref(&d), &mut |_| Ok(row.clone()), &mut s2).unwrap());
            });
        }
        let c: Vec<u32> = (0..16).collect();
        let sc: Vec<f32> = (0..16).map(|i| i as f32 * 0.3).collect();
        let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 3 };
        time("dflash2 q and draw of one draft", 10_000, &mut || {
            std::hint::black_box(draw_draft(q_sparse(&c, &sc, 1.0).unwrap(), &mut s).unwrap());
        });
        time("copy of one row (the row's clone)", 200, &mut || {
            std::hint::black_box(row.clone());
        });
    }

    /// The target's distribution as it stood at 80246247, verbatim but for its name: the plain sampler's sorted
    /// vector, its f64 mass in that order, `p` by a linear search, the residual in the sorted order. The "before"
    /// arm of [`host_cost_fast_against_80246247`].
    struct OldDist {
        w: Vec<(u32, f32)>,
        mass: f64,
    }

    impl OldDist {
        fn of(s: &Sampler, row: &[f32]) -> Result<Self> {
            let w = s.weights(row).map_err(|e| candle_core::Error::msg(format!("{e:#}")))?;
            let mass = w.iter().map(|e| f64::from(e.1)).sum();
            Ok(OldDist { w, mass })
        }
        fn p(&self, x: u32) -> f64 {
            self.w.iter().find(|e| e.0 == x).map_or(0.0, |e| f64::from(e.1) / self.mass)
        }
        fn draw(&self, s: &mut Sampler) -> u32 {
            s.draw(&self.w)
        }
        fn residual(&self, d: &Draft, s: &mut Sampler) -> u32 {
            let r: Vec<(u32, f64)> =
                self.w.iter().map(|&(y, v)| (y, (f64::from(v) / self.mass - d.q.prob(y, d.token)).max(0.0))).collect();
            let total: f64 = r.iter().map(|e| e.1).sum();
            let u = s.uniform();
            if total <= 0.0 {
                return self.draw(s);
            }
            scan(r.into_iter(), u * total).expect("a residual of positive mass")
        }
    }

    /// [`verdict`] at 80246247 over [`OldDist`].
    fn old_verdict(
        drafts: &[Draft],
        row: &mut dyn FnMut(usize) -> Result<Vec<f32>>,
        s: &mut Sampler,
    ) -> Result<Verdict> {
        let mut logp = Vec::with_capacity(drafts.len() + 1);
        for (i, d) in drafts.iter().enumerate() {
            let p = OldDist::of(s, &row(i)?)?;
            let q = d.q.prob(d.token, d.token);
            let pd = p.p(d.token);
            if accept(s.uniform(), pd, q) {
                logp.push(pd.ln());
                continue;
            }
            let next = p.residual(d, s);
            logp.push(p.p(next).ln());
            return Ok(Verdict { accepted: i, next, logp });
        }
        let p = OldDist::of(s, &row(drafts.len())?)?;
        let next = p.draw(s);
        logp.push(p.p(next).ln());
        Ok(Verdict { accepted: drafts.len(), next, logp })
    }

    /// The head's `q` at 80246247: the weights, then their total in a second pass.
    fn old_q_dense(l: &[f32], temp: f32) -> DraftQ {
        let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let w: Vec<f32> = l.iter().map(|&x| ((x - max) / temp).exp()).collect();
        let total = w.iter().map(|&x| f64::from(x)).sum();
        DraftQ::Dense { w, total }
    }

    /// The host's cost of sampling on Inkling's vocabulary, before (the code of 80246247, [`OldDist`]) and after
    /// ([`Dist::of`], [`crate::nucleus::Row`]), on the rows of `LLVQ_SAMPLER_ROWS` (comma-separated files of f32
    /// rows of 200,058 logits) or, unset, on synthetic softcapped rows. Three arms a setting: the plain sampler's
    /// pick of one token (`Sampler::pick_reference` against `Sampler::pick`, on the host row), the server's plain
    /// step (the pick and its `ln p`), and one speculative pass of four head drafts (each a dense `q` and a draw,
    /// from the row with noise added) judged on five rows, the rows' copies included in both arms. Rounds
    /// interleave the arms; each round's figure is its mean over the rows; the median and the range of the rounds
    /// are printed. Also: the share of draws that needed the reference's sort, and the head's size. A host
    /// microbench, no model: `cargo test --release -p llvq-llm --lib host_cost_fast -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn host_cost_fast_against_80246247() {
        const N: usize = 200_058;
        const ROUNDS: usize = 7;
        const KD: usize = 4;
        let rows: Vec<Vec<f32>> = match std::env::var("LLVQ_SAMPLER_ROWS") {
            Ok(paths) => paths
                .split(',')
                .flat_map(|path| {
                    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
                    assert_eq!(b.len() % (4 * N), 0, "{path}: not rows of {N} f32");
                    let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    v.chunks(N).map(|r| r.to_vec()).collect::<Vec<_>>()
                })
                .collect(),
            Err(_) => crate::nucleus::tests::rows(1, N).into_iter().take(3).map(|r| r.1).collect(),
        };
        let nr = rows.len();
        let mut z = 77u64;
        let noisy: Vec<Vec<f32>> = rows
            .iter()
            .map(|r| {
                r.iter()
                    .map(|&x| {
                        z = mix(z ^ 1);
                        x + ((z >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
                    })
                    .collect()
            })
            .collect();
        println!("{nr} rows of {N} logits");
        let med = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            format!("median {:.3} ms, range {:.3}..{:.3}", v[v.len() / 2], v[0], v[v.len() - 1])
        };
        for (temp, top_p) in [(1.0f32, 1.0f32), (1.0, 0.95), (0.7, 0.9)] {
            let (mut heads, mut fb, mut draws) = (vec![], 0usize, 0usize);
            for (i, r) in rows.iter().enumerate() {
                let s = Sampler { temp, top_p, state: 0 };
                let row = s.row(r).unwrap();
                heads.push(row.head_len().unwrap_or(N));
                let mut st = i as u64;
                for _ in 0..200 {
                    st = mix(st + 1);
                    fb += usize::from(row.draw_detail(st).1);
                    draws += 1;
                }
            }
            heads.sort_unstable();
            println!(
                "T {temp} top_p {top_p}: head of {}..{} tokens (median {}), {fb} of {draws} draws on a shared weight",
                heads[0],
                heads[nr - 1],
                heads[nr / 2]
            );
            let mut t = [vec![], vec![], vec![], vec![], vec![], vec![]];
            for round in 0..ROUNDS {
                let seed = 1000 * round as u64;
                let mut time = |slot: usize, f: &mut dyn FnMut(usize)| {
                    let t0 = std::time::Instant::now();
                    for i in 0..nr {
                        f(i);
                    }
                    t[slot].push(t0.elapsed().as_secs_f64() * 1e3 / nr as f64);
                };
                let tensors: Vec<candle_core::Tensor> = rows
                    .iter()
                    .map(|r| candle_core::Tensor::new(r.as_slice(), &candle_core::Device::Cpu).unwrap())
                    .collect();
                let (mut a, mut b) = (Sampler { temp, top_p, state: seed }, Sampler { temp, top_p, state: seed });
                let (mut xa, mut xb) = (vec![], vec![]);
                time(0, &mut |i| xa.push(a.pick_reference(&tensors[i]).unwrap()));
                time(1, &mut |i| xb.push(b.pick(&tensors[i]).unwrap()));
                assert_eq!(xa, xb, "round {round}: the plain picks differ");
                let (mut a, mut b) = (Sampler { temp, top_p, state: seed }, Sampler { temp, top_p, state: seed });
                time(2, &mut |i| {
                    let p = OldDist::of(&a, &rows[i]).unwrap();
                    let x = p.draw(&mut a);
                    std::hint::black_box(p.p(x).ln());
                });
                time(3, &mut |i| {
                    let p = Dist::of(&b, &rows[i]).unwrap();
                    let x = p.draw(&mut b);
                    std::hint::black_box(p.p(x).ln());
                });
                let pass = |i: usize, s: &mut Sampler, old: bool| {
                    let drafts: Vec<Draft> = (0..KD)
                        .map(|j| {
                            let l = &noisy[(i + j) % nr];
                            let q = if old { old_q_dense(l, temp) } else { q_dense(l, temp).unwrap() };
                            draw_draft(q, s).unwrap()
                        })
                        .collect();
                    let mut row = |j: usize| Ok(rows[(i + j) % nr].clone());
                    let v = if old { old_verdict(&drafts, &mut row, s) } else { verdict(&drafts, &mut row, s) };
                    std::hint::black_box(v.unwrap());
                };
                let (mut a, mut b) = (Sampler { temp, top_p, state: seed }, Sampler { temp, top_p, state: seed });
                time(4, &mut |i| pass(i, &mut a, true));
                time(5, &mut |i| pass(i, &mut b, false));
            }
            let names =
                ["plain pick, 80246247", "plain pick, now", "server plain step, 80246247", "server plain step, now"];
            for (slot, name) in names.iter().enumerate() {
                println!("T {temp} top_p {top_p}: {name}: {} a token", med(&mut t[slot]));
            }
            println!(
                "T {temp} top_p {top_p}: speculative pass of {KD} head drafts, 80246247: {} a pass",
                med(&mut t[4])
            );
            println!("T {temp} top_p {top_p}: speculative pass of {KD} head drafts, now: {} a pass", med(&mut t[5]));
        }
        let r = &rows[0];
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            std::hint::black_box(r.clone());
        }
        println!("copy of one row: {:.3} ms", t0.elapsed().as_secs_f64() * 1e3 / 50.0);
    }

    /// The tiny Qwen3 through [`crate::decode::lm::LmTarget`]: the plain sampled loop is the plain sampler token for
    /// token, and a copy source in rows passes made of steps decodes, its drafts verified by `rows_logits` and its
    /// cache back to the tokens fed.
    #[test]
    fn the_tiny_qwen_samples_through_the_engine() {
        let m = crate::model::tests_support::tiny_model_kernel();
        let prompt: Vec<u32> = [1u32, 5, 9, 2, 7, 5, 9, 2, 7, 5, 9].to_vec();
        let mut drafted = 0;
        for seed in 0..4u64 {
            let mut cache = crate::lm::CausalLm::new_cache(&m);
            let mut t = crate::decode::lm::LmTarget::new(&m, &mut cache, 0, &[]).rows_by_steps(8);
            let mut s = Sampler { temp: 1.0, top_p: 0.95, state: seed };
            let g = generate_sampled(&mut t, &mut CopySource::new(CopyConfig::default(), 0), &prompt, 12, Policy::Fixed(3), &mut s).unwrap();
            assert_eq!(g.tokens.len(), 12);
            assert_eq!(t.mark().1, prompt.len() + 11, "seed {seed}: the cache holds the prompt and the tokens fed");
            // A source that drafts at every pass, so `rows_logits` runs whatever the tiny model samples.
            let mut cache = crate::lm::CausalLm::new_cache(&m);
            let mut t = crate::decode::lm::LmTarget::new(&m, &mut cache, 0, &[]).rows_by_steps(8);
            let mut s = Sampler { temp: 1.0, top_p: 0.95, state: seed };
            let g = generate_sampled(&mut t, &mut Always(5), &prompt, 12, Policy::Fixed(3), &mut s).unwrap();
            assert_eq!(g.tokens.len(), 12);
            assert_eq!(t.mark().1, prompt.len() + 11, "seed {seed}: drafted, the cache holds the prompt and the tokens fed");
            drafted += g.drafted;
            let mut cache = crate::lm::CausalLm::new_cache(&m);
            let mut t = crate::decode::lm::LmTarget::new(&m, &mut cache, 0, &[]);
            let mut s = Sampler { temp: 1.0, top_p: 0.95, state: seed };
            let plain = generate_sampled(&mut t, &mut NoDraft, &prompt, 12, Policy::Plain, &mut s).unwrap();
            let mut cache = crate::lm::CausalLm::new_cache(&m);
            let mut s = Sampler { temp: 1.0, top_p: 0.95, state: seed };
            // The engine reads the prompt but its last token, then steps that token: the same here.
            let n = prompt.len();
            crate::lm::CausalLm::prefill(&m, &prompt[..n - 1], &mut cache).unwrap();
            let mut l = crate::lm::CausalLm::step(&m, prompt[n - 1], n - 1, &mut cache).unwrap();
            let mut want = vec![];
            for i in 0..12 {
                let x = s.pick(&l.flatten_all().unwrap().to_dtype(candle_core::DType::F32).unwrap()).unwrap();
                want.push(x);
                l = crate::lm::CausalLm::step(&m, x, n + i, &mut cache).unwrap();
            }
            assert_eq!(plain.tokens, want, "seed {seed}");
        }
        assert!(drafted > 0, "no draft reached rows_logits");
    }

    /// A source that drafts `k` times the same token at every pass, a point mass.
    struct Always(u32);

    impl<T: Target> DraftSource<T> for Always {
        fn needs_taps(&self) -> bool {
            false
        }
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn begin(&mut self, _t: &mut T, _anchor: u32) -> Result<()> {
            Ok(())
        }
        fn next(&mut self, _t: &mut T) -> Result<(u32, f32)> {
            Ok((self.0, 0.9))
        }
        fn block(&mut self, _t: &mut T, _text: &[u32], _anchor: u32, k: usize, room: usize) -> Result<Vec<u32>> {
            Ok(vec![self.0; k.min(room)])
        }
    }

    /// The scope of the module's claim (audit 2026-12-13 A1): a token whose weight the plain draw's f32 running sum
    /// absorbs is never drawn plainly, whatever the stream gives, and the nucleus leaves it out of `p` too, even at
    /// `top_p` 1, so the two paths differ by the running sum's rounding only, never by a whole token.
    #[test]
    fn an_absorbed_token_is_outside_p_as_outside_the_plain_draw() {
        // Token 0 at logit 0, token 1 at -20: weight e^-20 = 2.1e-9, under half an f32 ulp of token 0's.
        let row = [0.0f32, -20.0];
        let s = Sampler { temp: 1.0, top_p: 1.0, state: 0 };
        assert_eq!(Dist::of(&s, &row).unwrap().p(1), 0.0, "the fast path");
        assert_eq!(Dist::reference(&s, &row).unwrap().p(1), 0.0, "the reference");
        // At -16 (1.1e-7, over half an ulp) the token moves the sum: kept, `p > 0`.
        assert!(Dist::of(&s, &[0.0, -16.0]).unwrap().p(1) > 0.0);
        let w = s.weights(&row).unwrap();
        for bits in [0u64, 1, u64::MAX / 2, u64::MAX - 1, u64::MAX].into_iter().chain((0..20_000u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))) {
            assert_eq!(Sampler::draw_bits(&w, bits), 0, "bits {bits:#x}");
        }
    }

    /// Every sampled loop's seeded outputs, as two digests per case over 40 seeds, lengths 1, 5 and 12, with and
    /// without a stop token. The first holds everything but `ln p`: the tokens, the pass log (its fake seconds
    /// included), the counts, whether a stop ended the generation, the cache after it and the stream's state. It is
    /// the same on every host. The second holds the bits of `ln p`, which go through the platform's `expf` (the
    /// weights of [`softmax_weights`] and `nucleus`): macOS's `expf` differs by one rounding from glibc's and the
    /// Windows UCRT's on some arguments, so `ln p` is pinned per host family, both recordings kept. The same
    /// first digest means the same tokens for the same seed, the plain sampler's and the speculative loops' alike,
    /// and the same reads of the stream. Covers the auto rule's branches the chi-square tests leave out (audit F3):
    /// `kmin`, the plain run, `count_draft`, the ledger.
    // Recorded on `e8c7e2a4`, before the greedy and sampled loops became one skeleton
    // (`docs/mesures/inkling-refactor2-2026-12-13.txt`); the nine auto forms re-pinned on 2026-12-13 for the fixed
    // price table. Split in two on 2026-12-14: the one digest it was until then failed on Linux and Windows on four
    // cases, the tokens equal. The other-host `ln p` digests were computed on the Mac with `expf` taken as
    // `(x as f64).exp() as f32`, which gave the Linux and Windows CI jobs' former whole digests on all 16 cases.
    const SAMPLED_RECORD: [(&str, u64); 16] = [
        ("plain", 0xb286cc776047375c),
        ("fixed1 dense", 0x39b81125264580bd),
        ("fixed3 dense", 0x76dff1c4219fc9c9),
        ("fixed2 sparse", 0x0548f23472a50f1c),
        ("fixed2 equal", 0x204eb9d13d5a3383),
        ("fixed2 greedy point", 0xfc678ffc3d12af46),
        ("fixed3 copy", 0x8afddb06926b01a5),
        ("auto head", 0xb325f8b1f279f7a3),
        ("auto copy-gate+head", 0x797641fedbd3813b),
        ("auto copy-follow", 0x537034b106fc1e2c),
        ("auto copy+head", 0x28ffdd926e16591d),
        ("auto steady", 0x1326af1ef574ef4b),
        ("auto kmin2 count_draft", 0x9fb71185ed1f921d),
        ("auto plain_run", 0xa19c4fd12720163b),
        ("auto ledger", 0x6c5064efc3a0be38),
        ("auto greedy point", 0xc24a0a45aa44e8a7),
    ];

    /// The `ln p` digest of each case of [`SAMPLED_RECORD`], on this host family.
    #[cfg(target_os = "macos")]
    const SAMPLED_LOGP_RECORD: [u64; 16] = [
        0x9204f9bce40b42ab, // plain
        0x334f18dbd6d5bdea, // fixed1 dense
        0x6649ea58c7545a43, // fixed3 dense
        0x6c1892b7dc08a546, // fixed2 sparse
        0x1081f98e5e77ac1f, // fixed2 equal
        0x64d22636bae7f03c, // fixed2 greedy point
        0xafac30a9a64176b1, // fixed3 copy
        0x289aa087b97277f2, // auto head
        0x289aa087b97277f2, // auto copy-gate+head
        0xe0f36dfa4bf0ea2a, // auto copy-follow
        0xab974895ab851db8, // auto copy+head
        0x05faa86a6a8591da, // auto steady
        0x4bbbc8ee106060a1, // auto kmin2 count_draft
        0x4abbea40e0800425, // auto plain_run
        0xf9ef27340f074b5b, // auto ledger
        0xacab9552682ce342, // auto greedy point
    ];
    #[cfg(not(target_os = "macos"))]
    const SAMPLED_LOGP_RECORD: [u64; 16] = [
        0x9204f9bce40b42ab, // plain
        0x334f18dbd6d5bdea, // fixed1 dense
        0x6649ea58c7545a43, // fixed3 dense
        0x6c1892b7dc08a546, // fixed2 sparse
        0x6dcbdc1356e07fa4, // fixed2 equal
        0x64d22636bae7f03c, // fixed2 greedy point
        0xafac30a9a64176b1, // fixed3 copy
        0x289aa087b97277f2, // auto head
        0x289aa087b97277f2, // auto copy-gate+head
        0xe0f36dfa4bf0ea2a, // auto copy-follow
        0x40381b5d43832a84, // auto copy+head
        0xa1511ec65e044b6b, // auto steady
        0x4bbbc8ee106060a1, // auto kmin2 count_draft
        0x4abbea40e0800425, // auto plain_run
        0xf9ef27340f074b5b, // auto ledger
        0x0bcc95a6fd63ab8f, // auto greedy point
    ];

    /// The two digests of one case: everything but `ln p`, then `ln p`.
    fn sampled_digest(case: &str) -> (u64, u64) {
        let calib = AutoK::TUNED.calibration().unwrap();
        let auto = |c: Calibrated, kmax: usize| AutoK::calibrated(kmax, c);
        let copy_follow = Sources { copy: Some(CopyConfig { follow: true, ..CopyConfig::default() }), head: false, gate: None };
        let policy = match case {
            "plain" => Policy::Plain,
            "fixed1 dense" => Policy::Fixed(1),
            "fixed3 dense" | "fixed3 copy" => Policy::Fixed(3),
            "fixed2 sparse" | "fixed2 equal" | "fixed2 greedy point" => Policy::Fixed(2),
            "auto head" | "auto greedy point" => Policy::Auto(AutoK::TUNED, Sources::HEAD),
            "auto copy-gate+head" => Policy::Auto(AutoK::TUNED, Sources::parse("copy-gate+head").unwrap()),
            "auto copy-follow" => Policy::Auto(AutoK::TUNED, copy_follow),
            "auto copy+head" => Policy::Auto(AutoK::TUNED, Sources::parse("copy+head").unwrap()),
            "auto steady" => Policy::Auto(AutoK::STEADY, Sources::HEAD),
            "auto kmin2 count_draft" => Policy::Auto(auto(Calibrated { kmin: 2, count_draft: true, ..calib }, 5), Sources::HEAD),
            "auto plain_run" => Policy::Auto(AutoK::WIDE_ROWS_JOB, Sources::HEAD),
            "auto ledger" => Policy::Auto(auto(Calibrated { ledger: 3, stop_p: 0.3, ..calib }, 7), Sources::parse("copy-gate+head").unwrap()),
            c => panic!("{c}"),
        };
        let fnv = |h: &mut u64, x: u64| {
            *h ^= x;
            *h = h.wrapping_mul(0x100000001b3);
        };
        let (mut h, mut hl): (u64, u64) = (0xcbf29ce484222325, 0xcbf29ce484222325);
        let mut f = |x: u64| fnv(&mut h, x);
        for stop in [vec![], vec![3u32]] {
            for len in [1usize, 5, 12] {
                for seed in 0..40u64 {
                    let (temp, top_p) = if seed % 2 == 0 { (1.0f32, 1.0f32) } else { (0.7, 0.9) };
                    let mut t = Toy { ctx: vec![], clock: 0.0, stop: stop.clone() };
                    let mut s = Sampler { temp, top_p, state: mix(seed ^ 0x5eed) };
                    let g = match case {
                        "plain" | "auto copy-follow" => generate_sampled(&mut t, &mut NoDraft, &PROMPT, len, policy, &mut s),
                        "fixed2 sparse" => generate_sampled(&mut t, &mut ToyDraft { q: Q::Sparse, chain: vec![] }, &PROMPT, len, policy, &mut s),
                        "fixed2 equal" => generate_sampled(&mut t, &mut ToyDraft { q: Q::Equal, chain: vec![] }, &PROMPT, len, policy, &mut s),
                        "fixed2 greedy point" | "auto greedy point" => {
                            generate_sampled(&mut t, &mut GreedyDraft { chain: vec![] }, &PROMPT, len, policy, &mut s)
                        }
                        "fixed3 copy" => generate_sampled(&mut t, &mut CopySource::new(CopyConfig::default(), 0), &PROMPT, len, policy, &mut s),
                        _ => generate_sampled(&mut t, &mut ToyDraft { q: Q::Dense, chain: vec![] }, &PROMPT, len, policy, &mut s),
                    }
                    .unwrap();
                    for &x in &g.tokens {
                        f(u64::from(x));
                    }
                    for &l in &g.logp {
                        fnv(&mut hl, u64::from(l.to_bits()));
                    }
                    for p in &g.pass_log {
                        f(p.0 as u64);
                        f(p.1 as u64);
                        f(p.2.to_bits());
                        f(p.3.to_bits());
                    }
                    for &c in g.chosen.iter().chain(&g.hist) {
                        f(c as u64);
                    }
                    for x in [g.passes, g.drafted, g.accepted, g.copy_passes, g.copy_drafted, g.copy_accepted, g.gate_opens, usize::from(g.stopped)] {
                        f(x as u64);
                    }
                    f(g.draft_s.to_bits());
                    f(g.decode_s.to_bits());
                    for &x in &t.ctx {
                        f(u64::from(x));
                    }
                    f(s.state);
                }
            }
        }
        (h, hl)
    }

    #[test]
    fn sampled_seeded_outputs_are_as_recorded() {
        let got: Vec<(&str, (u64, u64))> = SAMPLED_RECORD.iter().map(|(c, _)| (*c, sampled_digest(c))).collect();
        for (c, (d, l)) in &got {
            eprintln!("        (\"{c}\", {d:#018x}), ln p {l:#018x}");
        }
        for (((c, want), want_logp), (_, (d, l))) in SAMPLED_RECORD.iter().zip(&SAMPLED_LOGP_RECORD).zip(&got) {
            assert_eq!(*d, *want, "{c}: the seeded sampled outputs moved");
            assert_eq!(*l, *want_logp, "{c}: the seeded ln p moved on this host family");
        }
    }

    /// A refused request reads nothing: the prompt is not fed and the stream not drawn (audit 2026-12-13 A5).
    #[test]
    fn a_refused_sampled_request_reads_nothing() {
        for (temp, policy, word) in [
            (1.0f32, Policy::Auto(AutoK::METAL, Sources::HEAD), "bucket rule"),
            (0.0, Policy::Plain, "greedy decoding"),
        ] {
            let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![] };
            let mut s = Sampler { temp, top_p: 1.0, state: 77 };
            let e = generate_sampled(&mut t, &mut NoDraft, &PROMPT, 4, policy, &mut s).unwrap_err();
            assert!(e.to_string().contains(word), "{e}");
            assert!(t.ctx.is_empty(), "{word}: the prompt was fed");
            assert_eq!(s.state, 77, "{word}: the stream was drawn");
        }
    }

    // -----------------------------------------------------------------------------------------------------------
    // Speculative sampling's card levers (`decode::card`), through their host twins.
    // -----------------------------------------------------------------------------------------------------------

    /// The head's `q` on the card, by its twin: drafts drawn from integer weights as the card draws them give the
    /// plain sampler's distribution, fixed k of 1 to 3 and the auto rule's sampled form, at T 1 and at T 0.7 with a
    /// nucleus of 0.9, and with the served sources.
    #[test]
    fn card_q_drafts_give_the_plain_distribution() {
        for (temp, top_p) in [(1.0f32, 1.0f32), (0.7, 0.9)] {
            for k in 1..=3 {
                let c = run(|| ToyDraft { q: Q::Fixed, chain: vec![] }, Policy::Fixed(k), temp, top_p, 5, N, 110 + k as u64);
                assert!(c.accepted > N / 4 && c.accepted < c.drafted, "k {k}: {} of {}", c.accepted, c.drafted);
                assert_plain(&format!("card q k{k} T{temp} top_p {top_p}"), &c, temp, top_p);
            }
            let auto = Policy::Auto(AutoK::TUNED, Sources::HEAD);
            let c = run(|| ToyDraft { q: Q::Fixed, chain: vec![] }, auto, temp, top_p, 7, N, 120);
            assert!(c.drafted > N, "the auto rule drafted {} drafts", c.drafted);
            assert_plain(&format!("card q auto T{temp} top_p {top_p}"), &c, temp, top_p);
        }
        let served = Sources::parse("copy-gate+head").expect("the served sources");
        let c = run(|| ToyDraft { q: Q::Fixed, chain: vec![] }, Policy::Auto(AutoK::TUNED, served), 1.0, 1.0, 7, N, 121);
        assert_plain("card q auto copy-gate+head", &c, 1.0, 1.0);
    }

    /// One card-q draft against one row, the target's row fixed: the token out of [`verdict`] has the target's
    /// distribution (chi-square at 1e-6 over 200,000 draws), the residual reading the card's whole row of weights.
    #[test]
    fn the_verdict_of_one_card_q_draft_is_p() {
        let row = vec![0.9f32, -0.4, 1.7, 0.2];
        let s0 = Sampler { temp: 1.0, top_p: 1.0, state: 0 };
        let p = Dist::of(&s0, &row).unwrap();
        let w = card::fixed_weights_twin(&[1.5, 0.8, -1.0, 0.0], 1.0).unwrap();
        let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 78 };
        let n = 200_000;
        let mut cells = [0u64; V];
        let mut rejected = 0;
        for _ in 0..n {
            let d = card::fixed_draft(w.clone(), s.next_u64()).unwrap();
            let v = verdict(std::slice::from_ref(&d), &mut |_| Ok(row.clone()), &mut s).unwrap();
            cells[(if v.accepted == 1 { d.token } else { v.next }) as usize] += 1;
            rejected += usize::from(v.accepted == 0);
        }
        let x: f64 = cells.iter().enumerate().map(|(y, &o)| (o as f64 - p.p(y as u32) * n as f64).powi(2) / (p.p(y as u32) * n as f64)).sum();
        eprintln!("verdict card q: chi2 {x:.1} against {:.1}, rejected {rejected}", chi2_crit(3.0));
        assert!(x < chi2_crit(3.0), "chi2 {x:.1}");
        assert!(rejected > n / 20, "the residual was reached {rejected} times");
    }

    /// The rows' `p` on the card, by its twin, the card's weights the host's and 4 ulp off them: every policy's
    /// tokens, `ln p`-free counts, passes, cache and stream equal the host path's for the same seed (the claim is
    /// identity, so it is tested token for token), at T 1 and top_p 1, T 1.3 and top_p 1.5, and at top_p 0.9 where
    /// every row is read on the host by name. Most tests are decided on the card.
    #[test]
    fn card_row_p_gives_the_host_tokens_seed_for_seed() {
        let served = Sources::parse("copy-gate+head").unwrap();
        let (mut card, mut straddled, mut host) = (0usize, 0usize, 0usize);
        for (temp, top_p) in [(1.0f32, 1.0f32), (1.3, 1.5), (0.7, 0.9)] {
            for (pi, policy) in [Policy::Fixed(1), Policy::Fixed(3), Policy::Auto(AutoK::TUNED, Sources::HEAD), Policy::Auto(AutoK::TUNED, served)]
                .into_iter()
                .enumerate()
            {
                for q in [Q::Dense, Q::Fixed, Q::Sparse] {
                    for seed in 0..60u64 {
                        let go = |mode: CardMode, ulps: u32| {
                            with_row_p(mode, ulps, || {
                                let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![3] };
                                let mut s = Sampler { temp, top_p, state: mix(seed ^ 0xC0DE) };
                                let g = generate_sampled(&mut t, &mut ToyDraft { q, chain: vec![] }, &PROMPT, 9, policy, &mut s).unwrap();
                                (g, t.ctx, s.state)
                            })
                        };
                        let (h, hctx, hs) = go(CardMode::Host, 0);
                        for (mode, ulps) in [(CardMode::Card, 0), (CardMode::Card, 4), (CardMode::Check, 4)] {
                            let (c, cctx, cs) = go(mode, ulps);
                            let ctx = format!("T {temp} top_p {top_p} policy {pi} {q:?} seed {seed} {mode:?} {ulps} ulp");
                            assert_eq!((&c.tokens, c.passes, c.drafted, c.accepted, c.stopped), (&h.tokens, h.passes, h.drafted, h.accepted, h.stopped), "{ctx}");
                            assert_eq!((&cctx, cs), (&hctx, hs), "{ctx}: the cache or the stream");
                            assert_eq!(c.logp.len(), h.logp.len(), "{ctx}");
                            for (a, b) in c.logp.iter().zip(&h.logp) {
                                assert!((a - b).abs() < 1e-4, "{ctx}: ln p {a} against {b}");
                            }
                            if mode == CardMode::Card {
                                card += c.row_counts.card_accept + c.row_counts.card_reject;
                                straddled += c.row_counts.straddled;
                                host += c.row_counts.host;
                            }
                        }
                        assert_eq!(h.row_counts.card_accept + h.row_counts.card_reject + h.row_counts.straddled, 0);
                    }
                }
            }
        }
        eprintln!("card row p: {card} tests on the card, {straddled} straddled, {host} on the host");
        assert!(card > 10 * (straddled + 1), "the card decided {card} tests, {straddled} straddled");
        assert!(host > 0, "top_p 0.9 is read on the host");
    }

    /// The rows' `p` on the card keeps the plain sampler's distribution (chi-square at 1e-6), the card's weights 4
    /// ulp off the host's: the same check as the host path's, on the card path's own tokens.
    #[test]
    fn card_row_p_gives_the_plain_distribution() {
        with_row_p(CardMode::Card, 4, || {
            for q in [Q::Dense, Q::Fixed] {
                let c = run(|| ToyDraft { q, chain: vec![] }, Policy::Fixed(3), 1.0, 1.0, 5, N, 130);
                assert_plain(&format!("card rows {q:?} k3"), &c, 1.0, 1.0);
                let c = run(|| ToyDraft { q, chain: vec![] }, Policy::Auto(AutoK::TUNED, Sources::HEAD), 1.2, 1.0, 7, N, 131);
                assert_plain(&format!("card rows {q:?} auto"), &c, 1.2, 1.0);
            }
        });
    }

    /// One pass at a time, on rows shaped as Inkling's (200,058 tokens, softcapped, ties, a third at `-inf`, all
    /// equal, one dominant) and on widths 4 and 1,000: the card path's verdict is the host's (drafts accepted, token
    /// after them, stream), the card's weights the host's or off by 4 ulp, for dense, card-q, sparse and point drafts,
    /// temperatures 1, 0.7, 1.3 and 1e-30. `check` agrees. The share of tests the bounds straddle is printed: what
    /// the card reads back besides its sums.
    #[test]
    fn card_and_host_verdicts_agree_pass_by_pass() {
        let (mut decided, mut straddled) = (0usize, 0usize);
        for n in [4usize, 1000, 200_058] {
            let rows = crate::nucleus::tests::rows(n as u64 + 7, n);
            for (ri, (what, _)) in rows.iter().enumerate() {
                for &(temp, top_p) in &[(1.0f32, 1.0f32), (0.7, 1.0), (1.3, 2.0), (1e-30, 1.0)] {
                    let k = 3usize;
                    let target: Vec<Vec<f32>> = (0..=k).map(|i| rows[(ri + i) % rows.len()].1.clone()).collect();
                    let reps = if n > 10_000 { 4 } else { 40 };
                    for rep in 0..reps {
                        let mut s = Sampler { temp, top_p, state: mix(n as u64 ^ (ri as u64) << 8 ^ rep) };
                        let drafts: Vec<Draft> = (0..k)
                            .map(|i| match rep % 4 {
                                // Drafts near the target: its own row as q, so most are accepted and the bounds matter.
                                0 => draw_draft(q_dense(&target[i], temp.max(1e-3)).unwrap(), &mut s).unwrap(),
                                1 => card::fixed_draft(card::fixed_weights_twin(&target[(i + 1) % (k + 1)], temp.max(1e-3)).unwrap(), s.next_u64()).unwrap(),
                                2 => {
                                    let c: Vec<u32> = (0..16.min(n) as u32).map(|j| (j * 7919 + i as u32) % n as u32).collect();
                                    let sc: Vec<f32> = c.iter().map(|&j| target[i][j as usize].max(-50.0)).collect();
                                    draw_draft(q_sparse(&c, &sc, 1.0).unwrap(), &mut s).unwrap()
                                }
                                _ => Draft::point((s.next_u64() % n as u64) as u32, 1.0),
                            })
                            .collect();
                        let state = s.state;
                        let mut h = Sampler { temp, top_p, state };
                        let host = verdict(&drafts, &mut |i| Ok(target[i].clone()), &mut h).unwrap();
                        for (mode, ulps) in [(CardMode::Card, 0u32), (CardMode::Card, 4), (CardMode::Check, 4)] {
                            let mut c = Sampler { temp, top_p, state };
                            let mut src = Rows { rows: &target, mode, ulps };
                            phases::take_rows();
                            let got = verdict_src(&drafts, &mut src, &mut c, Dist::of).unwrap();
                            let rc = phases::take_rows();
                            let ctx = format!("{what}, n {n}, T {temp}, top_p {top_p}, rep {rep}, {mode:?} {ulps} ulp");
                            assert_eq!((got.accepted, got.next, c.state), (host.accepted, host.next, h.state), "{ctx}");
                            if mode == CardMode::Card {
                                decided += rc.card_accept + rc.card_reject;
                                straddled += rc.straddled;
                            }
                        }
                    }
                }
            }
        }
        eprintln!("card and host verdicts: {decided} tests decided on the card's bounds, {straddled} straddled");
        assert!(decided > 20 * (straddled + 1), "{decided} decided, {straddled} straddled");
    }

    /// The rows of a pass with the card's statistics computed by the twin, for the pass-by-pass test.
    struct Rows<'a> {
        rows: &'a [Vec<f32>],
        mode: CardMode,
        ulps: u32,
    }

    impl crate::decode::RowSource for Rows<'_> {
        fn row(&mut self, i: usize) -> Result<Vec<f32>> {
            Ok(self.rows[i].clone())
        }
        fn row_p(&self) -> CardMode {
            self.mode
        }
        fn stats(&mut self, xs: &[u32], temp: f32) -> Result<Vec<card::RowStats>> {
            let u = self.ulps;
            Ok(xs.iter().enumerate().map(|(i, &x)| card::row_stats_twin(&self.rows[i], x, temp, &|j, a| card_exp(a, u, j as u64))).collect())
        }
    }

    /// `check` has teeth: card weights 1 % off the host's break the bounds' premise, and over many passes some test
    /// the bounds decide is decided otherwise by the host, which `check` refuses by name; `card` would have emitted
    /// it. A NaN row is refused with the host's message whatever the mode.
    #[test]
    fn check_refuses_a_card_whose_weights_break_the_bounds() {
        let rows = crate::nucleus::tests::rows(5, 1000);
        let mut refused = 0;
        for rep in 0..400u64 {
            let target: Vec<Vec<f32>> = (0..2).map(|i| rows[(rep as usize + i) % rows.len()].1.clone()).collect();
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: mix(rep) };
            let d = draw_draft(q_dense(&target[0], 1.0).unwrap(), &mut s).unwrap();
            struct Off<'a>(&'a [Vec<f32>]);
            impl crate::decode::RowSource for Off<'_> {
                fn row(&mut self, i: usize) -> Result<Vec<f32>> {
                    Ok(self.0[i].clone())
                }
                fn row_p(&self) -> CardMode {
                    CardMode::Check
                }
                fn stats(&mut self, xs: &[u32], temp: f32) -> Result<Vec<card::RowStats>> {
                    Ok(xs.iter().enumerate().map(|(i, &x)| card::row_stats_twin(&self.0[i], x, temp, &|_, a| a.exp() * 1.01)).collect())
                }
            }
            if let Err(e) = verdict_src(std::slice::from_ref(&d), &mut Off(&target), &mut s, Dist::of) {
                assert!(e.to_string().contains("the card's bounds decided"), "{e}");
                refused += 1;
            }
        }
        assert!(refused > 0, "check never refused weights 1 % off");
        let mut bad = vec![0.5f32; 1000];
        bad[17] = f32::NAN;
        let d = Draft::point(3, 1.0);
        for mode in [CardMode::Card, CardMode::Check] {
            let rows = [bad.clone(), bad.clone()];
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 1 };
            let e = verdict_src(std::slice::from_ref(&d), &mut Rows { rows: &rows, mode, ulps: 0 }, &mut s, Dist::of).unwrap_err();
            assert!(e.to_string().contains("logit 17 is NaN"), "{mode:?}: {e}");
        }
    }

    /// The phases of a sampled pass: off by default (nothing recorded); on, one record a pass, each phase within the
    /// pass's own seconds, the rows' reads counted where a row is read. On a target whose row reads take a known
    /// time, the reads phase holds at least that time.
    #[test]
    fn the_phases_sum_to_at_most_the_pass() {
        struct Slow(Toy);
        impl Target for Slow {
            type Taps = ();
            type Mark = usize;
            fn feed(&mut self, prompt: &[u32], taps: bool) -> Result<(u32, Vec<()>)> {
                self.0.feed(prompt, taps)
            }
            fn step(&mut self, id: u32, taps: bool) -> Result<(u32, Option<()>)> {
                self.0.step(id, taps)
            }
            fn max_rows(&self) -> usize {
                8
            }
            fn exactness(&self) -> Exactness {
                Exactness::BitIdentical
            }
            fn rows(&mut self, r: &[u32], taps: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize, Option<()>)> {
                self.0.rows(r, taps, gate)
            }
            fn hands_logits(&self) -> bool {
                true
            }
            fn step_logits(&mut self, id: u32, taps: bool) -> Result<(Vec<f32>, Option<()>)> {
                self.0.step_logits(id, taps)
            }
            fn rows_logits(&mut self, rows: &[u32], _taps: bool, judge: crate::decode::Judge) -> Result<(usize, Option<()>)> {
                let base = self.0.ctx.clone();
                let (a, c) = judge(&mut |i: usize| {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    let mut h = base.clone();
                    h.extend_from_slice(&rows[..=i]);
                    Ok(target_logits(&h))
                })?;
                crate::decode::check_gate(a, c, rows.len())?;
                self.0.ctx.extend_from_slice(&rows[..c]);
                Ok((a, None))
            }
            fn mark(&self) -> usize {
                self.0.ctx.len()
            }
            fn rollback(&mut self, m: &usize) -> Result<()> {
                self.0.rollback(m)
            }
            fn reset(&mut self) -> Result<()> {
                Ok(())
            }
            fn stop_tokens(&self) -> &[u32] {
                &self.0.stop
            }
            fn now(&self) -> f64 {
                // A real clock, so the phases are compared with the passes on one time base.
                thread_local!(static T0: std::time::Instant = std::time::Instant::now());
                T0.with(|t| t.elapsed().as_secs_f64())
            }
        }
        impl DraftSource<Slow> for ToyDraft {
            fn needs_taps(&self) -> bool {
                true
            }
            fn reset(&mut self) -> Result<()> {
                Ok(())
            }
            fn begin(&mut self, t: &mut Slow, anchor: u32) -> Result<()> {
                DraftSource::<Toy>::begin(self, &mut t.0, anchor)
            }
            fn next_sampled(&mut self, t: &mut Slow, s: &mut Sampler) -> Result<Draft> {
                DraftSource::<Toy>::next_sampled(self, &mut t.0, s)
            }
            fn block(&mut self, _t: &mut Slow, _text: &[u32], _anchor: u32, _k: usize, _room: usize) -> Result<Vec<u32>> {
                candle_core::bail!("the toy drafter samples")
            }
            fn block_sampled(&mut self, t: &mut Slow, text: &[u32], anchor: u32, k: usize, room: usize, s: &mut Sampler) -> Result<Vec<Draft>> {
                DraftSource::<Toy>::block_sampled(self, &mut t.0, text, anchor, k, room, s)
            }
        }
        let go = |on: bool| {
            phases::enable(on);
            let mut t = Slow(Toy { ctx: vec![], clock: 0.0, stop: vec![] });
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 9 };
            let g = generate_sampled(&mut t, &mut ToyDraft { q: Q::Dense, chain: vec![] }, &PROMPT, 12, Policy::Fixed(2), &mut s).unwrap();
            phases::enable(false);
            g
        };
        assert!(go(false).phases.is_empty(), "off by default: nothing recorded");
        let g = go(true);
        assert_eq!(g.phases.len(), g.pass_log.len());
        let tol = 2e-4;
        for (i, (p, l)) in g.phases.iter().zip(&g.pass_log).enumerate() {
            let (_, a, sec, ds) = *l;
            assert!(p.draft_forward + p.draft_q <= ds + tol, "pass {i}: drafting {:?} over {ds}", p);
            assert!(p.rows_read + p.accept + p.residual <= sec + tol, "pass {i}: {:?} over {sec}", p);
            assert!(p.sum() <= sec + ds + tol, "pass {i}");
            // Every rows pass reads at least the rows its verdict reached: the accepted ones and one more, 2 ms each.
            if l.0 > 1 {
                assert!(p.rows_read >= 0.002 * (a + 1) as f64 * 0.95, "pass {i}: rows read {} for {} rows", p.rows_read, a + 1);
                assert!(p.rows_read <= sec + tol);
            }
        }
        let line = phases::line(&g.phases, g.decode_s);
        assert!(line.starts_with(&format!("sampled phases: {} passes, ms draft forward ", g.phases.len())), "{line}");
    }

    /// A seeded sampled generation gives the same tokens whatever the clock: the auto rule's sampled form prices its
    /// draft counts from a fixed table ([`super::super::auto::CostTable`]), never from a measured time, so the stream
    /// a seed consumes does not depend on how long a pass took. Two clocks (fixed costs, and costs scaled by a factor
    /// in [0.5, 2) a call, under two skews) over every auto form with a head or a copy source, at T 1 and T 0.7 with a
    /// nucleus: the tokens, the passes and the stream are the same. Under the measured prices (before 2026-12-13) the
    /// first of these differed.
    #[test]
    fn a_seed_gives_the_same_tokens_whatever_the_clock() {
        let served = Sources::parse("copy-gate+head").unwrap();
        let copy = Sources::parse("copy").unwrap();
        let (mut runs, mut differ_tokens) = (0usize, 0usize);
        for (temp, top_p) in [(1.0f32, 1.0f32), (0.7, 0.9)] {
            for policy in [Policy::Auto(AutoK::TUNED, Sources::HEAD), Policy::Auto(AutoK::TUNED, served), Policy::Auto(AutoK::STEADY, Sources::HEAD), Policy::Auto(AutoK::TUNED, copy)] {
                for seed in 0..40u64 {
                    let go = |skew: u64| {
                        TOY_SKEW.with(|c| c.set(skew));
                        let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![] };
                        let mut s = Sampler { temp, top_p, state: mix(seed ^ 0x5EED) };
                        let g = generate_sampled(&mut t, &mut ToyDraft { q: Q::Dense, chain: vec![] }, &PROMPT, 40, policy, &mut s).unwrap();
                        TOY_SKEW.with(|c| c.set(0));
                        (g.tokens, g.passes, g.drafted, s.state)
                    };
                    let a = go(0);
                    for skew in [7u64, 99] {
                        let b = go(skew);
                        runs += 1;
                        differ_tokens += usize::from(a.0 != b.0);
                        assert_eq!(a, b, "T {temp} top_p {top_p} {policy:?} seed {seed} skew {skew}: the tokens follow the clock");
                    }
                }
            }
        }
        assert_eq!(differ_tokens, 0, "{differ_tokens} of {runs}");
    }

    // -----------------------------------------------------------------------------------------------------------
    // The draws on the card (`--sampled-draw`, `decode::card`), through their host twins.
    // -----------------------------------------------------------------------------------------------------------

    /// The rows of one pass for the draws lever, its card computed by the twins.
    struct DrawRows<'a> {
        rows: &'a [Vec<f32>],
        mode: CardMode,
        ulps: u32,
    }

    impl crate::decode::RowSource for DrawRows<'_> {
        fn row(&mut self, i: usize) -> Result<Vec<f32>> {
            Ok(self.rows[i].clone())
        }
        fn draws(&self) -> CardMode {
            self.mode
        }
        fn pstats(&mut self, xs: &[u32], temp: f32, export: bool) -> Result<card::PStats> {
            let rows = self.rows;
            twin_pstats(&mut |i| Ok(rows[i].clone()), xs, temp, self.ulps, export)
        }
        fn card_draw(&mut self, i: usize, q: card::DrawQ, sp: u64, temp: f32, u53: u64) -> Result<card::CardDraw> {
            twin_draw(&self.rows[i], q, sp, temp, u53, self.ulps)
        }
    }

    /// The draws on the card keep the plain sampler's distribution, exactly enumerated (chi-square at 1e-6 over 40,000
    /// generations): card-q drafts at fixed k 1 and 3, point drafts of a greedy chain, the auto rule with the served
    /// sources (copies are point drafts), at T 1 and 1.3, the card's `exp` the host's and 4 ulp off it.
    #[test]
    fn card_draws_give_the_plain_distribution() {
        let served = Sources::parse("copy-gate+head").unwrap();
        with_draw(CardMode::Card, 0, || {
            for k in [1usize, 3] {
                let c = run(|| ToyDraft { q: Q::Fixed, chain: vec![] }, Policy::Fixed(k), 1.0, 1.0, 5, N, 140 + k as u64);
                assert!(c.accepted > N / 4 && c.accepted < c.drafted, "k {k}: {} of {}", c.accepted, c.drafted);
                assert_plain(&format!("card draws card q k{k}"), &c, 1.0, 1.0);
            }
            let c = run(|| GreedyDraft { chain: vec![] }, Policy::Fixed(2), 1.0, 1.0, 5, N, 150);
            assert!(c.accepted < c.drafted, "the point drafts were never rejected");
            assert_plain("card draws greedy point k2", &c, 1.0, 1.0);
            let c = run(|| ToyDraft { q: Q::Fixed, chain: vec![] }, Policy::Auto(AutoK::TUNED, served), 1.0, 1.0, 7, N, 151);
            assert_plain("card draws auto copy-gate+head", &c, 1.0, 1.0);
        });
        with_draw(CardMode::Card, 4, || {
            let c = run(|| ToyDraft { q: Q::Fixed, chain: vec![] }, Policy::Fixed(3), 1.3, 1.0, 5, N, 152);
            assert_plain("card draws card q k3 T 1.3, 4 ulp", &c, 1.3, 1.0);
            let c = run(|| ToyDraft { q: Q::Fixed, chain: vec![] }, Policy::Auto(AutoK::TUNED, served), 1.3, 1.0, 7, N, 153);
            assert_plain("card draws auto copy-gate+head T 1.3, 4 ulp", &c, 1.3, 1.0);
        });
    }

    /// One draft against one fixed row: the token out of the card's verdict has the row's distribution (chi-square at
    /// 1e-6 over 200,000 passes), for a card-q draft and for a point draft, the residual reached often; and a pass of
    /// no draft is `p`'s own draw.
    #[test]
    fn the_verdict_of_one_card_draw_is_p() {
        let rows = vec![vec![0.9f32, -0.4, 1.7, 0.2], vec![-0.3f32, 0.5, 0.1, f32::NEG_INFINITY]];
        let s0 = Sampler { temp: 1.0, top_p: 1.0, state: 0 };
        let p = Dist::of(&s0, &rows[0]).unwrap();
        let w = card::fixed_weights_twin(&[1.5, 0.8, -1.0, 0.0], 1.0).unwrap();
        for what in ["card q", "point", "no draft"] {
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 79 };
            let n = 200_000;
            let mut cells = [0u64; V];
            let mut rejected = 0;
            for _ in 0..n {
                let drafts = match what {
                    "card q" => vec![card::fixed_draft(w.clone(), s.next_u64()).unwrap()],
                    "point" => vec![Draft::point(1, 1.0)],
                    _ => vec![],
                };
                phases::take_rows();
                let v = verdict_src(&drafts, &mut DrawRows { rows: &rows, mode: CardMode::Card, ulps: 0 }, &mut s, Dist::of).unwrap();
                assert_eq!(phases::take_rows().drawn, 1);
                let y = if !drafts.is_empty() && v.accepted == 1 { drafts[0].token } else { v.next };
                cells[y as usize] += 1;
                rejected += usize::from(!drafts.is_empty() && v.accepted == 0);
            }
            let x: f64 = cells.iter().enumerate().map(|(y, &o)| (o as f64 - p.p(y as u32) * n as f64).powi(2) / (p.p(y as u32) * n as f64)).sum();
            eprintln!("verdict card draw, {what}: chi2 {x:.1} against {:.1}, rejected {rejected}", chi2_crit(3.0));
            assert!(x < chi2_crit(3.0), "{what}: chi2 {x:.1}");
            assert!(what == "no draft" || rejected > n / 20, "{what}: the residual was reached {rejected} times");
        }
    }

    /// The residual's integer weights are `max(0, p - q)` to 2^-50, and the draw is the first token whose running sum
    /// of them in token order exceeds the target: each token is reached exactly from the first stream value whose
    /// target passes the sum before it. The flags: a total that moved (2, 3), no residual mass (4).
    #[test]
    fn the_card_residual_is_max_p_minus_q_in_token_order() {
        let mut z = 17u64;
        for case in 0..300 {
            z = mix(z);
            let n = 2 + (z % 700) as usize;
            let lp: Vec<f32> = (0..n).map(|i| ((mix(z ^ i as u64) >> 40) as f32 / (1u64 << 24) as f32) * 12.0 - 6.0).collect();
            let lq: Vec<f32> = (0..n).map(|i| ((mix(z ^ 0xABC ^ i as u64) >> 40) as f32 / (1u64 << 24) as f32) * 12.0 - 6.0).collect();
            let temp = [1.0f32, 0.7, 1.3][case % 3];
            let p = card::p_weights_twin(&lp, temp, &|_, a| a.exp()).unwrap();
            let sp: u64 = p.iter().sum();
            let qw = card::fixed_weights_twin(&lq, temp).unwrap();
            let sq: u64 = qw.iter().sum();
            let qs = [card::DrawQTwin::None, card::DrawQTwin::Point((z % n as u64) as u32), card::DrawQTwin::Fixed { w: &qw, total: sq }];
            for q in qs {
                let qy = |y: usize| match q {
                    card::DrawQTwin::None => 0.0,
                    card::DrawQTwin::Point(x) => f64::from(u8::from(y == x as usize)),
                    card::DrawQTwin::Fixed { w, total } => w[y] as f64 / total as f64,
                };
                let r: Vec<u64> = (0..n).map(|y| card::resid_weight(p[y], sp, qy(y))).collect();
                let rt: u64 = r.iter().sum();
                let exact: Vec<f64> = (0..n).map(|y| (p[y] as f64 / sp as f64 - qy(y)).max(0.0)).collect();
                let et: f64 = exact.iter().sum();
                for y in 0..n {
                    assert!((r[y] as f64 / rt as f64 - exact[y] / et).abs() < 1e-12 + 2f64.powi(-50) / et, "case {case} token {y}");
                }
                let mut before = 0u64;
                for y in 0..n {
                    if r[y] == 0 {
                        continue;
                    }
                    // The first stream value whose target reaches `before`, and the last one under the next sum.
                    let first = ((u128::from(before) << 53).div_ceil(u128::from(rt))) as u64;
                    let last = (((u128::from(before + r[y]) << 53).div_ceil(u128::from(rt))) as u64).saturating_sub(1);
                    for u in [first, last] {
                        let d = card::draw_twin(&p, sp, q, u);
                        assert_eq!((d.token, d.flag, d.rtotal, d.pw), (y as u32, 0, rt, p[y]), "case {case} token {y} u {u}");
                    }
                    before += r[y];
                }
                assert_eq!(card::draw_twin(&p, sp + 1, q, 0).flag, 2);
            }
            assert_eq!(card::draw_twin(&p, sp, card::DrawQTwin::Fixed { w: &qw, total: sq + 1 }, 0).flag, 3);
            // q equal to p: every residual weight is zero.
            assert_eq!(card::draw_twin(&p, sp, card::DrawQTwin::Fixed { w: &p, total: sp }, 0).flag, 4);
        }
    }

    /// A seed gives one answer under the draws lever, and `check` (every statistic and draw replayed on the host from
    /// the card's integers) agrees with `card` seed for seed and never refuses. A pass the lever cannot draw (a dense
    /// host `q`, `top_p < 1`) runs the host path by name: its answers are the host path's, token for token.
    #[test]
    fn card_draws_give_one_answer_a_seed_and_check_agrees() {
        let served = Sources::parse("copy-gate+head").unwrap();
        let (mut drawn, mut host, mut same_as_host, mut runs) = (0usize, 0usize, 0usize, 0usize);
        for (temp, top_p) in [(1.0f32, 1.0f32), (0.7, 0.9)] {
            for policy in [Policy::Fixed(1), Policy::Fixed(3), Policy::Auto(AutoK::TUNED, Sources::HEAD), Policy::Auto(AutoK::TUNED, served)] {
                for q in [Q::Fixed, Q::Dense] {
                    for seed in 0..30u64 {
                        let go = |mode: CardMode, ulps: u32| {
                            with_draw(mode, ulps, || {
                                let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![3] };
                                let mut s = Sampler { temp, top_p, state: mix(seed ^ 0xD8A3) };
                                let g = generate_sampled(&mut t, &mut ToyDraft { q, chain: vec![] }, &PROMPT, 12, policy, &mut s).unwrap();
                                (g, t.ctx, s.state)
                            })
                        };
                        let ctx = format!("T {temp} top_p {top_p} {policy:?} {q:?} seed {seed}");
                        let key = |r: &(GenOut, Vec<u32>, u64)| (r.0.tokens.clone(), r.0.passes, r.0.drafted, r.0.accepted, r.0.stopped, r.1.clone(), r.2);
                        let (a, b, c, h) = (go(CardMode::Card, 4), go(CardMode::Card, 4), go(CardMode::Check, 4), go(CardMode::Host, 0));
                        assert_eq!(key(&a), key(&b), "{ctx}: two runs of one seed");
                        assert_eq!(key(&a), key(&c), "{ctx}: check against card");
                        assert_eq!(a.0.logp, c.0.logp, "{ctx}: ln p");
                        let card_path = top_p >= 1.0 && matches!(q, Q::Fixed);
                        if card_path {
                            assert_eq!(a.0.row_counts.draw_host, 0, "{ctx}");
                            drawn += a.0.row_counts.drawn;
                            runs += 1;
                            same_as_host += usize::from(a.0.tokens == h.0.tokens);
                        } else {
                            assert_eq!(a.0.row_counts.drawn, 0, "{ctx}");
                            assert_eq!(key(&a), key(&h), "{ctx}: the host path, by name");
                            host += a.0.row_counts.draw_host;
                        }
                    }
                }
            }
        }
        eprintln!("card draws: {drawn} passes drawn on the card, {host} sent to the host by name; {same_as_host} of {runs} card answers equal to the host path's");
        assert!(drawn > 200 && host > 500, "{drawn} drawn, {host} on the host");
        assert!(same_as_host < runs, "the card's p gave the host's tokens on every seed: is the lever on?");
    }

    /// `check` has teeth: a card whose draw is off by one token, or whose statistics are off by one unit of a
    /// weight, is refused by name, where `card` would have emitted it. A row the card flags is refused with the host's
    /// message.
    #[test]
    fn check_refuses_a_card_draw_off_its_replay() {
        struct Off<'a> {
            rows: &'a [Vec<f32>],
            draw: bool,
        }
        impl crate::decode::RowSource for Off<'_> {
            fn row(&mut self, i: usize) -> Result<Vec<f32>> {
                Ok(self.rows[i].clone())
            }
            fn draws(&self) -> CardMode {
                CardMode::Check
            }
            fn pstats(&mut self, xs: &[u32], temp: f32, export: bool) -> Result<card::PStats> {
                let rows = self.rows;
                let (mut st, all) = twin_pstats(&mut |i| Ok(rows[i].clone()), xs, temp, 0, export)?;
                if !self.draw {
                    st[0].px += 1;
                }
                Ok((st, all))
            }
            fn card_draw(&mut self, i: usize, q: card::DrawQ, sp: u64, temp: f32, u53: u64) -> Result<card::CardDraw> {
                let mut d = twin_draw(&self.rows[i], q, sp, temp, u53, 0)?;
                if self.draw {
                    d.token = (d.token + 1) % self.rows[i].len() as u32;
                }
                Ok(d)
            }
        }
        let rows = vec![vec![0.4f32, 1.1, -0.2, 0.0, 0.8]; 2];
        for draw in [true, false] {
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 5 };
            let e = verdict_src(&[Draft::point(2, 1.0)], &mut Off { rows: &rows, draw }, &mut s, Dist::of).unwrap_err();
            assert!(e.to_string().contains("sampled draw check"), "{e}");
        }
        let mut bad = vec![0.5f32; 6];
        bad[4] = f32::NAN;
        for mode in [CardMode::Card, CardMode::Check] {
            let rows = [bad.clone(), bad.clone()];
            let mut s = Sampler { temp: 1.0, top_p: 1.0, state: 1 };
            let e = verdict_src(&[Draft::point(3, 1.0)], &mut DrawRows { rows: &rows, mode, ulps: 0 }, &mut s, Dist::of).unwrap_err();
            assert!(e.to_string().contains("logit 4 is NaN"), "{mode:?}: {e}");
        }
    }

    /// The draws lever's answers, pinned: a change of the order of the stream, of the residual's arithmetic or of the
    /// scan's order moves this digest (the twins are the card's arithmetic, so the card's answers move with them).
    #[test]
    fn card_draw_seeded_outputs_are_as_recorded() {
        let served = Sources::parse("copy-gate+head").unwrap();
        let mut h: u64 = 0xcbf29ce484222325;
        let mut f = |x: u64| {
            h ^= x;
            h = h.wrapping_mul(0x100000001b3);
        };
        with_draw(CardMode::Card, 0, || {
            for policy in [Policy::Fixed(3), Policy::Auto(AutoK::TUNED, served)] {
                for seed in 0..40u64 {
                    let mut t = Toy { ctx: vec![], clock: 0.0, stop: vec![3] };
                    let mut s = Sampler { temp: 1.0, top_p: 1.0, state: mix(seed ^ 0x5eed) };
                    let g = generate_sampled(&mut t, &mut ToyDraft { q: Q::Fixed, chain: vec![] }, &PROMPT, 12, policy, &mut s).unwrap();
                    g.tokens.iter().for_each(|&x| f(u64::from(x)));
                    g.logp.iter().for_each(|&l| f(u64::from(l.to_bits())));
                    [g.passes, g.drafted, g.accepted].iter().for_each(|&x| f(x as u64));
                    f(s.state);
                }
            }
        });
        eprintln!("card draws digest {h:#018x}");
        assert_eq!(h, CARD_DRAW_RECORD, "the draws lever's seeded answers moved");
    }

    /// [`card_draw_seeded_outputs_are_as_recorded`]'s digest, recorded on 2026-12-14 when the lever was added.
    const CARD_DRAW_RECORD: u64 = 0x3b98_6523_a9b3_c0e5;
}
