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
//!   draft by draft ([`calibrated_sampled`]) where the greedy rule picks the best count of a whole chain.
//! - The randomness is one stream a request, the plain sampler's ([`crate::repl::Sampler::next_u64`], SplitMix64 from
//!   the request's seed). The plain loop reads one value a token; this mode reads one a drawn draft, one an
//!   acceptance test and one a final draw, so the same seed gives the two paths the same distribution and not the
//!   same tokens.
//! - The arithmetic runs on the host: each row of `p` is read to the host (200,058 f32 for Inkling, 0.8 MB) only when
//!   the verdict reaches it, as the plain sampler reads its one row a token. At temperature zero this mode is not
//!   used: the greedy loops ([`super::fixed`], [`super::auto`]) are unchanged, bit for bit.

use candle_core::Result;

use super::auto::{copy_count, ledger, rows_to_commit, Costs, GenOut, Sources, COPY_FORGET, COPY_PRIOR};
use super::copy::{self, GateState};
use super::{AutoRule, Calibrated, Committed, DraftSource, Emit, Policy, Target};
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
}

impl DraftQ {
    /// `q(x)`, `drafted` the token the draft holds (a point mass's).
    pub fn prob(&self, x: u32, drafted: u32) -> f64 {
        match self {
            DraftQ::Point => f64::from(u8::from(x == drafted)),
            DraftQ::Dense { w, total } => w.get(x as usize).map_or(0.0, |&v| f64::from(v) / total),
            DraftQ::Sparse { w, total } => w.iter().filter(|e| e.0 == x).map(|e| f64::from(e.1)).sum::<f64>() / total,
        }
    }

    /// The largest probability: what a rule may read before the draw.
    pub fn conf(&self) -> f32 {
        match self {
            DraftQ::Point => 1.0,
            DraftQ::Dense { w, total } => (f64::from(crate::nucleus::max_and_bad(w).0.max(0.0)) / total) as f32,
            DraftQ::Sparse { w, total } => (f64::from(w.iter().map(|e| e.1).fold(0.0f32, f32::max)) / total) as f32,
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
    fn residual(&self, d: &Draft, s: &mut Sampler) -> u32 {
        // q off its support is exactly zero; on it, `DraftQ::prob`'s own value.
        let support: Vec<(u32, f64)> = match &d.q {
            DraftQ::Dense { .. } => vec![],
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
                DraftQ::Dense { .. } => d.q.prob(y, d.token),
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
            return self.draw(s);
        }
        scan(r.into_iter(), u * total).expect("a residual of positive mass")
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
    let mut logp = Vec::with_capacity(drafts.len() + 1);
    for (i, d) in drafts.iter().enumerate() {
        let p = dist(s, &row(i)?)?;
        let q = d.q.prob(d.token, d.token);
        if q <= 0.0 {
            candle_core::bail!("sample: draft {i} ({}) has no probability under its own distribution", d.token);
        }
        let pd = p.p(d.token);
        if accept(s.uniform(), pd, q) {
            logp.push(pd.ln());
            continue;
        }
        let next = p.residual(d, s);
        logp.push(p.p(next).ln());
        return Ok(Verdict { accepted: i, next, logp });
    }
    let p = dist(s, &row(drafts.len())?)?;
    let next = p.draw(s);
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

/// One served one-row step of `id`, its taps given to `src` when `tapped`, and the token drawn after it with its
/// `ln p`.
fn step<T: Target, S: DraftSource<T>>(t: &mut T, src: &mut S, id: u32, tapped: bool, s: &mut Sampler) -> Result<(u32, f64)> {
    let (l, x) = t.step_logits(id, tapped)?;
    if tapped {
        src.observe(t, x, Committed::Step)?;
    }
    let p = Dist::of(s, &l)?;
    let next = p.draw(s);
    Ok((next, p.p(next).ln()))
}

/// One rows pass of `anchor` and `drafts` judged by [`verdict`]: its verdict. The
/// rows committed are those plain decoding would have fed ([`super::auto::rows_to_commit`]); with `tapped`, their
/// taps go to `src`.
#[allow(clippy::too_many_arguments)]
fn rows<T: Target, S: DraftSource<T>>(
    t: &mut T,
    src: &mut S,
    anchor: u32,
    drafts: &[Draft],
    tapped: bool,
    stop: &[u32],
    room: usize,
    s: &mut Sampler,
) -> Result<Verdict> {
    let mut all = Vec::with_capacity(drafts.len() + 1);
    all.push(anchor);
    all.extend(drafts.iter().map(|d| d.token));
    let mut got = None;
    let mut judge = |row: &mut dyn FnMut(usize) -> Result<Vec<f32>>| -> Result<(usize, usize)> {
        let v = verdict(drafts, row, s)?;
        let a = v.accepted;
        got = Some(v);
        Ok((a, rows_to_commit(&all[1..], a, stop, room)))
    };
    let (a, x) = t.rows_logits(&all, tapped, &mut judge)?;
    if tapped {
        src.observe(t, x, Committed::Rows)?;
    }
    let v = got.ok_or_else(|| candle_core::Error::msg("sample: the target never judged its rows"))?;
    if v.accepted != a {
        candle_core::bail!("sample: the target kept {a} drafts, the verdict {}", v.accepted);
    }
    Ok(v)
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
/// policy of [`policy_refusal`].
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
    let mut out = match policy {
        _ if t.max_rows() < 2 => plain(t, first, max_new, s, &mut em)?,
        Policy::Plain => plain(t, first, max_new, s, &mut em)?,
        Policy::Fixed(k) => fixed(t, src, first, prompt, max_new, k, s, &mut em)?,
        Policy::Auto(a, so) => match a.rule {
            AutoRule::Calibrated(c) => calibrated_sampled(t, src, first, prompt, max_new, a.kmax, c, so, s, &mut em)?,
            AutoRule::Buckets { .. } => unreachable!("refused above"),
        },
    };
    em.flush(&out.tokens);
    out.cancelled = em.cancelled();
    out.stopped = !out.cancelled && out.tokens.len() < max_new;
    Ok(out)
}

/// Emit `x`, its `ln p` beside it unless it is the first token (drawn before the decoding, its `ln p` not known
/// here).
fn push(out: &mut GenOut, x: u32, lp: Option<f64>) {
    out.tokens.push(x);
    if let Some(l) = lp {
        out.logp.push(l as f32);
    }
}

/// The plain sampled loop: one served step a token, each drawn by the plain sampler's draw.
fn plain<T: Target>(t: &mut T, first: u32, max_new: usize, s: &mut Sampler, em: &mut Emit) -> Result<GenOut> {
    let stop = t.stop_tokens().to_vec();
    let mut anchor = first;
    let mut lp = None;
    let mut out = GenOut::default();
    let t1 = t.now();
    while out.tokens.len() < max_new && !stop.contains(&anchor) {
        push(&mut out, anchor, lp);
        if !em.flush(&out.tokens) || out.tokens.len() == max_new {
            break;
        }
        let tp = t.now();
        let (x, l) = step(t, &mut super::NoDraft, anchor, false, s)?;
        (anchor, lp) = (x, Some(l));
        out.passes += 1;
        out.pass_log.push((1, 0, t.now() - tp, 0.0));
    }
    out.decode_s = t.now() - t1;
    Ok(out)
}

/// Up to `k` drafts a pass from `src` ([`DraftSource::block_sampled`]), each pass judged by [`verdict`]. A pass of no
/// draft is a served step.
#[allow(clippy::too_many_arguments)]
fn fixed<T: Target, S: DraftSource<T>>(
    t: &mut T,
    src: &mut S,
    first: u32,
    prompt: &[u32],
    max_new: usize,
    k: usize,
    s: &mut Sampler,
    em: &mut Emit,
) -> Result<GenOut> {
    if k == 0 || k + 1 > t.max_rows() {
        candle_core::bail!("decode: {k} drafts a pass, the target's rows pass takes 1 to {}", t.max_rows().saturating_sub(1));
    }
    let stop = t.stop_tokens().to_vec();
    let taps = src.needs_taps();
    let mut anchor = first;
    let mut lp = None;
    let mut out = GenOut { hist: vec![0; k + 1], ..Default::default() };
    let mut text = prompt.to_vec();
    let t1 = t.now();
    'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
        push(&mut out, anchor, lp);
        text.push(anchor);
        if !em.flush(&out.tokens) || out.tokens.len() == max_new {
            break;
        }
        let room = max_new - out.tokens.len();
        let td = t.now();
        let drafts = src.block_sampled(t, &text, anchor, k, room, s)?;
        let ds = t.now() - td;
        out.draft_s += ds;
        if drafts.len() > k {
            candle_core::bail!("decode: a source asked for {k} drafts made {}", drafts.len());
        }
        let tr = t.now();
        if drafts.is_empty() {
            let (x, l) = step(t, src, anchor, taps, s)?;
            (anchor, lp) = (x, Some(l));
            out.passes += 1;
            out.hist[0] += 1;
            out.pass_log.push((1, 0, t.now() - tr, ds));
            continue;
        }
        let v = rows(t, src, anchor, &drafts, taps, &stop, room, s)?;
        let a = v.accepted;
        let toks: Vec<u32> = drafts.iter().map(|d| d.token).collect();
        src.result(t, &toks, a)?;
        out.passes += 1;
        out.drafted += drafts.len();
        out.accepted += a;
        out.hist[a] += 1;
        out.pass_log.push((drafts.len() + 1, a, t.now() - tr, ds));
        for (i, &d) in toks[..a].iter().enumerate() {
            if stop.contains(&d) || out.tokens.len() == max_new {
                break 'gen;
            }
            push(&mut out, d, Some(v.logp[i]));
            text.push(d);
        }
        (anchor, lp) = (v.next, Some(v.logp[a]));
    }
    out.decode_s = t.now() - t1;
    Ok(out)
}

/// The sampled form of [`AutoRule::Calibrated`], CUDA's rule: the greedy loop's estimates (the calibration of the
/// drafter's confidence, the pass costs, the copy rate, the copy gate, the plain run and the ledger), with the
/// head's count decided draft by draft. Draft `i` is verified when its calibrated confidence, read before it is
/// drawn, raises the expected tokens a second of the pass over the best count so far; the first draft that does not
/// is dropped, and drafting stops there, or after a draft whose calibrated confidence is under `stop_p`. A copied
/// pass is a pass of point masses, its count [`copy_count`]'s, which reads only the text and the rates.
#[allow(clippy::too_many_arguments)]
fn calibrated_sampled<T: Target, S: DraftSource<T>>(
    t: &mut T,
    head: &mut S,
    first: u32,
    prompt: &[u32],
    max_new: usize,
    kmax: usize,
    auto: Calibrated,
    src: Sources,
    s: &mut Sampler,
    em: &mut Emit,
) -> Result<GenOut> {
    let rows_max = t.max_rows();
    if kmax == 0 || kmax + 1 > rows_max {
        candle_core::bail!("sampled auto: {kmax} drafts at most, the rows step takes 1 to {}", rows_max.saturating_sub(1));
    }
    let prior = t.rows_prior();
    if prior.len() != rows_max + 1 {
        candle_core::bail!("sampled auto: a prior of {} costs for a rows pass of 1 to {rows_max} rows", prior.len());
    }
    if src.copy.is_none() && !src.head {
        candle_core::bail!("sampled auto: a draft source copies or reads the head");
    }
    let stop = t.stop_tokens().to_vec();
    let mut anchor = first;
    let mut lp = None;
    let width = if src.copy.is_some() { rows_max } else { kmax + 1 };
    let mut out = GenOut { hist: vec![0; width], chosen: vec![0; width], ..Default::default() };
    let t1 = t.now();
    let mut costs = Costs::with_prior(prior);
    let (mut kept_sum, mut pred_sum) = (auto.prior, auto.prior);
    let (mut plain_left, mut misses) = (0usize, 0usize);
    let mut copy_acc = COPY_PRIOR;
    let mut text: Vec<u32> = if src.copy.is_some() { prompt.to_vec() } else { vec![] };
    let mut source: Option<(usize, usize)> = None;
    let mut gate = GateState::default();
    let (mut ledger_mean, mut ledger_n, mut head_off) = (0.0f64, 0usize, 0usize);
    // Under `steady_plain` (the STEADY rule), the first step after the prompt is not priced, as in the greedy loop
    // ([`Calibrated::steady_plain`]): the second step, plain too, prices the rest. The sampled form keeps it because
    // it cannot bias the output: whether a step is priced reads only its position (the first plain step of the
    // answer), never a drawn token or a verdict, so it moves only the clock that later passes read to choose their
    // count before any of their drafts is drawn. Each pass stays exact given what came before it.
    let mut unpriced = auto.steady_plain;
    'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
        push(&mut out, anchor, lp);
        if src.copy.is_some() {
            text.push(anchor);
        }
        if !em.flush(&out.tokens) || out.tokens.len() == max_new {
            break;
        }
        let room = max_new - out.tokens.len();
        // A plain step: the first one (it prices the rest), a plain run, the head idled by the ledger, no head.
        let plain_step = plain_left > 0 || costs.plain.n == 0;
        if !plain_step {
            if let Some(cfg) = src.copy {
                let prefer = source.map(|(from, then)| from + text.len() - then);
                let found = copy::propose_from(&text, (rows_max - 1).min(room), cfg, prefer);
                if let Some(c) = &found {
                    source = Some((c.from, text.len()));
                }
                let open = |c: &copy::CopyDraft, gate: &mut GateState| match src.gate {
                    None => true,
                    Some(g) => gate.see(g, copy::run_before(&text, c.from, g.open_at)),
                };
                if let Some(c) = found.filter(|c| open(c, &mut gate)) {
                    copy_acc.0 = COPY_FORGET * copy_acc.0 + (1.0 - COPY_FORGET) * COPY_PRIOR.0;
                    copy_acc.1 = COPY_FORGET * copy_acc.1 + (1.0 - COPY_FORGET) * COPY_PRIOR.1;
                    let n = copy_count(&costs, copy_acc.0 / copy_acc.1, c.tokens.len());
                    if n > 0 {
                        let drafts: Vec<Draft> = c.tokens[..n].iter().map(|&x| Draft::point(x, f32::NAN)).collect();
                        let tr = t.now();
                        let v = rows(t, head, anchor, &drafts, src.head, &stop, room, s)?;
                        let a = v.accepted;
                        let sec = t.now() - tr;
                        out.passes += 1;
                        out.drafted += n;
                        out.accepted += a;
                        out.hist[a] += 1;
                        out.chosen[n] += 1;
                        out.copy_passes += 1;
                        out.copy_drafted += n;
                        out.copy_accepted += a;
                        copy_acc.0 += a as f64;
                        copy_acc.1 += (a + 1).min(n) as f64;
                        if let Some(g) = src.gate {
                            gate.result(g, a);
                        }
                        costs.add_rows(n + 1, sec);
                        out.pass_log.push((n + 1, a, sec, 0.0));
                        for (i, d) in drafts[..a].iter().enumerate() {
                            if stop.contains(&d.token) || out.tokens.len() == max_new {
                                break 'gen;
                            }
                            push(&mut out, d.token, Some(v.logp[i]));
                            text.push(d.token);
                        }
                        (anchor, lp) = (v.next, Some(v.logp[a]));
                        continue;
                    }
                }
            }
        }
        if plain_step || !src.head || head_off > 0 {
            if !plain_step && src.head {
                // The ledger idles the head: a plain step that keeps its taps.
                head_off -= 1;
            }
            let tp = t.now();
            let (x, l) = step(t, head, anchor, src.head, s)?;
            (anchor, lp) = (x, Some(l));
            let sec = t.now() - tp;
            if !std::mem::take(&mut unpriced) {
                costs.plain.add(sec);
            }
            out.pass_log.push((1, 0, sec, 0.0));
            plain_left = plain_left.saturating_sub(1);
            out.passes += 1;
            out.chosen[0] += 1;
            continue;
        }
        let td = t.now();
        let c = kept_sum / pred_sum;
        head.begin(t, anchor)?;
        let mut drafts: Vec<Draft> = vec![];
        let (mut p_run, mut expect) = (1.0f64, 1.0f64);
        let mut best_rate = if auto.kmin == 0 { 1.0 / costs.plain.v } else { f64::NEG_INFINITY };
        let per_draft = if costs.draft.n > 0 { costs.draft.v } else { 0.0 };
        let mut calls = 0usize;
        while drafts.len() < kmax {
            let d = head.next_sampled(t, s)?;
            calls += 1;
            let q = (c * f64::from(d.conf)).min(1.0);
            let i = drafts.len() + 1;
            let cost = costs.rows(i + 1) + if auto.count_draft { per_draft * i as f64 } else { 0.0 };
            let rate = (expect + p_run * q) / cost;
            if i > auto.kmin && rate <= best_rate {
                // Not worth its row: dropped, and no draft after it.
                break;
            }
            p_run *= q;
            expect += p_run;
            if i >= auto.kmin {
                best_rate = best_rate.max(rate);
            }
            drafts.push(d);
            if q < f64::from(auto.stop_p) && i >= auto.kmin {
                break;
            }
        }
        let k = drafts.len();
        let draft_s = t.now() - td;
        out.draft_s += draft_s;
        costs.draft.add(draft_s / calls.max(1) as f64);
        out.chosen[k] += 1;
        if k == 0 {
            let tp = t.now();
            let (x, l) = step(t, head, anchor, true, s)?;
            (anchor, lp) = (x, Some(l));
            let sec = t.now() - tp;
            costs.plain.add(sec);
            out.pass_log.push((1, 0, sec, draft_s));
            out.passes += 1;
            misses += 1;
            if misses >= 2 && auto.plain_run > 0 {
                (plain_left, misses) = (auto.plain_run, 0);
            }
            head_off = ledger(auto.ledger, &mut ledger_mean, &mut ledger_n, costs.plain.v / (draft_s + sec));
            continue;
        }
        let tr = t.now();
        let v = rows(t, head, anchor, &drafts, true, &stop, room, s)?;
        let a = v.accepted;
        let sec = t.now() - tr;
        out.passes += 1;
        out.drafted += k;
        out.accepted += a;
        out.hist[a] += 1;
        for (j, d) in drafts.iter().enumerate().take(a + 1) {
            pred_sum += f64::from(d.conf);
            kept_sum += (j < a) as u32 as f64;
        }
        costs.add_rows(k + 1, sec);
        out.pass_log.push((k + 1, a, sec, draft_s));
        let rate = (a + 1) as f64 / (draft_s + sec);
        head_off = ledger(auto.ledger, &mut ledger_mean, &mut ledger_n, rate * costs.plain.v);
        if rate < 1.0 / costs.plain.v {
            misses += 1;
            if misses >= 2 && auto.plain_run > 0 {
                (plain_left, misses) = (auto.plain_run, 0);
            }
        } else {
            misses = 0;
        }
        for (i, d) in drafts[..a].iter().enumerate() {
            if stop.contains(&d.token) || out.tokens.len() == max_new {
                break 'gen;
            }
            push(&mut out, d.token, Some(v.logp[i]));
            if src.copy.is_some() {
                text.push(d.token);
            }
        }
        (anchor, lp) = (v.next, Some(v.logp[a]));
    }
    out.decode_s = t.now() - t1;
    out.gate_opens = gate.opens;
    Ok(out)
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

    impl Target for Toy {
        type Taps = ();
        type Mark = usize;
        fn feed(&mut self, prompt: &[u32], _taps: bool) -> Result<(u32, Vec<()>)> {
            self.ctx.extend_from_slice(prompt);
            Ok((super::super::first_max(&target_logits(&self.ctx)), vec![]))
        }
        fn step(&mut self, id: u32, _taps: bool) -> Result<(u32, Option<()>)> {
            self.ctx.push(id);
            self.clock += 1.0;
            Ok((super::super::first_max(&target_logits(&self.ctx)), None))
        }
        fn max_rows(&self) -> usize {
            8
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
            self.clock += 1.0;
            Ok((target_logits(&self.ctx), None))
        }
        fn rows_logits(&mut self, rows: &[u32], _taps: bool, judge: crate::decode::Judge) -> Result<(usize, Option<()>)> {
            let base = self.ctx.clone();
            let (a, c) = judge(&mut |i: usize| {
                let mut h = base.clone();
                h.extend_from_slice(&rows[..=i]);
                Ok(target_logits(&h))
            })?;
            crate::decode::check_gate(a, c, rows.len())?;
            self.ctx.extend_from_slice(&rows[..c]);
            self.clock += 1.0 + 0.1 * rows.len() as f64;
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

    /// What a toy drafter's `q` is.
    #[derive(Clone, Copy, Debug)]
    enum Q {
        /// Its own logits (half the target's plus a salted noise), softmax over the vocabulary.
        Dense,
        /// The same, restricted to its two largest: `q` is zero where `p` is not.
        Sparse,
        /// The plain sampler's own weights of the target's row: `q = p`.
        Equal,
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
            let d = draw_draft(self.q(s), s)?;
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

    /// Every sampled loop's seeded outputs, as a digest per case: the tokens, their `ln p` bits, the pass log (its fake
    /// seconds included), the counts, whether a stop ended the generation, and the cache after it, over 40 seeds,
    /// lengths 1, 5 and 12, with and without a stop token. Recorded on `e8c7e2a4`, before the greedy and sampled
    /// loops became one skeleton (`docs/mesures/inkling-refactor2-2026-12-13.txt`): the same digests after mean the
    /// same tokens for the same seed, the plain sampler's and the speculative loops' alike, and the same reads of the
    /// stream. Covers the auto rule's branches the chi-square tests leave out (audit F3): `kmin`, the plain run,
    /// `count_draft`, the ledger.
    const SAMPLED_RECORD: [(&str, u64); 16] = [
        ("plain", 0x423958082a1d1186),
        ("fixed1 dense", 0xb9a8626f8e04da16),
        ("fixed3 dense", 0xe03acffbbc950969),
        ("fixed2 sparse", 0x77bb7bf92c1cbbff),
        ("fixed2 equal", 0x68a28a2b7be7f4e3),
        ("fixed2 greedy point", 0xbbb8ecfbbbeafa1b),
        ("fixed3 copy", 0x4af2eafe53af16f3),
        ("auto head", 0x89b6c009b1fc5982),
        ("auto copy-gate+head", 0x09737aeac6c62d2a),
        ("auto copy-follow", 0xa78a8f4b695fc25b),
        ("auto copy+head", 0xe141a9c82ccb8175),
        ("auto steady", 0xe5c1993a3f6c9a49),
        ("auto kmin2 count_draft", 0xa593cabcd2fe8c70),
        ("auto plain_run", 0xb696092a52bf0d24),
        ("auto ledger", 0x3121529154bf301c),
        ("auto greedy point", 0x54426d1ed6381704),
    ];

    fn sampled_digest(case: &str) -> u64 {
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
        let mut h: u64 = 0xcbf29ce484222325;
        let mut f = |x: u64| {
            h ^= x;
            h = h.wrapping_mul(0x100000001b3);
        };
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
                        f(u64::from(l.to_bits()));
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
        h
    }

    #[test]
    fn sampled_seeded_outputs_are_as_recorded() {
        let got: Vec<(&str, u64)> = SAMPLED_RECORD.iter().map(|(c, _)| (*c, sampled_digest(c))).collect();
        for (c, d) in &got {
            eprintln!("        (\"{c}\", {d:#018x}),");
        }
        for ((c, want), (_, d)) in SAMPLED_RECORD.iter().zip(&got) {
            assert_eq!(*d, *want, "{c}: the seeded sampled outputs moved");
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
}
