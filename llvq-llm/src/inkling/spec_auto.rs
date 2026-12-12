//! The decisions of `--spec-k auto` (CUDA, [`super::spec_cuda`]), host side and on every build: how many drafts a
//! pass verifies, where they come from, which are kept, what is committed. The device work goes through
//! [`AutoTarget`]; the CUDA target is `spec_cuda`'s, the tests below drive the same loop with a fake model.
//!
//! Two draft sources ([`DraftSource`]): the block drafter (the head, `mtp.safetensors`) and copies from the context
//! ([`super::copy`], the prompt and every emitted token). A copied pass goes through the same rows pass and the same
//! token gate as a drafted one: a draft is kept only while the target's own pick on its row is that draft, so the
//! emitted tokens are the target's greedy picks whatever the source proposes.

use candle_core::Result;

use super::copy::{self, CopyConfig, CopyGate, GateState};
use super::draft::AutoK;
use super::ROWS_MAX;

/// Where the drafts of an auto pass come from (`inkrun --spec-draft`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftSource {
    /// Copies from the context, tried first at every pass, with the matcher's settings.
    pub copy: Option<CopyConfig>,
    /// The block drafter: the source when no copy is verified, and its taps kept up to date at every pass.
    pub head: bool,
    /// When the copies may be verified ([`CopyGate`]); `None`: at every pass, as the copy arms first ran.
    pub gate: Option<CopyGate>,
}

impl DraftSource {
    /// The block drafter alone: the auto loop as it ran before copies.
    pub const HEAD: DraftSource = DraftSource { copy: None, head: true, gate: None };

    /// `head`, `copy`, `copy+head`, `copy-follow`, `copy-follow+head` (the matcher's n from 4 down to 2), or
    /// `copy-gate`, `copy-gate+head` (copy-follow behind [`CopyGate::DEFAULT`]); any other word is refused.
    pub fn parse(s: &str) -> Option<Self> {
        let cfg = |follow| Some(CopyConfig { follow, ..CopyConfig::default() });
        let gate = Some(CopyGate::DEFAULT);
        Some(match s {
            "head" => Self::HEAD,
            "copy" => DraftSource { copy: cfg(false), head: false, gate: None },
            "copy+head" => DraftSource { copy: cfg(false), head: true, gate: None },
            "copy-follow" => DraftSource { copy: cfg(true), head: false, gate: None },
            "copy-follow+head" => DraftSource { copy: cfg(true), head: true, gate: None },
            "copy-gate" => DraftSource { copy: cfg(true), head: false, gate },
            "copy-gate+head" => DraftSource { copy: cfg(true), head: true, gate },
            _ => return None,
        })
    }

    /// The word [`Self::parse`] reads; a gate other than [`CopyGate::DEFAULT`], or one on copies without follow,
    /// has none and is named `gated`.
    pub fn name(self) -> &'static str {
        match (self.copy.map(|c| c.follow), self.head, self.gate) {
            (None, _, _) => "head",
            (Some(false), false, None) => "copy",
            (Some(false), true, None) => "copy+head",
            (Some(true), false, None) => "copy-follow",
            (Some(true), true, None) => "copy-follow+head",
            (Some(true), false, Some(CopyGate::DEFAULT)) => "copy-gate",
            (Some(true), true, Some(CopyGate::DEFAULT)) => "copy-gate+head",
            (Some(_), _, Some(_)) => "gated",
        }
    }
}

/// What one generation did.
#[derive(Debug, Clone, Default)]
pub struct GenOut {
    pub tokens: Vec<u32>,
    /// Seconds to read the prompt and pick the first token.
    pub first_s: f64,
    /// Seconds from the first token to the last.
    pub decode_s: f64,
    /// Forward calls after the prompt.
    pub passes: usize,
    /// Drafts proposed and drafts kept.
    pub drafted: usize,
    pub accepted: usize,
    /// Seconds in the drafter, within `decode_s`.
    pub draft_s: f64,
    /// `hist[a]`: passes that kept `a` drafts.
    pub hist: Vec<usize>,
    /// `--spec-k auto` only: `chosen[k]`, passes run with `k` drafts (0: a plain step).
    pub chosen: Vec<usize>,
    /// Every pass after the first token, in order: (rows, drafts kept, seconds of the pass, seconds drafting before
    /// it). A plain step is `(1, 0, s, d)`.
    pub pass_log: Vec<(usize, usize, f64, f64)>,
    /// `Inkling::greedy_trace` only: at every emitted position but the last, the drafter's chain from that
    /// position's token, `(token, probability)` a draft.
    pub trace: Vec<Vec<(u32, f32)>>,
    /// Passes whose drafts were copied from the context, their drafts and the drafts kept (within `passes`,
    /// `drafted` and `accepted`).
    pub copy_passes: usize,
    pub copy_drafted: usize,
    pub copy_accepted: usize,
    /// Times the copy gate opened (`DraftSource::gate`); 0 without a gate.
    pub gate_opens: usize,
}

/// The device side of the auto loop.
pub trait AutoTarget {
    /// One one-row step of `id`, its taps handed to the drafter when `tapped`; the target's pick.
    fn plain(&mut self, id: u32, tapped: bool) -> Result<u32>;
    /// One rows pass of `rows` (the anchor, then the drafts): every row's pick read, `gate(picks)` drafts kept,
    /// the anchor and those drafts committed (`gate + 1` rows), and with `tapped` their taps handed to the drafter.
    /// Returns the picks and the drafts kept.
    fn rows(&mut self, rows: &[u32], tapped: bool, gate: &dyn Fn(&[u32]) -> usize) -> Result<(Vec<u32>, usize)>;
    /// Start a chain of the block drafter from `anchor`.
    fn head_begin(&mut self, anchor: u32) -> Result<()>;
    /// The chain's next draft and the drafter's probability of it.
    fn head_next(&mut self) -> Result<(u32, f32)>;
    /// Seconds on a clock that only moves forward.
    fn now(&self) -> f64;
}

/// A running mean that forgets: the first value, then 0.8 old + 0.2 new.
#[derive(Debug, Clone, Copy, Default)]
struct Ema {
    v: f64,
    n: usize,
}

impl Ema {
    fn add(&mut self, x: f64) {
        self.v = if self.n == 0 { x } else { 0.8 * self.v + 0.2 * x };
        self.n += 1;
    }
}

/// What a pass costs, in seconds, measured as the loop runs: a plain step (its taps given to the drafter
/// included), a rows pass of T rows (its commit and the drafter's append included). A T not run yet is priced
/// from the plain step by a prior ratio, scaled by how the rows run so far compare with theirs.
struct Costs {
    plain: Ema,
    rows: [Ema; ROWS_MAX + 1],
    fit: Ema,
    /// Seconds a draft.
    draft: Ema,
}

/// Prior cost of a rows pass of T rows over a plain step (T = 0..=ROWS_MAX, index 0 unused): an estimate for the
/// wide rows on the L4, written (4c0f531b) before they were timed. The rows-wide job then measured w1 1.194,
/// w2 1.404, w4 1.872, w8 2.890 on the L4 (`docs/mesures/inkling-nuit-cuda-2026-12-12.txt` section 3), below it;
/// no other card. The loop rescales it by the passes it times (`Costs::fit`). Its length is `ROWS_MAX + 1`, so a
/// change of `ROWS_MAX` stops the build here.
const ROWS_PRIOR: [f64; ROWS_MAX + 1] = [1.0, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3];

impl Costs {
    fn new() -> Self {
        Costs { plain: Ema::default(), rows: [Ema::default(); ROWS_MAX + 1], fit: Ema::default(), draft: Ema::default() }
    }
    fn rows(&self, t: usize) -> f64 {
        if self.rows[t].n > 0 {
            self.rows[t].v
        } else {
            self.plain.v * ROWS_PRIOR[t] * if self.fit.n > 0 { self.fit.v } else { 1.0 }
        }
    }
    fn add_rows(&mut self, t: usize, s: f64) {
        self.rows[t].add(s);
        if self.plain.n > 0 {
            self.fit.add(s / (self.plain.v * ROWS_PRIOR[t]));
        }
    }
}

/// The acceptance of a copied draft given that the drafts before it were kept, one rate for every row: (kept, seen)
/// pseudo-trials, starting at this prior of three in four. One in two (the Mac's) verifies nothing under
/// [`ROWS_PRIOR`]: two rows at 1.5 steps for an expected 1.5 tokens never beats a plain step, so the rate would
/// never be measured.
const COPY_PRIOR: (f64, f64) = (3.0, 4.0);

/// At every pass where the matcher proposes a copy, both counts move this far back toward [`COPY_PRIOR`]
/// (`c <- f c + (1 - f) prior`) before the choice. The rate follows the last twenty or so copies, and a rate that
/// fell low enough to stop the copies climbs back to the prior while matches keep coming, so a copy that starts
/// late (a file after the reasoning) is tried again.
const COPY_FORGET: f64 = 0.95;

/// How many of `n` copied drafts a pass verifies: the auto rule's cost model with a zero drafting cost. With `q`
/// the copy acceptance rate, a pass of `i` copied drafts is expected to give `1 + q + .. + q^i` tokens for the cost
/// of a rows pass of `i + 1` rows ([`Costs::rows`], the measured cost or its prior); `i = 0` is a plain step at its
/// measured cost. The `i` of most tokens a second wins, the smaller on a tie. `stop_p`, `kmin` and `count_draft`
/// govern the head's drafting and are not read: a copy costs no drafting.
fn copy_count(costs: &Costs, q: f64, n: usize) -> usize {
    let mut best = (1.0 / costs.plain.v, 0usize);
    let (mut keep, mut expect) = (1.0f64, 1.0f64);
    for i in 1..=n {
        keep *= q;
        expect += keep;
        let rate = expect / costs.rows(i + 1);
        if rate > best.0 {
            best = (rate, i);
        }
    }
    best.1
}

/// The token gate: the drafts kept are the longest prefix of `drafts` equal to the target's picks on their rows
/// (`picks[i]` is the pick after row `i`, so draft `i` is checked against `picks[i]`).
pub fn kept(drafts: &[u32], picks: &[u32]) -> usize {
    drafts.iter().zip(picks).take_while(|(d, p)| d == p).count()
}

/// Greedy decoding with the number of drafts chosen pass by pass (`--spec-k auto`), from `first` (the target's
/// pick after `prompt`, read by the caller, the drafter's taps of the prompt given when `src.head`). Every emitted
/// token is the target's pick, whatever is chosen.
///
/// The head (as before copies): each pass drafts one token at a time with the drafter's probability of it,
/// calibrated by the ratio of the drafts kept to the probabilities of the drafts verified so far. With `P_i` the
/// product of the first `i` calibrated probabilities, `1 + P_1 + .. + P_i` tokens are expected from a rows pass of
/// `i` drafts; the pass keeps the `i` (0 to `kmax`) with the most tokens a second, a rows pass of `i + 1` rows priced
/// at its measured cost and `i = 0` at a plain step's. Drafting stops after a draft under `stop_p`. `i = 0` takes a
/// plain step. Two passes in a row that delivered fewer tokens a second, drafting included, than a plain step would
/// have switch to `plain_run` plain steps, then the loop drafts again. The first step is plain: it prices the rest.
///
/// A copy source (`src.copy`): after the first step and outside a plain run, every pass first asks the matcher for
/// up to `ROWS_MAX - 1` tokens (fewer near `max_new`), from the last copy's source moved on when `follow` is set;
/// [`copy_count`] picks how many to verify. With a gate (`src.gate`), only while it is open: a proposal whose source
/// the text has not followed long enough leaves the pass to the head, the copy rate untouched. A pass of at least one copied draft is a rows pass of those drafts; it
/// does not draft with the head and does not count toward the plain run. Otherwise the pass is the head's (with
/// `src.head`) or a plain step.
pub fn auto_loop<T: AutoTarget>(
    t: &mut T,
    first: u32,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    auto: AutoK,
    src: DraftSource,
) -> Result<GenOut> {
    let kmax = auto.kmax;
    if kmax == 0 || kmax + 1 > ROWS_MAX {
        candle_core::bail!("greedy_auto: {kmax} drafts at most, the rows step takes 1 to {}", ROWS_MAX - 1);
    }
    if src.copy.is_none() && !src.head {
        candle_core::bail!("greedy_auto: a draft source copies or reads the head");
    }
    let mut anchor = first;
    // A copied pass may hold up to ROWS_MAX - 1 drafts, more than kmax.
    let width = if src.copy.is_some() { ROWS_MAX } else { kmax + 1 };
    let mut out = GenOut { hist: vec![0; width], chosen: vec![0; width], ..Default::default() };
    let t1 = t.now();
    let mut costs = Costs::new();
    // Calibration of the drafter's probabilities: kept drafts over predicted, from `prior` pseudo-trials.
    let (mut kept_sum, mut pred_sum) = (auto.prior, auto.prior);
    let (mut plain_left, mut misses) = (0usize, 0usize);
    let mut copy_acc = COPY_PRIOR;
    // The text so far, for the copy source: the prompt and every emitted token.
    let mut text: Vec<u32> = if src.copy.is_some() { prompt.to_vec() } else { vec![] };
    // The last copy's source and the text's length then: where that copy stands now is `from + len - then`.
    let mut source: Option<(usize, usize)> = None;
    let mut gate = GateState::default();
    'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
        out.tokens.push(anchor);
        if src.copy.is_some() {
            text.push(anchor);
        }
        if out.tokens.len() == max_new {
            break;
        }
        if plain_left > 0 || costs.plain.n == 0 {
            let tp = t.now();
            anchor = t.plain(anchor, src.head)?;
            let s = t.now() - tp;
            costs.plain.add(s);
            out.pass_log.push((1, 0, s, 0.0));
            plain_left = plain_left.saturating_sub(1);
            out.passes += 1;
            out.chosen[0] += 1;
            continue;
        }
        if let Some(cfg) = src.copy {
            let room = (ROWS_MAX - 1).min(max_new - out.tokens.len());
            let prefer = source.map(|(from, then)| from + text.len() - then);
            let found = copy::propose_from(&text, room, cfg, prefer);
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
                    let tr = t.now();
                    let mut rows = Vec::with_capacity(n + 1);
                    rows.push(anchor);
                    rows.extend_from_slice(&c.tokens[..n]);
                    let copy_gate = |picks: &[u32]| kept(&rows[1..], picks);
                    let (picks, a) = t.rows(&rows, src.head, &copy_gate)?;
                    let s = t.now() - tr;
                    out.passes += 1;
                    out.drafted += n;
                    out.accepted += a;
                    out.hist[a] += 1;
                    out.chosen[n] += 1;
                    out.copy_passes += 1;
                    out.copy_drafted += n;
                    out.copy_accepted += a;
                    // Each verified copy is a trial: those kept, and the first refused.
                    copy_acc.0 += a as f64;
                    copy_acc.1 += (a + 1).min(n) as f64;
                    if let Some(g) = src.gate {
                        gate.result(g, a);
                    }
                    costs.add_rows(n + 1, s);
                    out.pass_log.push((n + 1, a, s, 0.0));
                    for &d in &rows[1..=a] {
                        if stop.contains(&d) || out.tokens.len() == max_new {
                            break 'gen;
                        }
                        out.tokens.push(d);
                        text.push(d);
                    }
                    anchor = picks[a];
                    continue;
                }
            }
        }
        if !src.head {
            // No copy verified and no head: a plain step.
            let tp = t.now();
            anchor = t.plain(anchor, false)?;
            let s = t.now() - tp;
            costs.plain.add(s);
            out.pass_log.push((1, 0, s, 0.0));
            out.passes += 1;
            out.chosen[0] += 1;
            continue;
        }
        let td = t.now();
        let c = kept_sum / pred_sum;
        t.head_begin(anchor)?;
        let mut drafts: Vec<(u32, f32)> = vec![];
        let (mut p_run, mut expect) = (1.0f64, 1.0f64);
        // With kmin > 0 a plain step is not a candidate: the best of i >= kmin, or all that was drafted.
        let (mut best_k, mut best_rate) = if auto.kmin == 0 { (0usize, 1.0 / costs.plain.v) } else { (0usize, f64::NEG_INFINITY) };
        let per_draft = if costs.draft.n > 0 { costs.draft.v } else { 0.0 };
        while drafts.len() < kmax {
            let (tok, p) = t.head_next()?;
            let q = (c * p as f64).min(1.0);
            p_run *= q;
            expect += p_run;
            drafts.push((tok, p));
            let i = drafts.len();
            let cost = costs.rows(i + 1) + if auto.count_draft { per_draft * i as f64 } else { 0.0 };
            let rate = expect / cost;
            if i >= auto.kmin && rate > best_rate {
                (best_k, best_rate) = (i, rate);
            }
            if q < auto.stop_p as f64 && i >= auto.kmin {
                break;
            }
        }
        if best_k == 0 && auto.kmin > 0 {
            best_k = drafts.len();
        }
        let draft_s = t.now() - td;
        out.draft_s += draft_s;
        costs.draft.add(draft_s / drafts.len().max(1) as f64);
        out.chosen[best_k] += 1;
        if best_k == 0 {
            // The drafts are not worth a rows pass: a plain step, the drafting lost.
            let tp = t.now();
            anchor = t.plain(anchor, true)?;
            let s = t.now() - tp;
            costs.plain.add(s);
            out.pass_log.push((1, 0, s, draft_s));
            out.passes += 1;
            misses += 1;
            if misses >= 2 && auto.plain_run > 0 {
                (plain_left, misses) = (auto.plain_run, 0);
            }
            continue;
        }
        let tr = t.now();
        let mut rows = Vec::with_capacity(best_k + 1);
        rows.push(anchor);
        rows.extend(drafts[..best_k].iter().map(|d| d.0));
        let gate = |picks: &[u32]| kept(&rows[1..], picks);
        let (picks, a) = t.rows(&rows, true, &gate)?;
        let s = t.now() - tr;
        out.passes += 1;
        out.drafted += best_k;
        out.accepted += a;
        out.hist[a] += 1;
        // Each verified draft is a trial: those kept, and the first refused.
        for (j, d) in drafts[..best_k].iter().enumerate().take(a + 1) {
            pred_sum += d.1 as f64;
            kept_sum += (j < a) as u32 as f64;
        }
        costs.add_rows(best_k + 1, s);
        out.pass_log.push((best_k + 1, a, s, draft_s));
        // Did the pass, drafting included, beat a plain step?
        let rate = (a + 1) as f64 / (draft_s + s);
        if rate < 1.0 / costs.plain.v {
            misses += 1;
            if misses >= 2 && auto.plain_run > 0 {
                (plain_left, misses) = (auto.plain_run, 0);
            }
        } else {
            misses = 0;
        }
        for &d in &rows[1..=a] {
            if stop.contains(&d) || out.tokens.len() == max_new {
                break 'gen;
            }
            out.tokens.push(d);
            if src.copy.is_some() {
                text.push(d);
            }
        }
        anchor = picks[a];
    }
    out.decode_s = t.now() - t1;
    out.gate_opens = gate.opens;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const STOP: u32 = 1;

    /// A model's pick after a history.
    type Model = Box<dyn Fn(&[u32]) -> u32>;

    /// A model on the host: its pick after a history is `next(history)`. The cache is the committed history; a
    /// rows pass commits what the gate keeps and nothing else. The clock moves by fixed costs, so every decision
    /// of the loop is reproducible.
    struct Fake {
        next: Model,
        hist: Vec<u32>,
        clock: f64,
        /// Positions whose taps went to the drafter.
        taps: usize,
        /// The head's chain: its context and how many drafts it gave.
        chain: Vec<u32>,
        drafted: usize,
        /// Every rows pass: (rows, rows committed).
        commits: Vec<(usize, usize)>,
    }

    /// Seconds of a plain step and of a rows pass of T rows (the L40S's base ratios, rounded).
    const PLAIN_S: f64 = 1.0;
    const ROWS_S: [f64; ROWS_MAX + 1] = [0.0, 1.33, 1.55, 1.75, 1.79, 1.95, 2.1, 2.25, 2.4];

    impl Fake {
        fn new(next: Model, prompt: &[u32]) -> (Self, u32) {
            let first = next(prompt);
            (Fake { next, hist: prompt.to_vec(), clock: 0.0, taps: 0, chain: vec![], drafted: 0, commits: vec![] }, first)
        }
    }

    impl AutoTarget for Fake {
        fn plain(&mut self, id: u32, tapped: bool) -> Result<u32> {
            self.hist.push(id);
            self.clock += PLAIN_S;
            self.taps += tapped as usize;
            Ok((self.next)(&self.hist))
        }
        fn rows(&mut self, rows: &[u32], tapped: bool, gate: &dyn Fn(&[u32]) -> usize) -> Result<(Vec<u32>, usize)> {
            assert!(!rows.is_empty() && rows.len() <= ROWS_MAX, "{} rows", rows.len());
            let mut h = self.hist.clone();
            let mut picks = vec![];
            for &r in rows {
                h.push(r);
                picks.push((self.next)(&h));
            }
            let a = gate(&picks);
            assert!(a < rows.len(), "kept {a} of {} drafts", rows.len() - 1);
            self.hist.extend_from_slice(&rows[..=a]);
            self.clock += ROWS_S[rows.len()];
            self.taps += if tapped { a + 1 } else { 0 };
            self.commits.push((rows.len(), a + 1));
            Ok((picks, a))
        }
        fn head_begin(&mut self, anchor: u32) -> Result<()> {
            self.chain = self.hist.clone();
            self.chain.push(anchor);
            self.drafted = 0;
            self.clock += 0.02;
            Ok(())
        }
        fn head_next(&mut self) -> Result<(u32, f32)> {
            // Right three times in four, and confident when right.
            let right = (self.next)(&self.chain);
            let wrong = (self.chain.len() + self.drafted) % 4 == 3;
            let tok = if wrong { right + 1 } else { right };
            self.chain.push(tok);
            self.drafted += 1;
            self.clock += 0.05;
            Ok((tok, if wrong { 0.4 } else { 0.95 }))
        }
        fn now(&self) -> f64 {
            self.clock
        }
    }

    /// A file of `n` tokens in 2..=40, with some 7s.
    fn file(n: usize, seed: u32) -> Vec<u32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                2 + (x >> 16) % 39
            })
            .collect()
    }

    /// An edit: the prompt holds a file, the model writes it back with every 7 renamed 99, then stops.
    fn edit_model(prompt_len: usize, f: Vec<u32>) -> Model {
        Box::new(move |h: &[u32]| {
            let i = h.len() - prompt_len;
            match f.get(i) {
                Some(7) => 99,
                Some(&t) => t,
                None => STOP,
            }
        })
    }

    /// Fresh text: a hash of the last three tokens over a small vocabulary, so short n-grams recur and copies are
    /// proposed and often refused. Never the stop token.
    fn fresh_model() -> Model {
        Box::new(|h: &[u32]| {
            let n = h.len();
            let a = h[n.saturating_sub(3)..].iter().fold(2166136261u32, |s, &t| (s ^ t).wrapping_mul(16777619));
            2 + a % 23
        })
    }

    fn plain_ref(next: &dyn Fn(&[u32]) -> u32, prompt: &[u32], max_new: usize) -> Vec<u32> {
        let mut h = prompt.to_vec();
        let mut out = vec![];
        let mut t = next(&h);
        while out.len() < max_new && t != STOP {
            out.push(t);
            h.push(t);
            t = next(&h);
        }
        out
    }

    const SOURCES: [&str; 7] = ["head", "copy", "copy+head", "copy-follow", "copy-follow+head", "copy-gate", "copy-gate+head"];

    /// Fresh text that never repeats for long: a hash of the last three tokens and of the position, so short n-grams
    /// recur, copies are proposed and refused, and no source is followed for long. Never the stop token.
    fn chatter_model() -> Model {
        Box::new(|h: &[u32]| {
            let n = h.len();
            let a = h[n.saturating_sub(3)..].iter().fold(2166136261u32 ^ n as u32, |s, &t| (s ^ t).wrapping_mul(16777619));
            2 + a % 23
        })
    }

    /// A rewrite after a preamble: the model writes 80 tokens of chatter, then the prompt's file of 500 tokens with
    /// its two 7s renamed 99, then stops.
    fn rewrite_model(prompt_len: usize, f: Vec<u32>) -> Model {
        let chatter = chatter_model();
        Box::new(move |h: &[u32]| {
            let i = h.len() - prompt_len;
            if i < 80 {
                return chatter(h);
            }
            match f.get(i - 80) {
                Some(7) => 99,
                Some(&t) => t,
                None => STOP,
            }
        })
    }

    /// The two models, by name, with their prompt.
    fn case(name: &str) -> (Vec<u32>, Model) {
        match name {
            "edit" => {
                let f = file(300, 5);
                let mut prompt = vec![3, 4, 5];
                prompt.extend_from_slice(&f);
                prompt.push(6);
                let m = edit_model(prompt.len(), f);
                (prompt, m)
            }
            "rewrite" => {
                // A file whose only 7s are at 150 and 320.
                let mut f: Vec<u32> = file(500, 11).into_iter().map(|t| if t == 7 { 8 } else { t }).collect();
                (f[150], f[320]) = (7, 7);
                let mut prompt = vec![3, 4, 5];
                prompt.extend_from_slice(&f);
                prompt.push(6);
                let m = rewrite_model(prompt.len(), f);
                (prompt, m)
            }
            "chatter" => (vec![9, 10, 11, 12], chatter_model()),
            _ => (vec![9, 10, 11, 12], fresh_model()),
        }
    }

    fn run(name: &str, s: &str, max_new: usize) -> (GenOut, Fake, Vec<u32>) {
        let (prompt, m) = case(name);
        let (mut fake, first) = Fake::new(m, &prompt);
        let g = auto_loop(&mut fake, first, &prompt, max_new, &[STOP], AutoK::TUNED, DraftSource::parse(s).unwrap()).unwrap();
        (g, fake, prompt)
    }

    #[test]
    fn every_source_emits_the_plain_tokens() {
        for name in ["edit", "fresh", "rewrite", "chatter"] {
            for max_new in [1, 2, 7, 8, 30, 301, 302, 1000] {
                let (prompt, m) = case(name);
                let want = plain_ref(m.as_ref(), &prompt, max_new);
                for s in SOURCES {
                    let src = DraftSource::parse(s).unwrap();
                    let (g, fake, _) = run(name, s, max_new);
                    assert_eq!(g.tokens, want, "{name} max_new {max_new} {s}");
                    // The cache holds the prompt then the emitted tokens: every one but the last, which is
                    // committed only when a pass ran after it.
                    let n = g.tokens.len();
                    assert!(fake.hist.len() >= prompt.len() + n.saturating_sub(1), "{name} {max_new} {s}");
                    let held = (fake.hist.len() - prompt.len()).min(n);
                    assert_eq!(fake.hist[prompt.len()..prompt.len() + held], g.tokens[..held], "{name} {max_new} {s}");
                    // The drafter read every committed position when the head is a source, none otherwise.
                    assert_eq!(fake.taps, if src.head { fake.hist.len() - prompt.len() } else { 0 }, "{name} {max_new} {s}");
                    assert_eq!(g.passes, g.pass_log.len());
                    assert_eq!(g.chosen.iter().sum::<usize>(), g.passes, "{name} {max_new} {s}");
                    assert_eq!(g.hist.iter().sum::<usize>(), fake.commits.len());
                    assert_eq!(g.pass_log.iter().map(|p| p.1).sum::<usize>(), g.accepted);
                    assert!(g.copy_accepted <= g.copy_drafted && g.accepted <= g.drafted);
                    if src.copy.is_none() {
                        assert_eq!((g.copy_passes, g.hist.len()), (0, AutoK::TUNED.kmax + 1));
                    } else {
                        assert_eq!(g.hist.len(), ROWS_MAX);
                    }
                }
            }
        }
    }

    #[test]
    fn a_rows_pass_commits_the_anchor_and_the_drafts_kept() {
        for s in SOURCES {
            for name in ["edit", "fresh", "rewrite", "chatter"] {
                let (g, fake, _) = run(name, s, 400);
                // Every pass of more than one row is a rows pass; each committed its anchor and the drafts kept.
                let rows: Vec<(usize, usize)> = g.pass_log.iter().filter(|p| p.0 > 1).map(|p| (p.0, p.1 + 1)).collect();
                assert_eq!(rows, fake.commits, "{name} {s}");
                assert!(fake.commits.iter().all(|&(r, k)| k <= r));
            }
        }
    }

    #[test]
    fn copy_follow_copies_a_file_in_full_passes() {
        let (g, _, _) = run("edit", "copy-follow", 1000);
        assert_eq!(g.tokens.len(), 300);
        // Most passes copy, and many verify and keep ROWS_MAX - 1 drafts.
        assert!(g.copy_passes * 2 > g.passes, "{} copied passes of {}", g.copy_passes, g.passes);
        assert!(g.hist[ROWS_MAX - 1] > 10, "{:?}", g.hist);
        assert!(g.passes * 3 < g.tokens.len(), "{} passes for {} tokens", g.passes, g.tokens.len());
        // Without follow the copy also lands, the rename breaks it at every 7.
        let (c, _, _) = run("edit", "copy", 1000);
        assert_eq!(c.tokens, g.tokens);
        assert!(c.copy_passes > 0);
        // copy+head drafts with the head where no copy is verified.
        let (h, _, _) = run("fresh", "copy+head", 300);
        assert!(h.drafted > h.copy_drafted && h.draft_s > 0.0);
        let (n, _, _) = run("fresh", "copy", 300);
        assert_eq!(n.draft_s, 0.0);
        assert_eq!(n.drafted, n.copy_drafted);
    }

    /// Runs `s` and the head alone on `name`: (gated, head).
    fn against_head(name: &str, s: &str, max_new: usize) -> ((GenOut, Fake), (GenOut, Fake)) {
        let (g, a, _) = run(name, s, max_new);
        let (h, b, _) = run(name, "head", max_new);
        ((g, a), (h, b))
    }

    #[test]
    fn a_closed_gate_is_the_head_alone() {
        // On text that never follows a source for 64 tokens the matcher proposes copies at most passes, and the
        // gated arm is the head's pass for pass: tokens, passes, timings, taps and commits.
        let (prompt, _) = case("chatter");
        let mut text = prompt.clone();
        let (g0, _, _) = run("chatter", "head", 400);
        text.extend_from_slice(&g0.tokens);
        let proposed = (prompt.len() + 1..text.len()).filter(|&l| copy::propose(&text[..l], 7, CopyConfig::default()).is_some()).count();
        assert!(proposed > 100, "{proposed} proposals");
        let longest = (prompt.len() + 1..text.len())
            .filter_map(|l| copy::propose(&text[..l], 7, CopyConfig::default()).map(|c| copy::run_before(&text[..l], c.from, 64)))
            .max()
            .unwrap();
        assert!(longest < CopyGate::DEFAULT.open_at, "a run of {longest}");
        for max_new in [1, 2, 64, 400] {
            let ((g, a), (h, b)) = against_head("chatter", "copy-gate+head", max_new);
            let tag = format!("max_new {max_new}");
            assert_eq!((g.gate_opens, g.copy_passes, g.copy_drafted), (0, 0, 0), "{tag}");
            assert_eq!(g.tokens, h.tokens, "{tag}");
            assert_eq!(g.pass_log, h.pass_log, "{tag}");
            assert_eq!((g.passes, g.drafted, g.accepted, g.draft_s, g.decode_s), (h.passes, h.drafted, h.accepted, h.draft_s, h.decode_s), "{tag}");
            assert_eq!(g.chosen[..=AutoK::TUNED.kmax], h.chosen[..], "{tag}");
            assert_eq!((a.hist, a.taps, a.commits), (b.hist, b.taps, b.commits), "{tag}");
        }
        // Ungated, the same text pays copied passes.
        let (u, _, _) = run("chatter", "copy-follow+head", 400);
        assert!(u.copy_passes > 0);
    }

    #[test]
    fn the_gate_opens_on_a_rewrite_and_copies_it() {
        let ((g, _), (h, _)) = against_head("rewrite", "copy-gate+head", 1000);
        assert_eq!(g.tokens, h.tokens);
        assert_eq!(g.tokens.len(), 580);
        // Opened once the file had been followed for 64 tokens, then the copy carries the file.
        assert!(g.gate_opens >= 1, "{} openings", g.gate_opens);
        assert!(g.copy_passes * 2 > g.passes, "{} copied passes of {}", g.copy_passes, g.passes);
        assert!(g.decode_s < h.decode_s * 0.9, "{} against the head's {}", g.decode_s, h.decode_s);
        // Before the gate opens, the passes are the head's: the preamble and the file's first 64 tokens at least.
        let same = g.pass_log.iter().zip(&h.pass_log).take_while(|(x, y)| x == y).count();
        let covered: usize = h.pass_log[..same].iter().map(|p| p.1 + 1).sum();
        assert!(covered >= 80 + CopyGate::DEFAULT.open_at - ROWS_MAX, "{covered} tokens alike");
    }

    #[test]
    fn copy_count_reads_the_cost_model() {
        let mut c = Costs::new();
        c.plain.add(1.0);
        // Priors 1.2, 1.5, 1.8 .. 3.3: at q = 1/2 no pass beats a plain step (2 rows: 1.5 tokens for 1.5 steps,
        // a tie, and the plain step wins it); at the prior's 3/4, 4 rows; at q = 0.95, 8 rows.
        assert_eq!(copy_count(&c, 0.5, 7), 0);
        assert_eq!(copy_count(&c, 0.75, 7), 3);
        assert_eq!(copy_count(&c, 0.95, 7), 7);
        assert_eq!(copy_count(&c, 0.95, 3), 3);
        assert_eq!(copy_count(&c, 0.95, 0), 0);
        // A copy that is never kept is a plain step.
        assert_eq!(copy_count(&c, 0.0, 7), 0);
        // Measured costs replace the priors: an 8-row pass at 10 steps is not worth it.
        c.add_rows(8, 10.0);
        assert!(copy_count(&c, 0.95, 7) < 7);
    }

    #[test]
    fn sources_parse_and_name() {
        for s in SOURCES {
            assert_eq!(DraftSource::parse(s).unwrap().name(), s);
        }
        assert_eq!(DraftSource::parse("head"), Some(DraftSource::HEAD));
        assert_eq!(DraftSource::parse("copy-follow").unwrap().copy, Some(CopyConfig { n_min: 2, n_max: 4, follow: true }));
        assert_eq!(DraftSource::parse("copy-gate+head").unwrap().gate, Some(CopyGate::DEFAULT));
        assert_eq!(DraftSource::parse("copy-gate").unwrap().copy, Some(CopyConfig { n_min: 2, n_max: 4, follow: true }));
        assert_eq!(DraftSource::parse("copy-follow+head").unwrap().gate, None);
        let other = DraftSource { gate: Some(CopyGate { open_at: 8, close_after: 1 }), ..DraftSource::parse("copy-gate").unwrap() };
        assert_eq!(other.name(), "gated");
        for bad in ["", "Head", "copy+follow", "head+copy", "copy-follow+", "gate", "copy-gate+", "gated"] {
            assert_eq!(DraftSource::parse(bad), None, "{bad}");
        }
        let (prompt, m) = case("fresh");
        let (mut fake, first) = Fake::new(m, &prompt);
        assert!(auto_loop(&mut fake, first, &prompt, 5, &[STOP], AutoK::TUNED, DraftSource { copy: None, head: false, gate: None }).is_err());
    }

    /// `greedy_auto` as it stood at cfbf509d (`spec_cuda.rs`), transcribed onto [`AutoTarget`] line for line: the
    /// head's decisions are this one's.
    fn auto_cfbf509d<T: AutoTarget>(t: &mut T, first: u32, max_new: usize, stop: &[u32], auto: AutoK) -> Result<GenOut> {
        let kmax = auto.kmax;
        let mut anchor = first;
        let mut out = GenOut { hist: vec![0; kmax + 1], chosen: vec![0; kmax + 1], ..Default::default() };
        let t1 = t.now();
        let mut costs = Costs::new();
        let (mut kept_sum, mut pred_sum) = (auto.prior, auto.prior);
        let (mut plain_left, mut misses) = (0usize, 0usize);
        'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
            out.tokens.push(anchor);
            if out.tokens.len() == max_new {
                break;
            }
            if plain_left > 0 || costs.plain.n == 0 {
                let tp = t.now();
                anchor = t.plain(anchor, true)?;
                costs.plain.add(t.now() - tp);
                out.pass_log.push((1, 0, t.now() - tp, 0.0));
                plain_left = plain_left.saturating_sub(1);
                out.passes += 1;
                out.chosen[0] += 1;
                continue;
            }
            let td = t.now();
            let c = kept_sum / pred_sum;
            t.head_begin(anchor)?;
            let mut drafts: Vec<(u32, f32)> = vec![];
            let (mut p_run, mut expect) = (1.0f64, 1.0f64);
            let (mut best_k, mut best_rate) = if auto.kmin == 0 { (0usize, 1.0 / costs.plain.v) } else { (0usize, f64::NEG_INFINITY) };
            let per_draft = if costs.draft.n > 0 { costs.draft.v } else { 0.0 };
            while drafts.len() < kmax {
                let (tok, p) = t.head_next()?;
                let q = (c * p as f64).min(1.0);
                p_run *= q;
                expect += p_run;
                drafts.push((tok, p));
                let i = drafts.len();
                let cost = costs.rows(i + 1) + if auto.count_draft { per_draft * i as f64 } else { 0.0 };
                let rate = expect / cost;
                if i >= auto.kmin && rate > best_rate {
                    (best_k, best_rate) = (i, rate);
                }
                if q < auto.stop_p as f64 && i >= auto.kmin {
                    break;
                }
            }
            if best_k == 0 && auto.kmin > 0 {
                best_k = drafts.len();
            }
            let draft_s = t.now() - td;
            out.draft_s += draft_s;
            costs.draft.add(draft_s / drafts.len().max(1) as f64);
            out.chosen[best_k] += 1;
            if best_k == 0 {
                let tp = t.now();
                anchor = t.plain(anchor, true)?;
                let s = t.now() - tp;
                costs.plain.add(s);
                out.pass_log.push((1, 0, s, draft_s));
                out.passes += 1;
                misses += 1;
                if misses >= 2 && auto.plain_run > 0 {
                    (plain_left, misses) = (auto.plain_run, 0);
                }
                continue;
            }
            let tr = t.now();
            let mut rows = Vec::with_capacity(best_k + 1);
            rows.push(anchor);
            rows.extend(drafts[..best_k].iter().map(|d| d.0));
            let r1 = rows[1..].to_vec();
            let (picks, a) = t.rows(&rows, true, &|p: &[u32]| r1.iter().zip(p).take_while(|(d, p)| d == p).count())?;
            out.passes += 1;
            out.drafted += best_k;
            out.accepted += a;
            out.hist[a] += 1;
            for (j, d) in drafts[..best_k].iter().enumerate().take(a + 1) {
                pred_sum += d.1 as f64;
                kept_sum += (j < a) as u32 as f64;
            }
            costs.add_rows(best_k + 1, t.now() - tr);
            out.pass_log.push((best_k + 1, a, t.now() - tr, draft_s));
            let rate = (a + 1) as f64 / (draft_s + (t.now() - tr));
            if rate < 1.0 / costs.plain.v {
                misses += 1;
                if misses >= 2 && auto.plain_run > 0 {
                    (plain_left, misses) = (auto.plain_run, 0);
                }
            } else {
                misses = 0;
            }
            for &d in &rows[1..=a] {
                if stop.contains(&d) || out.tokens.len() == max_new {
                    break 'gen;
                }
                out.tokens.push(d);
            }
            anchor = picks[a];
        }
        out.decode_s = t.now() - t1;
        Ok(out)
    }

    #[test]
    fn the_head_source_decides_as_before_copies() {
        let rules = [AutoK::TUNED, AutoK::WIDE_ROWS_JOB, AutoK { kmin: 2, count_draft: true, ..AutoK::TUNED }];
        for name in ["edit", "fresh"] {
            for auto in rules {
                for max_new in [1, 5, 64, 400] {
                    let (prompt, m) = case(name);
                    let (mut a, first) = Fake::new(m, &prompt);
                    let new = auto_loop(&mut a, first, &prompt, max_new, &[STOP], auto, DraftSource::HEAD).unwrap();
                    let (_, m) = case(name);
                    let (mut b, first) = Fake::new(m, &prompt);
                    let old = auto_cfbf509d(&mut b, first, max_new, &[STOP], auto).unwrap();
                    let tag = format!("{name} {auto:?} {max_new}");
                    assert_eq!(new.tokens, old.tokens, "{tag}");
                    assert_eq!(new.pass_log, old.pass_log, "{tag}");
                    assert_eq!((&new.chosen, &new.hist), (&old.chosen, &old.hist), "{tag}");
                    assert_eq!((new.passes, new.drafted, new.accepted), (old.passes, old.drafted, old.accepted), "{tag}");
                    assert_eq!((new.draft_s, new.decode_s), (old.draft_s, old.decode_s), "{tag}");
                    assert_eq!((a.hist, a.taps, a.commits), (b.hist, b.taps, b.commits), "{tag}");
                }
            }
        }
    }
}
