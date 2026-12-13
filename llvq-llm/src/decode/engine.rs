//! The one decode loop: every policy ([`super::Policy`]) in both modes, greedy and sampled, runs [`drive`].
//!
//! The loop owns what every pass shares: emit the anchor and hand it to the sink, stop at `max_new`, a stop token or
//! a refusing sink, run the pass a [`Rule`] plans (a one-row step, or a rows pass of drafts), count it, emit the run
//! of drafts the pass accepted up to a stop token or `max_new`, and move the anchor. The target commits and rolls
//! back inside [`super::Target::rows`] and [`super::Target::rows_logits`]; the drafter is handed exactly the committed
//! taps ([`super::DraftSource::observe`]).
//!
//! What differs between the modes is a [`Mode`]: how a draft is produced (an argmax chain, or a draw with its `q`),
//! how a row is judged (equality with the target's pick, or the acceptance test and the residual draw), and when the
//! rule may look at a head chain. The greedy mode ([`Greedy`]) prices a whole chain after it is drafted
//! ([`super::auto::HeadPricer::after_draft`]); the sampled mode ([`super::sample::Sampled`]) prices each draft
//! before its draw is used, and the pricer reads nothing of it but a [`PreDraw`]: a drawn token's fate cannot reach
//! the decision of the pass that drew it.
//!
//! What differs between the policies is a [`Rule`]: the plain loop and the fixed-k loop ([`super::fixed`]), the two
//! auto rules ([`super::auto`]). The bucket rule is greedy only: it implements [`Rule`] for [`Greedy`] alone.

use candle_core::Result;

use super::auto::{gate_of, GenOut, HeadPricer};
use super::{Committed, DraftSource, Emit, Target};

/// What the sampled mode lets a rule read of a draft while it decides the pass's count: the largest probability of
/// the draft's distribution, known before the draw ([`super::sample::Draft::conf`]). Built only from a draft's stated
/// confidence, never from its token, so a rule handed `PreDraw` values cannot condition on a drawn token's
/// probability under `q` or `p`, nor on whether it will be accepted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreDraw(f32);

impl PreDraw {
    /// The confidence a source stated for a draft before drawing it.
    pub(crate) fn of(d: &super::sample::Draft) -> Self {
        PreDraw(d.conf)
    }

    pub fn get(self) -> f32 {
        self.0
    }
}

/// What a rows pass returned to the loop: the drafts accepted, the token after them, and the note of each of those
/// `a + 1` tokens (the greedy pick's margin, or the sampled token's `ln p`).
pub(crate) struct Verified<N> {
    pub a: usize,
    pub next: u32,
    pub notes: Vec<N>,
}

/// The pass a rule asks for.
pub(crate) enum Pass<D> {
    /// One served one-row step of the anchor.
    Step,
    /// A rows pass of the anchor and these drafts.
    Rows(Vec<D>),
}

/// A pass and how to run it.
pub(crate) struct Plan<D> {
    pub pass: Pass<D>,
    /// Whether the target computes the taps of the committed positions.
    pub taps: bool,
    /// Whether the source is told of the committed positions ([`DraftSource::observe`]): the fixed-k loop tells it of
    /// every pass, the auto rules only when the head reads taps.
    pub observe: bool,
    /// Whether [`DraftSource::result`] is called after a rows pass (the fixed-k loop's sources read it).
    pub result: bool,
    /// Seconds drafting for this pass, added to [`GenOut::draft_s`] and logged beside it.
    pub ds: f64,
}

impl<D> Plan<D> {
    /// A one-row step, `taps` read and observed alike.
    pub(crate) fn step(taps: bool, ds: f64) -> Self {
        Plan { pass: Pass::Step, taps, observe: taps, result: false, ds }
    }

    /// A rows pass of `drafts`, `taps` read and observed alike.
    pub(crate) fn rows(drafts: Vec<D>, taps: bool, ds: f64) -> Self {
        Plan { pass: Pass::Rows(drafts), taps, observe: taps, result: false, ds }
    }
}

/// How a mode produces drafts and judges rows. Implemented by [`Greedy`] and [`super::sample::Sampled`].
pub(crate) trait Mode<T: Target> {
    /// A draft: its token (greedy), or its token and the distribution it was drawn from (sampled).
    type D;
    /// What travels with an emitted token: the margin of the greedy pick, or the sampled token's `ln p`.
    type Note: Copy;

    fn token(d: &Self::D) -> u32;
    /// A draft copied from the context: a token chosen without a draw.
    fn point(x: u32) -> Self::D;
    /// The note of the first token, which the caller picked or drew.
    fn first_note(&self, t: &T) -> Self::Note;
    /// Emit `x` with its note.
    fn emit(out: &mut GenOut, x: u32, n: Self::Note);
    /// One served one-row step of `id`: the token after it and its note.
    fn step<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, id: u32, taps: bool, observe: bool) -> Result<(u32, Self::Note)>;
    /// One rows pass of `anchor` and `drafts`, judged by the mode; it commits what plain decoding would have fed
    /// ([`super::auto::rows_to_commit`]), `room` tokens still to emit.
    #[allow(clippy::too_many_arguments)]
    fn rows<S: DraftSource<T>>(
        &mut self,
        t: &mut T,
        src: &mut S,
        anchor: u32,
        drafts: &[Self::D],
        taps: bool,
        observe: bool,
        stop: &[u32],
        room: usize,
    ) -> Result<Verified<Self::Note>>;
    /// The drafts of a fixed-k pass ([`DraftSource::block`] or [`DraftSource::block_sampled`]).
    fn block<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, text: &[u32], anchor: u32, k: usize, room: usize) -> Result<Vec<Self::D>>;
    /// The head's chain of a calibrated pass, after [`DraftSource::begin`]: up to `kmax` drafts, the count the
    /// pricer allows. Returns the drafts verified, their confidences (what the calibration learns from), and the
    /// drafter calls made (what the drafting cost is divided by).
    fn head_chain<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, kmax: usize, pricer: &mut HeadPricer) -> Result<(Vec<Self::D>, Vec<f32>, usize)>;
}

/// What a policy decides pass by pass. The loop calls [`Self::plan`] once a pass, then [`Self::after_step`] or
/// [`Self::after_rows`] with the pass's seconds.
pub(crate) trait Rule<T: Target, M: Mode<T>> {
    /// The record before the first pass (the widths of its histograms).
    fn out(&self) -> GenOut;
    /// The next pass after `anchor`, `text` the prompt and every token emitted (`anchor` last), `room` tokens still to
    /// emit (at least 1).
    #[allow(clippy::too_many_arguments)]
    fn plan<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, mode: &mut M, text: &[u32], anchor: u32, room: usize, out: &mut GenOut) -> Result<Plan<M::D>>;
    /// The step planned ran in `sec` seconds.
    fn after_step(&mut self, _sec: f64, _out: &mut GenOut) {}
    /// The rows pass planned verified `n` drafts, accepted `a`, in `sec` seconds.
    fn after_rows(&mut self, _n: usize, _a: usize, _sec: f64, _out: &mut GenOut) {}
    /// After the last pass.
    fn finish(&self, _out: &mut GenOut) {}
}

/// Decode from `first` (emitted first, not fed yet; the target's pick or draw after `prompt`, which the cache
/// holds) under `rule`, the passes run in `mode`, each pass's tokens handed to `em` before the next pass. Stops at
/// `max_new` tokens, before a stop token (never emitted, never committed), or when the sink refuses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive<T: Target, S: DraftSource<T>, M: Mode<T>, R: Rule<T, M>>(
    t: &mut T,
    src: &mut S,
    mode: &mut M,
    rule: &mut R,
    first: u32,
    prompt: &[u32],
    max_new: usize,
    em: &mut Emit,
) -> Result<GenOut> {
    let stop = t.stop_tokens().to_vec();
    let mut out = rule.out();
    // The text so far, for the copy sources: the prompt and every emitted token.
    let mut text = prompt.to_vec();
    let (mut anchor, mut note) = (first, mode.first_note(t));
    // The phases and counts of this generation only.
    super::phases::take();
    super::phases::take_rows();
    let timed = super::phases::enabled();
    let t1 = t.now();
    'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
        M::emit(&mut out, anchor, note);
        text.push(anchor);
        if !em.flush(&out.tokens) || out.tokens.len() == max_new {
            break;
        }
        let room = max_new - out.tokens.len();
        let plan = rule.plan(t, src, mode, &text, anchor, room, &mut out)?;
        out.draft_s += plan.ds;
        match plan.pass {
            Pass::Step => {
                let tp = t.now();
                (anchor, note) = mode.step(t, src, anchor, plan.taps, plan.observe)?;
                let sec = t.now() - tp;
                out.passes += 1;
                out.pass_log.push((1, 0, sec, plan.ds));
                if timed {
                    out.phases.push(super::phases::take());
                }
                rule.after_step(sec, &mut out);
            }
            Pass::Rows(drafts) => {
                let n = drafts.len();
                let tr = t.now();
                let v = mode.rows(t, src, anchor, &drafts, plan.taps, plan.observe, &stop, room)?;
                if plan.result {
                    let toks: Vec<u32> = drafts.iter().map(M::token).collect();
                    src.result(t, &toks, v.a)?;
                }
                let sec = t.now() - tr;
                out.passes += 1;
                out.drafted += n;
                out.accepted += v.a;
                out.hist[v.a] += 1;
                out.pass_log.push((n + 1, v.a, sec, plan.ds));
                if timed {
                    out.phases.push(super::phases::take());
                }
                rule.after_rows(n, v.a, sec, &mut out);
                for (d, &nt) in drafts[..v.a].iter().zip(&v.notes) {
                    let x = M::token(d);
                    if stop.contains(&x) || out.tokens.len() == max_new {
                        break 'gen;
                    }
                    M::emit(&mut out, x, nt);
                    text.push(x);
                }
                (anchor, note) = (v.next, v.notes[v.a]);
            }
        }
    }
    out.decode_s = t.now() - t1;
    out.row_counts = super::phases::take_rows();
    rule.finish(&mut out);
    em.flush(&out.tokens);
    out.cancelled = em.cancelled();
    out.stopped = !out.cancelled && out.tokens.len() < max_new;
    Ok(out)
}

/// Greedy decoding: a draft is a token, a row is judged by equality with the target's pick (the token gate), and a
/// head chain is priced once drafted. The emitted tokens are the target's greedy picks whatever is drafted.
pub(crate) struct Greedy;

impl<T: Target> Mode<T> for Greedy {
    type D = u32;
    type Note = Option<f32>;

    fn token(d: &u32) -> u32 {
        *d
    }

    fn point(x: u32) -> u32 {
        x
    }

    fn first_note(&self, t: &T) -> Option<f32> {
        t.margin(0)
    }

    fn emit(out: &mut GenOut, x: u32, n: Option<f32>) {
        out.tokens.push(x);
        out.margins.extend(n);
    }

    fn step<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, id: u32, taps: bool, observe: bool) -> Result<(u32, Option<f32>)> {
        let (p, x) = t.step(id, taps)?;
        if observe {
            src.observe(t, x, Committed::Step)?;
        }
        Ok((p, t.margin(0)))
    }

    fn rows<S: DraftSource<T>>(
        &mut self,
        t: &mut T,
        src: &mut S,
        anchor: u32,
        drafts: &[u32],
        taps: bool,
        observe: bool,
        stop: &[u32],
        room: usize,
    ) -> Result<Verified<Option<f32>>> {
        let mut rows = Vec::with_capacity(drafts.len() + 1);
        rows.push(anchor);
        rows.extend_from_slice(drafts);
        let gate = gate_of(drafts, stop, room);
        let (picks, a, x) = t.rows(&rows, taps, &gate)?;
        if observe {
            src.observe(t, x, Committed::Rows)?;
        }
        Ok(Verified { a, next: picks[a], notes: (0..=a).map(|i| t.margin(i)).collect() })
    }

    fn block<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, text: &[u32], anchor: u32, k: usize, room: usize) -> Result<Vec<u32>> {
        src.block(t, text, anchor, k, room)
    }

    fn head_chain<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, kmax: usize, pricer: &mut HeadPricer) -> Result<(Vec<u32>, Vec<f32>, usize)> {
        let (mut chain, mut confs) = (vec![], vec![]);
        while chain.len() < kmax {
            let (x, p) = src.next(t)?;
            chain.push(x);
            confs.push(p);
            if pricer.after_draft(p) {
                break;
            }
        }
        let calls = chain.len();
        let k = pricer.best_after_chain();
        chain.truncate(k);
        confs.truncate(k);
        Ok((chain, confs, calls))
    }
}
