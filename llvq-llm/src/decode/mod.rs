//! The decode engine every model shares: what it asks of a model ([`Target`]), where drafts come from
//! ([`DraftSource`]), how many a pass verifies ([`Policy`]), and the token gate that keeps the emitted tokens the
//! target's own greedy picks whatever is drafted.
//!
//! - [`generate`] reads a prompt and decodes after it; [`decode_from`] decodes after a prompt the cache already holds.
//! - [`engine`]: the one decode loop, which every policy drives in both modes (greedy here, sampled in [`sample`]).
//! - [`fixed`]: the plain rule and the fixed-k rule. [`auto`]: the rules that choose the drafts of a pass.
//! - [`copy`]: drafts copied from the context (prompt lookup), with the gate that lets them through. Host only, so
//!   every target gets them.
//! - [`lm`]: a [`Target`] over any [`crate::lm::CausalLm`], one row at a time.
//! - [`pick`]: the host argmax.
//! - [`sample`]: speculative sampling, the engine's mode for a temperature above zero: drafts drawn from the source's
//!   distribution, accepted with probability `min(1, p/q)`, the target's distribution `p` the plain sampler's.
//!
//! Implementations: Inkling on CUDA (`inkling::spec_cuda`, rows step of 8 rows, bit for bit) and on Metal
//! ([`crate::inkling::spec`], exact rows of 8), the Qwen family on 4E's chain verify ([`crate::speculative`], 4 rows,
//! bit for bit) and on any eager backend ([`lm::LmTarget`], 1 row: the engine is plain decoding there). Draft sources:
//! Inkling's block drafter (both backends), the copy matcher ([`copy::CopySource`] in the fixed-k loop, inline in the
//! auto loop, any target), and the Qwen drafter model of `specrun` ([`crate::speculative`]).

pub mod auto;
pub mod card;
pub mod copy;
pub mod engine;
pub mod fixed;
pub mod lm;
pub mod phases;
pub mod pick;
pub mod sample;

use candle_core::Result;

pub use auto::{AutoK, AutoRule, Calibrated, GenOut, Sources};
pub use pick::{first_max, host_picks, host_picks_margins};
pub use sample::{decode_sampled, generate_sampled, Draft, DraftQ};

/// The rows of a sampled rows pass as the judge reads them ([`Target::rows_logits`]): row `i`'s logits on the host,
/// f32, one a vocabulary entry, each row read when asked; and, on a target that computes them, the card's statistics
/// of the rows ([`card::RowStats`]), from which the acceptance test of a draft is decided without reading its row.
/// Every closure `FnMut(usize) -> Result<Vec<f32>>` is a source with no statistics.
pub trait RowSource {
    /// Row `i`'s logits.
    fn row(&mut self, i: usize) -> Result<Vec<f32>>;
    /// How the judge reads `p` at a drafted token: on the host by default ([`card::CardMode::Host`]).
    fn row_p(&self) -> card::CardMode {
        card::CardMode::Host
    }
    /// The statistics of rows `0..xs.len()`, `xs[i]` the token drafted after row `i`, at temperature `temp`: one
    /// launch for every row. Called only when [`Self::row_p`] is not `Host`.
    fn stats(&mut self, _xs: &[u32], _temp: f32) -> Result<Vec<card::RowStats>> {
        candle_core::bail!("this target computes no statistics of its rows")
    }
    /// Where the judge's tests and draw run (lever `--sampled-draw`): on the host by default, reading rows
    /// ([`card::CardMode::Host`]); `Card` and `Check` on the card's integer `p` ([`card::PStat`], [`card::CardDraw`]).
    fn draws(&self) -> card::CardMode {
        card::CardMode::Host
    }
    /// `p`'s statistics of rows `0..xs.len()` on the card, `xs[i]` the token drafted after row `i`
    /// ([`card::DRAW_NONE`]: none), at `temp`, one launch; with `export`, every row's integer weights too (the check
    /// arm's replay). Called only when [`Self::draws`] is not `Host`.
    fn pstats(&mut self, _xs: &[u32], _temp: f32, _export: bool) -> Result<card::PStats> {
        candle_core::bail!("this target draws nothing on the card")
    }
    /// One draw on the card from row `i`: `max(0, p_i - q)` normalised, or `p_i` under [`card::DrawQ::None`], `sp` the
    /// row's total from [`Self::pstats`], `u53` the stream value's top 53 bits. Called only when [`Self::draws`] is not
    /// `Host`.
    fn card_draw(&mut self, _i: usize, _q: card::DrawQ, _sp: u64, _temp: f32, _u53: u64) -> Result<card::CardDraw> {
        candle_core::bail!("this target draws nothing on the card")
    }
}

impl<F: FnMut(usize) -> Result<Vec<f32>>> RowSource for F {
    fn row(&mut self, i: usize) -> Result<Vec<f32>> {
        self(i)
    }
}

/// The rows of a sampled rows pass, as the judge reads them.
pub type RowLogits<'a> = &'a mut dyn RowSource;

/// The gate of a sampled rows pass ([`Target::rows_logits`]): reads the rows it needs and returns `(a, c)`, `a` drafts
/// kept and the first `c` rows committed, as the token gate of [`Target::rows`] does.
pub type Judge<'a> = &'a mut dyn FnMut(RowLogits) -> Result<(usize, usize)>;

/// What a rows pass owes the one-row step. Stated by the target and printed by the benches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exactness {
    /// Every row of a rows pass is the one-row step bit for bit, so the engine emits plain decoding's tokens.
    BitIdentical,
    /// The rows are the verifier's own arithmetic, not the step's (Inkling's Metal prompt path): a near tie can flip a
    /// token, so the emitted tokens are measured against plain decoding, not owed.
    Approximate,
}

/// Which positions a [`DraftSource::observe`] call reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Committed {
    /// A piece of the prompt.
    Prompt,
    /// A one-row step.
    Step,
    /// The rows a rows pass committed.
    Rows,
}

/// A model the engine decodes: one sequence on one cache, greedy.
///
/// The engine is generic over the target and the source, never `dyn`: the per-token loop is monomorphised, and the
/// associated `Taps` type (Inkling's hidden states) could not cross a trait object. The token gate handed to
/// [`Self::rows`] is a `&dyn Fn`, called once a pass beside a device pass of milliseconds.
pub trait Target {
    /// What a draft source reads of the committed positions (hidden-state taps); `()` when the target has none.
    type Taps;
    /// What [`Self::mark`] keeps.
    type Mark;

    /// Read `prompt` after the cache. Returns the target's pick after its last row and, with `taps`, the taps of
    /// every position (in the pieces the target read them).
    fn feed(&mut self, prompt: &[u32], taps: bool) -> Result<(u32, Vec<Self::Taps>)>;
    /// One served one-row step of `id`: the target's pick, and with `taps` the step's taps.
    fn step(&mut self, id: u32, taps: bool) -> Result<(u32, Option<Self::Taps>)>;
    /// Most rows one [`Self::rows`] call takes; 1 means no rows pass, and the engine decodes plainly.
    fn max_rows(&self) -> usize;
    /// What a rows pass owes the one-row step.
    fn exactness(&self) -> Exactness;
    /// Prior cost of a rows pass of `t` rows over a one-row step, `t = 0..=max_rows` (index 0 unused), before the
    /// auto rule has timed one: the target's journal's estimate. By default one step plus half a step a further row,
    /// the slope `inkverify steady` read on the Mac's exact rows (2.49 steps at 4 rows, 4.35 at 8).
    fn rows_prior(&self) -> Vec<f64> {
        linear_prior(self.max_rows(), 0.5)
    }
    /// The fixed prices the sampled auto rule reads ([`auto::CostTable`]): by default [`Self::rows_prior`] as it is,
    /// no drafting cost. Never a measured quantity: a seed must give the same tokens on every run.
    fn sampled_costs(&self) -> auto::CostTable {
        auto::CostTable::of_prior(&self.rows_prior())
    }
    /// One rows pass of `rows` (the anchor, then the drafts): every row's pick read, `gate(picks) = (a, c)`: `a`
    /// drafts kept, the first `c` rows committed (1 to `a + 1`, [`auto::rows_to_commit`]), the rest forgotten.
    /// Returns the picks, the drafts kept and, with `taps`, the taps of the committed rows.
    fn rows(&mut self, rows: &[u32], taps: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize, Option<Self::Taps>)>;
    /// The margin of the pick on row `row` of the last pass (row 0 of a step or of the prompt), when the target
    /// reads margins.
    fn margin(&self, _row: usize) -> Option<f32> {
        None
    }
    /// Whether the target hands the logits of its rows ([`Self::step_logits`], [`Self::rows_logits`]): what sampled
    /// decoding ([`sample`]) reads. False by default, and such a target decodes greedily only.
    fn hands_logits(&self) -> bool {
        false
    }
    /// [`Self::step`] that returns the row's logits on the host (f32, one a vocabulary entry) instead of its pick.
    fn step_logits(&mut self, _id: u32, _taps: bool) -> Result<(Vec<f32>, Option<Self::Taps>)> {
        candle_core::bail!("this target hands no logits: it decodes greedily only")
    }
    /// [`Self::rows`] whose gate reads the rows' logits instead of their picks: `judge` is called once, reads the rows
    /// it needs, and returns `(a, c)`. Returns the drafts kept and, with `taps`, the taps of the committed rows.
    fn rows_logits(&mut self, _rows: &[u32], _taps: bool, _judge: Judge) -> Result<(usize, Option<Self::Taps>)> {
        candle_core::bail!("this target hands no logits: it decodes greedily only")
    }
    /// The cache's state now.
    fn mark(&self) -> Self::Mark;
    /// Back to a mark taken on this cache.
    fn rollback(&mut self, m: &Self::Mark) -> Result<()>;
    /// Back to the cache the target was built on.
    fn reset(&mut self) -> Result<()>;
    /// Tokens that end a generation (not emitted).
    fn stop_tokens(&self) -> &[u32];
    /// Seconds on a clock that only moves forward.
    fn now(&self) -> f64;
}

/// `t = 0..=max_rows`: `1 + slope (t - 1)`, index 0 set to 1.
pub fn linear_prior(max_rows: usize, slope: f64) -> Vec<f64> {
    (0..=max_rows).map(|t| if t == 0 { 1.0 } else { 1.0 + slope * (t - 1) as f64 }).collect()
}

/// Where drafts come from, for a target `T`: generic over it, so a head drafter reads that target's taps and head.
pub trait DraftSource<T: Target> {
    /// Whether this source reads taps (the copy source does not: the target then computes none).
    fn needs_taps(&self) -> bool;
    /// Forget every position, before a generation.
    fn reset(&mut self) -> Result<()>;
    /// The target committed positions; `taps` theirs when [`Self::needs_taps`]. Called for every pass, taps or not.
    fn observe(&mut self, _t: &mut T, _taps: Option<T::Taps>, _at: Committed) -> Result<()> {
        Ok(())
    }
    /// Before a chain of [`AutoRule::Buckets`], outside the drafting time it charges.
    fn prepare(&mut self, _t: &mut T) -> Result<()> {
        Ok(())
    }
    /// Start a chain after `anchor`.
    fn begin(&mut self, _t: &mut T, _anchor: u32) -> Result<()> {
        candle_core::bail!("this draft source makes blocks, not chains")
    }
    /// The chain's next draft and the source's probability of it.
    fn next(&mut self, _t: &mut T) -> Result<(u32, f32)> {
        candle_core::bail!("this draft source makes blocks, not chains")
    }
    /// A chain of up to `k` drafts after `anchor`, stopped before the first draft whose probability `go` refuses:
    /// what [`AutoRule::Buckets`] asks for. By default [`Self::begin`] then [`Self::next`].
    fn chain(&mut self, t: &mut T, anchor: u32, k: usize, go: &mut dyn FnMut(f32) -> bool) -> Result<Vec<(u32, f32)>> {
        let mut out = vec![];
        if k == 0 {
            return Ok(out);
        }
        self.begin(t, anchor)?;
        while out.len() < k {
            let (d, p) = self.next(t)?;
            if !go(p) {
                break;
            }
            out.push((d, p));
        }
        Ok(out)
    }
    /// The drafts of a fixed-k pass after `anchor` (`text` the prompt and every emitted token, `anchor` last):
    /// `k` asked, `room` tokens still to emit (at least 1). The source decides whether it drafts past `room - 1`.
    fn block(&mut self, t: &mut T, text: &[u32], anchor: u32, k: usize, room: usize) -> Result<Vec<u32>>;
    /// Sampled decoding: the chain's next draft drawn from the source's distribution at the sampler's temperature,
    /// with randomness from its stream, and that distribution ([`sample::Draft`]). By default the draft of
    /// [`Self::next`] as a point mass, its probability the confidence: a source that does not sample proposes a token
    /// that is a function of the text, accepted with probability `p(x)`, which keeps the method exact.
    fn next_sampled(&mut self, t: &mut T, _s: &mut crate::repl::Sampler) -> Result<Draft> {
        let (x, p) = self.next(t)?;
        Ok(Draft::point(x, p))
    }
    /// Sampled decoding: the drafts of a fixed-k pass ([`Self::block`]'s arguments), drawn from the source's
    /// distribution. By default [`Self::block`]'s drafts as point masses.
    fn block_sampled(
        &mut self,
        t: &mut T,
        text: &[u32],
        anchor: u32,
        k: usize,
        room: usize,
        _s: &mut crate::repl::Sampler,
    ) -> Result<Vec<Draft>> {
        Ok(self.block(t, text, anchor, k, room)?.into_iter().map(|x| Draft::point(x, f32::NAN)).collect())
    }
    /// A pass verified `drafts` of this source and kept `kept`, after the target committed.
    fn result(&mut self, _t: &mut T, _drafts: &[u32], _kept: usize) -> Result<()> {
        Ok(())
    }
}

/// No draft source: the type of the source of [`Policy::Plain`] and of an auto pass with copies alone.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoDraft;

impl<T: Target> DraftSource<T> for NoDraft {
    fn needs_taps(&self) -> bool {
        false
    }
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn block(&mut self, _t: &mut T, _text: &[u32], _anchor: u32, _k: usize, _room: usize) -> Result<Vec<u32>> {
        Ok(vec![])
    }
}

/// How many drafts a pass verifies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Policy {
    /// One served step a token.
    Plain,
    /// `k` drafts a pass from the source's [`DraftSource::block`].
    Fixed(usize),
    /// Chosen pass by pass, from the head's chains and the context's copies ([`auto`]).
    Auto(AutoK, Sources),
}

/// Check a gate's answer against the rows it judged: `a` drafts kept of `rows - 1`, `c` rows committed.
pub fn check_gate(a: usize, c: usize, rows: usize) -> Result<()> {
    if a + 1 > rows || c == 0 || c > a + 1 {
        candle_core::bail!("decode: the gate kept {a} drafts of {}, commit {c}", rows - 1);
    }
    Ok(())
}

/// Read `prompt` into the target, then decode after it under `policy`, `src` the draft source (reset first). The
/// emitted tokens are the target's greedy picks whatever the policy and the source, up to `max_new` or a stop token
/// (not kept).
pub fn generate<T: Target, S: DraftSource<T>>(t: &mut T, src: &mut S, prompt: &[u32], max_new: usize, policy: Policy) -> Result<GenOut> {
    let reads = match policy {
        Policy::Plain => false,
        Policy::Fixed(_) => src.needs_taps(),
        Policy::Auto(_, s) => s.head && src.needs_taps(),
    };
    if !matches!(policy, Policy::Plain) {
        src.reset()?;
    }
    let t0 = t.now();
    let (first, taps) = t.feed(prompt, reads)?;
    if reads {
        for x in taps {
            src.observe(t, Some(x), Committed::Prompt)?;
        }
    }
    let first_s = t.now() - t0;
    let mut out = decode_from(t, src, first, prompt, max_new, policy)?;
    out.first_s = first_s;
    Ok(out)
}

/// Decode after a prompt the cache already holds: `first` the target's pick after it (emitted first, not fed yet),
/// `prompt` its tokens (the copy source reads them). The source is not reset.
///
/// A target of one row ([`Target::max_rows`] 1) has no rows pass to verify drafts with: every policy is plain decoding
/// there.
pub fn decode_from<T: Target, S: DraftSource<T>>(t: &mut T, src: &mut S, first: u32, prompt: &[u32], max_new: usize, policy: Policy) -> Result<GenOut> {
    decode_stream(t, src, first, prompt, max_new, policy, &mut |_| true)
}

/// [`decode_from`] that hands the emitted tokens to `sink` as the passes emit them: the first token, then each
/// pass's kept drafts and the target's pick after them, in order, before the next pass runs. When `sink` returns
/// `false` the generation stops there ([`GenOut::cancelled`]): the cache then holds what the passes so far committed,
/// which may run past the tokens the caller took, so a caller that stops a generation rolls the cache back. The
/// decisions of every policy do not read the sink, so a sink that always returns `true` changes nothing.
pub fn decode_stream<T: Target, S: DraftSource<T>>(
    t: &mut T,
    src: &mut S,
    first: u32,
    prompt: &[u32],
    max_new: usize,
    policy: Policy,
    sink: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<GenOut> {
    let mut em = Emit::new(sink);
    let g = &mut engine::Greedy;
    match policy {
        _ if t.max_rows() < 2 => engine::drive(t, src, g, &mut fixed::PlainRule, first, prompt, max_new, &mut em),
        Policy::Plain => engine::drive(t, src, g, &mut fixed::PlainRule, first, prompt, max_new, &mut em),
        Policy::Fixed(k) => engine::drive(t, src, g, &mut fixed::FixedRule::new(t, k)?, first, prompt, max_new, &mut em),
        Policy::Auto(a, s) => auto::run(t, src, first, prompt, max_new, a, s, &mut em),
    }
}

/// The tokens a generation has handed to its sink so far ([`decode_stream`]).
pub(crate) struct Emit<'a> {
    sink: &'a mut dyn FnMut(&[u32]) -> bool,
    sent: usize,
    cancelled: bool,
}

impl<'a> Emit<'a> {
    pub(crate) fn new(sink: &'a mut dyn FnMut(&[u32]) -> bool) -> Self {
        Emit { sink, sent: 0, cancelled: false }
    }

    /// Hand the tokens of `emitted` not handed yet to the sink. `false` once the sink refused.
    pub(crate) fn flush(&mut self, emitted: &[u32]) -> bool {
        if !self.cancelled && emitted.len() > self.sent {
            self.cancelled = !(self.sink)(&emitted[self.sent..]);
            self.sent = emitted.len();
        }
        !self.cancelled
    }

    /// Whether the sink stopped the generation.
    pub(crate) fn cancelled(&self) -> bool {
        self.cancelled
    }
}
