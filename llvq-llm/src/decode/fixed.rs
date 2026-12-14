//! The plain rule and the fixed-k rule, in either mode: one served step a token, or `k` drafts of one source a pass
//! through the target's rows pass. Every model's fixed-k decoding runs here: Inkling's block drafter on CUDA and on
//! Metal, Qwen's drafter model and its copy source on 4E's chain verify ([`crate::speculative`]).

use candle_core::Result;

use super::auto::GenOut;
use super::engine::{Mode, Pass, Plan, Rule};
use super::{DraftSource, Target};

/// Plain decoding: one served step a token, the source neither read nor told.
pub(crate) struct PlainRule;

impl<T: Target, M: Mode<T>> Rule<T, M> for PlainRule {
    fn out(&self) -> GenOut {
        GenOut::default()
    }

    fn plan<S: DraftSource<T>>(&mut self, _t: &mut T, _src: &mut S, _mode: &mut M, _text: &[u32], _anchor: u32, _room: usize, _out: &mut GenOut) -> Result<Plan<M::D>> {
        Ok(Plan::step(false, 0.0))
    }
}

/// Up to `k` drafts a pass from the source ([`DraftSource::block`], or [`DraftSource::block_sampled`] in the sampled
/// mode). A pass of no draft is a served step; a pass of drafts is a rows pass judged by the mode, which commits
/// what plain decoding would have fed ([`super::auto::rows_to_commit`]). The source is told of every pass and of each
/// rows pass's result.
pub(crate) struct FixedRule {
    k: usize,
}

impl FixedRule {
    /// Refused by name when the target's rows pass cannot verify `k` drafts.
    pub(crate) fn new<T: Target>(t: &T, k: usize) -> Result<Self> {
        if k == 0 || k + 1 > t.max_rows() {
            candle_core::bail!("decode: {k} drafts a pass, the target's rows pass takes 1 to {}", t.max_rows().saturating_sub(1));
        }
        Ok(FixedRule { k })
    }
}

impl<T: Target, M: Mode<T>> Rule<T, M> for FixedRule {
    fn out(&self) -> GenOut {
        GenOut { hist: vec![0; self.k + 1], ..Default::default() }
    }

    fn plan<S: DraftSource<T>>(&mut self, t: &mut T, src: &mut S, mode: &mut M, text: &[u32], anchor: u32, room: usize, _out: &mut GenOut) -> Result<Plan<M::D>> {
        let td = t.now();
        let drafts = mode.block(t, src, text, anchor, self.k, room)?;
        let ds = t.now() - td;
        if drafts.len() > self.k {
            candle_core::bail!("decode: a source asked for {} drafts made {}", self.k, drafts.len());
        }
        let taps = src.needs_taps();
        let pass = if drafts.is_empty() { Pass::Step } else { Pass::Rows(drafts) };
        Ok(Plan { result: matches!(pass, Pass::Rows(_)), pass, taps, observe: true, ds })
    }

    fn after_step(&mut self, _sec: f64, out: &mut GenOut) {
        out.hist[0] += 1;
    }
}
