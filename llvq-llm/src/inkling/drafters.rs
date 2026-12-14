//! The block drafters Inkling's draft sources draw from, behind one trait: the head (`mtp.safetensors`,
//! [`super::draft::Drafter`]) and DFlash2 ([`super::dflash2::DFlash2`]).
//!
//! The decode engine ([`crate::decode`]) sees one draft source a backend (`spec::MetalHead`, `spec_cuda::CudaHead`);
//! each holds a `&mut dyn InkDrafter` and hands it what it reads of the target ([`InkFns`]). So the engine, the two
//! sources and the server's loop name no drafter: the drafter is chosen where it is loaded (`inkrun --drafter`, the
//! server's local file) and everything after goes through this trait.

use candle_core::{Result, Tensor};

use super::draft::{DraftHead, Drafter, DrafterMark, RowsFn};
use crate::decode::Draft;
use crate::repl::Sampler;

/// What a drafter reads of the target, built by the draft source of a backend.
pub struct InkFns<'a> {
    /// The target's normed embedding of a token, `[1, H]`.
    pub embed: &'a dyn Fn(u32) -> Result<Tensor>,
    /// The served head as the head drafter calls it: softcapped logits, and on CUDA the projection its `fused` pick
    /// reads.
    pub head: DraftHead<'a>,
    /// The served head before its softcap, `[rows, vocab]` f32 over the unpadded vocabulary.
    pub uncapped: RowsFn<'a>,
}

/// A block drafter of Inkling: a context of the target's taps (`[n, 4, H]` f32 a commit), marks and rollbacks of that
/// context, and chains of drafts after an anchor, each draft with the drafter's probability of it.
pub trait InkDrafter {
    /// `head` or `dflash2`.
    fn kind(&self) -> &'static str;
    /// Commit the taps of the next positions.
    fn append(&mut self, taps: &Tensor) -> Result<()>;
    /// Positions committed.
    fn held(&self) -> usize;
    /// The context as it stands.
    fn mark(&self) -> DrafterMark;
    /// Back to a mark of this context: the next commit writes at its position. Refused when the context can no longer
    /// draft as it did at the mark (a mark past the context; for DFlash2, positions its ring has overwritten).
    fn rollback(&mut self, m: &DrafterMark) -> Result<()>;
    /// Forget the sequence.
    fn reset(&mut self) -> Result<()>;
    /// Drafts one chain can make.
    fn max_drafts(&self) -> usize;
    /// Bytes of the weights on the device.
    fn weight_bytes(&self) -> usize;
    /// Bytes of the context cache.
    fn cache_bytes(&self) -> usize;
    /// Start a chain after `anchor`, the token the target chose for position [`Self::held`].
    fn start_chain(&mut self, f: &InkFns, anchor: u32) -> Result<()>;
    /// The chain's next draft and the drafter's probability of it.
    fn next_draft(&mut self, f: &InkFns) -> Result<(u32, f32)>;
    /// Sampled decoding: the chain's next draft drawn from the drafter's own distribution at the sampler's
    /// temperature, with that distribution ([`crate::decode::Draft`]); the token drawn is the next slot's
    /// predecessor. The head: its softcapped softmax over the vocabulary. DFlash2: its selector's softmax over its
    /// candidates.
    fn next_sampled(&mut self, f: &InkFns, s: &mut Sampler) -> Result<Draft>;
    /// Up to `k` drafts after `anchor`, stopped before the first whose probability `go` refuses. By default
    /// [`Self::start_chain`] then [`Self::next_draft`].
    fn chain_until(&mut self, f: &InkFns, anchor: u32, k: usize, go: &mut dyn FnMut(f32) -> bool) -> Result<Vec<(u32, f32)>> {
        let mut out = vec![];
        if k == 0 {
            return Ok(out);
        }
        self.start_chain(f, anchor)?;
        while out.len() < k {
            let (d, p) = self.next_draft(f)?;
            if !go(p) {
                break;
            }
            out.push((d, p));
        }
        Ok(out)
    }
    /// The `k` drafts of a fixed-k pass after `anchor`.
    fn block(&mut self, f: &InkFns, anchor: u32, k: usize) -> Result<Vec<u32>>;
    /// Where [`Self::next_sampled`] computes its `q` and its draw ([`crate::decode::card::CardMode`]): only the head
    /// has a card form (lever `Levers::sampled_head_q`); DFlash2's `q` covers 16 candidates and stays on the host.
    fn set_card_q(&mut self, _mode: crate::decode::card::CardMode) {}
}

/// The head drafter through the trait: every call the inherent method the sources called before the trait existed,
/// so its drafts and probabilities are unchanged bit for bit.
impl InkDrafter for Drafter {
    fn kind(&self) -> &'static str {
        "head"
    }

    fn append(&mut self, taps: &Tensor) -> Result<()> {
        Drafter::append(self, taps)
    }

    fn held(&self) -> usize {
        Drafter::held(self)
    }

    fn mark(&self) -> DrafterMark {
        Drafter::mark(self)
    }

    fn rollback(&mut self, m: &DrafterMark) -> Result<()> {
        Drafter::rollback(self, m)
    }

    fn reset(&mut self) -> Result<()> {
        Drafter::reset(self)
    }

    fn max_drafts(&self) -> usize {
        Drafter::max_drafts(self)
    }

    fn weight_bytes(&self) -> usize {
        Drafter::weight_bytes(self)
    }

    fn cache_bytes(&self) -> usize {
        Drafter::cache_bytes(self)
    }

    fn start_chain(&mut self, f: &InkFns, anchor: u32) -> Result<()> {
        self.chain = Some(Drafter::begin(self, anchor, f.embed)?);
        Ok(())
    }

    fn next_draft(&mut self, f: &InkFns) -> Result<(u32, f32)> {
        let mut run = self.chain.take().ok_or_else(|| candle_core::Error::msg("greedy_auto: a draft before a chain"))?;
        let r = run.next_head(self, &f.head);
        self.chain = Some(run);
        r
    }

    fn next_sampled(&mut self, f: &InkFns, s: &mut Sampler) -> Result<Draft> {
        let mut run = self.chain.take().ok_or_else(|| candle_core::Error::msg("sampled draft: a draft before a chain"))?;
        let r = run.next_sampled(self, &f.head, s);
        self.chain = Some(run);
        r
    }

    /// [`Drafter::draft_until`]: the `old` path's chain, the one the Mac's bucket rule measured.
    fn chain_until(&mut self, f: &InkFns, anchor: u32, k: usize, go: &mut dyn FnMut(f32) -> bool) -> Result<Vec<(u32, f32)>> {
        Drafter::draft_until(self, anchor, k, go, f.embed, f.head.capped)
    }

    fn block(&mut self, f: &InkFns, anchor: u32, k: usize) -> Result<Vec<u32>> {
        Drafter::draft(self, anchor, k, f.embed, f.head.capped)
    }

    fn set_card_q(&mut self, mode: crate::decode::card::CardMode) {
        self.card_q = mode;
    }
}
