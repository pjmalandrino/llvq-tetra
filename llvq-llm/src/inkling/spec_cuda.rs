//! Inkling on CUDA as a target of the decode engine ([`crate::decode`]): [`CudaTarget`] (the served one-row step and
//! the rows step of stage fT, [`Inkling::forward_rows`]) and [`CudaHead`] (a block drafter, the head or DFlash2,
//! through [`super::drafters::InkDrafter`]).
//!
//! Every loop reads the prompt the same way (pieces of [`Inkling::prefill_piece`], visits recorded so the drafter's
//! taps can be read) and picks every greedy token as the first maximum of the logits, on the host or, under the
//! served form's device pick, on the card (the same tokens; the trace and lever arms of `inkrun` pick on the host).
//! The sampled loop draws from rows read to the host instead ([`crate::decode::sample`]). A rows pass feeds
//! `[anchor, d1..dK]`, keeps the drafts the target's own picks agree with, then the target's pick after them, and
//! commits the rows plain decoding would have fed ([`Inkling::commit_rows`]). Each row of a rows step carries the
//! one-row step's bits by construction of its kernels, so the emitted tokens are meant to be the plain loop's; the
//! gate measures it.

use std::time::Instant;

use candle_core::{DType, Result, Tensor};

use super::draft::{Chain, DraftHead, Drafter, RowsFn};
use super::drafters::{InkDrafter, InkFns};
use super::{prefill_pieces, Inkling, InklingCache, InklingMark};
use crate::decode::pick::host_row;
use crate::decode::{self, check_gate, Committed, Draft, DraftSource, Exactness, NoDraft, Policy, Target};
use crate::repl::Sampler;

/// The visits whose outputs are the drafter's first three taps: the visits before
/// [`super::DRAFT_TAP_INPUTS`] (the inputs of visits 5, 23 and 41, `mtp_config.target_layer_ids`); the fourth is the
/// final normed state.
pub const TAP_VISITS: [usize; 3] = [
    super::DRAFT_TAP_INPUTS[0] - 1,
    super::DRAFT_TAP_INPUTS[1] - 1,
    super::DRAFT_TAP_INPUTS[2] - 1,
];

/// The host argmax both backends pick with, defined beside the auto loop on every build.
pub use crate::decode::pick::{first_max, host_picks};

/// What [`Inkling::lever_check`] found, per drafter (index 0 the reference).
#[derive(Debug, Clone, Default)]
pub struct LeverCheck {
    /// The plain tokens.
    pub tokens: Vec<u32>,
    /// Positions where every drafter drafted a chain.
    pub positions: usize,
    /// Positions whose chain differs from the reference's, tokens or probability bits.
    pub differ: Vec<usize>,
    /// The first such position, with the reference's chain and this drafter's: (token, probability bits).
    pub first: Vec<Option<(usize, Chain, Chain)>>,
    /// Seconds drafting, the stream drained after each chain (under `census`, with the profile's drains).
    pub draft_s: Vec<f64>,
    /// Under `census`: (section or kernel, calls, seconds) charged to each drafter's draftings and commits.
    pub census: Vec<Vec<(&'static str, u64, f64)>>,
}

/// What one generation did, the decode engine's record.
pub use crate::decode::GenOut;

/// The knobs of `--spec-k auto` ([`Inkling::greedy_auto`]) and where its drafts come from.
pub use crate::decode::{AutoK, Sources};

/// Inkling on CUDA as a decode target: the served one-row step, the rows step and its commit. Built on a cache that
/// holds what the caller fed; [`Target::reset`] comes back to it.
pub struct CudaTarget<'a> {
    model: &'a Inkling,
    cache: &'a mut InklingCache,
    stop: Vec<u32>,
    start: InklingMark,
    t0: Instant,
}

impl<'a> CudaTarget<'a> {
    pub fn new(model: &'a Inkling, cache: &'a mut InklingCache, stop: &[u32]) -> Self {
        let start = cache.mark();
        CudaTarget { model, cache, stop: stop.to_vec(), start, t0: Instant::now() }
    }
}

/// The taps of `f`'s rows, the drafter's four inputs a row, `[rows, 4, H]` f32.
fn rows_taps(taps: &[Tensor], normed: &Tensor) -> Result<Tensor> {
    let mut t: Vec<Tensor> = taps.to_vec();
    t.push(normed.clone());
    Tensor::stack(&t, 1)?.to_dtype(DType::F32)
}

impl Target for CudaTarget<'_> {
    type Taps = Tensor;
    type Mark = InklingMark;

    fn feed(&mut self, prompt: &[u32], taps: bool) -> Result<(u32, Vec<Tensor>)> {
        let (logits, t) = self.model.read_prompt(self.cache, prompt)?;
        Ok((self.model.picks(&logits)?[0], if taps { t } else { vec![] }))
    }

    fn step(&mut self, id: u32, taps: bool) -> Result<(u32, Option<Tensor>)> {
        if taps {
            let (o, taps) = self.model.forward_tapped(&[id], self.cache, false, false, &TAP_VISITS)?;
            let next = self.model.picks(&o.logits)?[0];
            Ok((next, Some(Tensor::stack(&taps, 1)?.to_dtype(DType::F32)?)))
        } else {
            let l = self.model.forward(&[id], self.cache, false, false)?.logits;
            Ok((self.model.picks(&l)?[0], None))
        }
    }

    /// The rows bound of the model's pass levers: 8, or 16 under `--rows-max 16` (`PassLevers::rows_max`), which a
    /// sampled answer sets back to 8 (`ServedSpec::sampled`).
    fn max_rows(&self) -> usize {
        self.model.levers().pass.rows_max.rows()
    }

    /// CUDA's prior to 8 rows ([`crate::decode::auto::ROWS_PRIOR`]), carried to 16 rows by an estimate the greedy
    /// loop corrects online ([`crate::decode::auto::ROWS_PRIOR_16`]).
    fn rows_prior(&self) -> Vec<f64> {
        match self.model.levers().pass.rows_max {
            super::RowsMax::R8 => crate::decode::auto::ROWS_PRIOR.to_vec(),
            super::RowsMax::R16 => crate::decode::auto::ROWS_PRIOR_16.to_vec(),
        }
    }

    fn sampled_costs(&self) -> crate::decode::auto::CostTable {
        crate::decode::auto::CostTable::inkling()
    }

    fn exactness(&self) -> Exactness {
        Exactness::BitIdentical
    }

    fn rows(&mut self, rows: &[u32], taps: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize, Option<Tensor>)> {
        let visits: &[usize] = if taps { &TAP_VISITS } else { &[] };
        let f = self.model.forward_rows(rows, self.cache, visits)?;
        let picks = self.model.picks(&f.logits)?;
        let (a, c) = gate(&picks);
        check_gate(a, c, rows.len())?;
        let kept = if taps { Some(rows_taps(&f.taps, &f.normed)?.narrow(0, 0, c)?) } else { None };
        self.model.commit_rows(f, c)?;
        Ok((picks, a, kept))
    }

    fn hands_logits(&self) -> bool {
        true
    }

    /// The step of [`Target::step`], its row read to the host as the server's plain sampler reads it.
    fn step_logits(&mut self, id: u32, taps: bool) -> Result<(Vec<f32>, Option<Tensor>)> {
        if taps {
            let (o, taps) = self.model.forward_tapped(&[id], self.cache, false, false, &TAP_VISITS)?;
            Ok((host_row(&o.logits, 0)?, Some(Tensor::stack(&taps, 1)?.to_dtype(DType::F32)?)))
        } else {
            let l = self.model.forward(&[id], self.cache, false, false)?.logits;
            Ok((host_row(&l, 0)?, None))
        }
    }

    /// The rows step of [`Target::rows`], each row read to the host only when the judge asks for it, and under
    /// [`super::Levers::sampled_row_p`] the drafted rows' statistics computed on the card ([`CardRows`]).
    fn rows_logits(&mut self, rows: &[u32], taps: bool, judge: decode::Judge) -> Result<(usize, Option<Tensor>)> {
        let visits: &[usize] = if taps { &TAP_VISITS } else { &[] };
        let f = self.model.forward_rows(rows, self.cache, visits)?;
        let (a, c) = {
            let lv = self.model.levers();
            let mut src = CardRows { logits: &f.logits, mode: lv.sampled_row_p, draw: lv.sampled_draw };
            judge(&mut src)?
        };
        check_gate(a, c, rows.len())?;
        let kept = if taps { Some(rows_taps(&f.taps, &f.normed)?.narrow(0, 0, c)?) } else { None };
        self.model.commit_rows(f, c)?;
        Ok((a, kept))
    }

    fn mark(&self) -> InklingMark {
        self.cache.mark()
    }

    fn rollback(&mut self, m: &InklingMark) -> Result<()> {
        self.cache.rollback(m)
    }

    fn reset(&mut self) -> Result<()> {
        self.cache.rollback(&self.start)
    }

    fn stop_tokens(&self) -> &[u32] {
        &self.stop
    }

    fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
}

/// The rows of a sampled rows pass on CUDA: each row read to the host when asked, and under `mode` (lever
/// [`super::Levers::sampled_row_p`]) the drafted rows' statistics in one launch of `hq_rowstats`
/// ([`super::headq_cuda::card_row_stats`]).
struct CardRows<'a> {
    logits: &'a Tensor,
    mode: decode::card::CardMode,
    /// Lever [`super::Levers::sampled_draw`]: the tests and the draw of a pass on the card's integer `p`, no row read.
    draw: decode::card::CardMode,
}

impl decode::RowSource for CardRows<'_> {
    fn row(&mut self, i: usize) -> Result<Vec<f32>> {
        host_row(self.logits, i)
    }

    fn row_p(&self) -> decode::card::CardMode {
        self.mode
    }

    fn stats(&mut self, xs: &[u32], temp: f32) -> Result<Vec<decode::card::RowStats>> {
        super::headq_cuda::card_row_stats(self.logits, xs, temp)
    }

    fn draws(&self) -> decode::card::CardMode {
        self.draw
    }

    fn pstats(&mut self, xs: &[u32], temp: f32, export: bool) -> Result<decode::card::PStats> {
        super::headq_cuda::card_pstats(self.logits, xs, temp, export)
    }

    fn card_draw(&mut self, i: usize, q: decode::card::DrawQ, sp: u64, temp: f32, u53: u64) -> Result<decode::card::CardDraw> {
        super::headq_cuda::card_sample_draw(self.logits, i, q, sp, temp, u53)
    }
}

/// A block drafter as a draft source of [`CudaTarget`], whatever [`InkDrafter`] it holds (the head or DFlash2): its
/// taps appended as the target commits, its chains drawn through the target's embedding and head.
pub struct CudaHead<'d> {
    drafter: &'d mut dyn InkDrafter,
}

impl<'d> CudaHead<'d> {
    pub fn new(drafter: &'d mut dyn InkDrafter) -> Self {
        CudaHead { drafter }
    }
}

/// What a drafter reads of the model on CUDA: its normed embedding, its head (with the projection the head's `fused`
/// pick reads), and its head before the softcap.
fn with_fns<R>(model: &Inkling, f: impl FnOnce(&InkFns) -> R) -> R {
    let embed = |x: u32| model.embed_normed(&[x]);
    let head = |h: &Tensor| model.head(h);
    let uncapped = |h: &Tensor| model.head_logits_uncapped(h);
    let raw = model.head_raw();
    let dh = DraftHead { capped: &head, raw: raw.as_ref().map(|(f, v, c)| (f as RowsFn, *v, *c)) };
    f(&InkFns { embed: &embed, head: dh, uncapped: &uncapped })
}

impl DraftSource<CudaTarget<'_>> for CudaHead<'_> {
    fn needs_taps(&self) -> bool {
        true
    }

    fn reset(&mut self) -> Result<()> {
        self.drafter.reset()
    }

    fn observe(&mut self, _t: &mut CudaTarget<'_>, taps: Option<Tensor>, _at: Committed) -> Result<()> {
        match taps {
            Some(x) => self.drafter.append(&x),
            None => Ok(()),
        }
    }

    fn begin(&mut self, t: &mut CudaTarget<'_>, anchor: u32) -> Result<()> {
        let d = &mut *self.drafter;
        decode::phases::timed(decode::phases::Phase::DraftForward, || with_fns(t.model, |f| d.start_chain(f, anchor)))
    }

    fn next(&mut self, t: &mut CudaTarget<'_>) -> Result<(u32, f32)> {
        let d = &mut *self.drafter;
        with_fns(t.model, |f| d.next_draft(f))
    }

    /// `k` drafts by [`InkDrafter::block`] whatever the room left, as every fixed-k arm of `inkrun` measured.
    fn block(&mut self, t: &mut CudaTarget<'_>, _text: &[u32], anchor: u32, k: usize, _room: usize) -> Result<Vec<u32>> {
        let d = &mut *self.drafter;
        with_fns(t.model, |f| d.block(f, anchor, k))
    }

    fn next_sampled(&mut self, t: &mut CudaTarget<'_>, s: &mut Sampler) -> Result<Draft> {
        let d = &mut *self.drafter;
        with_fns(t.model, |f| d.next_sampled(f, s))
    }

    /// `k` drafts drawn by [`InkDrafter::next_sampled`] after one chain start, whatever the room left.
    fn block_sampled(&mut self, t: &mut CudaTarget<'_>, _text: &[u32], anchor: u32, k: usize, _room: usize, s: &mut Sampler) -> Result<Vec<Draft>> {
        if k == 0 {
            return Ok(vec![]);
        }
        let d = &mut *self.drafter;
        with_fns(t.model, |f| {
            d.start_chain(f, anchor)?;
            (0..k).map(|_| d.next_sampled(f, s)).collect()
        })
    }
}

impl Inkling {
    /// Read `prompt` in the model's pieces with the visits recorded: the last row's logits and the drafter's taps of
    /// every position, `[n, 4, H]` f32 a piece.
    fn read_prompt(&self, cache: &mut InklingCache, prompt: &[u32]) -> Result<(Tensor, Vec<Tensor>)> {
        let mut logits = None;
        let mut taps = vec![];
        for (start, n) in prefill_pieces(prompt.len(), self.prefill_piece) {
            let out = self.forward(&prompt[start..start + n], cache, true, false)?;
            let mut t: Vec<Tensor> = TAP_VISITS.iter().map(|&v| out.visits[v].hidden.clone()).collect();
            t.push(out.final_normed.clone().ok_or_else(|| candle_core::Error::msg("no final state from a recorded forward"))?);
            taps.push(Tensor::stack(&t, 1)?.to_dtype(DType::F32)?);
            logits = Some(out.logits);
        }
        Ok((logits.ok_or_else(|| candle_core::Error::msg("an empty prompt"))?, taps))
    }

    /// Read `ids` after what `cache` holds as [`Self::forward_pieces`] reads them, the same pieces on the unrecorded
    /// path, and commit every position's taps to `drafter`: the served read of a prompt, bit for bit
    /// ([`Self::forward_tapped`]), that also feeds the drafter. The logits of the last position, `[1, vocab]`.
    pub fn feed_tapped(&self, cache: &mut InklingCache, drafter: &mut dyn InkDrafter, ids: &[u32]) -> Result<Tensor> {
        let mut logits = None;
        for (start, n) in prefill_pieces(ids.len(), self.prefill_piece) {
            let (o, taps) = self.forward_tapped(&ids[start..start + n], cache, false, false, &TAP_VISITS)?;
            drafter.append(&Tensor::stack(&taps, 1)?.to_dtype(DType::F32)?)?;
            logits = Some(o.logits);
        }
        logits.ok_or_else(|| candle_core::Error::msg("feed_tapped: no id"))
    }

    /// The draft sources of the server's speculative path: the copy gate, then the block drafter.
    pub fn served_spec_sources() -> Sources {
        Sources::parse("copy-gate+head").expect("a source the parser names")
    }

    /// Compile the units of a rows pass under this model's [`super::ServedSpec`] ([`Self::served_spec`]) before any
    /// request is timed: one pass of two rows on a throwaway cache, its picks taken as the loop takes them (the pick
    /// unit compiled under `device_pick`), dropped (its rows undone). Set the form first.
    pub fn warm_rows(&self) -> Result<()> {
        let mut cache = self.new_cache();
        self.forward(&[1, 2], &mut cache, false, false)?;
        let r = self.with_served_spec(|| {
            let f = self.forward_rows(&[3, 4], &mut cache, &TAP_VISITS)?;
            self.picks(&f.logits).map(drop)
        });
        r?;
        self.dev.synchronize()
    }

    /// Run `f` under this model's [`super::ServedSpec`] (its rows kernels and its pick), then put the levers back.
    fn with_served_spec<R>(&self, f: impl FnOnce() -> Result<R>) -> Result<R> {
        self.with_spec(self.served_spec(), f)
    }

    /// Run `f` under the form `spec` (its rows kernels, its pick and its pass levers), then put the levers back.
    fn with_spec<R>(&self, spec: super::ServedSpec, f: impl FnOnce() -> Result<R>) -> Result<R> {
        let before = self.levers();
        let lv = spec.levers(before);
        self.set_rows_levers(lv.rows);
        self.set_device_pick(lv.device_pick);
        self.set_pass_levers(lv.pass);
        let r = f();
        self.set_rows_levers(before.rows);
        self.set_device_pick(before.device_pick);
        self.set_pass_levers(before.pass);
        r
    }

    /// Greedy decoding after a prompt `cache` holds (read by [`Self::feed_tapped`], so `drafter` holds its taps):
    /// the decode engine's auto loop under the form's rule ([`super::SpecRule`]) with [`Self::served_spec_sources`], on the rows kernels
    /// of this model's [`super::ServedSpec`] ([`Self::served_spec`]) and its pick (on the card under
    /// `device_pick`, the same tokens), handing each pass's tokens to `sink` ([`decode::decode_stream`]). `first` the
    /// pick after the prompt, `text` the tokens the copy source reads (the prompt, every turn of it). The tokens are
    /// the plain loop's. A drafter that holds nothing (cut at a rollback it could not follow) drafts nothing: copies
    /// alone then. The cache afterwards holds what the passes committed.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_served_spec(
        &self,
        cache: &mut InklingCache,
        drafter: &mut dyn InkDrafter,
        first: u32,
        text: &[u32],
        max_new: usize,
        stop: &[u32],
        sink: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<GenOut> {
        let mut src = Self::served_spec_sources();
        if drafter.held() == 0 {
            src = Sources { head: false, ..src };
        }
        // Greedy by construction: every pick of the loop is a first maximum, so the device pick may serve it. A
        // sampled decoding is not this function and never runs under the served form's pick.
        let auto = self.served_spec().rule.auto();
        self.with_served_spec(|| {
            decode::decode_stream(
                &mut CudaTarget::new(self, cache, stop),
                &mut CudaHead::new(drafter),
                first,
                text,
                max_new,
                Policy::Auto(auto, src),
                sink,
            )
        })
    }

    /// Sampled decoding after a prompt `cache` holds, [`Self::decode_served_spec`]'s loop in the decode engine's sampled
    /// mode ([`decode::sample`]): the same sources, rows kernels and rule (its sampled form), the host's picks, drafts drawn from
    /// the drafter's distribution and accepted with probability `min(1, p/q)`. `first` is the token the request's
    /// sampler `s` drew after the prompt; every later draw reads `s`'s stream, and `p` is `s`'s distribution, so the
    /// tokens follow the plain loop's distribution (not its tokens). The cache afterwards holds what the passes
    /// committed, as in the greedy loop.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_served_spec_sampled(
        &self,
        cache: &mut InklingCache,
        drafter: &mut dyn InkDrafter,
        first: u32,
        text: &[u32],
        max_new: usize,
        stop: &[u32],
        s: &mut Sampler,
        sink: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<GenOut> {
        let mut src = Self::served_spec_sources();
        if drafter.held() == 0 {
            src = Sources { head: false, ..src };
        }
        // The served form for a sampled answer: its rows kernels and its rule, the device pick off by construction
        // ([`super::ServedSpec::sampled`]), since the sampler reads whole rows. The rule runs in its sampled form
        // (`decode::sample`), which decides each draft before its draw.
        let spec = self.served_spec().sampled();
        let auto = spec.rule.auto();
        // Speculative sampling's card levers ([`super::Levers::sampled_head_q`], `sampled_row_p`): the head's `q` is
        // the drafter's to compute, so it is told; the rows' `p` is read by [`CardRows`] from the levers.
        drafter.set_card_q(self.levers().sampled_head_q);
        let r = self.with_spec(spec, || {
            decode::decode_sampled(
                &mut CudaTarget::new(self, cache, stop),
                &mut CudaHead::new(&mut *drafter),
                first,
                text,
                max_new,
                Policy::Auto(auto, src),
                s,
                sink,
            )
        });
        drafter.set_card_q(decode::card::CardMode::Host);
        r
    }

    /// Plain greedy decoding: the prompt, then one served one-row step a token, up to `max_new` tokens or a token of
    /// `stop` (not kept). The decode engine's plain loop on [`CudaTarget`].
    pub fn greedy_plain(&self, cache: &mut InklingCache, prompt: &[u32], max_new: usize, stop: &[u32]) -> Result<GenOut> {
        decode::generate(&mut CudaTarget::new(self, cache, stop), &mut NoDraft, prompt, max_new, Policy::Plain)
    }

    /// Greedy decoding with `k` drafts a pass (1 to 7), verified by the rows step: the decode engine's fixed-k loop on
    /// [`CudaTarget`] and [`CudaHead`]. `drafter` is reset first.
    pub fn greedy_drafted(
        &self,
        cache: &mut InklingCache,
        drafter: &mut dyn InkDrafter,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        k: usize,
    ) -> Result<GenOut> {
        decode::generate(&mut CudaTarget::new(self, cache, stop), &mut CudaHead::new(drafter), prompt, max_new, Policy::Fixed(k))
    }

    /// One served one-row step of `id` that also hands its taps to the drafter: the plain loop's logits, bit for
    /// bit (the unrecorded path, [`Inkling::forward_tapped`]). Returns the pick.
    fn plain_tapped(&self, cache: &mut InklingCache, drafter: &mut Drafter, id: u32) -> Result<u32> {
        let (o, taps) = self.forward_tapped(&[id], cache, false, false, &TAP_VISITS)?;
        let next = host_picks(&o.logits)?[0];
        drafter.append(&Tensor::stack(&taps, 1)?.to_dtype(DType::F32)?)?;
        Ok(next)
    }

    /// Plain greedy decoding that drafts, at every position, a chain of `k` drafts with each of `drafters` (one per
    /// path of [`super::draft::DraftLever`], each with its own context, the first the reference), and compares every
    /// chain, tokens and probability bits, with the first drafter's. Each drafter commits the same taps through its
    /// own path, so the commits are compared too. With `census`, every drafting and every commit runs under the kernel
    /// profile (a [`crate::kernel_profile::scope`] around its calls) and its sections are charged to its drafter; the plain steps are not.
    #[allow(clippy::too_many_arguments)]
    pub fn lever_check(
        &self,
        cache: &mut InklingCache,
        drafters: &mut [Drafter],
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        k: usize,
        census: bool,
    ) -> Result<LeverCheck> {
        let n = drafters.len();
        for d in drafters.iter_mut() {
            d.reset()?;
        }
        let (logits, taps) = self.read_prompt(cache, prompt)?;
        for t in &taps {
            for d in drafters.iter_mut() {
                d.append(t)?;
            }
        }
        let mut next = host_picks(&logits)?[0];
        let embed = |t: u32| self.embed_normed(&[t]);
        let head = |h: &Tensor| self.head(h);
        let raw = self.head_raw();
        let dh = DraftHead { capped: &head, raw: raw.as_ref().map(|(f, v, c)| (f as RowsFn, *v, *c)) };
        let mut out = LeverCheck { differ: vec![0; n], first: vec![None; n], draft_s: vec![0.0; n], ..Default::default() };
        let mut times: Vec<std::collections::BTreeMap<&'static str, (u64, f64)>> = vec![Default::default(); n];
        let mut charge = |i: usize| {
            for (name, c, s) in super::take_kernel_times() {
                let e = times[i].entry(name).or_default();
                e.0 += c;
                e.1 += s;
            }
        };
        super::take_kernel_times();
        while out.tokens.len() < max_new && !stop.contains(&next) {
            out.tokens.push(next);
            if out.tokens.len() == max_new {
                break;
            }
            let mut chains: Vec<Chain> = Vec::with_capacity(n);
            for (i, d) in drafters.iter().enumerate() {
                let census_scope = crate::kernel_profile::scope(census);
                let td = Instant::now();
                let r = (|| {
                    let mut run = d.begin(next, &embed)?;
                    (0..k).map(|_| run.next_head(d, &dh).map(|(t, p)| (t, p.to_bits()))).collect::<Result<Vec<_>>>()
                })();
                d.device_sync()?;
                out.draft_s[i] += td.elapsed().as_secs_f64();
                drop(census_scope);
                charge(i);
                chains.push(r?);
            }
            out.positions += 1;
            for i in 1..n {
                if chains[i] != chains[0] {
                    out.differ[i] += 1;
                    if out.first[i].is_none() {
                        out.first[i] = Some((out.tokens.len() - 1, chains[0].clone(), chains[i].clone()));
                    }
                }
            }
            let (o, taps) = self.forward_tapped(&[next], cache, false, false, &TAP_VISITS)?;
            next = host_picks(&o.logits)?[0];
            let t = Tensor::stack(&taps, 1)?.to_dtype(DType::F32)?;
            for (i, d) in drafters.iter_mut().enumerate() {
                let r = {
                    let _census = crate::kernel_profile::scope(census);
                    d.append(&t)
                };
                charge(i);
                r?;
            }
        }
        out.census = times.into_iter().map(|m| m.into_iter().map(|(k, (c, s))| (k, c, s)).collect()).collect();
        Ok(out)
    }

    /// Plain greedy decoding that also records, at every position, the drafter's chain of `k` drafts from that
    /// position's token with their probabilities, and the seconds of the step and of the chain: the tokens are the
    /// plain loop's, and any rule that picks a number of drafts a pass can be replayed on the record (a rows pass of
    /// `i` drafts from position `t` keeps the drafts that equal the plain tokens `t + 1 ..`).
    pub fn greedy_trace(
        &self,
        cache: &mut InklingCache,
        drafter: &mut Drafter,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        k: usize,
    ) -> Result<GenOut> {
        drafter.reset()?;
        let t0 = Instant::now();
        let (logits, taps) = self.read_prompt(cache, prompt)?;
        for t in &taps {
            drafter.append(t)?;
        }
        let mut next = host_picks(&logits)?[0];
        let mut out = GenOut { first_s: t0.elapsed().as_secs_f64(), ..Default::default() };
        let t1 = Instant::now();
        let embed = |t: u32| self.embed_normed(&[t]);
        let head = |h: &Tensor| self.head(h);
        let raw = self.head_raw();
        let dh = DraftHead { capped: &head, raw: raw.as_ref().map(|(f, v, c)| (f as RowsFn, *v, *c)) };
        while out.tokens.len() < max_new && !stop.contains(&next) {
            out.tokens.push(next);
            if out.tokens.len() == max_new {
                break;
            }
            let td = Instant::now();
            let mut run = drafter.begin(next, &embed)?;
            let mut chain = Vec::with_capacity(k);
            for _ in 0..k {
                chain.push(run.next_head(drafter, &dh)?);
            }
            let ds = td.elapsed().as_secs_f64();
            out.draft_s += ds;
            out.trace.push(chain);
            let tp = Instant::now();
            next = self.plain_tapped(cache, drafter, next)?;
            out.passes += 1;
            out.pass_log.push((1, 0, tp.elapsed().as_secs_f64(), ds));
        }
        out.decode_s = t1.elapsed().as_secs_f64();
        Ok(out)
    }

    /// Greedy decoding with the number of drafts chosen pass by pass (`--spec-k auto`), verified by the rows step
    /// as [`Self::greedy_drafted`], so the tokens are the plain loop's whatever is chosen: the decode engine's auto
    /// loop on [`CudaTarget`] and [`CudaHead`], the head's rule alone with [`Sources::HEAD`], and with a copy source a
    /// copied pass first wherever the context offers one. `drafter` is reset first; without the head it reads nothing
    /// and the passes take no taps.
    #[allow(clippy::too_many_arguments)]
    pub fn greedy_auto(
        &self,
        cache: &mut InklingCache,
        drafter: &mut dyn InkDrafter,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        auto: AutoK,
        src: Sources,
    ) -> Result<GenOut> {
        decode::generate(&mut CudaTarget::new(self, cache, stop), &mut CudaHead::new(drafter), prompt, max_new, Policy::Auto(auto, src))
    }
}
