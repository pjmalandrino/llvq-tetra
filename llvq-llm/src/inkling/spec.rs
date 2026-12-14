//! Inkling on Metal as a target of the decode engine ([`crate::decode`]): [`MetalTarget`] (the one-row step and a
//! rows pass in one of three forms, [`Verify`]) and [`MetalHead`] (a block drafter, the head or DFlash2, through
//! [`super::drafters::InkDrafter`]).
//!
//! Every loop reads the prompt the same way (pieces of [`Inkling::prefill_piece`]) and picks every greedy token as the
//! first maximum of the logits read to the host; the sampled loop draws from those rows ([`crate::decode::sample`]).
//! A rows pass feeds `[anchor, d1..dK]` in one call, keeps the drafts the
//! target's own picks agree with, then the target's pick after them, and keeps in the cache the rows plain decoding
//! would have fed. With [`Verify::Exact`] every row is the one-row step bit for bit; with [`Verify::Prompt`] the rows
//! run through the prompt path and a near tie can flip a token. Whether the emitted tokens equal the plain loop's is
//! measured (`inkspec ident`).

use std::time::Instant;

use candle_core::{Result, Tensor};

use super::draft::DraftHead;
use super::drafters::{InkDrafter, InkFns};
use super::{Inkling, InklingCache, InklingMark};
use crate::decode::auto::TapQueue;
use crate::decode::pick::host_row;
use crate::decode::{self, check_gate, Committed, Draft, DraftSource, Exactness, NoDraft, Policy, Target};
use crate::repl::Sampler;
pub use crate::decode::pick::{first_max, host_picks, host_picks_margins};
pub use crate::decode::{AutoK, AutoRule, GenOut, Sources};

/// How a drafted pass reads its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verify {
    /// The prompt path (several-row products): fast, but its logits differ in their low bits from the one-row
    /// step's, so a near tie can flip a token.
    Prompt,
    /// [`Inkling::forward_rows_exact`]: every row bit for bit the one-row step. With the several-row kernels the rows
    /// are left pending and the kept ones committed; without them refused rows are taken back by a rollback to the
    /// pass's start and a second call on the rows kept.
    Exact,
}

/// Read `prompt` in the model's pieces; the last row's logits, and the taps of every position when they are on.
fn read_prompt(model: &Inkling, cache: &mut InklingCache, prompt: &[u32]) -> Result<(Tensor, Vec<Tensor>)> {
    let mut logits = None;
    let mut taps = vec![];
    for (start, n) in super::prefill_pieces(prompt.len(), model.prefill_piece()) {
        let out = model.forward(&prompt[start..start + n], cache, false, false)?;
        if let Some(t) = out.taps {
            taps.push(t);
        }
        logits = Some(out.logits);
    }
    Ok((logits.ok_or_else(|| candle_core::Error::msg("an empty prompt"))?, taps))
}

/// Inkling on Metal as a decode target. Built on a cache that holds what the caller fed; [`Target::reset`] comes back
/// to it.
pub struct MetalTarget<'a> {
    model: &'a Inkling,
    cache: &'a mut InklingCache,
    stop: Vec<u32>,
    start: InklingMark,
    verify: Verify,
    /// The several-row kernels leave the rows pending ([`Verify::Exact`] only): committed after the pick.
    stacked: bool,
    /// The margins of the last pass's picks, row by row.
    margins: Vec<f32>,
    /// Calls that read again the rows kept after a refusal ([`Verify::Exact`] without the several-row kernels).
    replays: usize,
    /// With phases on (a measurement mode): seconds in the verify call and its read back, the ring commit, the
    /// drafter's append, the device drained at each boundary.
    phases: Option<([f64; 3], Instant)>,
    t0: Instant,
}

impl<'a> MetalTarget<'a> {
    /// A target whose rows pass is `verify`; `phases` times its parts ([`GenOut::parts`]).
    pub fn new(model: &'a Inkling, cache: &'a mut InklingCache, stop: &[u32], verify: Verify, phases: bool) -> Self {
        #[cfg(ink_glue)]
        let stacked = verify == Verify::Exact && super::layers::rows_kernels() && cfg!(all(target_os = "macos", feature = "metal"));
        #[cfg(not(ink_glue))]
        let stacked = false;
        let start = cache.mark();
        MetalTarget {
            model,
            cache,
            stop: stop.to_vec(),
            start,
            verify,
            stacked,
            margins: vec![],
            replays: 0,
            phases: phases.then(|| ([0.0; 3], Instant::now())),
            t0: Instant::now(),
        }
    }

    /// With phases on: drain the device and add the seconds since the last boundary to part `i`.
    fn part(&mut self, i: usize) -> Result<()> {
        if let Some((parts, t)) = self.phases.as_mut() {
            self.model.device().synchronize()?;
            parts[i] += t.elapsed().as_secs_f64();
            *t = Instant::now();
        }
        Ok(())
    }

    /// With phases on: drain the device and restart the clock of the parts.
    fn part_start(&mut self) -> Result<()> {
        if let Some((_, t)) = self.phases.as_mut() {
            self.model.device().synchronize()?;
            *t = Instant::now();
        }
        Ok(())
    }

    /// The rows pass's call: its outputs, with the rows left pending when stacked.
    fn rows_call(&mut self, rows: &[u32]) -> Result<super::ForwardOut> {
        match self.verify {
            Verify::Prompt => {
                super::layers::set_keep_rows(rows.len() > 1);
                let f = self.model.forward(rows, self.cache, false, true);
                super::layers::set_keep_rows(false);
                f
            }
            #[cfg(ink_glue)]
            Verify::Exact => {
                super::set_defer_rows(self.stacked);
                let f = self.model.forward_rows_exact(rows, self.cache);
                if f.is_err() {
                    super::set_defer_rows(false);
                }
                f
            }
            #[cfg(not(ink_glue))]
            Verify::Exact => candle_core::bail!("exact rows need the fused glue"),
        }
    }

    /// Keep the first `c` rows of a pass of `rows` in the cache, `start` the cache before the pass when the rows were
    /// not left pending.
    fn keep(&mut self, rows: &[u32], c: usize, start: Option<InklingMark>) -> Result<()> {
        match (self.verify, self.stacked, start) {
            #[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
            (Verify::Exact, true, _) => {
                // The stacked call left its rows pending: keep the first `c`.
                super::set_defer_rows(false);
                self.cache.commit_rows(c)?;
                self.part(1)?;
            }
            #[cfg(not(all(ink_glue, target_os = "macos", feature = "metal")))]
            (Verify::Exact, true, _) => candle_core::bail!("deferred rows need the Metal several-row kernels"),
            (Verify::Exact, false, Some(m)) if c < rows.len() => {
                // Back to the pass's start, then the rows kept once more: the same bits as in the pass.
                self.cache.rollback(&m)?;
                self.model.set_taps(false);
                #[cfg(ink_glue)]
                let r = self.model.forward_rows_exact(&rows[..c], self.cache).map(|_| ());
                #[cfg(not(ink_glue))]
                let r: Result<()> = Err(candle_core::Error::msg("exact rows need the fused glue"));
                self.model.set_taps(true);
                r?;
                self.replays += 1;
            }
            (Verify::Exact, false, _) => {}
            (Verify::Prompt, _, _) => self.cache.cut_last(rows.len() - c)?,
        }
        Ok(())
    }
}

impl Target for MetalTarget<'_> {
    type Taps = Tensor;
    type Mark = InklingMark;

    fn feed(&mut self, prompt: &[u32], taps: bool) -> Result<(u32, Vec<Tensor>)> {
        let (logits, t) = read_prompt(self.model, self.cache, prompt)?;
        let (p, m) = host_picks_margins(&logits)?[0];
        self.margins = vec![m];
        Ok((p, if taps { t } else { vec![] }))
    }

    fn step(&mut self, id: u32, taps: bool) -> Result<(u32, Option<Tensor>)> {
        let f = self.model.forward(&[id], self.cache, false, false)?;
        let taps = if taps { Some(f.taps.ok_or_else(|| candle_core::Error::msg("no taps from the one-row step"))?) } else { None };
        let (t, m) = host_picks_margins(&f.logits)?[0];
        self.margins = vec![m];
        Ok((t, taps))
    }

    fn max_rows(&self) -> usize {
        super::ROWS_MAX
    }

    fn exactness(&self) -> Exactness {
        match self.verify {
            Verify::Exact => Exactness::BitIdentical,
            Verify::Prompt => Exactness::Approximate,
        }
    }

    fn rows(&mut self, rows: &[u32], taps: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize, Option<Tensor>)> {
        let start = if self.verify == Verify::Exact && !self.stacked { Some(self.cache.mark()) } else { None };
        self.part_start()?;
        let f = self.rows_call(rows)?;
        let pm = host_picks_margins(&f.logits)?;
        self.part(0)?;
        let picks: Vec<u32> = pm.iter().map(|p| p.0).collect();
        let (a, c) = gate(&picks);
        check_gate(a, c, rows.len())?;
        self.keep(rows, c, start)?;
        let kept = match (taps, f.taps) {
            (true, Some(t)) => Some(t.narrow(0, 0, c)?),
            (true, None) => candle_core::bail!("no taps from the verify call"),
            (false, _) => None,
        };
        self.margins = pm.iter().map(|p| p.1).collect();
        Ok((picks, a, kept))
    }

    fn hands_logits(&self) -> bool {
        true
    }

    /// The one-row step of [`Target::step`], its row read to the host.
    fn step_logits(&mut self, id: u32, taps: bool) -> Result<(Vec<f32>, Option<Tensor>)> {
        let f = self.model.forward(&[id], self.cache, false, false)?;
        let taps = if taps { Some(f.taps.ok_or_else(|| candle_core::Error::msg("no taps from the one-row step"))?) } else { None };
        self.margins.clear();
        Ok((host_row(&f.logits, 0)?, taps))
    }

    /// The rows pass of [`Target::rows`], each row read to the host only when the judge asks for it.
    fn rows_logits(&mut self, rows: &[u32], taps: bool, judge: decode::Judge) -> Result<(usize, Option<Tensor>)> {
        let start = if self.verify == Verify::Exact && !self.stacked { Some(self.cache.mark()) } else { None };
        self.part_start()?;
        let f = self.rows_call(rows)?;
        let (a, c) = {
            let mut row = |i: usize| host_row(&f.logits, i);
            judge(&mut row)?
        };
        self.part(0)?;
        check_gate(a, c, rows.len())?;
        self.keep(rows, c, start)?;
        let kept = match (taps, f.taps) {
            (true, Some(t)) => Some(t.narrow(0, 0, c)?),
            (true, None) => candle_core::bail!("no taps from the verify call"),
            (false, _) => None,
        };
        self.margins.clear();
        Ok((a, kept))
    }

    fn margin(&self, row: usize) -> Option<f32> {
        self.margins.get(row).copied()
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

/// A block drafter as a draft source of [`MetalTarget`]: whatever [`InkDrafter`] it holds, the head or DFlash2. Under
/// the auto rule its taps queue ([`TapQueue`]): the taps of plain steps and of copied passes wait and reach the
/// drafter in one append just before its next chain, those of a pass the head drafted at once, as the Mac's loop of
/// `9e464d15` did. In a fixed-k loop every pass's taps reach it at once.
pub struct MetalHead<'d> {
    drafter: &'d mut dyn InkDrafter,
    queue: Option<TapQueue<Tensor>>,
}

/// What a drafter reads of the model on Metal: its normed embedding, its head as `head_logits` caps it, and before the
/// softcap.
fn with_fns<R>(model: &Inkling, f: impl FnOnce(&InkFns) -> R) -> R {
    let embed = |x: u32| model.embed_normed(&[x]);
    let head = |h: &Tensor| model.head_logits(h);
    let uncapped = |h: &Tensor| model.head_logits_uncapped(h);
    f(&InkFns { embed: &embed, head: DraftHead { capped: &head, raw: None }, uncapped: &uncapped })
}

impl<'d> MetalHead<'d> {
    /// `queued`: the auto rule's appends; else every pass's taps at once.
    pub fn new(drafter: &'d mut dyn InkDrafter, queued: bool) -> Self {
        MetalHead { drafter, queue: queued.then(TapQueue::default) }
    }

    /// The head starts a chain: the taps held go to the drafter in one append.
    fn flush(&mut self) -> Result<()> {
        if let Some(q) = self.queue.as_mut() {
            let held = q.chain();
            if !held.is_empty() {
                self.drafter.append(&Tensor::cat(&held, 0)?)?;
            }
        }
        Ok(())
    }
}

impl DraftSource<MetalTarget<'_>> for MetalHead<'_> {
    fn needs_taps(&self) -> bool {
        true
    }

    fn reset(&mut self) -> Result<()> {
        self.drafter.reset()
    }

    fn observe(&mut self, t: &mut MetalTarget<'_>, taps: Option<Tensor>, at: Committed) -> Result<()> {
        match (at, self.queue.as_mut()) {
            (Committed::Step, Some(q)) => q.plain(taps),
            (Committed::Rows, Some(q)) => {
                if let Some(k) = q.rows(taps) {
                    self.drafter.append(&k)?;
                }
            }
            (_, _) => {
                if let Some(x) = taps {
                    self.drafter.append(&x)?;
                }
                if at == Committed::Rows {
                    t.part(2)?;
                }
            }
        }
        Ok(())
    }

    fn prepare(&mut self, _t: &mut MetalTarget<'_>) -> Result<()> {
        self.flush()
    }

    fn begin(&mut self, t: &mut MetalTarget<'_>, anchor: u32) -> Result<()> {
        self.flush()?;
        let d = &mut *self.drafter;
        with_fns(t.model, |f| d.start_chain(f, anchor))
    }

    fn next(&mut self, t: &mut MetalTarget<'_>) -> Result<(u32, f32)> {
        let d = &mut *self.drafter;
        with_fns(t.model, |f| d.next_draft(f))
    }

    /// The drafter's [`InkDrafter::chain_until`]: for the head the `old` path's chain the Mac's bucket rule measured.
    fn chain(&mut self, t: &mut MetalTarget<'_>, anchor: u32, k: usize, go: &mut dyn FnMut(f32) -> bool) -> Result<Vec<(u32, f32)>> {
        // `prepare` gave the drafter its taps; a second flush finds none and marks the pass drafted.
        self.flush()?;
        let d = &mut *self.drafter;
        with_fns(t.model, |f| d.chain_until(f, anchor, k, go))
    }

    /// `k` drafts by [`InkDrafter::block`] whatever the room left, as the Mac's fixed-k arms measured.
    fn block(&mut self, t: &mut MetalTarget<'_>, _text: &[u32], anchor: u32, k: usize, _room: usize) -> Result<Vec<u32>> {
        let d = &mut *self.drafter;
        with_fns(t.model, |f| d.block(f, anchor, k))
    }

    fn next_sampled(&mut self, t: &mut MetalTarget<'_>, s: &mut Sampler) -> Result<Draft> {
        let d = &mut *self.drafter;
        with_fns(t.model, |f| d.next_sampled(f, s))
    }

    /// `k` drafts drawn by [`InkDrafter::next_sampled`] after one chain start, whatever the room left.
    fn block_sampled(&mut self, t: &mut MetalTarget<'_>, _text: &[u32], anchor: u32, k: usize, _room: usize, s: &mut Sampler) -> Result<Vec<Draft>> {
        if k == 0 {
            return Ok(vec![]);
        }
        self.flush()?;
        let d = &mut *self.drafter;
        with_fns(t.model, |f| {
            d.start_chain(f, anchor)?;
            (0..k).map(|_| d.next_sampled(f, s)).collect()
        })
    }
}

/// Sampled decoding under `policy` through the exact rows pass, `s` the request's sampler: the decode engine's
/// sampled mode ([`decode::sample`]), the tokens distributed as the plain sampler's. With a drafter, it is reset
/// first and the model's taps are on for the call; `Policy::Plain` reads no drafter. Measurement only on the Mac: the
/// server's speculative loop runs on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn sampled(
    model: &Inkling,
    cache: &mut InklingCache,
    drafter: Option<&mut dyn InkDrafter>,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    policy: Policy,
    s: &mut Sampler,
) -> Result<GenOut> {
    let reads = drafter.is_some() && !matches!(policy, Policy::Plain);
    model.set_taps(reads);
    let mut t = MetalTarget::new(model, cache, stop, Verify::Exact, false);
    let queued = matches!(policy, Policy::Auto(..));
    let r = match drafter {
        Some(d) if reads => decode::generate_sampled(&mut t, &mut MetalHead::new(d, queued), prompt, max_new, policy, s),
        _ => decode::generate_sampled(&mut t, &mut NoDraft, prompt, max_new, policy, s),
    };
    model.set_taps(false);
    super::layers::set_keep_rows(false);
    super::set_defer_rows(false);
    r
}

/// The rule and the sources of the copy-only loop ([`decode_copy_stream`]): the CUDA rule's knobs ([`AutoK::TUNED`],
/// the one rule with a copy gate; its head knobs are never read, no head drafting) and copies behind
/// [`crate::decode::copy::CopyGate::DEFAULT`], no head.
pub fn copy_only_policy() -> Policy {
    Policy::Auto(AutoK::TUNED, Sources::parse("copy-gate").expect("copy-gate is a source"))
}

/// Turn on the rows pass the copy-only loop verifies with, as `inkverify steady` timed it
/// (`docs/mesures/inkling-mac-serve-2026-12-13.txt`): the several-row kernels, the wide attention rows and the MoE
/// rows with two output rows a simdgroup. Each is read by the rows pass only, never by the one-row step or the
/// prompt, so a load that turns them on decodes its plain steps and reads its prompts as before. Refused off the
/// Metal fused glue.
pub fn copy_only_levers() -> Result<()> {
    #[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
    {
        super::layers::set_rows_kernels(true);
        super::attn_dense::set_wide_rows(true);
        crate::fused_metal::set_moe_rows_r2(true);
        Ok(())
    }
    #[cfg(not(all(ink_glue, target_os = "macos", feature = "metal")))]
    candle_core::bail!("the copy-only loop runs on the Metal several-row kernels only")
}

/// Greedy decoding after a prompt `cache` holds, drafts copied from the context only (`llvq serve --speculative on
/// --spec-draft copy-gate`): the decode engine's auto loop over [`MetalTarget`] with the exact rows pass, rows left
/// pending, policy [`copy_only_policy`], no drafter and no taps. `first` is the pick after the prompt, `text` the
/// prompt's ids; each pass's tokens go to `sink` ([`decode::decode_stream`]'s contract). Every token is the one-row
/// step's greedy pick. Needs the Metal several-row kernels (`layers::set_rows_kernels`), refused otherwise.
#[allow(clippy::too_many_arguments)]
pub fn decode_copy_stream(
    model: &Inkling,
    cache: &mut InklingCache,
    first: u32,
    text: &[u32],
    max_new: usize,
    stop: &[u32],
    sink: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<GenOut> {
    if !cfg!(all(ink_glue, target_os = "macos", feature = "metal")) {
        candle_core::bail!("the copy-only loop runs on the Metal several-row kernels only");
    }
    #[cfg(ink_glue)]
    if !super::layers::rows_kernels() {
        candle_core::bail!("the copy-only loop needs the several-row kernels (layers::set_rows_kernels)");
    }
    model.set_taps(false);
    let mut t = MetalTarget::new(model, cache, stop, Verify::Exact, false);
    let r = decode::decode_stream(&mut t, &mut NoDraft, first, text, max_new, copy_only_policy(), sink);
    super::set_defer_rows(false);
    r
}

/// Plain greedy decoding: the prompt, then one token a call, up to `max_new` tokens or a token of `stop` (not kept).
pub fn greedy_plain(model: &Inkling, cache: &mut InklingCache, prompt: &[u32], max_new: usize, stop: &[u32]) -> Result<GenOut> {
    decode::generate(&mut MetalTarget::new(model, cache, stop, Verify::Exact, false), &mut NoDraft, prompt, max_new, Policy::Plain)
}

/// Greedy decoding with `k` drafts a pass through `verify`'s rows: the decode engine's fixed-k loop. The model's taps
/// and the convolution rows are turned on for the call and off after it, as is the deferred rows switch; `drafter`
/// is reset first. `phases` times the parts of each pass ([`GenOut::parts`]).
#[allow(clippy::too_many_arguments)]
pub fn greedy_drafted(
    model: &Inkling,
    cache: &mut InklingCache,
    drafter: &mut dyn InkDrafter,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    k: usize,
    verify: Verify,
    phases: bool,
) -> Result<GenOut> {
    model.set_taps(true);
    let mut t = MetalTarget::new(model, cache, stop, verify, phases);
    let r = decode::generate(&mut t, &mut MetalHead::new(drafter, false), prompt, max_new, Policy::Fixed(k));
    model.set_taps(false);
    super::layers::set_keep_rows(false);
    super::set_defer_rows(false);
    let (replays, parts) = (t.replays, t.phases.map(|p| p.0).unwrap_or_default());
    r.map(|out| GenOut { replays, parts, ..out })
}

/// Greedy decoding that drafts only when it pays: the decode engine's auto loop under `auto`'s rule
/// ([`AutoK::METAL`] is the one measured here), through the exact rows pass with its rows left pending. Every token is
/// the target's greedy pick, whatever is chosen. `drafter` is required when `src` reads the head, and reset first;
/// the model's taps are on for the call when it does, and off after it.
#[allow(clippy::too_many_arguments)]
pub fn greedy_auto(
    model: &Inkling,
    cache: &mut InklingCache,
    drafter: Option<&mut dyn InkDrafter>,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    auto: AutoK,
    src: Sources,
) -> Result<GenOut> {
    if !cfg!(all(ink_glue, target_os = "macos", feature = "metal")) {
        candle_core::bail!("K = auto runs on the Metal several-row kernels only");
    }
    #[cfg(ink_glue)]
    if !super::layers::rows_kernels() {
        candle_core::bail!("K = auto needs the several-row kernels (--rows-kernels on)");
    }
    if src.head && drafter.is_none() {
        candle_core::bail!("draft source {} needs the block drafter", src.name());
    }
    model.set_taps(src.head);
    let mut t = MetalTarget::new(model, cache, stop, Verify::Exact, false);
    let policy = Policy::Auto(auto, src);
    let r = match drafter {
        Some(d) if src.head => decode::generate(&mut t, &mut MetalHead::new(d, true), prompt, max_new, policy),
        _ => decode::generate(&mut t, &mut NoDraft, prompt, max_new, policy),
    };
    model.set_taps(false);
    super::set_defer_rows(false);
    r
}
