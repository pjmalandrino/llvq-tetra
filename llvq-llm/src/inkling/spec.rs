//! Greedy decoding of Inkling, plain and with the block drafter ([`super::draft`]).
//!
//! Both read the prompt the same way (pieces of [`Inkling::prefill_piece`]) and pick every token as the first
//! maximum of the logits read to the host. The drafted loop feeds `[anchor, d1..dK]` in one call, keeps the drafts
//! the target's own picks agree with, then the target's pick after them, and cuts the cache back to the rows kept
//! ([`InklingCache::cut_last`]). Every emitted token is a pick of the target on a row whose inputs are the tokens
//! already emitted; the rows of a several-row call run through the prompt path, so the logits of a verified row are
//! those of that path, not of the one-row step. Whether the emitted tokens equal the plain loop's is measured
//! (`inkspec ident`), not given by construction.

use std::time::Instant;

use candle_core::{Result, Tensor};

use super::draft::Drafter;
pub use super::spec_auto::{AutoK, AutoRule, DraftSource, GenOut};
pub use crate::decode::pick::{first_max, host_picks, host_picks_margins};
use super::{Inkling, InklingCache};

/// How a drafted pass reads its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verify {
    /// The prompt path (several-row products): fast, but its logits differ in their low bits from the one-row
    /// step's, so a near tie can flip a token.
    Prompt,
    /// [`Inkling::forward_rows_exact`]: every row bit for bit the one-row step. Refused rows are taken back by a
    /// rollback to the pass's start and a second call on the rows kept.
    Exact,
}

/// Whether `LLVQ_SPEC_PHASES` is set.
fn phases_on() -> bool {
    std::env::var_os("LLVQ_SPEC_PHASES").is_some()
}

/// With phases on: drain the device and add the seconds since `t` to `acc`; `t` restarts.
fn part(on: bool, dev: &candle_core::Device, acc: &mut f64, t: &mut Instant) -> Result<()> {
    if on {
        dev.synchronize()?;
        *acc += t.elapsed().as_secs_f64();
        *t = Instant::now();
    }
    Ok(())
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

/// Plain greedy decoding: the prompt, then one token a call, up to `max_new` tokens or a token of `stop` (not kept).
pub fn greedy_plain(model: &Inkling, cache: &mut InklingCache, prompt: &[u32], max_new: usize, stop: &[u32]) -> Result<GenOut> {
    let t0 = Instant::now();
    let (logits, _) = read_prompt(model, cache, prompt)?;
    let (mut next, mut margin) = host_picks_margins(&logits)?[0];
    let mut out = GenOut { first_s: t0.elapsed().as_secs_f64(), ..Default::default() };
    let t1 = Instant::now();
    while out.tokens.len() < max_new && !stop.contains(&next) {
        out.tokens.push(next);
        out.margins.push(margin);
        if out.tokens.len() == max_new {
            break;
        }
        let l = model.forward(&[next], cache, false, false)?.logits;
        out.passes += 1;
        (next, margin) = host_picks_margins(&l)?[0];
    }
    out.decode_s = t1.elapsed().as_secs_f64();
    Ok(out)
}

/// Greedy decoding with `k` drafts a pass. The model's taps and the convolution rows are turned on for the call and
/// off after it; `drafter` is reset first.
#[allow(clippy::too_many_arguments)]
pub fn greedy_drafted(
    model: &Inkling,
    cache: &mut InklingCache,
    drafter: &mut Drafter,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    k: usize,
    verify: Verify,
) -> Result<GenOut> {
    model.set_taps(true);
    let r = drafted_inner(model, cache, drafter, prompt, max_new, stop, k, verify);
    model.set_taps(false);
    super::layers::set_keep_rows(false);
    r
}

#[allow(clippy::too_many_arguments)]
fn drafted_inner(
    model: &Inkling,
    cache: &mut InklingCache,
    drafter: &mut Drafter,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    k: usize,
    verify: Verify,
) -> Result<GenOut> {
    drafter.reset()?;
    let t0 = Instant::now();
    let (logits, taps) = read_prompt(model, cache, prompt)?;
    for t in &taps {
        drafter.append(t)?;
    }
    let (mut anchor, mut margin) = host_picks_margins(&logits)?[0];
    let mut out = GenOut { first_s: t0.elapsed().as_secs_f64(), hist: vec![0; k + 1], ..Default::default() };
    let t1 = Instant::now();
    let embed = |t: u32| model.embed_normed(&[t]);
    let head = |h: &Tensor| model.head_logits(h);
    'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
        out.tokens.push(anchor);
        out.margins.push(margin);
        if out.tokens.len() == max_new {
            break;
        }
        let td = Instant::now();
        let drafts = drafter.draft(anchor, k, &embed, &head)?;
        out.draft_s += td.elapsed().as_secs_f64();
        let mut rows = Vec::with_capacity(k + 1);
        rows.push(anchor);
        rows.extend_from_slice(&drafts);
        #[cfg(ink_glue)]
        let stacked = verify == Verify::Exact && super::layers::rows_kernels() && cfg!(all(target_os = "macos", feature = "metal"));
        #[cfg(not(ink_glue))]
        let stacked = false;
        let start = if verify == Verify::Exact && !stacked { Some(cache.mark()) } else { None };
        super::set_defer_rows(stacked);
        let ph = phases_on();
        let mut tq = Instant::now();
        if ph {
            model.device().synchronize()?;
            tq = Instant::now();
        }
        let f = match verify {
            Verify::Prompt => {
                super::layers::set_keep_rows(rows.len() > 1);
                let f = model.forward(&rows, cache, false, true);
                super::layers::set_keep_rows(false);
                f?
            }
            #[cfg(ink_glue)]
            Verify::Exact => model.forward_rows_exact(&rows, cache)?,
            #[cfg(not(ink_glue))]
            Verify::Exact => candle_core::bail!("exact rows need the fused glue"),
        };
        out.passes += 1;
        let pm = host_picks_margins(&f.logits)?;
        part(ph, model.device(), &mut out.parts[0], &mut tq)?;
        let picks: Vec<u32> = pm.iter().map(|p| p.0).collect();
        let a = drafts.iter().zip(&picks).take_while(|(d, p)| d == p).count();
        out.drafted += drafts.len();
        out.accepted += a;
        out.hist[a] += 1;
        match (&start, a < drafts.len()) {
            (Some(m), true) => {
                // Back to the pass's start, then the rows kept once more: the same bits as in the pass.
                cache.rollback(m)?;
                model.set_taps(false);
                #[cfg(ink_glue)]
                model.forward_rows_exact(&rows[..a + 1], cache)?;
                model.set_taps(true);
                out.replays += 1;
            }
            #[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
            (None, _) if stacked => {
                // The stacked call left its rows pending: keep the anchor and the accepted drafts.
                super::set_defer_rows(false);
                cache.commit_rows(a + 1)?;
                part(ph, model.device(), &mut out.parts[1], &mut tq)?;
            }
            (None, _) => cache.cut_last(drafts.len() - a)?,
            (Some(_), false) => {}
        }
        let taps = f.taps.ok_or_else(|| candle_core::Error::msg("no taps from the verify call"))?;
        drafter.append(&taps.narrow(0, 0, a + 1)?)?;
        part(ph, model.device(), &mut out.parts[2], &mut tq)?;
        for (i, &d) in drafts[..a].iter().enumerate() {
            if stop.contains(&d) || out.tokens.len() == max_new {
                break 'gen;
            }
            out.tokens.push(d);
            out.margins.push(pm[i].1);
        }
        (anchor, margin) = pm[a];
    }
    out.decode_s = t1.elapsed().as_secs_f64();
    Ok(out)
}

/// The device side of [`super::spec_auto::auto_loop`] on Metal: the one-row step, the exact rows pass with its rows
/// left pending and committed after the pick ([`InklingCache::commit_rows`]), the block drafter. Taps of plain steps
/// and of copied passes wait in `pending` and reach the drafter in one append before its next chain; the taps of a
/// pass the head drafted reach it at once, as the Mac's loop of `9e464d15` did.
#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
struct MetalTarget<'a> {
    model: &'a Inkling,
    cache: &'a mut InklingCache,
    drafter: Option<&'a mut Drafter>,
    /// Taps of committed positions not yet given to the drafter.
    taps: super::spec_auto::TapQueue<Tensor>,
    /// The margins of the last pass's picks, row by row.
    margins: Vec<f32>,
    run: Option<super::draft::DraftRun>,
    t0: Instant,
}

#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
impl MetalTarget<'_> {
    /// The head starts a chain: the taps held go to the drafter in one append.
    fn flush(&mut self) -> Result<()> {
        let held = self.taps.chain();
        if let (Some(d), false) = (self.drafter.as_deref_mut(), held.is_empty()) {
            d.append(&Tensor::cat(&held, 0)?)?;
        }
        Ok(())
    }

    fn drafter(&mut self) -> Result<&mut Drafter> {
        self.drafter.as_deref_mut().ok_or_else(|| candle_core::Error::msg("greedy_auto: the head was asked for, no drafter"))
    }
}

#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
impl super::spec_auto::AutoTarget for MetalTarget<'_> {
    fn plain(&mut self, id: u32, tapped: bool) -> Result<u32> {
        let f = self.model.forward(&[id], self.cache, false, false)?;
        let taps = if tapped { Some(f.taps.ok_or_else(|| candle_core::Error::msg("no taps from the one-row step"))?) } else { None };
        self.taps.plain(taps);
        let (t, m) = host_picks_margins(&f.logits)?[0];
        self.margins = vec![m];
        Ok(t)
    }

    fn rows(&mut self, rows: &[u32], tapped: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize)> {
        super::set_defer_rows(true);
        let f = self.model.forward_rows_exact(rows, self.cache);
        super::set_defer_rows(false);
        let f = f?;
        let pm = host_picks_margins(&f.logits)?;
        let picks: Vec<u32> = pm.iter().map(|p| p.0).collect();
        let (a, c) = gate(&picks);
        if a + 1 > rows.len() || c == 0 || c > a + 1 {
            candle_core::bail!("greedy_auto: the gate kept {a} drafts of {}, commit {c}", rows.len() - 1);
        }
        self.cache.commit_rows(c)?;
        let kept = match (tapped, f.taps) {
            (true, Some(t)) => Some(t.narrow(0, 0, c)?),
            (true, None) => candle_core::bail!("no taps from the verify call"),
            (false, _) => None,
        };
        if let Some(k) = self.taps.rows(kept) {
            self.drafter()?.append(&k)?;
        }
        self.margins = pm.iter().map(|p| p.1).collect();
        Ok((picks, a))
    }

    fn head_begin(&mut self, anchor: u32) -> Result<()> {
        self.flush()?;
        let model = self.model;
        let embed = |t: u32| model.embed_normed(&[t]);
        let run = self.drafter()?.begin(anchor, &embed)?;
        self.run = Some(run);
        Ok(())
    }

    fn head_next(&mut self) -> Result<(u32, f32)> {
        let model = self.model;
        let head = |h: &Tensor| model.head_logits(h);
        let mut run = self.run.take().ok_or_else(|| candle_core::Error::msg("greedy_auto: a draft before a chain"))?;
        let r = run.next(self.drafter()?, &head);
        self.run = Some(run);
        r
    }

    fn head_prepare(&mut self) -> Result<()> {
        self.flush()
    }

    fn head_chain(&mut self, anchor: u32, k: usize, go: &mut dyn FnMut(f32) -> bool) -> Result<Vec<(u32, f32)>> {
        // `head_prepare` gave the drafter its taps; a second flush finds none and marks the pass drafted.
        self.flush()?;
        let model = self.model;
        let embed = |t: u32| model.embed_normed(&[t]);
        let head = |h: &Tensor| model.head_logits(h);
        self.drafter()?.draft_until(anchor, k, go, &embed, &head)
    }

    fn margin(&self, row: usize) -> Option<f32> {
        self.margins.get(row).copied()
    }

    fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
}

/// Greedy decoding that drafts only when it pays: [`super::spec_auto::auto_loop`] under `auto`'s rule
/// ([`AutoK::METAL`] is the one measured here), through the exact rows pass. Every token is the target's greedy pick,
/// whatever is chosen. `drafter` is required when `src` reads the head, and reset first; the model's taps are on for
/// the call when it does, and off after it.
#[allow(clippy::too_many_arguments)]
pub fn greedy_auto(
    model: &Inkling,
    cache: &mut InklingCache,
    drafter: Option<&mut Drafter>,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    auto: AutoK,
    src: DraftSource,
) -> Result<GenOut> {
    model.set_taps(src.uses_head());
    let r = auto_inner(model, cache, drafter, prompt, max_new, stop, auto, src);
    model.set_taps(false);
    super::set_defer_rows(false);
    r
}

#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
#[allow(clippy::too_many_arguments)]
fn auto_inner(
    model: &Inkling,
    cache: &mut InklingCache,
    mut drafter: Option<&mut Drafter>,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    auto: AutoK,
    src: DraftSource,
) -> Result<GenOut> {
    if !super::layers::rows_kernels() {
        candle_core::bail!("K = auto needs the several-row kernels (--rows-kernels on)");
    }
    if src.uses_head() && drafter.is_none() {
        candle_core::bail!("draft source {} needs the block drafter", src.name());
    }
    if !src.uses_head() {
        drafter = None;
    }
    if let Some(d) = drafter.as_deref_mut() {
        d.reset()?;
    }
    let t0 = Instant::now();
    let (logits, taps) = read_prompt(model, cache, prompt)?;
    if let Some(d) = drafter.as_deref_mut() {
        for t in &taps {
            d.append(t)?;
        }
    }
    let (first, margin) = host_picks_margins(&logits)?[0];
    let first_s = t0.elapsed().as_secs_f64();
    let mut target =
        MetalTarget { model, cache, drafter, taps: Default::default(), margins: vec![margin], run: None, t0: Instant::now() };
    let mut out = super::spec_auto::auto_loop(&mut target, first, prompt, max_new, stop, auto, src)?;
    out.first_s = first_s;
    Ok(out)
}

#[cfg(not(all(ink_glue, target_os = "macos", feature = "metal")))]
#[allow(clippy::too_many_arguments)]
fn auto_inner(
    _model: &Inkling,
    _cache: &mut InklingCache,
    _drafter: Option<&mut Drafter>,
    _prompt: &[u32],
    _max_new: usize,
    _stop: &[u32],
    _auto: AutoK,
    _src: DraftSource,
) -> Result<GenOut> {
    candle_core::bail!("K = auto runs on the Metal several-row kernels only")
}
