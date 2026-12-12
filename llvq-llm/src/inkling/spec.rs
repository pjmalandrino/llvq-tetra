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

use candle_core::{DType, Device, Result, Tensor};

use super::draft::Drafter;
use super::{Inkling, InklingCache};

/// The first maximum of a row.
pub fn first_max(v: &[f32]) -> u32 {
    let (mut best, mut at) = (f32::NEG_INFINITY, 0usize);
    for (i, &x) in v.iter().enumerate() {
        if x > best {
            best = x;
            at = i;
        }
    }
    at as u32
}

/// Every row's first maximum, the logits read to the host.
pub fn host_picks(logits: &Tensor) -> Result<Vec<u32>> {
    Ok(host_picks_margins(logits)?.into_iter().map(|(t, _)| t).collect())
}

/// Every row's first maximum and its margin over the second largest logit.
pub fn host_picks_margins(logits: &Tensor) -> Result<Vec<(u32, f32)>> {
    let l = logits.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let l = if l.rank() == 1 { l.unsqueeze(0)? } else { l };
    Ok(l.to_vec2::<f32>()?
        .iter()
        .map(|r| {
            let t = first_max(r);
            let second = r.iter().enumerate().filter(|&(i, _)| i != t as usize).map(|(_, &x)| x).fold(f32::NEG_INFINITY, f32::max);
            (t, r[t as usize] - second)
        })
        .collect())
}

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
    /// Seconds in the drafter (block and head walk), within `decode_s`.
    pub draft_s: f64,
    /// Accepted drafts per pass, for every pass: `hist[a]` passes kept `a` drafts.
    pub hist: Vec<usize>,
    /// For every emitted token, the margin of its pick over the second logit on the row that picked it.
    pub margins: Vec<f32>,
    /// Calls that read again the rows kept after a refusal ([`Verify::Exact`]).
    pub replays: usize,
    /// With `LLVQ_SPEC_PHASES` set (a measurement mode; the device drained at each boundary): seconds in the
    /// verify call and its read back, the ring commit, the drafter's append.
    pub parts: [f64; 3],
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

/// The draft length chosen a pass ([`greedy_auto`]): at most `kmax` drafts, the draft stopped at the first one
/// whose drafter probability is under `tau`, and plain one-row steps while drafting is measured slower.
#[derive(Debug, Clone, Copy)]
pub struct AutoK {
    pub kmax: usize,
    pub tau: f32,
}

/// An exponential mean.
#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
#[derive(Debug, Clone, Copy, Default)]
struct Ema(Option<f64>);

#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
impl Ema {
    fn add(&mut self, v: f64) {
        self.0 = Some(match self.0 {
            None => v,
            Some(m) => 0.7 * m + 0.3 * v,
        });
    }
}

/// Greedy decoding that drafts only when it pays: each pass drafts up to `auto.kmax` tokens, stopped at the first
/// draft under `auto.tau`; the wall time per emitted token of the drafted passes and of plain steps is tracked, and
/// while the drafted passes are slower the loop takes plain one-row steps, trying drafts again after a pause that
/// doubles at each failed try. Every token is the target's greedy pick, whatever is chosen (exact verify only).
pub fn greedy_auto(
    model: &Inkling,
    cache: &mut InklingCache,
    drafter: &mut Drafter,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    auto: AutoK,
) -> Result<GenOut> {
    model.set_taps(true);
    let r = auto_inner(model, cache, drafter, prompt, max_new, stop, auto);
    model.set_taps(false);
    super::set_defer_rows(false);
    r
}

#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
fn auto_inner(
    model: &Inkling,
    cache: &mut InklingCache,
    drafter: &mut Drafter,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    auto: AutoK,
) -> Result<GenOut> {
    if !super::layers::rows_kernels() {
        candle_core::bail!("K = auto needs the several-row kernels (--rows-kernels on)");
    }
    drafter.reset()?;
    let t0 = Instant::now();
    let (logits, taps) = read_prompt(model, cache, prompt)?;
    for t in &taps {
        drafter.append(t)?;
    }
    let (mut anchor, mut margin) = host_picks_margins(&logits)?[0];
    let mut out = GenOut { first_s: t0.elapsed().as_secs_f64(), hist: vec![0; auto.kmax + 1], ..Default::default() };
    let t1 = Instant::now();
    let embed = |t: u32| model.embed_normed(&[t]);
    let head = |h: &Tensor| model.head_logits(h);
    // Seconds a token: plain steps, drafted passes.
    let (mut plain, mut drafted) = (Ema::default(), Ema::default());
    // Plain steps left before drafts are tried again; drafted passes left before they are judged.
    let (mut plain_left, mut probe_left, mut pause) = (2usize, 0usize, 8usize);
    let mut pending: Vec<Tensor> = vec![];
    'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
        out.tokens.push(anchor);
        out.margins.push(margin);
        if out.tokens.len() == max_new {
            break;
        }
        let tp = Instant::now();
        let drafts: Vec<u32> = if plain_left > 0 {
            vec![]
        } else {
            if !pending.is_empty() {
                drafter.append(&Tensor::cat(&pending, 0)?)?;
                pending.clear();
            }
            let td = Instant::now();
            let d = drafter.draft_probs(anchor, auto.kmax, auto.tau, &embed, &head)?;
            out.draft_s += td.elapsed().as_secs_f64();
            d.into_iter().map(|x| x.0).collect()
        };
        if drafts.is_empty() {
            // A plain one-row step.
            let f = model.forward(&[anchor], cache, false, false)?;
            out.passes += 1;
            out.hist[0] += 1;
            pending.push(f.taps.ok_or_else(|| candle_core::Error::msg("no taps from the one-row step"))?);
            (anchor, margin) = host_picks_margins(&f.logits)?[0];
            let s = tp.elapsed().as_secs_f64();
            if plain_left > 0 {
                plain.add(s);
                plain_left -= 1;
                if plain_left == 0 {
                    probe_left = 3;
                }
            }
            continue;
        }
        let mut rows = Vec::with_capacity(drafts.len() + 1);
        rows.push(anchor);
        rows.extend_from_slice(&drafts);
        super::set_defer_rows(true);
        let f = model.forward_rows_exact(&rows, cache);
        super::set_defer_rows(false);
        let f = f?;
        out.passes += 1;
        let pm = host_picks_margins(&f.logits)?;
        let a = drafts.iter().zip(pm.iter().map(|p| p.0)).take_while(|(d, p)| **d == *p).count();
        out.drafted += drafts.len();
        out.accepted += a;
        out.hist[a] += 1;
        cache.commit_rows(a + 1)?;
        let taps = f.taps.ok_or_else(|| candle_core::Error::msg("no taps from the verify call"))?;
        drafter.append(&taps.narrow(0, 0, a + 1)?)?;
        let s = tp.elapsed().as_secs_f64();
        drafted.add(s / (a + 1) as f64);
        for (i, &d) in drafts[..a].iter().enumerate() {
            if stop.contains(&d) || out.tokens.len() == max_new {
                break 'gen;
            }
            out.tokens.push(d);
            out.margins.push(pm[i].1);
        }
        (anchor, margin) = pm[a];
        probe_left = probe_left.saturating_sub(1);
        if let (0, Some(p), Some(d)) = (probe_left, plain.0, drafted.0) {
            if d > p {
                // Drafting is slower here: plain steps for a while, then try again.
                plain_left = pause;
                pause = (pause * 2).min(128);
                drafted = Ema::default();
            } else {
                pause = 8;
            }
        }
    }
    out.decode_s = t1.elapsed().as_secs_f64();
    Ok(out)
}

#[cfg(not(all(ink_glue, target_os = "macos", feature = "metal")))]
fn auto_inner(
    _model: &Inkling,
    _cache: &mut InklingCache,
    _drafter: &mut Drafter,
    _prompt: &[u32],
    _max_new: usize,
    _stop: &[u32],
    _auto: AutoK,
) -> Result<GenOut> {
    candle_core::bail!("K = auto runs on the Metal several-row kernels only")
}
