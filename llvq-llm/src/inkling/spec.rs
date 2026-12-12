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

use super::copy::{self, CopyConfig};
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
    /// Verify passes whose drafts were copied from the context ([`DraftSource::Copy`]), their drafts and the
    /// drafts kept.
    pub copy_passes: usize,
    pub copy_drafted: usize,
    pub copy_accepted: usize,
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

/// The draft length chosen a pass ([`greedy_auto`]): drafts while the measured chance that every draft so far
/// is taken stays at least `tau` (at most `kmax`), then the count of them the verify pass takes is the one of best expected tokens a second,
/// with the acceptance of each probability measured on the run and the cost of each row count measured on the
/// run; none when a plain one-row step is expected faster. After `idle_after` passes in a row that verified no
/// draft, the drafter is left idle for `idle` plain steps.
#[derive(Debug, Clone, Copy)]
pub struct AutoK {
    pub kmax: usize,
    pub tau: f32,
    /// Where the drafts come from.
    pub src: DraftSource,
    /// The copy matcher's settings, read when `src` copies.
    pub copy: CopyConfig,
}

/// The draft source of [`greedy_auto`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    /// The block drafter (`mtp.safetensors`).
    Head,
    /// Tokens copied from the prompt and the text emitted so far ([`super::copy`]); a plain step when nothing
    /// matches. No drafter is loaded and the taps stay off.
    Copy,
    /// A copy when one matches, else the block drafter.
    CopyHead,
}

impl DraftSource {
    /// `head`, `copy` or `copy+head`; anything else is refused.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "head" => Some(Self::Head),
            "copy" => Some(Self::Copy),
            "copy+head" => Some(Self::CopyHead),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Head => "head",
            Self::Copy => "copy",
            Self::CopyHead => "copy+head",
        }
    }

    /// Whether the block drafter is read.
    pub fn uses_head(self) -> bool {
        self != Self::Copy
    }
}

#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
const AUTO_BUCKETS: usize = 10;

/// Running estimates of [`greedy_auto`]: the acceptance of a draft by its drafter probability (tenths), the
/// seconds of a pass by its row count, the seconds of a drafter call.
#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
struct AutoState {
    /// (accepted, seen) a probability bucket, from a prior of 2 drafts at the bucket's lower edge.
    acc: [(f64, f64); AUTO_BUCKETS],
    /// Seconds of a call of `n + 1` rows (index n), exponential mean; `None` until measured.
    cost: Vec<Option<f64>>,
    draft_s: Option<f64>,
    /// (accepted, seen) of a copied draft given that the drafts before it were kept, one rate for every row, from
    /// a prior of one in two.
    copy_acc: (f64, f64),
}

#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
impl AutoState {
    fn new(kmax: usize) -> Self {
        let mut acc = [(0.0, 0.0); AUTO_BUCKETS];
        for (b, a) in acc.iter_mut().enumerate() {
            *a = (2.0 * b as f64 / AUTO_BUCKETS as f64, 2.0);
        }
        AutoState { acc, cost: vec![None; kmax + 2], draft_s: None, copy_acc: (1.0, 2.0) }
    }

    fn bucket(p: f32) -> usize {
        ((p.max(0.0) * AUTO_BUCKETS as f32) as usize).min(AUTO_BUCKETS - 1)
    }

    fn rate(&self, p: f32) -> f64 {
        let (a, n) = self.acc[Self::bucket(p)];
        a / n
    }

    fn see(&mut self, p: f32, ok: bool) {
        let e = &mut self.acc[Self::bucket(p)];
        e.0 += f64::from(u8::from(ok));
        e.1 += 1.0;
    }

    fn ema(slot: &mut Option<f64>, v: f64) {
        *slot = Some(match *slot {
            None => v,
            Some(m) => 0.8 * m + 0.2 * v,
        });
    }

    /// Seconds of a call of `rows` rows: measured, else the one-row step times 1 + 0.5 (rows - 1), the slope
    /// `inkverify steady` reads with the wide rows (2.49 one-row steps at 4 rows, 4.35 at 8).
    fn cost_of(&self, rows: usize) -> Option<f64> {
        self.cost[rows - 1].or_else(|| self.cost[0].map(|c| c * (1.0 + 0.5 * (rows - 1) as f64)))
    }

    /// The draft count of best expected tokens a second, 0 for a plain step.
    fn choose(&self, probs: &[f32]) -> usize {
        let rates: Vec<f64> = probs.iter().map(|&p| self.rate(p)).collect();
        self.choose_rates(&rates)
    }

    /// Acceptance of a copied draft given that the drafts before it were kept.
    fn copy_rate(&self) -> f64 {
        self.copy_acc.0 / self.copy_acc.1
    }

    /// [`Self::choose`] from each draft's chance of being kept given the drafts before it.
    fn choose_rates(&self, rates: &[f64]) -> usize {
        let Some(c1) = self.cost_of(1) else { return 0 };
        let mut best = (1.0 / c1, 0usize);
        let (mut keep, mut tokens) = (1.0f64, 1.0f64);
        for (i, &r) in rates.iter().enumerate() {
            keep *= r;
            tokens += keep;
            if let Some(c) = self.cost_of(i + 2) {
                if tokens / c > best.0 {
                    best = (tokens / c, i + 1);
                }
            }
        }
        best.1
    }
}

/// Greedy decoding that drafts only when it pays (see [`AutoK`]). Every token is the target's greedy pick,
/// whatever is chosen (exact verify only). `drafter` is required unless the source is [`DraftSource::Copy`].
pub fn greedy_auto(
    model: &Inkling,
    cache: &mut InklingCache,
    drafter: Option<&mut Drafter>,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    auto: AutoK,
) -> Result<GenOut> {
    model.set_taps(auto.src.uses_head());
    let r = auto_inner(model, cache, drafter, prompt, max_new, stop, auto);
    model.set_taps(false);
    super::set_defer_rows(false);
    r
}

#[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
fn auto_inner(
    model: &Inkling,
    cache: &mut InklingCache,
    mut drafter: Option<&mut Drafter>,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    auto: AutoK,
) -> Result<GenOut> {
    const IDLE_AFTER: usize = 2;
    const IDLE: usize = 8;
    if !super::layers::rows_kernels() {
        candle_core::bail!("K = auto needs the several-row kernels (--rows-kernels on)");
    }
    let head_on = auto.src.uses_head();
    if head_on && drafter.is_none() {
        candle_core::bail!("draft source {} needs the block drafter", auto.src.name());
    }
    if !head_on {
        drafter = None;
    }
    let copy_on = auto.src != DraftSource::Head;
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
    let (mut anchor, mut margin) = host_picks_margins(&logits)?[0];
    let mut out = GenOut { first_s: t0.elapsed().as_secs_f64(), hist: vec![0; auto.kmax + 1], ..Default::default() };
    let t1 = Instant::now();
    let embed = |t: u32| model.embed_normed(&[t]);
    let head = |h: &Tensor| model.head_logits(h);
    let mut st = AutoState::new(auto.kmax);
    // Plain steps left with the drafter idle; passes in a row that verified no draft.
    let (mut idle_left, mut empty) = (2usize, 0usize);
    // Taps of committed positions not yet given to the drafter.
    let mut pending: Vec<Tensor> = vec![];
    // The text so far, for the copy source: the prompt and every emitted token.
    let mut text: Vec<u32> = if copy_on { prompt.to_vec() } else { vec![] };
    // The last copy's source and the text's length then: where that copy stands now is `from + len - then`.
    let mut source: Option<(usize, usize)> = None;
    'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
        out.tokens.push(anchor);
        out.margins.push(margin);
        if copy_on {
            text.push(anchor);
        }
        if out.tokens.len() == max_new {
            break;
        }
        let mut drafts: Vec<(u32, f32)> = vec![];
        let mut copied = false;
        if copy_on {
            let room = auto.kmax.min(max_new - out.tokens.len());
            let prefer = source.map(|(from, then)| from + text.len() - then);
            if let Some(c) = copy::propose_from(&text, room, auto.copy, prefer) {
                source = Some((c.from, text.len()));
                let rates = vec![st.copy_rate(); c.tokens.len()];
                let n = st.choose_rates(&rates);
                drafts = c.tokens[..n].iter().map(|&t| (t, f32::NAN)).collect();
                copied = n > 0;
            }
        }
        if !copied && idle_left == 0 {
            if let Some(d) = drafter.as_deref_mut() {
                if !pending.is_empty() {
                    d.append(&Tensor::cat(&pending, 0)?)?;
                    pending.clear();
                }
                let td = Instant::now();
                // Draft while the chance that every draft so far is taken stays at least `tau`.
                let mut keep = 1.0f64;
                let mut go = |p: f32| {
                    keep *= st.rate(p);
                    keep >= f64::from(auto.tau)
                };
                drafts = d.draft_until(anchor, auto.kmax, &mut go, &embed, &head)?;
                let ds = td.elapsed().as_secs_f64();
                out.draft_s += ds;
                AutoState::ema(&mut st.draft_s, ds);
                let probs: Vec<f32> = drafts.iter().map(|d| d.1).collect();
                drafts.truncate(st.choose(&probs));
            }
        }
        let tp = Instant::now();
        if drafts.is_empty() {
            // A plain one-row step.
            let f = model.forward(&[anchor], cache, false, false)?;
            out.passes += 1;
            out.hist[0] += 1;
            if head_on {
                pending.push(f.taps.ok_or_else(|| candle_core::Error::msg("no taps from the one-row step"))?);
            }
            (anchor, margin) = host_picks_margins(&f.logits)?[0];
            AutoState::ema(&mut st.cost[0], tp.elapsed().as_secs_f64());
            if idle_left > 0 {
                idle_left -= 1;
            } else {
                empty += 1;
                if empty >= IDLE_AFTER {
                    idle_left = IDLE;
                    empty = 0;
                }
            }
            continue;
        }
        let mut rows = Vec::with_capacity(drafts.len() + 1);
        rows.push(anchor);
        rows.extend(drafts.iter().map(|d| d.0));
        super::set_defer_rows(true);
        let f = model.forward_rows_exact(&rows, cache);
        super::set_defer_rows(false);
        let f = f?;
        out.passes += 1;
        let pm = host_picks_margins(&f.logits)?;
        // The token gate: a draft is kept only while the target's own pick on its row is that draft.
        let a = drafts.iter().zip(pm.iter().map(|p| p.0)).take_while(|(d, p)| d.0 == *p).count();
        out.drafted += drafts.len();
        out.accepted += a;
        out.hist[a] += 1;
        cache.commit_rows(a + 1)?;
        if head_on {
            let taps = f.taps.ok_or_else(|| candle_core::Error::msg("no taps from the verify call"))?;
            let kept = taps.narrow(0, 0, a + 1)?;
            match (copied, drafter.as_deref_mut()) {
                // A copied pass: the drafter reads these positions before its next draft.
                (true, _) => pending.push(kept),
                (false, Some(d)) => d.append(&kept)?,
                (false, None) => {}
            }
        }
        AutoState::ema(&mut st.cost[drafts.len()], tp.elapsed().as_secs_f64());
        if copied {
            out.copy_passes += 1;
            out.copy_drafted += drafts.len();
            out.copy_accepted += a;
            st.copy_acc.0 += a as f64;
            st.copy_acc.1 += (a + 1).min(drafts.len()) as f64;
        } else {
            for (i, d) in drafts.iter().enumerate().take((a + 1).min(drafts.len())) {
                st.see(d.1, i < a);
            }
            empty = if a == 0 { empty + 1 } else { 0 };
            if empty >= IDLE_AFTER {
                idle_left = IDLE;
                empty = 0;
            }
        }
        for (i, d) in drafts[..a].iter().enumerate() {
            if stop.contains(&d.0) || out.tokens.len() == max_new {
                break 'gen;
            }
            out.tokens.push(d.0);
            out.margins.push(pm[i].1);
            if copy_on {
                text.push(d.0);
            }
        }
        (anchor, margin) = pm[a];
    }
    out.decode_s = t1.elapsed().as_secs_f64();
    Ok(out)
}

#[cfg(not(all(ink_glue, target_os = "macos", feature = "metal")))]
fn auto_inner(
    _model: &Inkling,
    _cache: &mut InklingCache,
    _drafter: Option<&mut Drafter>,
    _prompt: &[u32],
    _max_new: usize,
    _stop: &[u32],
    _auto: AutoK,
) -> Result<GenOut> {
    candle_core::bail!("K = auto runs on the Metal several-row kernels only")
}
