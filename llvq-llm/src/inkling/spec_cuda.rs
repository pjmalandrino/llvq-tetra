//! Greedy decoding of Inkling on CUDA, plain and with the block drafter ([`super::draft`]), verified by the rows step
//! of stage fT ([`Inkling::forward_rows`]).
//!
//! Both loops read the prompt the same way (pieces of [`Inkling::prefill_piece`], visits recorded so the drafter's
//! taps can be read) and pick every token as the first maximum of the logits read to the host. The plain loop then
//! takes one served one-row step a token. The drafted loop feeds `[anchor, d1..dK]` to one rows step, keeps the drafts
//! the target's own picks agree with, then the target's pick after them, and commits the rows kept
//! ([`Inkling::commit_rows`]). Each row of a rows step carries the one-row step's bits by construction of its
//! kernels, so the emitted tokens are meant to be the plain loop's; the gate measures it.

use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};

use super::draft::{Chain, DraftHead, Drafter, RowsFn};
use super::{layers, prefill_pieces, Inkling, InklingCache, ROWS_MAX};

/// The visits whose outputs are the drafter's first three taps (the inputs of visits 5, 23 and 41,
/// `mtp_config.target_layer_ids`); the fourth is the final normed state.
pub const TAP_VISITS: [usize; 3] = [4, 22, 40];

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
    let l = logits.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let l = if l.rank() == 1 { l.unsqueeze(0)? } else { l };
    Ok(l.to_vec2::<f32>()?.iter().map(|r| first_max(r)).collect())
}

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
    /// [`Inkling::greedy_trace`] only: at every emitted position but the last, the drafter's chain from that
    /// position's token, `(token, probability)` a draft.
    pub trace: Vec<Vec<(u32, f32)>>,
}

/// The knobs of `--spec-k auto` ([`Inkling::greedy_auto`]), defined beside the drafter.
pub use super::draft::AutoK;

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

impl Inkling {
    /// The normed embedding of one token, `[1, H]`, as the one-row step computes it.
    pub fn embed_normed(&self, id: u32) -> Result<Tensor> {
        let r = match &self.embed_table {
            Some(t) => t.rows(&[id], &self.dev)?,
            None => self.ck.embed_rows(&[id], &self.dev)?,
        };
        layers::rms_norm(&r, &self.embed_norm, self.cfg.rms_norm_eps)
    }

    /// The served head on states `h` `[T, H]`: softcapped logits.
    pub fn head_logits(&self, h: &Tensor) -> Result<Tensor> {
        self.head(h)
    }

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

    /// Plain greedy decoding: the prompt, then one served one-row step a token, up to `max_new` tokens or a token of
    /// `stop` (not kept).
    pub fn greedy_plain(&self, cache: &mut InklingCache, prompt: &[u32], max_new: usize, stop: &[u32]) -> Result<GenOut> {
        let t0 = Instant::now();
        let (logits, _) = self.read_prompt(cache, prompt)?;
        let mut next = host_picks(&logits)?[0];
        let mut out = GenOut { first_s: t0.elapsed().as_secs_f64(), ..Default::default() };
        let t1 = Instant::now();
        while out.tokens.len() < max_new && !stop.contains(&next) {
            out.tokens.push(next);
            if out.tokens.len() == max_new {
                break;
            }
            let tp = Instant::now();
            let l = self.forward(&[next], cache, false, false)?.logits;
            out.passes += 1;
            next = host_picks(&l)?[0];
            out.pass_log.push((1, 0, tp.elapsed().as_secs_f64(), 0.0));
        }
        out.decode_s = t1.elapsed().as_secs_f64();
        Ok(out)
    }

    /// Greedy decoding with `k` drafts a pass (1 to 7), verified by the rows step. `drafter` is reset first.
    pub fn greedy_drafted(
        &self,
        cache: &mut InklingCache,
        drafter: &mut Drafter,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        k: usize,
    ) -> Result<GenOut> {
        if k == 0 || k + 1 > super::glue::ROWS_MAX {
            candle_core::bail!("greedy_drafted: {k} drafts a pass, the rows step takes 1 to {}", super::glue::ROWS_MAX - 1);
        }
        drafter.reset()?;
        let t0 = Instant::now();
        let (logits, taps) = self.read_prompt(cache, prompt)?;
        for t in &taps {
            drafter.append(t)?;
        }
        let mut anchor = host_picks(&logits)?[0];
        let mut out = GenOut { first_s: t0.elapsed().as_secs_f64(), hist: vec![0; k + 1], ..Default::default() };
        let t1 = Instant::now();
        let embed = |t: u32| self.embed_normed(t);
        let head = |h: &Tensor| self.head(h);
        'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
            out.tokens.push(anchor);
            if out.tokens.len() == max_new {
                break;
            }
            let td = Instant::now();
            let drafts = drafter.draft(anchor, k, &embed, &head)?;
            let ds = td.elapsed().as_secs_f64();
            out.draft_s += ds;
            let tr = Instant::now();
            let mut rows = Vec::with_capacity(k + 1);
            rows.push(anchor);
            rows.extend_from_slice(&drafts);
            let f = self.forward_rows(&rows, cache, &TAP_VISITS)?;
            out.passes += 1;
            let picks = host_picks(&f.logits)?;
            let a = drafts.iter().zip(&picks).take_while(|(d, p)| d == p).count();
            out.drafted += drafts.len();
            out.accepted += a;
            out.hist[a] += 1;
            let mut t: Vec<Tensor> = f.taps.clone();
            t.push(f.normed.clone());
            let kept = Tensor::stack(&t, 1)?.to_dtype(DType::F32)?.narrow(0, 0, a + 1)?;
            self.commit_rows(f, a + 1)?;
            drafter.append(&kept)?;
            out.pass_log.push((k + 1, a, tr.elapsed().as_secs_f64(), ds));
            for &d in &drafts[..a] {
                if stop.contains(&d) || out.tokens.len() == max_new {
                    break 'gen;
                }
                out.tokens.push(d);
            }
            anchor = picks[a];
        }
        out.decode_s = t1.elapsed().as_secs_f64();
        Ok(out)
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
    /// profile ([`super::set_kernel_profile`]) and its sections are charged to its drafter; the plain steps are not.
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
        let embed = |t: u32| self.embed_normed(t);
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
                super::set_kernel_profile(census);
                let td = Instant::now();
                let r = (|| {
                    let mut run = d.begin(next, &embed)?;
                    (0..k).map(|_| run.next_head(d, &dh).map(|(t, p)| (t, p.to_bits()))).collect::<Result<Vec<_>>>()
                })();
                d.device_sync()?;
                out.draft_s[i] += td.elapsed().as_secs_f64();
                super::set_kernel_profile(false);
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
                super::set_kernel_profile(census);
                let r = d.append(&t);
                super::set_kernel_profile(false);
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
        let embed = |t: u32| self.embed_normed(t);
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
    /// as [`Self::greedy_drafted`], so the tokens are the plain loop's whatever is chosen.
    ///
    /// Each pass drafts one token at a time with the drafter's probability of it, calibrated by the ratio of the
    /// drafts kept to the probabilities of the drafts verified so far. With `P_i` the product of the first `i`
    /// calibrated probabilities, `1 + P_1 + .. + P_i` tokens are expected from a rows pass of `i` drafts; the pass
    /// keeps the `i` (0 to `kmax`) with the most tokens a second, a rows pass of `i + 1` rows priced at its measured
    /// cost and `i = 0` at a plain step's. Drafting stops after a draft under `stop_p`. `i = 0` takes a plain step.
    /// Two passes in a row that delivered fewer tokens a second, drafting included, than a plain step would have
    /// switch to `plain_run` plain steps, then the loop drafts again. The first step is plain: it prices the rest.
    pub fn greedy_auto(
        &self,
        cache: &mut InklingCache,
        drafter: &mut Drafter,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
        auto: AutoK,
    ) -> Result<GenOut> {
        let kmax = auto.kmax;
        if kmax == 0 || kmax + 1 > super::glue::ROWS_MAX {
            candle_core::bail!("greedy_auto: {kmax} drafts at most, the rows step takes 1 to {}", super::glue::ROWS_MAX - 1);
        }
        drafter.reset()?;
        let t0 = Instant::now();
        let (logits, taps) = self.read_prompt(cache, prompt)?;
        for t in &taps {
            drafter.append(t)?;
        }
        let mut anchor = host_picks(&logits)?[0];
        let mut out =
            GenOut { first_s: t0.elapsed().as_secs_f64(), hist: vec![0; kmax + 1], chosen: vec![0; kmax + 1], ..Default::default() };
        let t1 = Instant::now();
        let embed = |t: u32| self.embed_normed(t);
        let head = |h: &Tensor| self.head(h);
        let raw = self.head_raw();
        let dh = DraftHead { capped: &head, raw: raw.as_ref().map(|(f, v, c)| (f as RowsFn, *v, *c)) };
        let mut costs = Costs { plain: Ema::default(), rows: [Ema::default(); ROWS_MAX + 1], fit: Ema::default(), draft: Ema::default() };
        // Calibration of the drafter's probabilities: kept drafts over predicted, from `prior` pseudo-trials.
        let (mut kept_sum, mut pred_sum) = (auto.prior, auto.prior);
        let (mut plain_left, mut misses) = (0usize, 0usize);
        'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
            out.tokens.push(anchor);
            if out.tokens.len() == max_new {
                break;
            }
            if plain_left > 0 || costs.plain.n == 0 {
                let tp = Instant::now();
                anchor = self.plain_tapped(cache, drafter, anchor)?;
                costs.plain.add(tp.elapsed().as_secs_f64());
                out.pass_log.push((1, 0, tp.elapsed().as_secs_f64(), 0.0));
                plain_left = plain_left.saturating_sub(1);
                out.passes += 1;
                out.chosen[0] += 1;
                continue;
            }
            let td = Instant::now();
            let c = kept_sum / pred_sum;
            let mut run = drafter.begin(anchor, &embed)?;
            let mut drafts: Vec<(u32, f32)> = vec![];
            let (mut p_run, mut expect) = (1.0f64, 1.0f64);
            // With kmin > 0 a plain step is not a candidate: the best of i >= kmin, or all that was drafted.
            let (mut best_k, mut best_rate) = if auto.kmin == 0 { (0usize, 1.0 / costs.plain.v) } else { (0usize, f64::NEG_INFINITY) };
            let per_draft = if costs.draft.n > 0 { costs.draft.v } else { 0.0 };
            while drafts.len() < kmax {
                let (tok, p) = run.next_head(drafter, &dh)?;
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
            let draft_s = td.elapsed().as_secs_f64();
            out.draft_s += draft_s;
            costs.draft.add(draft_s / drafts.len().max(1) as f64);
            out.chosen[best_k] += 1;
            if best_k == 0 {
                // The drafts are not worth a rows pass: a plain step, the drafting lost.
                let tp = Instant::now();
                anchor = self.plain_tapped(cache, drafter, anchor)?;
                let s = tp.elapsed().as_secs_f64();
                costs.plain.add(s);
                out.pass_log.push((1, 0, s, draft_s));
                out.passes += 1;
                misses += 1;
                if misses >= 2 && auto.plain_run > 0 {
                    (plain_left, misses) = (auto.plain_run, 0);
                }
                continue;
            }
            let tr = Instant::now();
            let mut rows = Vec::with_capacity(best_k + 1);
            rows.push(anchor);
            rows.extend(drafts[..best_k].iter().map(|d| d.0));
            let f = self.forward_rows(&rows, cache, &TAP_VISITS)?;
            out.passes += 1;
            let picks = host_picks(&f.logits)?;
            let a = rows[1..].iter().zip(&picks).take_while(|(d, p)| d == p).count();
            out.drafted += best_k;
            out.accepted += a;
            out.hist[a] += 1;
            // Each verified draft is a trial: those kept, and the first refused.
            for (j, d) in drafts[..best_k].iter().enumerate().take(a + 1) {
                pred_sum += d.1 as f64;
                kept_sum += (j < a) as u32 as f64;
            }
            let mut t: Vec<Tensor> = f.taps.clone();
            t.push(f.normed.clone());
            let kept = Tensor::stack(&t, 1)?.to_dtype(DType::F32)?.narrow(0, 0, a + 1)?;
            self.commit_rows(f, a + 1)?;
            drafter.append(&kept)?;
            costs.add_rows(best_k + 1, tr.elapsed().as_secs_f64());
            out.pass_log.push((best_k + 1, a, tr.elapsed().as_secs_f64(), draft_s));
            // Did the pass, drafting included, beat a plain step?
            let rate = (a + 1) as f64 / (draft_s + tr.elapsed().as_secs_f64());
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
        out.decode_s = t1.elapsed().as_secs_f64();
        Ok(out)
    }
}
