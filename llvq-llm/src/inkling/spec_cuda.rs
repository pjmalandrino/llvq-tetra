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

use super::draft::Drafter;
use super::{layers, prefill_pieces, Inkling, InklingCache};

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
            let l = self.forward(&[next], cache, false, false)?.logits;
            out.passes += 1;
            next = host_picks(&l)?[0];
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
            out.draft_s += td.elapsed().as_secs_f64();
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
            self.commit_rows(cache, f, a + 1)?;
            drafter.append(&kept)?;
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
}
