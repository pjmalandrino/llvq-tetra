//! Inkling 2 Mini's block drafter (`mtp.safetensors`), in the engine.
//!
//! The drafter, as `mtp_config` describes it (3 dense layers, a block of 8, a rank-256 recurrent head), read from the
//! checkpoint's tensors and from the offline replay `ops/inkling/drafter_replay.py`, which it follows step for step.
//! For every committed position it keeps, per layer, a context key and value made from the target's four taps
//! ([`super::ForwardOut::taps`]) mixed by `softmax(fuse_weight)`. For an anchor (the token the target just chose, at
//! position `P`), the block `[embed(anchor), mask x 7]` at positions `P..P+7` runs through the 3 layers, attending to
//! the context (a window of 1,024 on the local layers) and to the whole block. The recurrent head then walks
//! `s = 1..K`, and the served head's first maximum on row `s` plus its correction is draft `s`.
//!
//! The drafter only proposes. Whatever it drafts, the tokens a caller emits are the target's own choices: a draft
//! counts only when the target picks the same token at that row.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};

/// The drafter's shape, `mtp_config`.
#[derive(Debug, Clone)]
pub struct DraftConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub rope_theta: f64,
    pub local: Vec<usize>,
    pub window: usize,
    pub block: usize,
    pub rank: usize,
    pub eps: f64,
}

impl DraftConfig {
    /// From a checkpoint `config.json` (`mtp_config` at the top or under `text_config`).
    pub fn from_config(path: &Path) -> anyhow::Result<Self> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let m = v.get("mtp_config").or_else(|| v.get("text_config").and_then(|t| t.get("mtp_config")));
        let m = m.ok_or_else(|| anyhow::anyhow!("{}: no mtp_config", path.display()))?;
        let u = |k: &str| -> anyhow::Result<usize> {
            m[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow::anyhow!("mtp_config.{k}"))
        };
        let taps: Vec<u64> = serde_json::from_value(m["target_layer_ids"].clone())?;
        anyhow::ensure!(taps == [5, 23, 41, 48], "mtp_config.target_layer_ids {taps:?}, this drafter reads 5, 23, 41, 48");
        anyhow::ensure!(m["markov_head_type"] == "rnn_hidden", "markov_head_type {}", m["markov_head_type"]);
        Ok(Self {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim: u("head_dim")?,
            intermediate: u("intermediate_size")?,
            rope_theta: m["rope_theta"].as_f64().ok_or_else(|| anyhow::anyhow!("rope_theta"))?,
            local: serde_json::from_value(m["local_layer_ids"].clone())?,
            window: u("sliding_window_size")?,
            block: u("block_size")?,
            rank: u("markov_rank")?,
            eps: m["rms_norm_eps"].as_f64().ok_or_else(|| anyhow::anyhow!("rms_norm_eps"))?,
        })
    }
}

/// The drafter's weights and its context cache for one sequence.
pub struct Drafter {
    cfg: DraftConfig,
    w: HashMap<String, Tensor>,
    /// `softmax(fuse_weight)`, `[4, 4]` in f32: row `i` mixes the four taps for layer `i` (row 3: the head).
    alpha: Tensor,
    dtype: DType,
    dev: Device,
    /// Per layer, keys `[kv, held, hd]` (normed, rotated) and values, in `dtype`, with room past `held`.
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
    held: usize,
    /// The taps of the last committed position, `[1, 4, H]` in f32.
    last: Option<Tensor>,
}

fn rms(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let x32 = x.to_dtype(DType::F32)?;
    let ms = x32.sqr()?.mean_keepdim(D::Minus1)?;
    let y = x32.broadcast_div(&(ms + eps)?.sqrt()?)?;
    y.broadcast_mul(&w.to_dtype(DType::F32)?)?.to_dtype(x.dtype())
}

fn lin(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    x.matmul(&w.t()?)
}

impl Drafter {
    /// Load `mtp.safetensors` (BF16) on `dev`, its matrices in `dtype` (F32, F16 or BF16; norms and mixes in f32).
    pub fn load(weights: &Path, cfg: DraftConfig, dev: &Device, dtype: DType) -> anyhow::Result<Self> {
        let raw = candle_core::safetensors::load(weights, &Device::Cpu)?;
        let mut w = HashMap::new();
        for (k, t) in raw {
            let small = t.rank() == 1 || k == "fuse_weight";
            let dt = if small { DType::F32 } else { dtype };
            w.insert(k, t.to_dtype(dt)?.to_device(dev)?);
        }
        for l in 0..cfg.layers {
            for n in ["self_attn.q_proj", "self_attn.k_proj_ctx", "mlp.down_proj"] {
                anyhow::ensure!(w.contains_key(&format!("layers.{l}.{n}.weight")), "layers.{l}.{n}.weight missing");
            }
        }
        let alpha = candle_nn::ops::softmax_last_dim(&w["fuse_weight"])?;
        let (kvh, hd) = (cfg.kv_heads, cfg.head_dim);
        let empty = Tensor::zeros((kvh, 0, hd), dtype, dev)?;
        Ok(Self {
            keys: vec![empty.clone(); cfg.layers],
            values: vec![empty; cfg.layers],
            cfg,
            w,
            alpha,
            dtype,
            dev: dev.clone(),
            held: 0,
            last: None,
        })
    }

    /// Bytes of the weights on the device.
    pub fn weight_bytes(&self) -> usize {
        self.w.values().map(|t| t.elem_count() * t.dtype().size_in_bytes()).sum()
    }

    /// Bytes of the context cache.
    pub fn cache_bytes(&self) -> usize {
        self.keys.iter().chain(&self.values).map(|t| t.elem_count() * t.dtype().size_in_bytes()).sum()
    }

    /// Positions committed to the context.
    pub fn held(&self) -> usize {
        self.held
    }

    /// Forget the sequence.
    pub fn reset(&mut self) -> Result<()> {
        let e = Tensor::zeros((self.cfg.kv_heads, 0, self.cfg.head_dim), self.dtype, &self.dev)?;
        self.keys = vec![e.clone(); self.cfg.layers];
        self.values = vec![e; self.cfg.layers];
        self.held = 0;
        self.last = None;
        Ok(())
    }

    fn wt(&self, name: &str) -> &Tensor {
        self.w.get(name).unwrap_or_else(|| panic!("drafter weight {name}"))
    }

    /// `taps [T, 4, H]` mixed by row `i` of the fuse weights, then the RMS norm `norm`; `[T, H]` in `dtype`.
    fn mix(&self, taps: &Tensor, i: usize, norm: &str) -> Result<Tensor> {
        let a = self.alpha.i(i)?.reshape((1, 4, 1))?;
        let m = taps.broadcast_mul(&a)?.sum(1)?;
        rms(&m, self.wt(norm), self.cfg.eps)?.to_dtype(self.dtype)
    }

    /// The half-split rotation of `x [heads, T, hd]` at positions `p0..p0 + T`.
    fn rope(&self, x: &Tensor, p0: usize) -> Result<Tensor> {
        let (_, t, hd) = x.dims3()?;
        let half = hd / 2;
        let inv: Vec<f32> =
            (0..half).map(|i| (-(self.cfg.rope_theta.ln()) * i as f64 / half as f64).exp() as f32).collect();
        let inv = Tensor::from_vec(inv, (1, half), &self.dev)?;
        let pos = Tensor::arange(p0 as u32, (p0 + t) as u32, &self.dev)?.to_dtype(DType::F32)?.reshape((t, 1))?;
        let fr = pos.broadcast_mul(&inv)?;
        let (c, s) = (fr.cos()?.to_dtype(x.dtype())?, fr.sin()?.to_dtype(x.dtype())?);
        candle_nn::rotary_emb::rope(&x.unsqueeze(0)?.contiguous()?, &c, &s)?.squeeze(0)
    }

    /// Commit the taps `[n, 4, H]` (f32) of the next `n` positions: their context keys and values on every layer.
    pub fn append(&mut self, taps: &Tensor) -> Result<()> {
        let n = taps.dim(0)?;
        if n == 0 {
            return Ok(());
        }
        let (kvh, hd) = (self.cfg.kv_heads, self.cfg.head_dim);
        for i in 0..self.cfg.layers {
            let p = format!("layers.{i}.");
            let c = self.mix(taps, i, &format!("{p}dflare_norm.weight"))?;
            let k = lin(&c, self.wt(&format!("{p}self_attn.k_proj_ctx.weight")))?.reshape((n, kvh, hd))?;
            let v = lin(&c, self.wt(&format!("{p}self_attn.v_proj_ctx.weight")))?.reshape((n, kvh, hd))?;
            let k = rms(&k, self.wt(&format!("{p}self_attn.k_norm_ctx.weight")), self.cfg.eps)?.transpose(0, 1)?;
            let k = self.rope(&k, self.held)?;
            let v = v.transpose(0, 1)?.contiguous()?;
            self.keys[i] = Tensor::cat(&[&self.keys[i], &k], 1)?;
            self.values[i] = Tensor::cat(&[&self.values[i], &v], 1)?;
        }
        self.held += n;
        self.last = Some(taps.narrow(0, n - 1, 1)?);
        Ok(())
    }

    /// The 3 layers on the block of an anchor at position `held` whose normed embedding is `anchor_emb [1, H]`;
    /// the final normed rows `[block, H]`.
    fn block(&self, anchor_emb: &Tensor) -> Result<Tensor> {
        let c = &self.cfg;
        let (b, nh, kvh, hd) = (c.block, c.heads, c.kv_heads, c.head_dim);
        let rep = nh / kvh;
        let p0 = self.held;
        let mask = self.wt("mask_embed").to_dtype(self.dtype)?.reshape((1, c.hidden))?;
        let mut h = Tensor::cat(&[&anchor_emb.to_dtype(self.dtype)?, &mask.broadcast_as((b - 1, c.hidden))?.contiguous()?], 0)?;
        for i in 0..c.layers {
            let p = format!("layers.{i}.");
            let res = h.clone();
            let xn = rms(&h, self.wt(&format!("{p}input_layernorm.weight")), c.eps)?;
            let q = lin(&xn, self.wt(&format!("{p}self_attn.q_proj.weight")))?.reshape((b, nh, hd))?;
            let k = lin(&xn, self.wt(&format!("{p}self_attn.k_proj.weight")))?.reshape((b, kvh, hd))?;
            let v = lin(&xn, self.wt(&format!("{p}self_attn.v_proj.weight")))?.reshape((b, kvh, hd))?;
            let q = rms(&q, self.wt(&format!("{p}self_attn.q_norm.weight")), c.eps)?.transpose(0, 1)?;
            let k = rms(&k, self.wt(&format!("{p}self_attn.k_norm.weight")), c.eps)?.transpose(0, 1)?;
            let q = self.rope(&q, p0)?; // [nh, b, hd]
            let k = self.rope(&k, p0)?; // [kvh, b, hd]
            let v = v.transpose(0, 1)?.contiguous()?;
            // The context this layer sees: positions before the anchor, from `anchor - window` on a local layer.
            let lo = if c.local.contains(&i) { p0.saturating_sub(c.window) } else { 0 };
            let kc = self.keys[i].narrow(1, lo, p0 - lo)?;
            let vc = self.values[i].narrow(1, lo, p0 - lo)?;
            let keys = Tensor::cat(&[&kc, &k], 1)?.contiguous()?; // [kvh, S, hd]
            let vals = Tensor::cat(&[&vc, &v], 1)?.contiguous()?;
            // Head g * rep + j reads key head g: the query rows of a group as one matrix.
            let qg = q.contiguous()?.reshape((kvh, rep * b, hd))?;
            let s = (qg.matmul(&keys.t()?)? * (hd as f64).powf(-0.5))?;
            let pr = candle_nn::ops::softmax_last_dim(&s.to_dtype(DType::F32)?)?.to_dtype(self.dtype)?;
            let o = pr.matmul(&vals)?.reshape((nh, b, hd))?.transpose(0, 1)?.reshape((b, nh * hd))?;
            h = (res + lin(&o, self.wt(&format!("{p}self_attn.o_proj.weight")))?)?;
            let res = h.clone();
            let mn = rms(&h, self.wt(&format!("{p}post_attention_layernorm.weight")), c.eps)?;
            let g = lin(&mn, self.wt(&format!("{p}mlp.gate_proj.weight")))?;
            let u = lin(&mn, self.wt(&format!("{p}mlp.up_proj.weight")))?;
            h = (res + lin(&(candle_nn::ops::silu(&g)? * u)?, self.wt(&format!("{p}mlp.down_proj.weight")))?)?;
        }
        rms(&h, self.wt("norm.weight"), c.eps)
    }

    /// Up to `k` drafts after `anchor`, the token the target chose for position `held`. `head` maps rows `[1, H]`
    /// (f32) to logits; `embed` is the target's normed embedding of a token, `[1, H]`. Needs at least one committed
    /// position.
    pub fn draft(
        &self,
        anchor: u32,
        k: usize,
        embed: &dyn Fn(u32) -> Result<Tensor>,
        head: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Vec<u32>> {
        let c = &self.cfg;
        if k == 0 {
            return Ok(vec![]);
        }
        if k >= c.block {
            candle_core::bail!("draft: {k} drafts from a block of {}", c.block);
        }
        let last = self.last.as_ref().ok_or_else(|| candle_core::Error::msg("draft: no committed position"))?;
        let hb = self.block(&embed(anchor)?)?;
        let f_rnn = self.mix(last, c.layers, "markov_head.dflare_norm.weight")?;
        let mut state = Tensor::zeros((1, c.rank), self.dtype, &self.dev)?;
        let mut prev = anchor;
        let mut out = Vec::with_capacity(k);
        let w1 = self.wt("markov_head.markov_w1.weight");
        let (rp, rpb) = (self.wt("markov_head.rnn_proj.weight"), self.wt("markov_head.rnn_proj.bias"));
        let (ho, hob) = (self.wt("markov_head.hidden_out.weight"), self.wt("markov_head.hidden_out.bias"));
        for s in 1..=k {
            let row = hb.narrow(0, s, 1)?;
            let inp = Tensor::cat(&[&state, &w1.narrow(0, prev as usize, 1)?, &row, &f_rnn], 1)?;
            let proj = lin(&inp, rp)?.broadcast_add(&rpb.to_dtype(self.dtype)?)?;
            let g = candle_nn::ops::sigmoid(&proj.narrow(1, 0, c.rank)?)?;
            let cc = proj.narrow(1, c.rank, c.rank)?.tanh()?;
            let o = proj.narrow(1, 2 * c.rank, c.rank)?.tanh()?;
            state = ((&g * &state)? + ((1.0 - &g)? * cc)?)?;
            let delta = lin(&o, ho)?.broadcast_add(&hob.to_dtype(self.dtype)?)?;
            let x = (row + delta)?.to_dtype(DType::F32)?;
            let logits = head(&x)?;
            let t = logits.argmax_keepdim(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
            out.push(t);
            prev = t;
        }
        Ok(out)
    }

    /// The drafts of [`Self::draft`] one at a time, each with the drafter's own confidence: [`DraftRun::next`] gives
    /// draft `s` and the largest probability of the softmax of its logits. Same layers, same recurrent head; the
    /// token is the head's first maximum as `draft` takes it.
    pub fn begin(&self, anchor: u32, embed: &dyn Fn(u32) -> Result<Tensor>) -> Result<DraftRun> {
        let c = &self.cfg;
        let last = self.last.as_ref().ok_or_else(|| candle_core::Error::msg("draft: no committed position"))?;
        let hb = self.block(&embed(anchor)?)?;
        let f_rnn = self.mix(last, c.layers, "markov_head.dflare_norm.weight")?;
        let state = Tensor::zeros((1, c.rank), self.dtype, &self.dev)?;
        Ok(DraftRun { hb, f_rnn, state, prev: anchor, s: 0 })
    }
}

/// A block of drafts in progress ([`Drafter::begin`]).
pub struct DraftRun {
    hb: Tensor,
    f_rnn: Tensor,
    state: Tensor,
    prev: u32,
    s: usize,
}

impl DraftRun {
    /// Drafts made so far.
    pub fn len(&self) -> usize {
        self.s
    }

    /// Whether no draft was made yet.
    pub fn is_empty(&self) -> bool {
        self.s == 0
    }

    /// The next draft and the drafter's probability of it, `max softmax(logits)`.
    pub fn next(&mut self, d: &Drafter, head: &dyn Fn(&Tensor) -> Result<Tensor>) -> Result<(u32, f32)> {
        let c = &d.cfg;
        let s = self.s + 1;
        if s >= c.block {
            candle_core::bail!("draft: {s} drafts from a block of {}", c.block);
        }
        let w1 = d.wt("markov_head.markov_w1.weight");
        let (rp, rpb) = (d.wt("markov_head.rnn_proj.weight"), d.wt("markov_head.rnn_proj.bias"));
        let (ho, hob) = (d.wt("markov_head.hidden_out.weight"), d.wt("markov_head.hidden_out.bias"));
        let row = self.hb.narrow(0, s, 1)?;
        let inp = Tensor::cat(&[&self.state, &w1.narrow(0, self.prev as usize, 1)?, &row, &self.f_rnn], 1)?;
        let proj = lin(&inp, rp)?.broadcast_add(&rpb.to_dtype(d.dtype)?)?;
        let g = candle_nn::ops::sigmoid(&proj.narrow(1, 0, c.rank)?)?;
        let cc = proj.narrow(1, c.rank, c.rank)?.tanh()?;
        let o = proj.narrow(1, 2 * c.rank, c.rank)?.tanh()?;
        self.state = ((&g * &self.state)? + ((1.0 - &g)? * cc)?)?;
        let delta = lin(&o, ho)?.broadcast_add(&hob.to_dtype(d.dtype)?)?;
        let x = (row + delta)?.to_dtype(DType::F32)?;
        let logits = head(&x)?.to_dtype(DType::F32)?;
        let m = logits.max_keepdim(D::Minus1)?;
        let z = logits.broadcast_sub(&m)?.exp()?.sum_keepdim(D::Minus1)?;
        let t = logits.argmax_keepdim(D::Minus1)?.to_dtype(DType::F32)?;
        let v = Tensor::cat(&[&t, &z], 1)?.flatten_all()?.to_vec1::<f32>()?;
        let (tok, p) = (v[0] as u32, 1.0 / v[1]);
        self.prev = tok;
        self.s = s;
        Ok((tok, p))
    }
}

/// The knobs of `--spec-k auto` (`Inkling::greedy_auto`, CUDA): how many drafts a pass verifies, chosen pass by
/// pass. Here, out of the CUDA module, so that `inkrun` parses them on every build.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoK {
    /// Drafts a pass at most (1 to 7).
    pub kmax: usize,
    /// Drafting stops after a draft whose calibrated probability is under this.
    pub stop_p: f32,
    /// Plain steps taken in a row once two drafted passes in a row did not pay (0: never).
    pub plain_run: usize,
    /// Drafts a drafted pass keeps at least (0: a plain step may win), and drafting does not stop before.
    pub kmin: usize,
    /// The calibration's prior: `prior` kept over `prior` predicted.
    pub prior: f64,
    /// Whether a pass of `i` drafts is priced with its drafting (measured a draft) as well as its rows pass.
    pub count_draft: bool,
}

impl AutoK {
    /// The rule tuned off the card by replay of the trace job (`ops/inkling/spec_sim.py`,
    /// `docs/mesures/inkling-nuit-cuda-2026-12-12.txt` section 4): kmax 5, stop_p 0.8, no plain run, kmin 0,
    /// prior 8, drafting not priced. The rule every headline job runs (`AUTO=5,0.8,0,0,8,0`), and the default of
    /// `Auto` in `spec_sim.py` (`tuned_rule_is_the_one_default`).
    pub const TUNED: AutoK = AutoK { kmax: 5, stop_p: 0.8, plain_run: 0, kmin: 0, prior: 8.0, count_draft: false };

    /// The rule of the wide rows job of 2026-12-12 (`6b1c92f5`, `old auto` in its journal), before the tuning.
    /// `--spec-auto 6,0.25,8,0,2,0` reproduces it.
    pub const WIDE_ROWS_JOB: AutoK = AutoK { kmax: 6, stop_p: 0.25, plain_run: 8, kmin: 0, prior: 2.0, count_draft: false };

    /// `kmax,stop_p,plain_run[,kmin,prior,count_draft]`; the last three, when absent, are [`Self::TUNED`]'s.
    /// `count_draft` is `0` or `1`; any other word is refused. The ranges are the caller's to check.
    pub fn parse(v: &str) -> std::result::Result<AutoK, String> {
        let f: Vec<&str> = v.split(',').map(str::trim).collect();
        if f.len() != 3 && f.len() != 6 {
            return Err(format!("{v}: kmax,stop_p,plain_run[,kmin,prior,count_draft]"));
        }
        fn num<T: std::str::FromStr>(v: &str, name: &str, w: &str) -> std::result::Result<T, String> {
            w.parse().map_err(|_| format!("{v}: {name} {w:?} is not a number"))
        }
        let mut a = AutoK::TUNED;
        a.kmax = num(v, "kmax", f[0])?;
        a.stop_p = num(v, "stop_p", f[1])?;
        a.plain_run = num(v, "plain_run", f[2])?;
        if f.len() == 6 {
            a.kmin = num(v, "kmin", f[3])?;
            a.prior = num(v, "prior", f[4])?;
            a.count_draft = match f[5] {
                "0" => false,
                "1" => true,
                w => return Err(format!("{v}: count_draft {w:?}, 0 or 1")),
            };
        }
        Ok(a)
    }
}

impl Default for AutoK {
    fn default() -> Self {
        AutoK::TUNED
    }
}

#[cfg(test)]
mod tests {
    use super::AutoK;

    #[test]
    fn auto_k_parses_and_refuses() {
        assert_eq!(AutoK::default(), AutoK::TUNED);
        assert_eq!(AutoK::parse("5,0.8,0,0,8,0").unwrap(), AutoK::TUNED);
        assert_eq!(AutoK::parse("6,0.25,8,0,2,0").unwrap(), AutoK::WIDE_ROWS_JOB);
        assert_eq!(AutoK::parse("5,0.8,0").unwrap(), AutoK::TUNED);
        assert!(AutoK::parse("5,0.8,0,0,8,1").unwrap().count_draft);
        for bad in ["5,0.8,0,0,8,true", "5,0.8,0,0,8,2", "5,0.8,0,0,8,", "5,0.8", "5,0.8,0,0", "x,0.8,0"] {
            assert!(AutoK::parse(bad).is_err(), "{bad} accepted");
        }
    }

    /// `ops/inkling/spec_sim.py`'s `Auto` defaults to the same rule as [`AutoK::TUNED`].
    #[test]
    fn tuned_rule_is_the_one_default() {
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../ops/inkling/spec_sim.py")).expect("ops/inkling/spec_sim.py");
        let line = src.lines().find(|l| l.trim_start().starts_with("def __init__(self, kmax=")).expect("Auto.__init__ in spec_sim.py");
        let t = AutoK::TUNED;
        let want = format!(
            "def __init__(self, kmax={}, stop_p={}, plain_run={}, misses=2, kmin={}, prior={:.1}, count_draft={}",
            t.kmax,
            t.stop_p,
            t.plain_run,
            t.kmin,
            t.prior,
            if t.count_draft { "True" } else { "False" }
        );
        assert!(line.trim_start().starts_with(&want), "spec_sim.py: {line:?}, want {want:?}");
    }
}
