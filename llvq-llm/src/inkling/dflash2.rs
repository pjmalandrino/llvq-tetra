//! DFlash2, the public block drafter of Inkling 2 Mini (`incoai/Inkling-2-Mini-DFlash2` at revision 4f9088ea,
//! Apache-2.0), as a drafter of the engine ([`super::drafters::InkDrafter`]) beside the head ([`super::draft`]).
//!
//! Its specification is the offline replay `ops/inkling/dflash2_replay.py`, which this module follows step for step,
//! and which accepted 1.32 to 1.39 times the head's tokens a pass on the served file
//! (`docs/mesures/inkling-dflash2-replay-2026-12-13.txt`).
//!
//! - Context. Every committed position's four taps (the inputs of layer visits 5, 23 and 41 and the final normed state,
//!   [`super::ForwardOut::taps`]) are concatenated, projected by `fc` and normed by `hidden_norm`; each of the 5 layers
//!   projects that with its own `k_proj` (then `k_norm` and the rope at the position) and `v_proj`. The keys and values
//!   live in a ring of `window + slack` positions ([`DFlash2::set_ring_slack`]): a block reads at most the last
//!   `window - 1` positions, so a ring of that size plus a slack follows any rollback of up to `slack + 1` positions.
//! - Block. For an anchor at position `P` (the token the target chose, not fed yet), the rows
//!   `[embed(anchor), embed(mask) x 7]` at positions `P..P+7`, both embeddings the target's normed ones (mask id
//!   200,056), go through the 5 layers. Each layer: RMS norm, a grouped dynamic causal convolution of 2 taps over the
//!   block's rows (groups of 16 channels, a base kernel plus a projection of the normed input), the attention
//!   (non-causal: row `j` reads the context positions `t < P` with `P + j - t < window` and the whole block), the
//!   convolution of the output, the residual; then the same around the MLP. The final norm gives 8 rows.
//! - Selector. Rows 1..7 go through the target's head before its softcap; the 16 largest logits of each row are its
//!   candidates (over the 200,058 rows of the valid vocabulary, the head's width). Slot `s`'s score of candidate `c`
//!   is its logit plus `<A[prev] * W h_s, B[c]>` (rank 256, `A` and `B` the predecessor and successor codebooks, `prev`
//!   the anchor at slot 1 and the token chosen before after), softcapped at 30 after that correction as the config's
//!   `selector_softcap_mode` `after_correction` asks; greedy takes the first maximum. The draft's probability is the
//!   softmax of the 16 capped scores at the pick.
//!
//! One chain costs one device pass (the 5 layers on 8 rows, the head on 7 rows, a two-stage top-k, the codebook
//! products of every pair of consecutive candidates) and one read of 2,016 floats to the host; the walk over the 7
//! slots then runs on the host, so [`InkDrafter::next_draft`] costs no device work.
//!
//! The drafter only proposes: whatever it drafts, the tokens a caller emits are the target's own choices.
//!
//! Provenance. This module is my own Rust, adapted from the MIT reference `z-lab/dflash` `dflash/model.py` (commit
//! 1a3834c3, Copyright (c) 2026 Z Lab, MIT License) through the replay: the layer order, the convolution
//! (`_grouped_dynamic_convolve`) and the selector walk (`CandidateSelector.select`). The `after_correction` softcap,
//! the valid vocabulary and the normed embeddings follow the publisher's `sglang_inkling_dflash2.py` (Apache-2.0) and
//! SGLang's `srt/models/dflash.py` and `srt/models/inkling2.py` (Apache-2.0), read and not copied. The notices are in
//! `NOTICE` at the repository's root. The weights are not redistributed.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};

use super::draft::DrafterMark;
use super::drafters::{InkDrafter, InkFns};

/// The target layers whose features the drafter reads (`dflash_config.target_layer_ids`), the same four taps as the
/// head's.
pub const TAP_LAYERS: [u64; 4] = [5, 23, 41, 48];

/// Positions the ring holds past the window by default: a rollback of up to this many positions plus one keeps the
/// context whole.
pub const RING_SLACK: usize = 512;

/// Width of the first stage of the top-k: the logits are cut in chunks of this many, and the candidates are sought in
/// the `top_k` chunks of largest maximum only (they hold every one of the `top_k` largest logits). 391 chunks for
/// 200,058 logits: no sort of the top-k is wider than 512.
const CHUNK: usize = 512;

/// The drafter's shape, its `config.json`.
#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub rope_theta: f64,
    pub eps: f64,
    /// The sliding window of the attention over the context (2,048).
    pub window: usize,
    /// Rows of a block: the anchor and `block - 1` masks (8).
    pub block: usize,
    /// Taps of the dynamic convolution (2) and channels a group (16).
    pub conv_taps: usize,
    pub conv_group: usize,
    /// Candidates a slot (16) and rank of the bilinear term (256).
    pub top_k: usize,
    pub rank: usize,
    /// The selector's softcap (30) and its place: `true` after the bilinear correction (`after_correction`, the
    /// Inkling config's), `false` on the logits before it (`before_correction`, the MIT reference's).
    pub softcap: f32,
    pub cap_after: bool,
    /// The mask token, embedded by the target (200,056).
    pub mask_id: u32,
    /// Rows of the two codebooks (the padded vocabulary, 201,024).
    pub vocab_rows: usize,
}

impl DFlash2Config {
    /// From the drafter's `config.json`. Refuses another architecture than the one this module computes: other taps,
    /// a causal or a full-attention layer, another activation or rope, another softcap mode.
    pub fn from_config(path: &Path) -> anyhow::Result<Self> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let d = v.get("dflash_config").ok_or_else(|| anyhow::anyhow!("{}: no dflash_config", path.display()))?;
        let u = |o: &serde_json::Value, k: &str| -> anyhow::Result<usize> {
            o[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow::anyhow!("{}: {k}", path.display()))
        };
        let f = |o: &serde_json::Value, k: &str| -> anyhow::Result<f64> {
            o[k].as_f64().ok_or_else(|| anyhow::anyhow!("{}: {k}", path.display()))
        };
        let taps: Vec<u64> = serde_json::from_value(d["target_layer_ids"].clone())?;
        anyhow::ensure!(taps == TAP_LAYERS, "dflash_config.target_layer_ids {taps:?}, this drafter reads {TAP_LAYERS:?}");
        anyhow::ensure!(v["is_causal"] == false, "is_causal {}: DFlash2's attention is non-causal", v["is_causal"]);
        let kinds: Vec<String> = serde_json::from_value(v["layer_types"].clone())?;
        anyhow::ensure!(kinds.iter().all(|k| k == "sliding_attention"), "layer_types {kinds:?}: sliding_attention only");
        anyhow::ensure!(v["hidden_act"] == "silu", "hidden_act {}", v["hidden_act"]);
        anyhow::ensure!(v["rope_parameters"]["rope_type"] == "default", "rope_type {}", v["rope_parameters"]["rope_type"]);
        let cap_after = match d["selector_softcap_mode"].as_str() {
            Some("after_correction") => true,
            Some("before_correction") => false,
            m => anyhow::bail!("selector_softcap_mode {m:?}: after_correction or before_correction"),
        };
        let cfg = Self {
            hidden: u(&v, "hidden_size")?,
            layers: u(&v, "num_hidden_layers")?,
            heads: u(&v, "num_attention_heads")?,
            kv_heads: u(&v, "num_key_value_heads")?,
            head_dim: u(&v, "head_dim")?,
            intermediate: u(&v, "intermediate_size")?,
            rope_theta: f(&v["rope_parameters"], "rope_theta")?,
            eps: f(&v, "rms_norm_eps")?,
            window: u(&v, "sliding_window")?,
            block: u(d, "block_size")?,
            conv_taps: u(d, "conv_kernel_size")?,
            conv_group: u(d, "conv_group_size")?,
            top_k: u(d, "selector_top_k")?,
            rank: u(d, "selector_rank")?,
            softcap: f(d, "final_logit_softcapping")? as f32,
            cap_after,
            mask_id: u(d, "mask_token_id")? as u32,
            vocab_rows: u(&v, "vocab_size")?,
        };
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.layers >= 1, "num_hidden_layers {}", self.layers);
        anyhow::ensure!(self.kv_heads >= 1 && self.heads >= 1, "{} heads, {} key heads", self.heads, self.kv_heads);
        anyhow::ensure!(self.heads.is_multiple_of(self.kv_heads), "{} heads over {} key heads", self.heads, self.kv_heads);
        anyhow::ensure!(self.head_dim >= 2 && self.head_dim.is_multiple_of(2), "head_dim {}: even, for the rope", self.head_dim);
        anyhow::ensure!(self.conv_group >= 1, "conv_group_size {}", self.conv_group);
        anyhow::ensure!(self.hidden.is_multiple_of(self.conv_group), "hidden {} over groups of {}", self.hidden, self.conv_group);
        anyhow::ensure!(self.conv_taps >= 1, "conv_kernel_size {}", self.conv_taps);
        anyhow::ensure!(self.block >= 2 && self.window >= self.block, "block {}, window {}", self.block, self.window);
        anyhow::ensure!(self.top_k >= 1 && self.top_k <= CHUNK, "selector_top_k {}", self.top_k);
        anyhow::ensure!(self.softcap > 0.0, "final_logit_softcapping {}", self.softcap);
        Ok(())
    }
}

/// [`DFlash2::check_target`] on a config.
fn check_target(c: &DFlash2Config, hidden: usize, vocab: usize) -> anyhow::Result<()> {
    anyhow::ensure!(c.hidden == hidden, "DFlash2 hidden_size {}: the target's is {hidden}", c.hidden);
    anyhow::ensure!(c.vocab_rows >= vocab, "DFlash2 vocab_size {}: under the target's {vocab} tokens", c.vocab_rows);
    anyhow::ensure!((c.mask_id as usize) < vocab, "DFlash2 mask_token_id {}: outside the target's {vocab} tokens", c.mask_id);
    Ok(())
}

/// Every weight name the drafter reads, by layer: all are read by every commit or every chain, so a file without one
/// cannot draft and is refused at load (as the head's, audit S25).
pub fn weight_names(cfg: &DFlash2Config) -> Vec<String> {
    let mut v: Vec<String> = [
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ]
    .map(String::from)
    .into();
    for l in 0..cfg.layers {
        for n in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "attention_conv.base_kernel",
            "attention_conv.kernel_projection.weight",
            "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            v.push(format!("layers.{l}.{n}"));
        }
    }
    v
}

/// The shape each weight must have.
fn weight_shape(cfg: &DFlash2Config, name: &str) -> Vec<usize> {
    let (h, nh, kv, hd, i, r) = (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.intermediate, cfg.rank);
    let g = h / cfg.conv_group;
    let tail = name.rsplit_once("layers.").map_or(name, |(_, t)| t.split_once('.').map_or(t, |x| x.1));
    match tail {
        "fc.weight" => vec![h, 4 * h],
        "hidden_norm.weight" | "norm.weight" | "input_layernorm.weight" | "post_attention_layernorm.weight" => vec![h],
        "candidate_selector.hidden_projection.weight" => vec![r, h],
        "candidate_selector.predecessor_codebook" | "candidate_selector.successor_codebook" => vec![cfg.vocab_rows, r],
        "attention_conv.base_kernel" | "mlp_conv.base_kernel" => vec![2, cfg.conv_taps, h],
        "attention_conv.kernel_projection.weight" | "mlp_conv.kernel_projection.weight" => vec![2 * cfg.conv_taps * g, h],
        "self_attn.q_proj.weight" => vec![nh * hd, h],
        "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => vec![kv * hd, h],
        "self_attn.o_proj.weight" => vec![h, nh * hd],
        "self_attn.q_norm.weight" | "self_attn.k_norm.weight" => vec![hd],
        "mlp.gate_proj.weight" | "mlp.up_proj.weight" => vec![i, h],
        "mlp.down_proj.weight" => vec![h, i],
        _ => vec![],
    }
}

/// The dtype a weight is kept in: the norms and the selector's projection in f32, the rest in the drafter's dtype.
fn kept_dtype(name: &str, rank: usize, dtype: DType) -> DType {
    if rank == 1 || name == "candidate_selector.hidden_projection.weight" {
        DType::F32
    } else {
        dtype
    }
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

/// candle's half-split rope on `x [heads, T, hd]` with tables `[T, hd/2]`.
fn rope(x: &Tensor, c: &Tensor, s: &Tensor) -> Result<Tensor> {
    candle_nn::rotary_emb::rope(&x.unsqueeze(0)?.contiguous()?, c, s)?.squeeze(0)
}

/// The walk of one chain, on the host: per slot the candidates, their logits, and the codebook term of every pair of
/// a slot's predecessor and candidate.
#[derive(Debug, Clone)]
struct Walk {
    k: usize,
    /// `[slots, k]`: the candidates' logits before any softcap.
    unary: Vec<f32>,
    /// `[slots, k]`: the candidates.
    cand: Vec<u32>,
    /// `[slots, k, k]`: slot `s`, predecessor `i` (the anchor, row 0, at slot 0; candidate `i` of slot `s - 1` after),
    /// candidate `j`.
    pair: Vec<f32>,
    /// Slots walked, and the candidate index chosen at the last.
    s: usize,
    prev: usize,
}

impl Walk {
    fn slots(&self) -> usize {
        self.cand.len() / self.k
    }

    /// Slot `s`'s scores under the softcap `cap` (`after`: on the corrected score; else on the logit before the
    /// correction), the predecessor the last candidate chosen (the anchor at slot 0).
    fn scores(&self, cap: f32, after: bool) -> Vec<f32> {
        let (k, s) = (self.k, self.s);
        let row = if s == 0 { 0 } else { self.prev };
        let capf = |x: f32| (x / cap).tanh() * cap;
        (0..k)
            .map(|j| {
                let (u, b) = (self.unary[s * k + j], self.pair[(s * k + row) * k + j]);
                if after {
                    capf(u + b)
                } else {
                    capf(u) + b
                }
            })
            .collect()
    }

    /// Slot `s`'s pick: the first maximum of its scores, and the softmax of the scores at it.
    fn step(&mut self, cap: f32, after: bool) -> (u32, f32) {
        let (k, s) = (self.k, self.s);
        let scores = self.scores(cap, after);
        let best = crate::decode::first_max(&scores) as usize;
        let m = scores[best];
        let z: f32 = scores.iter().map(|&x| (x - m).exp()).sum();
        self.prev = best;
        self.s += 1;
        (self.cand[s * k + best], 1.0 / z)
    }

    /// Sampled decoding: slot `s`'s draft drawn from the softmax of its scores at `s`'s temperature over the slot's
    /// candidates ([`crate::decode::sample::q_sparse`]), the candidate drawn the next slot's predecessor.
    fn step_sampled(&mut self, cap: f32, after: bool, sm: &mut crate::repl::Sampler) -> Result<crate::decode::Draft> {
        let (k, s) = (self.k, self.s);
        let scores = self.scores(cap, after);
        let cands = &self.cand[s * k..(s + 1) * k];
        let d = crate::decode::phases::timed(crate::decode::phases::Phase::DraftQ, || {
            crate::decode::sample::draw_draft(crate::decode::sample::q_sparse(cands, &scores, sm.temp)?, sm)
        })?;
        self.prev = cands.iter().position(|&c| c == d.token).expect("a draft among the slot's candidates");
        self.s += 1;
        Ok(d)
    }
}

/// DFlash2's weights and its context ring for one sequence.
pub struct DFlash2 {
    cfg: DFlash2Config,
    w: HashMap<String, Tensor>,
    dtype: DType,
    dev: Device,
    /// The rope's inverse frequencies `[1, hd/2]`, f32.
    inv: Tensor,
    /// Ring of positions: `window + slack`.
    cap: usize,
    /// Per layer, keys `[kv, cap, hd]` (normed, rotated at their positions) and values: position `p` at slot `p % cap`.
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
    held: usize,
    /// The lowest position whose ring slot no append has overwritten since: the highest `held - cap` any append
    /// reached in this context. A rollback whose first block reads below it is refused (audit 2026-12-13 A3).
    floor: usize,
    /// This context's number ([`super::draft::next_context`]).
    seq: u64,
    /// The target's normed embedding of the mask token, `[block - 1, H]` in `dtype`, taken at the first chain.
    mask_rows: Option<Tensor>,
    walk: Option<Walk>,
}

impl DFlash2 {
    /// Load `model.safetensors` (BF16) on `dev`, its matrices in `dtype` (F32, F16 or BF16; the norms and the selector's
    /// projection in f32). One tensor at a time from the mapped file, each BF16 value converted on the host as
    /// candle's `to_dtype` converts it, so the weights are those of [`Self::from_tensors`].
    pub fn load(weights: &Path, cfg: DFlash2Config, dev: &Device, dtype: DType) -> anyhow::Result<Self> {
        // SAFETY: the file is read only and not modified while mapped (a checkpoint file of this process).
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(weights)? };
        let mut w = HashMap::new();
        let names: Vec<String> = st.tensors().into_iter().map(|(k, _)| k).collect();
        for k in names {
            let v = st.get(&k)?;
            let shape = v.shape().to_vec();
            anyhow::ensure!(format!("{:?}", v.dtype()) == "BF16", "{k}: {:?}, the drafter file is BF16", v.dtype());
            let b16 = v.data().chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]));
            let t = match kept_dtype(&k, shape.len(), dtype) {
                DType::F32 => Tensor::from_vec(b16.map(|x| x.to_f32()).collect::<Vec<f32>>(), shape, &Device::Cpu)?,
                DType::F16 => Tensor::from_vec(b16.map(|x| half::f16::from_f32(x.to_f32())).collect::<Vec<_>>(), shape, &Device::Cpu)?,
                DType::BF16 => Tensor::from_vec(b16.collect::<Vec<_>>(), shape, &Device::Cpu)?,
                d => anyhow::bail!("drafter weights in {d:?}: F32, F16 or BF16"),
            };
            w.insert(k, t.to_device(dev)?);
        }
        Self::from_weights(w, cfg, dev, dtype)
    }

    /// The drafter from its tensors by name, as `model.safetensors` holds them.
    pub fn from_tensors(raw: HashMap<String, Tensor>, cfg: DFlash2Config, dev: &Device, dtype: DType) -> anyhow::Result<Self> {
        let mut w = HashMap::new();
        for (k, t) in raw {
            let dt = kept_dtype(&k, t.rank(), dtype);
            w.insert(k, t.to_dtype(dt)?.to_device(dev)?);
        }
        Self::from_weights(w, cfg, dev, dtype)
    }

    fn from_weights(w: HashMap<String, Tensor>, cfg: DFlash2Config, dev: &Device, dtype: DType) -> anyhow::Result<Self> {
        cfg.check()?;
        // Every name the drafter reads, checked here: a file without one is refused by name at load.
        let missing: Vec<String> = weight_names(&cfg).into_iter().filter(|n| !w.contains_key(n)).collect();
        anyhow::ensure!(missing.is_empty(), "DFlash2 weights missing: {}", missing.join(", "));
        for n in weight_names(&cfg) {
            let want = weight_shape(&cfg, &n);
            anyhow::ensure!(w[&n].dims() == want.as_slice(), "DFlash2 weight {n}: shape {:?}, the config makes {want:?}", w[&n].dims());
        }
        let half = cfg.head_dim / 2;
        let inv: Vec<f32> = (0..half).map(|i| (-(cfg.rope_theta.ln()) * i as f64 / half as f64).exp() as f32).collect();
        let mut d = Self {
            inv: Tensor::from_vec(inv, (1, half), dev)?,
            cap: 0,
            keys: vec![],
            values: vec![],
            held: 0,
            floor: 0,
            seq: super::draft::next_context(),
            mask_rows: None,
            walk: None,
            cfg,
            w,
            dtype,
            dev: dev.clone(),
        };
        d.set_ring_slack(RING_SLACK)?;
        Ok(d)
    }

    /// The ring holds `window + slack` positions: a rollback of up to `slack + 1` positions keeps the context whole,
    /// a deeper one is refused. Refused while the context holds positions.
    pub fn set_ring_slack(&mut self, slack: usize) -> Result<()> {
        if self.held != 0 {
            candle_core::bail!("set_ring_slack: the context holds {} positions; reset first", self.held);
        }
        self.cap = self.cfg.window + slack;
        let z = || Tensor::zeros((self.cfg.kv_heads, self.cap, self.cfg.head_dim), self.dtype, &self.dev);
        self.keys = (0..self.cfg.layers).map(|_| z()).collect::<Result<_>>()?;
        self.values = (0..self.cfg.layers).map(|_| z()).collect::<Result<_>>()?;
        Ok(())
    }

    /// The drafter's shape.
    pub fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    /// Refused when this drafter was not made for a target of `hidden` channels and a vocabulary of `vocab` tokens
    /// (unpadded): its taps' width, its selector's codebooks over the vocabulary, its mask token inside it. Checked
    /// at load, so a mismatched file is refused there by name and not at the first request (audit 2026-12-13 A6).
    pub fn check_target(&self, hidden: usize, vocab: usize) -> anyhow::Result<()> {
        check_target(&self.cfg, hidden, vocab)
    }

    /// Wait for the drafter's device to finish its queued work.
    pub fn device_sync(&self) -> Result<()> {
        self.dev.synchronize()
    }

    fn wt(&self, name: &str) -> &Tensor {
        self.w.get(name).unwrap_or_else(|| panic!("DFlash2 weight {name}, not among the names `weight_names` checks at load"))
    }

    /// The rope's tables for positions `p0..p0 + t`, `[t, hd/2]` in `dtype`.
    fn rope_tables(&self, p0: usize, t: usize) -> Result<(Tensor, Tensor)> {
        let pos = Tensor::arange(p0 as u32, (p0 + t) as u32, &self.dev)?.to_dtype(DType::F32)?.reshape((t, 1))?;
        let fr = pos.broadcast_mul(&self.inv)?;
        Ok((fr.cos()?.to_dtype(self.dtype)?, fr.sin()?.to_dtype(self.dtype)?))
    }

    /// Write `x [kv, n, hd]` (positions `p0..p0 + n`, `n <= cap`) into the ring `buf` at their slots.
    fn ring_put(&self, buf: &Tensor, p0: usize, x: &Tensor) -> Result<()> {
        let n = x.dim(1)?;
        let s0 = p0 % self.cap;
        let first = n.min(self.cap - s0);
        buf.slice_set(&x.narrow(1, 0, first)?.contiguous()?, 1, s0)?;
        if first < n {
            buf.slice_set(&x.narrow(1, first, n - first)?.contiguous()?, 1, 0)?;
        }
        Ok(())
    }

    /// Positions `lo..lo + n` of the ring `buf` (`n <= cap`, all among the last `cap` committed), `[kv, n, hd]`.
    fn ring_get(&self, buf: &Tensor, lo: usize, n: usize) -> Result<Tensor> {
        let s0 = lo % self.cap;
        let first = n.min(self.cap - s0);
        if first == n {
            return buf.narrow(1, s0, n);
        }
        Tensor::cat(&[&buf.narrow(1, s0, first)?, &buf.narrow(1, 0, n - first)?], 1)
    }

    /// Commit the taps `[n, 4, H]` (f32) of the next `n` positions: their context keys and values on every layer. Of
    /// a commit longer than the ring, the positions no block can read again are skipped.
    pub fn append(&mut self, taps: &Tensor) -> Result<()> {
        let n = taps.dim(0)?;
        if n == 0 {
            return Ok(());
        }
        let c = &self.cfg;
        let (h, kv, hd) = (c.hidden, c.kv_heads, c.head_dim);
        let skip = n.saturating_sub(self.cap);
        let m = n - skip;
        let p0 = self.held + skip;
        let x = taps.narrow(0, skip, m)?.reshape((m, 4 * h))?.to_dtype(self.dtype)?;
        let th = rms(&lin(&x, self.wt("fc.weight"))?, self.wt("hidden_norm.weight"), c.eps)?;
        let (cs, sn) = self.rope_tables(p0, m)?;
        for i in 0..c.layers {
            let p = format!("layers.{i}.self_attn.");
            let k = lin(&th, self.wt(&format!("{p}k_proj.weight")))?.reshape((m, kv, hd))?;
            let k = rms(&k, self.wt(&format!("{p}k_norm.weight")), c.eps)?.transpose(0, 1)?;
            let k = rope(&k, &cs, &sn)?;
            let v = lin(&th, self.wt(&format!("{p}v_proj.weight")))?.reshape((m, kv, hd))?.transpose(0, 1)?.contiguous()?;
            self.ring_put(&self.keys[i], p0, &k)?;
            self.ring_put(&self.values[i], p0, &v)?;
        }
        self.held += n;
        self.floor = self.floor.max(self.held.saturating_sub(self.cap));
        self.walk = None;
        Ok(())
    }

    /// The grouped dynamic causal convolution of `x [b, H]` over its rows: row `r` is
    /// `sum_off (base[off] + dyn[r, off]) * x[r - off]` (zero above the first row), `dyn [b, taps, G]` one value a group
    /// of `conv_group` channels, `base [taps, H]`.
    fn conv(&self, x: &Tensor, dynk: &Tensor, base: &Tensor) -> Result<Tensor> {
        let (b, h) = x.dims2()?;
        let gs = self.cfg.conv_group;
        let g = h / gs;
        let mut out: Option<Tensor> = None;
        for off in 0..self.cfg.conv_taps.min(b) {
            let vals = if off == 0 {
                x.clone()
            } else {
                Tensor::cat(&[&Tensor::zeros((off, h), x.dtype(), x.device())?, &x.narrow(0, 0, b - off)?], 0)?
            };
            let d = dynk.i((.., off))?.contiguous()?.reshape((b, g, 1))?.broadcast_as((b, g, gs))?.contiguous()?.reshape((b, h))?;
            let coef = d.broadcast_add(&base.i(off)?.unsqueeze(0)?)?;
            let t = (coef * vals)?;
            out = Some(match out {
                None => t,
                Some(o) => (o + t)?,
            });
        }
        out.ok_or_else(|| candle_core::Error::msg("a convolution of no tap"))
    }

    /// The 5 layers on the block of an anchor at position `held` whose normed embedding is `anchor_emb [1, H]`; the
    /// final normed rows `[block, H]` in `dtype`.
    fn block_rows(&self, anchor_emb: &Tensor) -> Result<Tensor> {
        let c = &self.cfg;
        let (b, nh, kv, hd, h) = (c.block, c.heads, c.kv_heads, c.head_dim, c.hidden);
        let rep = nh / kv;
        let g = h / c.conv_group;
        let p0 = self.held;
        let mask_rows = self.mask_rows.as_ref().ok_or_else(|| candle_core::Error::msg("DFlash2: no mask row (a chain starts it)"))?;
        let mut x_h = Tensor::cat(&[&anchor_emb.to_dtype(self.dtype)?, mask_rows], 0)?;
        let (cs, sn) = self.rope_tables(p0, b)?;
        // The context a block reads: the positions row 0 sees, `lo..p0`; row `j` also hides position `t` when
        // `p0 + j - t >= window`, the first positions of that range.
        let lo = (p0 + 1).saturating_sub(c.window);
        let n = p0 - lo;
        let mask = if n > 0 && lo + c.window < p0 + b {
            let mut m = vec![0f32; b * (n + b)];
            for j in 0..b {
                for col in 0..n {
                    if lo + col + c.window <= p0 + j {
                        m[j * (n + b) + col] = f32::NEG_INFINITY;
                    }
                }
            }
            Some(Tensor::from_vec(m, (b, n + b), &self.dev)?)
        } else {
            None
        };
        let scale = (hd as f64).powf(-0.5);
        for i in 0..c.layers {
            let p = format!("layers.{i}.");
            let res = x_h.clone();
            let x = rms(&x_h, self.wt(&format!("{p}input_layernorm.weight")), c.eps)?;
            let ka = lin(&x, self.wt(&format!("{p}attention_conv.kernel_projection.weight")))?.reshape((b, 2, c.conv_taps, g))?;
            let base = self.wt(&format!("{p}attention_conv.base_kernel"));
            let x = self.conv(&x, &ka.i((.., 0))?, &base.i(0)?)?;
            let q = lin(&x, self.wt(&format!("{p}self_attn.q_proj.weight")))?.reshape((b, nh, hd))?;
            let q = rms(&q, self.wt(&format!("{p}self_attn.q_norm.weight")), c.eps)?.transpose(0, 1)?;
            let k = lin(&x, self.wt(&format!("{p}self_attn.k_proj.weight")))?.reshape((b, kv, hd))?;
            let k = rms(&k, self.wt(&format!("{p}self_attn.k_norm.weight")), c.eps)?.transpose(0, 1)?;
            let v = lin(&x, self.wt(&format!("{p}self_attn.v_proj.weight")))?.reshape((b, kv, hd))?.transpose(0, 1)?;
            let (q, k) = (rope(&q, &cs, &sn)?, rope(&k, &cs, &sn)?); // [nh, b, hd], [kv, b, hd]
            let (keys, vals) = if n == 0 {
                (k.contiguous()?, v.contiguous()?)
            } else {
                (
                    Tensor::cat(&[&self.ring_get(&self.keys[i], lo, n)?, &k], 1)?.contiguous()?,
                    Tensor::cat(&[&self.ring_get(&self.values[i], lo, n)?, &v], 1)?.contiguous()?,
                )
            };
            // Head `g * rep + j` reads key head `g`: the query rows of a group as one matrix.
            let qg = q.contiguous()?.reshape((kv, rep * b, hd))?;
            let s = (qg.matmul(&keys.t()?)?.to_dtype(DType::F32)? * scale)?;
            let s = match &mask {
                None => s,
                Some(m) => s.reshape((kv, rep, b, n + b))?.broadcast_add(m)?.reshape((kv, rep * b, n + b))?,
            };
            let pr = candle_nn::ops::softmax_last_dim(&s)?.to_dtype(self.dtype)?;
            let o = pr.matmul(&vals)?.reshape((nh, b, hd))?.transpose(0, 1)?.reshape((b, nh * hd))?;
            let o = lin(&o, self.wt(&format!("{p}self_attn.o_proj.weight")))?;
            x_h = (res + self.conv(&o, &ka.i((.., 1))?, &base.i(1)?)?)?;
            let res = x_h.clone();
            let x = rms(&x_h, self.wt(&format!("{p}post_attention_layernorm.weight")), c.eps)?;
            let km = lin(&x, self.wt(&format!("{p}mlp_conv.kernel_projection.weight")))?.reshape((b, 2, c.conv_taps, g))?;
            let base = self.wt(&format!("{p}mlp_conv.base_kernel"));
            let x = self.conv(&x, &km.i((.., 0))?, &base.i(0)?)?;
            let gt = lin(&x, self.wt(&format!("{p}mlp.gate_proj.weight")))?;
            let up = lin(&x, self.wt(&format!("{p}mlp.up_proj.weight")))?;
            let m = lin(&(candle_nn::ops::silu(&gt)? * up)?, self.wt(&format!("{p}mlp.down_proj.weight")))?;
            x_h = (res + self.conv(&m, &km.i((.., 1))?, &base.i(1)?)?)?;
        }
        rms(&x_h, self.wt("norm.weight"), c.eps)
    }

    /// The `top_k` largest logits of each row of `logits [r, V]` f32 and their columns (as f32, exact below 2^24):
    /// `(columns, values)`, both `[r, top_k]`, by decreasing value. Two stages on the device: the maxima of chunks of
    /// [`CHUNK`] columns, the `top_k` chunks of largest maximum (which hold every one of the `top_k` largest logits),
    /// then a sort of those chunks' columns.
    fn top_k(&self, logits: &Tensor) -> Result<(Tensor, Tensor)> {
        let (r, v) = logits.dims2()?;
        let k = self.cfg.top_k;
        if v < k {
            candle_core::bail!("DFlash2: {v} logits a row, the selector keeps {k}");
        }
        let nc = v.div_ceil(CHUNK);
        let vp = nc * CHUNK;
        let lp = if vp > v {
            Tensor::cat(&[logits, &Tensor::full(f32::NEG_INFINITY, (r, vp - v), logits.device())?], 1)?
        } else {
            logits.clone()
        };
        let l3 = lp.reshape((r, nc, CHUNK))?;
        let kc = k.min(nc);
        let kk = k.min(CHUNK);
        // Every sort is at most CHUNK wide: candle's Metal arg_sort is wrong past about 1,024 columns (a sort of 4,096
        // gave chunk starts and zeros, found on 2026-12-13 with real weights on Metal; the fixture's 512 passed).
        let chunks = l3.max(D::Minus1)?.arg_sort_last_dim(false)?.narrow(1, 0, kc)?.contiguous()?; // [r, kc] u32
        let idx = chunks.unsqueeze(2)?.broadcast_as((r, kc, CHUNK))?.contiguous()?;
        let vals = l3.gather(&idx, 1)?.contiguous()?; // [r, kc, CHUNK]
        let within = vals.arg_sort_last_dim(false)?.narrow(2, 0, kk)?.contiguous()?; // [r, kc, kk] u32
        let v1 = vals.gather(&within, 2)?.reshape((r, kc * kk))?.contiguous()?;
        let base = (chunks.to_dtype(DType::F32)? * CHUNK as f64)?.unsqueeze(2)?.broadcast_as((r, kc, kk))?.contiguous()?;
        let cols = (within.to_dtype(DType::F32)? + base)?.reshape((r, kc * kk))?.contiguous()?;
        let order = v1.arg_sort_last_dim(false)?.narrow(1, 0, k)?.contiguous()?;
        Ok((cols.gather(&order, 1)?, v1.gather(&order, 1)?))
    }

    /// The selector's inputs of a chain: from the block's rows 1.. `hid [r, H]` (f32), their logits before the softcap
    /// `logits [r, V]` (f32) and the anchor, the candidates, their logits and the codebook term of every pair, read
    /// to the host in one transfer.
    fn select(&self, hid: &Tensor, logits: &Tensor, anchor: u32) -> Result<Walk> {
        let c = &self.cfg;
        let (r, v) = logits.dims2()?;
        if v > c.vocab_rows {
            candle_core::bail!("DFlash2: a head of {v} rows, the codebooks hold {}", c.vocab_rows);
        }
        if anchor as usize >= c.vocab_rows {
            candle_core::bail!("DFlash2: anchor {anchor} past the codebooks' {} rows", c.vocab_rows);
        }
        let (k, rk) = (c.top_k, c.rank);
        let (cols, unary) = self.top_k(logits)?;
        let cand = cols.to_dtype(DType::U32)?;
        let hp = lin(hid, self.wt("candidate_selector.hidden_projection.weight"))?; // [r, R] f32
        let prev = Tensor::cat(&[&Tensor::new(&[anchor], &self.dev)?, &cand.narrow(0, 0, r - 1)?.flatten_all()?], 0)?;
        let pm = self.wt("candidate_selector.predecessor_codebook").index_select(&prev, 0)?.to_dtype(DType::F32)?;
        let first = pm.narrow(0, 0, 1)?.broadcast_as((k, rk))?.unsqueeze(0)?;
        let a = if r > 1 { Tensor::cat(&[&first, &pm.narrow(0, 1, (r - 1) * k)?.reshape((r - 1, k, rk))?], 0)? } else { first.contiguous()? };
        let a = a.broadcast_mul(&hp.unsqueeze(1)?)?.contiguous()?;
        let sm = self.wt("candidate_selector.successor_codebook").index_select(&cand.flatten_all()?, 0)?.to_dtype(DType::F32)?.reshape((r, k, rk))?;
        let pair = a.matmul(&sm.transpose(1, 2)?.contiguous()?)?; // [r, k, k]
        let all = Tensor::cat(&[&unary.flatten_all()?, &cols.flatten_all()?, &pair.flatten_all()?], 0)?.to_vec1::<f32>()?;
        let (u, rest) = all.split_at(r * k);
        let (cl, pr) = rest.split_at(r * k);
        Ok(Walk { k, unary: u.to_vec(), cand: cl.iter().map(|&x| x as u32).collect(), pair: pr.to_vec(), s: 0, prev: 0 })
    }

    /// Start a chain after `anchor`, the token the target chose for position [`Self::held`]: the block's 5 layers, the
    /// head (`uncapped`, `[rows, H]` f32 to logits before the softcap) and the selector's inputs. `embed` is the
    /// target's normed embedding of a token, `[1, H]`.
    pub fn begin(&mut self, anchor: u32, embed: &dyn Fn(u32) -> Result<Tensor>, uncapped: &dyn Fn(&Tensor) -> Result<Tensor>) -> Result<()> {
        let b = self.cfg.block;
        if self.mask_rows.is_none() {
            let m = embed(self.cfg.mask_id)?.to_dtype(self.dtype)?;
            self.mask_rows = Some(m.broadcast_as((b - 1, self.cfg.hidden))?.contiguous()?);
        }
        let hb = self.block_rows(&embed(anchor)?)?;
        let hid = hb.narrow(0, 1, b - 1)?.to_dtype(DType::F32)?;
        let logits = uncapped(&hid)?.to_dtype(DType::F32)?;
        self.walk = Some(self.select(&hid, &logits, anchor)?);
        Ok(())
    }

    /// The chain's next draft and the drafter's probability of it; host work only.
    pub fn next_draft_host(&mut self) -> Result<(u32, f32)> {
        let (cap, after) = (self.cfg.softcap, self.cfg.cap_after);
        let w = self.walk.as_mut().ok_or_else(|| candle_core::Error::msg("DFlash2: a draft before a chain"))?;
        if w.s >= w.slots() {
            candle_core::bail!("DFlash2: {} drafts from a block of {}", w.s + 1, w.slots() + 1);
        }
        Ok(w.step(cap, after))
    }

    /// Sampled decoding: the chain's next draft drawn from the selector's softmax at `sm`'s temperature; host work
    /// only.
    pub fn next_sampled_host(&mut self, sm: &mut crate::repl::Sampler) -> Result<crate::decode::Draft> {
        let (cap, after) = (self.cfg.softcap, self.cfg.cap_after);
        let w = self.walk.as_mut().ok_or_else(|| candle_core::Error::msg("DFlash2: a draft before a chain"))?;
        if w.s >= w.slots() {
            candle_core::bail!("DFlash2: {} drafts from a block of {}", w.s + 1, w.slots() + 1);
        }
        w.step_sampled(cap, after, sm)
    }

    /// The final normed rows of the block of `anchor` at position [`Self::held`], `[block, H]` f32: what the selector
    /// reads (the fixture test compares them with the replay's).
    pub fn rows(&mut self, anchor: u32, embed: &dyn Fn(u32) -> Result<Tensor>) -> Result<Tensor> {
        if self.mask_rows.is_none() {
            let m = embed(self.cfg.mask_id)?.to_dtype(self.dtype)?;
            self.mask_rows = Some(m.broadcast_as((self.cfg.block - 1, self.cfg.hidden))?.contiguous()?);
        }
        self.block_rows(&embed(anchor)?)?.to_dtype(DType::F32)
    }
}

impl InkDrafter for DFlash2 {
    fn kind(&self) -> &'static str {
        "dflash2"
    }

    fn append(&mut self, taps: &Tensor) -> Result<()> {
        DFlash2::append(self, taps)
    }

    fn held(&self) -> usize {
        self.held
    }

    fn mark(&self) -> DrafterMark {
        DrafterMark::at(self.held, self.seq)
    }

    /// Refused when the mark is of another context (taken before a reset), past the context, or when the ring has
    /// overwritten a position the mark's first block reads (a rollback deeper than the slack plus one, counted from
    /// the furthest append since, not from the current end).
    fn rollback(&mut self, m: &DrafterMark) -> Result<()> {
        if !m.of(self.seq) {
            candle_core::bail!("DFlash2 rollback to a mark of another context (taken before a reset, or in another drafter)");
        }
        let to = m.held();
        if to > self.held {
            candle_core::bail!("DFlash2 rollback to {to} positions; it holds {}", self.held);
        }
        let lo = (to + 1).saturating_sub(self.cfg.window);
        if lo < self.floor {
            candle_core::bail!(
                "DFlash2 rollback to {to} positions: the ring of {} no longer holds position {lo} (it holds {} on)",
                self.cap,
                self.floor
            );
        }
        self.held = to;
        self.walk = None;
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.held = 0;
        self.floor = 0;
        self.seq = super::draft::next_context();
        self.walk = None;
        Ok(())
    }

    fn max_drafts(&self) -> usize {
        self.cfg.block - 1
    }

    fn weight_bytes(&self) -> usize {
        self.w.values().map(|t| t.elem_count() * t.dtype().size_in_bytes()).sum()
    }

    fn cache_bytes(&self) -> usize {
        self.keys.iter().chain(&self.values).map(|t| t.elem_count() * t.dtype().size_in_bytes()).sum()
    }

    fn start_chain(&mut self, f: &InkFns, anchor: u32) -> Result<()> {
        self.begin(anchor, f.embed, f.uncapped)
    }

    fn next_draft(&mut self, _f: &InkFns) -> Result<(u32, f32)> {
        self.next_draft_host()
    }

    fn next_sampled(&mut self, _f: &InkFns, s: &mut crate::repl::Sampler) -> Result<crate::decode::Draft> {
        self.next_sampled_host(s)
    }

    fn block(&mut self, f: &InkFns, anchor: u32, k: usize) -> Result<Vec<u32>> {
        if k == 0 {
            return Ok(vec![]);
        }
        if k >= self.cfg.block {
            candle_core::bail!("draft: {k} drafts from a block of {}", self.cfg.block);
        }
        self.begin(anchor, f.embed, f.uncapped)?;
        (0..k).map(|_| self.next_draft_host().map(|d| d.0)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{weight_names, DFlash2, DFlash2Config, InkDrafter};
    use candle_core::{DType, Device, Tensor};
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// DFlash2's sampled walk: each slot's draft is drawn from the softmax of that slot's scores at the temperature
    /// over its candidates, the scores read with the drawn candidate as the predecessor (the pair term of the next
    /// slot follows the draw), and the draft is always one of the slot's candidates. A synthetic walk of 3 slots of 4
    /// candidates whose pair terms are large, so the predecessor moves the scores.
    #[test]
    fn a_sampled_walk_follows_the_drawn_predecessor() {
        let k = 4;
        let mut x = 5u64;
        let mut r = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 11) as f64 / (1u64 << 53) as f64) as f32 * 6.0 - 3.0
        };
        let unary: Vec<f32> = (0..3 * k).map(|_| r()).collect();
        let pair: Vec<f32> = (0..3 * k * k).map(|_| r() * 2.0).collect();
        let cand: Vec<u32> = (0..3 * k as u32).map(|i| 100 + i).collect();
        let walk = super::Walk { k, unary, cand: cand.clone(), pair, s: 0, prev: 0 };
        let mut seen_prev = std::collections::BTreeSet::new();
        for seed in 0..200u64 {
            let mut sm = crate::repl::Sampler { temp: 2.0, top_p: 1.0, state: seed };
            let mut w = walk.clone();
            let mut reference = walk.clone();
            for slot in 0..3 {
                let scores = reference.scores(30.0, true);
                let d = w.step_sampled(30.0, true, &mut sm).unwrap();
                let cands = &cand[slot * k..(slot + 1) * k];
                assert_eq!(d.q, crate::decode::sample::q_sparse(cands, &scores, 2.0).unwrap(), "seed {seed} slot {slot}");
                let j = cands.iter().position(|&c| c == d.token).expect("a draft among the slot's candidates");
                assert_eq!(w.prev, j, "the drawn candidate is the next predecessor");
                if slot == 0 {
                    seen_prev.insert(j);
                }
                reference.prev = j;
                reference.s += 1;
            }
        }
        assert!(seen_prev.len() > 2, "the draws at slot 0 never left one candidate: {seen_prev:?}");
    }

    /// The fixture `ops/inkling/dflash2_fixture.py` wrote from the replay's own module: a tiny DFlash2 (hidden 64, 2
    /// layers, window 12), 30 positions of taps, the target's tables, and per anchor the rows and paths the replay
    /// computed.
    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dflash2-tiny")
    }

    struct Fix {
        d: DFlash2,
        inputs: HashMap<String, Tensor>,
        expected: serde_json::Value,
    }

    fn load(slack: usize) -> Fix {
        let dir = fixture();
        let cfg = DFlash2Config::from_config(&dir.join("config.json")).expect("the fixture's config");
        let mut d = DFlash2::load(&dir.join("model.safetensors"), cfg, &Device::Cpu, DType::F32).expect("the fixture's weights");
        d.set_ring_slack(slack).unwrap();
        let inputs = candle_core::safetensors::load(dir.join("inputs.safetensors"), &Device::Cpu).expect("the fixture's inputs");
        let expected = serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
        Fix { d, inputs, expected }
    }

    /// Per anchor, by commits of the positions before it: the block's final rows' largest difference from the
    /// replay's (relative to their largest value), the path and the probabilities.
    type Run = Vec<(f32, Vec<u32>, Vec<f32>)>;

    fn run(f: &mut Fix) -> Run {
        let taps = f.inputs["taps"].clone();
        let rows = f.inputs["rows"].clone();
        let anchors = f.expected["anchors"].as_array().unwrap().clone();
        let embed = f.inputs["embed"].clone();
        let head = f.inputs["head"].clone();
        let emb = |t: u32| embed.narrow(0, t as usize, 1);
        let unc = |h: &Tensor| h.matmul(&head.t()?);
        let mut out = vec![];
        for (i, a) in anchors.iter().enumerate() {
            let (p, tok) = (a["pos"].as_u64().unwrap() as usize, a["token"].as_u64().unwrap() as u32);
            let held = f.d.held;
            f.d.append(&taps.narrow(0, held, p - held).unwrap()).unwrap();
            let mine = f.d.rows(tok, &emb).unwrap();
            let want = rows.get(i).unwrap();
            let scale = want.abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            let diff = (mine - want).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap() / scale;
            f.d.begin(tok, &emb, &unc).unwrap();
            let (path, probs): (Vec<u32>, Vec<f32>) = (0..7).map(|_| f.d.next_draft_host().unwrap()).unzip();
            out.push((diff, path, probs));
        }
        out
    }

    /// The Rust drafter reproduces the replay (`ops/inkling/dflash2_replay.py`, through the fixture): at every anchor,
    /// contexts shorter and longer than the window, the block's final rows within 1e-4 of their largest value, the
    /// 7-token path exactly, and each draft's probability within 1e-4. With the ring at its default slack and at a
    /// slack of 2, which wraps it (14 positions for 30). Its mutant: the softcap moved before the correction.
    #[test]
    fn dflash2_reproduces_the_replay_on_the_fixture() {
        for slack in [super::RING_SLACK, 2] {
            let mut f = load(slack);
            let got = run(&mut f);
            let anchors = f.expected["anchors"].as_array().unwrap().clone();
            assert_eq!(got.len(), anchors.len());
            let (mut worst_rows, mut worst_p) = (0f32, 0f32);
            for ((diff, path, probs), a) in got.iter().zip(&anchors) {
                worst_rows = worst_rows.max(*diff);
                let wp: Vec<f32> = serde_json::from_value(a["probs"].clone()).unwrap();
                worst_p = probs.iter().zip(&wp).fold(worst_p, |m, (x, y)| m.max((x - y).abs()));
                let p = a["pos"].as_u64().unwrap();
                assert!(*diff <= 1e-4, "slack {slack}, anchor {p}: rows differ by {diff:e} of their largest value");
                let want: Vec<u32> = serde_json::from_value(a["path"].clone()).unwrap();
                assert_eq!(path, &want, "slack {slack}, anchor {p}: the path");
                let wp: Vec<f32> = serde_json::from_value(a["probs"].clone()).unwrap();
                for (x, y) in probs.iter().zip(&wp) {
                    assert!((x - y).abs() <= 1e-4, "slack {slack}, anchor {p}: probability {x} against {y}");
                }
            }
            eprintln!("slack {slack}: rows within {worst_rows:e} of their largest value, probabilities within {worst_p:e}");
        }
    }

    /// The fixture's paths in the other softcap place differ from the config's at every anchor: the place is read.
    #[test]
    fn the_fixture_tells_the_softcap_places_apart() {
        let f = load(super::RING_SLACK);
        let anchors = f.expected["anchors"].as_array().unwrap();
        assert!(anchors.iter().all(|a| a["path"] != a["path_before"]));
        assert!(f.d.config().cap_after, "the config asks the softcap after the correction");
    }

    /// The two-stage top-k on the device is the host's exact top-k, with a padded last chunk.
    #[test]
    fn the_two_stage_top_k_is_the_exact_top_k() {
        let f = load(super::RING_SLACK);
        let v = 1_000usize;
        let mut st = 5u64;
        let vals: Vec<f32> = (0..7 * v)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 11) as f64 / (1u64 << 53) as f64 * 200.0 - 100.0) as f32
            })
            .collect();
        let logits = Tensor::from_vec(vals.clone(), (7, v), &Device::Cpu).unwrap();
        let (cols, top) = f.d.top_k(&logits).unwrap();
        let (cols, top) = (cols.to_vec2::<f32>().unwrap(), top.to_vec2::<f32>().unwrap());
        for r in 0..7 {
            let mut idx: Vec<usize> = (0..v).collect();
            idx.sort_by(|&a, &b| vals[r * v + b].total_cmp(&vals[r * v + a]));
            let want: Vec<f32> = idx[..16].iter().map(|&i| i as f32).collect();
            assert_eq!(cols[r], want, "row {r}");
            assert_eq!(top[r], idx[..16].iter().map(|&i| vals[r * v + i]).collect::<Vec<_>>(), "row {r}");
        }
    }

    /// A chain of `f`'s drafter after `anchor`: tokens and probability bits.
    fn chain(f: &mut Fix, anchor: u32) -> Vec<(u32, u32)> {
        let embed = f.inputs["embed"].clone();
        let head = f.inputs["head"].clone();
        let emb = |t: u32| embed.narrow(0, t as usize, 1);
        let unc = |h: &Tensor| h.matmul(&head.t()?);
        f.d.begin(anchor, &emb, &unc).unwrap();
        (0..7).map(|_| f.d.next_draft_host().map(|(t, p)| (t, p.to_bits())).unwrap()).collect()
    }

    /// A rollback forgets the positions after its mark: A, mark, B, rollback, then C drafts what A then C drafts on a
    /// fresh drafter, bit for bit; right after the rollback it drafts what A alone drafts. With the ring wrapped (slack
    /// 2: 14 positions, A of 20) and not. A rollback deeper than the slack plus one, once the ring has overwritten a
    /// position the mark's block reads, is refused; so is a mark past the context. Its mutant: the rollback that does
    /// not move the context back.
    #[test]
    fn a_dflash2_rollback_drafts_as_if_the_positions_never_came() {
        for (slack, a, b, c) in [(super::RING_SLACK, 9usize, 6usize, 4usize), (2, 20, 3, 5)] {
            let mut f = load(slack);
            let mut fresh = load(slack);
            let mut only_a = load(slack);
            let taps = f.inputs["taps"].clone();
            let (ta, tb, tc) = (taps.narrow(0, 0, a).unwrap(), taps.narrow(0, a, b).unwrap(), taps.narrow(0, 25, c).unwrap());
            f.d.append(&ta).unwrap();
            let m = InkDrafter::mark(&f.d);
            f.d.append(&tb).unwrap();
            let after_b = chain(&mut f, 17);
            InkDrafter::rollback(&mut f.d, &m).unwrap();
            assert_eq!(InkDrafter::held(&f.d), a);
            only_a.d.append(&ta).unwrap();
            assert_eq!(chain(&mut f, 17), chain(&mut only_a, 17), "slack {slack}: right after the rollback");
            f.d.append(&tc).unwrap();
            fresh.d.append(&ta).unwrap();
            fresh.d.append(&tc).unwrap();
            let got = chain(&mut f, 17);
            assert_eq!(got, chain(&mut fresh, 17), "slack {slack}");
            assert_ne!(got, after_b, "slack {slack}: the rolled-back positions changed nothing to undo");
        }
        // Slack 2: a ring of 14 follows a rollback of up to 3 positions once it has wrapped, not of 4.
        let mut f = load(2);
        let taps = f.inputs["taps"].clone();
        f.d.append(&taps.narrow(0, 0, 20).unwrap()).unwrap();
        let m = InkDrafter::mark(&f.d);
        f.d.append(&taps.narrow(0, 20, 3).unwrap()).unwrap();
        assert!(InkDrafter::rollback(&mut f.d, &m).is_ok(), "3 positions back");
        f.d.append(&taps.narrow(0, 20, 4).unwrap()).unwrap();
        let e = InkDrafter::rollback(&mut f.d, &m).expect_err("4 positions back is refused");
        assert!(e.to_string().contains("no longer holds"), "{e}");
        InkDrafter::reset(&mut f.d).unwrap();
        assert!(InkDrafter::rollback(&mut f.d, &m).is_err(), "a mark past the context is refused");
        // Regrown past the mark, a mark from before the reset stays refused (audit 2026-12-13 A4).
        f.d.append(&taps.narrow(0, 0, 25).unwrap()).unwrap();
        let e = InkDrafter::rollback(&mut f.d, &m).expect_err("a mark from before the reset is refused");
        assert!(e.to_string().contains("another context"), "{e}");
    }

    /// A config that would divide by zero or panic at the first chain is refused at load, by name (audit 2026-12-13
    /// A7): no key head, an odd or empty head, no convolution group, no convolution tap.
    #[test]
    fn a_degenerate_dflash2_config_is_refused() {
        let good = DFlash2Config::from_config(&fixture().join("config.json")).unwrap();
        assert!(good.check().is_ok());
        type Bend = fn(&mut DFlash2Config);
        let cases: [(&str, Bend); 5] = [
            ("key heads", |c| c.kv_heads = 0),
            ("head_dim", |c| c.head_dim = 7),
            ("head_dim", |c| c.head_dim = 0),
            ("conv_group_size", |c| c.conv_group = 0),
            ("conv_kernel_size", |c| c.conv_taps = 0),
        ];
        for (word, f) in cases {
            let mut c = good.clone();
            f(&mut c);
            let e = c.check().expect_err(word);
            assert!(e.to_string().contains(word), "{word}: {e}");
        }
    }

    /// A drafter made for another target is refused by name: another width, a codebook short of the vocabulary, a
    /// mask token outside it (audit 2026-12-13 A6).
    #[test]
    fn a_dflash2_of_another_target_is_refused() {
        let c = DFlash2Config::from_config(&fixture().join("config.json")).unwrap();
        let (h, v) = (c.hidden, c.vocab_rows);
        assert!(super::check_target(&c, h, v).is_ok());
        assert!(super::check_target(&c, h + 1, v).unwrap_err().to_string().contains("hidden_size"));
        assert!(super::check_target(&c, h, v + 1).unwrap_err().to_string().contains("vocab_size"));
        assert!(super::check_target(&c, h, c.mask_id as usize).unwrap_err().to_string().contains("mask_token_id"));
    }

    /// Nested marks on a wrapped ring (slack 2, a ring of 14): after a rollback, a rollback to an older mark is judged
    /// against the furthest append since, not against the current end. 18, mark m2, 20, mark m1, 23, back to m1
    /// (3 positions, kept), back to m2: its block reads position 7, which position 21 overwrote, so it is refused;
    /// a fresh drafter at 18 shows what the old check let through, a different chain. Its mutant: the floor not
    /// raised by `append` (audit 2026-12-13 A3).
    #[test]
    fn a_nested_dflash2_rollback_past_an_overwritten_slot_is_refused() {
        let mut f = load(2);
        let taps = f.inputs["taps"].clone();
        f.d.append(&taps.narrow(0, 0, 18).unwrap()).unwrap();
        let m2 = InkDrafter::mark(&f.d);
        f.d.append(&taps.narrow(0, 18, 2).unwrap()).unwrap();
        let m1 = InkDrafter::mark(&f.d);
        f.d.append(&taps.narrow(0, 20, 3).unwrap()).unwrap();
        InkDrafter::rollback(&mut f.d, &m1).expect("3 positions back on a ring of slack 2");
        let e = InkDrafter::rollback(&mut f.d, &m2).expect_err("position 7 was overwritten by 21");
        assert!(e.to_string().contains("no longer holds"), "{e}");
        // What a rollback to m2 would have drafted, against a drafter that holds 18 positions whole.
        let mut whole = load(2);
        whole.d.append(&taps.narrow(0, 0, 18).unwrap()).unwrap();
        let mut torn = load(2);
        torn.d.append(&taps.narrow(0, 0, 23).unwrap()).unwrap();
        torn.d.held = 18;
        assert_ne!(chain(&mut torn, 17), chain(&mut whole, 17), "the overwritten slots change the drafts");
    }

    /// Every name the drafter reads is checked at load: the fixture holds exactly those, and without any one of them
    /// the load is refused by name, as is a weight of another shape.
    #[test]
    fn a_missing_dflash2_weight_is_refused_at_load() {
        let dir = fixture();
        let cfg = DFlash2Config::from_config(&dir.join("config.json")).unwrap();
        let full = candle_core::safetensors::load(dir.join("model.safetensors"), &Device::Cpu).unwrap();
        let names = weight_names(&cfg);
        let mut held: Vec<&String> = full.keys().collect();
        held.sort();
        let mut want: Vec<&String> = names.iter().collect();
        want.sort();
        assert_eq!(held, want, "the fixture holds the names the drafter reads");
        for n in &names {
            let mut w = full.clone();
            w.remove(n);
            let e = DFlash2::from_tensors(w, cfg.clone(), &Device::Cpu, DType::F32).err().expect("refused");
            assert!(e.to_string().contains(n.as_str()), "{n}: {e}");
        }
        let mut w = full.clone();
        w.insert("fc.weight".into(), Tensor::zeros((64, 64), DType::BF16, &Device::Cpu).unwrap());
        let e = DFlash2::from_tensors(w, cfg, &Device::Cpu, DType::F32).err().expect("refused");
        assert!(e.to_string().contains("fc.weight"), "{e}");
    }

    /// The config is refused when it describes another drafter than the one computed here.
    #[test]
    fn another_dflash2_config_is_refused() {
        let text = std::fs::read_to_string(fixture().join("config.json")).unwrap();
        let dir = std::env::temp_dir().join(format!("llvq-dflash2-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (from, to) in [
            ("\"selector_softcap_mode\": \"after_correction\"", "\"selector_softcap_mode\": \"never\""),
            ("\"is_causal\": false", "\"is_causal\": true"),
            ("48\n", "47\n"),
        ] {
            assert!(text.contains(from), "{from}");
            let p = dir.join("config.json");
            std::fs::write(&p, text.replace(from, to)).unwrap();
            assert!(DFlash2Config::from_config(&p).is_err(), "{to} accepted");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The Rust drafter against the replay on real weights and real taps (not run by default: it reads
    /// `DFLASH2_WORK` = the replay's work directory, `gen.json`, `taps.f32`, `unembed.f32`, `mask_emb_200056.f32`,
    /// `dflash2-drafts.json`, and `DFLASH2_DIR` = the publisher's files; about 6 GB of memory). The first `n` anchors
    /// of one generation, on the CPU in f32: the paths the replay wrote, but for near ties.
    #[test]
    #[ignore]
    fn dflash2_reproduces_the_replay_on_real_taps() {
        let (Ok(work), Ok(dir)) = (std::env::var("DFLASH2_WORK"), std::env::var("DFLASH2_DIR")) else {
            panic!("DFLASH2_WORK and DFLASH2_DIR name the replay's work directory and the publisher's files");
        };
        let work = PathBuf::from(work);
        let dir = PathBuf::from(dir);
        let gi: usize = std::env::var("DFLASH2_GEN").ok().map_or(0, |v| v.parse().unwrap());
        let n: usize = std::env::var("DFLASH2_ANCHORS").ok().map_or(24, |v| v.parse().unwrap());
        let h = 2304usize;
        // DFLASH2_DEVICE=metal and DFLASH2_DTYPE=bf16: the device and the dtype the Mac's server would use.
        let dev = match std::env::var("DFLASH2_DEVICE").as_deref() {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Ok("metal") => Device::new_metal(0).unwrap(),
            _ => Device::Cpu,
        };
        let dtype = if std::env::var("DFLASH2_DTYPE").as_deref() == Ok("bf16") { DType::BF16 } else { DType::F32 };
        let read_f32 = |p: PathBuf| -> Vec<f32> {
            std::fs::read(&p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let gen: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(work.join("gen.json")).unwrap()).unwrap();
        let drafts: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(work.join("dflash2-drafts.json")).unwrap()).unwrap();
        let g = &gen["generations"][gi];
        let row = &drafts["rows"][gi];
        let (r0, r1) = (g["tap_rows"][0].as_u64().unwrap() as usize, g["tap_rows"][1].as_u64().unwrap() as usize);
        let seq: Vec<u32> = serde_json::from_value(row["seq"].clone()).unwrap();
        let p0 = row["p0"].as_u64().unwrap() as usize;
        let all = read_f32(work.join("taps.f32"));
        let taps = Tensor::from_vec(all[r0 * 5 * h..r1 * 5 * h].to_vec(), (r1 - r0, 5, h), &dev).unwrap();
        drop(all);
        let mask = Tensor::from_vec(read_f32(work.join("mask_emb_200056.f32")), (1, h), &dev).unwrap();
        let unembed = read_f32(work.join("unembed.f32"));
        let v = unembed.len() / h;
        let head = Tensor::from_vec(unembed, (v, h), &dev).unwrap();
        let cfg = DFlash2Config::from_config(&dir.join("config.json")).unwrap();
        let mut d = DFlash2::load(&dir.join("model.safetensors"), cfg, &dev, dtype).unwrap();
        let unc = |x: &Tensor| x.matmul(&head.t()?);
        let (mut same, mut total) = (0, 0);
        for p in p0..(p0 + n).min(seq.len()) {
            let held = d.held;
            d.append(&taps.narrow(0, held, p - held).unwrap().narrow(1, 0, 4).unwrap()).unwrap();
            let at = taps.narrow(0, p, 1).unwrap().narrow(1, 4, 1).unwrap().squeeze(1).unwrap();
            let emb = |t: u32| if t == 200056 { Ok(mask.clone()) } else { Ok(at.clone()) };
            d.begin(seq[p], &emb, &unc).unwrap();
            let path: Vec<u32> = (0..7).map(|_| d.next_draft_host().unwrap().0).collect();
            let want: Vec<u32> = serde_json::from_value(row["dflash2"][p - p0].clone()).unwrap();
            eprintln!("anchor {p}: mine {path:?} replay {want:?}");
            same += usize::from(path == want);
            total += 1;
        }
        eprintln!("{same} of {total} paths equal");
        assert!(same * 10 >= total * 9, "{same} of {total} paths equal");
    }

    /// The fixture on the Metal device, in f32 and in BF16, against the replay's paths: what the Mac's server runs.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn dflash2_on_metal_reproduces_the_fixture() {
        let dev = Device::new_metal(0).unwrap();
        let dir = fixture();
        for dtype in [DType::F32, DType::BF16] {
            let cfg = DFlash2Config::from_config(&dir.join("config.json")).unwrap();
            let mut d = DFlash2::load(&dir.join("model.safetensors"), cfg, &dev, dtype).unwrap();
            let inputs = candle_core::safetensors::load(dir.join("inputs.safetensors"), &dev).unwrap();
            let expected: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
            let (taps, embed, head) = (inputs["taps"].clone(), inputs["embed"].clone(), inputs["head"].clone());
            let emb = |t: u32| embed.narrow(0, t as usize, 1);
            let unc = |h: &Tensor| h.matmul(&head.t()?);
            let mut same = 0;
            let anchors = expected["anchors"].as_array().unwrap();
            for a in anchors {
                let (p, tok) = (a["pos"].as_u64().unwrap() as usize, a["token"].as_u64().unwrap() as u32);
                let held = d.held;
                d.append(&taps.narrow(0, held, p - held).unwrap()).unwrap();
                d.begin(tok, &emb, &unc).unwrap();
                let path: Vec<u32> = (0..7).map(|_| d.next_draft_host().unwrap().0).collect();
                let want: Vec<u32> = serde_json::from_value(a["path"].clone()).unwrap();
                eprintln!("{dtype:?} anchor {p}: {path:?} {want:?}");
                same += usize::from(path == want);
            }
            eprintln!("{dtype:?}: {same} of {} paths equal", anchors.len());
            if dtype == DType::F32 {
                assert_eq!(same, anchors.len(), "f32 on Metal");
            }
        }
    }

    /// The top-k on the Metal device over Inkling's 200,058 logits is the host's exact top-k: the sorts stay narrow
    /// enough for candle's Metal sort (a 4,096-wide sort returned chunk starts and zeros there). Its mutant: CHUNK
    /// 4,096.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn the_top_k_on_metal_is_exact_at_the_served_width() {
        let dev = Device::new_metal(0).unwrap();
        let dir = fixture();
        let cfg = DFlash2Config::from_config(&dir.join("config.json")).unwrap();
        let d = DFlash2::load(&dir.join("model.safetensors"), cfg, &dev, DType::F32).unwrap();
        let (r, v) = (7usize, 200_058usize);
        let mut st = 9u64;
        let vals: Vec<f32> = (0..r * v)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 11) as f64 / (1u64 << 53) as f64 * 60.0 - 30.0) as f32
            })
            .collect();
        let logits = Tensor::from_vec(vals.clone(), (r, v), &dev).unwrap();
        let (cols, _) = d.top_k(&logits).unwrap();
        let cols = cols.to_vec2::<f32>().unwrap();
        for (i, row) in cols.iter().enumerate() {
            let mut idx: Vec<usize> = (0..v).collect();
            idx.sort_by(|&a, &b| vals[i * v + b].total_cmp(&vals[i * v + a]));
            assert_eq!(row, &idx[..16].iter().map(|&j| j as f32).collect::<Vec<_>>(), "row {i}");
        }
    }
}
