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
//!
//! Three paths compute the same drafts ([`DraftLever`], `inkrun --draft-levers`): `old`, the candle ops as first
//! written; `prep`, the same ops without the work that repeats (the rope tables once a block and once a commit, the
//! mask rows and the head's biases cast once at load); `fused`, on CUDA, the chains of candle ops between two cuBLAS
//! products as single kernels (`kernels/ink_draft.cu`, [`super::draft_cuda`]) that compute the same values.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};

/// Which path computes the drafts (`inkrun --draft-levers`). Every path is meant to give the same drafts and the same
/// probabilities, bit for bit: `prep` by construction (the same ops on the same values, fewer times), `fused` by
/// kernels that follow candle's arithmetic and reduction orders (host replay `ink_draft_matches_candle.rs`; the card
/// check of `inkrun --draft-levers` measures it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftLever {
    /// The candle ops as first written: what every published number ran.
    #[default]
    Old,
    /// The rope tables computed once a block and once a commit, not once a head group; the mask rows and the
    /// recurrent head's two biases cast at load.
    Prep,
    /// `prep`, and on CUDA the RMS norms with their residual adds, the query and key norms with the rope, the
    /// attention softmax with its scale and casts, the recurrent head's input, gates and output, and the pick
    /// (softcap, maximum, first argmax, sum of exponentials) as eight kernels.
    Fused,
}

impl DraftLever {
    pub const ALL: [DraftLever; 3] = [DraftLever::Old, DraftLever::Prep, DraftLever::Fused];

    pub fn name(self) -> &'static str {
        match self {
            DraftLever::Old => "old",
            DraftLever::Prep => "prep",
            DraftLever::Fused => "fused",
        }
    }

    /// One name; any other word is refused.
    pub fn parse(v: &str) -> std::result::Result<Self, String> {
        Self::ALL.into_iter().find(|l| l.name() == v.trim()).ok_or_else(|| format!("{v:?}: old, prep or fused"))
    }

    /// A comma list of distinct names, `old` first: the arms of `--draft-levers`.
    pub fn parse_list(v: &str) -> std::result::Result<Vec<Self>, String> {
        let mut out = vec![];
        for w in v.split(',') {
            let l = Self::parse(w)?;
            if out.contains(&l) {
                return Err(format!("{v}: {} twice", l.name()));
            }
            out.push(l);
        }
        if out.first() != Some(&DraftLever::Old) {
            return Err(format!("{v}: the list starts with old, the reference every other arm is read against"));
        }
        Ok(out)
    }
}

/// A map of rows to rows on the device: the head, or the chain from the attention scores to their weights.
pub type RowsFn<'a> = &'a dyn Fn(&Tensor) -> Result<Tensor>;

/// The served head's projection before the softcap, the vocabulary and the softcap ([`DraftHead::raw`]).
pub type RawHead<'a> = (RowsFn<'a>, usize, f64);

/// A chain of drafts, each (token, bits of its probability).
pub type Chain = Vec<(u32, u32)>;

/// The served head as the drafter calls it.
pub struct DraftHead<'a> {
    /// Rows `[1, H]` (f32) to softcapped logits `[1, vocab]`.
    pub capped: &'a dyn Fn(&Tensor) -> Result<Tensor>,
    /// The projection before the softcap (rows past the vocabulary allowed), the vocabulary and the softcap: what
    /// the `fused` pick reads. `None`: the `fused` lever picks as `prep` does.
    pub raw: Option<RawHead<'a>>,
}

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

/// What `prep` computes once at load: the same tensors the `old` path computes at every call.
#[derive(Clone)]
struct Prep {
    /// The rope's inverse frequencies `[1, hd/2]` (f32), as [`Drafter::rope`] uploads them.
    inv: Tensor,
    /// `mask_embed` cast and broadcast to the block's last `block - 1` rows, contiguous.
    mask_rows: Tensor,
    /// The recurrent head's biases in the matrices' dtype.
    rpb: Tensor,
    hob: Tensor,
}

/// A point of a drafter's context ([`Drafter::mark`]): its positions, the taps of the last one, and the context it
/// was taken in.
#[derive(Clone)]
pub struct DrafterMark {
    held: usize,
    last: Option<Tensor>,
    seq: u64,
}

impl DrafterMark {
    /// Positions the context held at the mark.
    pub fn held(&self) -> usize {
        self.held
    }

    /// A mark of `held` positions and no taps in context `seq`: what a drafter that keeps no last taps marks
    /// ([`super::dflash2::DFlash2`]).
    pub(crate) fn at(held: usize, seq: u64) -> Self {
        DrafterMark { held, last: None, seq }
    }

    /// Whether the mark was taken in context `seq` ([`next_context`]).
    pub(crate) fn of(&self, seq: u64) -> bool {
        self.seq == seq
    }
}

/// A number no other drafter context of this process has: given at construction and at every reset, carried by
/// each mark, so a mark taken before a reset, or in another drafter, is refused even once the context has regrown
/// past its position (audit 2026-12-13 A4).
pub(crate) fn next_context() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// The drafter's weights and its context cache for one sequence.
pub struct Drafter {
    cfg: DraftConfig,
    w: HashMap<String, Tensor>,
    /// `softmax(fuse_weight)`, `[4, 4]` in f32: row `i` mixes the four taps for layer `i` (row 3: the head).
    alpha: Tensor,
    dtype: DType,
    dev: Device,
    /// Per layer, keys `[kv, held, hd]` (normed, rotated) and values, in `dtype`: exactly `held` positions, each
    /// commit a new tensor by `Tensor::cat` (the default); with [`Self::set_context_prealloc`], buffers of
    /// `[kv, capacity, hd]` whose first `held` positions are valid, written in place and doubled when full.
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
    held: usize,
    /// Commits write into preallocated buffers instead of concatenating (audit S24). Off by default: a speed
    /// lever, the same values (every reader narrows to `held` and copies).
    prealloc: bool,
    /// The taps of the last committed position, `[1, 4, H]` in f32.
    last: Option<Tensor>,
    lever: DraftLever,
    prep: Prep,
    #[cfg(llvq_cuda)]
    kernels: Option<std::sync::Arc<super::draft_cuda::DraftKernels>>,
    /// The chain under way of [`super::drafters::InkDrafter::start_chain`].
    pub(super) chain: Option<DraftRun>,
    /// This context's number ([`next_context`]).
    seq: u64,
    /// Where a sampled draft's `q` is computed and drawn ([`crate::decode::card`], lever
    /// [`super::Levers::sampled_head_q`]): the host by default.
    pub(super) card_q: crate::decode::card::CardMode,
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

/// Write `x [kv, n, hd]` at position `held` of the preallocated buffer `buf [kv, capacity, hd]` whose first `held`
/// positions are valid: in place when it has room, else into a new buffer of twice the capacity (at least 64, at
/// least `held + n`) holding the valid positions first. Returns the buffer to keep.
fn put(buf: &Tensor, held: usize, x: &Tensor) -> Result<Tensor> {
    let (kv, cap, hd) = buf.dims3()?;
    let n = x.dim(1)?;
    let buf = if held + n <= cap {
        buf.clone()
    } else {
        let grown = Tensor::zeros((kv, (2 * cap).max(64).max(held + n), hd), buf.dtype(), buf.device())?;
        if held > 0 {
            grown.slice_set(&buf.narrow(1, 0, held)?.contiguous()?, 1, 0)?;
        }
        grown
    };
    buf.slice_set(&x.contiguous()?, 1, held)?;
    Ok(buf)
}

/// The rope's inverse frequencies, `theta^(-i / half)`.
fn inv_freq(cfg: &DraftConfig) -> Vec<f32> {
    let half = cfg.head_dim / 2;
    (0..half).map(|i| (-(cfg.rope_theta.ln()) * i as f64 / half as f64).exp() as f32).collect()
}

/// candle's rope on `x [heads, T, hd]` with tables `[T, hd/2]`.
fn rope_with(x: &Tensor, c: &Tensor, s: &Tensor) -> Result<Tensor> {
    candle_nn::rotary_emb::rope(&x.unsqueeze(0)?.contiguous()?, c, s)?.squeeze(0)
}

/// Section names of the drafter's census, each with its host-side twin (the time to queue the section's work,
/// before the drain). Charged inside a census scope only ([`crate::kernel_profile::scope`]).
pub const SECTIONS: [(&str, &str); 7] = [
    ("draft.embed", "draft.embed.queue"),
    ("draft.block", "draft.block.queue"),
    ("draft.frnn", "draft.frnn.queue"),
    ("draft.rnn", "draft.rnn.queue"),
    ("draft.head", "draft.head.queue"),
    ("draft.pick", "draft.pick.queue"),
    ("draft.append", "draft.append.queue"),
];

/// Run `f` as section `i` of [`SECTIONS`]: under the kernel profile, the stream is drained before, the time to queue
/// is charged to the twin, then the stream is drained and the whole is charged to the section. Off the profile,
/// `f` alone.
fn section<T>(dev: &Device, i: usize, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let p = super::probe_begin(|| dev.synchronize().is_ok());
    let r = f()?;
    if let Some(t0) = p {
        super::probe_charge(SECTIONS[i].1, t0.elapsed().as_secs_f64());
    }
    super::probe_end(p, SECTIONS[i].0, || dev.synchronize().is_ok());
    Ok(r)
}

impl Drafter {
    /// Load `mtp.safetensors` (BF16) on `dev`, its matrices in `dtype` (F32, F16 or BF16; norms and mixes in f32).
    /// One tensor at a time from the mapped file: the host never holds the whole file, so the peak is the device copy
    /// plus one tensor (the Mac's `cf3c447d`, 0.95 to 0.84 GB added at K = 1). Each BF16 value is converted on the
    /// host as candle's `to_dtype` converts it (exact to f32; to f16 through f32), so the weights are those of
    /// [`Self::from_tensors`].
    pub fn load(weights: &Path, cfg: DraftConfig, dev: &Device, dtype: DType) -> anyhow::Result<Self> {
        // SAFETY: the file is read only and not modified while mapped (a checkpoint file of this process).
        let st = unsafe { candle_core::safetensors::MmapedSafetensors::new(weights)? };
        let mut w = HashMap::new();
        let names: Vec<String> = st.tensors().into_iter().map(|(k, _)| k).collect();
        for k in names {
            let v = st.get(&k)?;
            let shape = v.shape().to_vec();
            let small = shape.len() == 1 || k == "fuse_weight";
            let dt = if small { DType::F32 } else { dtype };
            anyhow::ensure!(format!("{:?}", v.dtype()) == "BF16", "{k}: {:?}, the drafter file is BF16", v.dtype());
            // BF16 bytes straight to the target type on the host, one copy (the f32 detour of `to_dtype`).
            let b16 = v.data().chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]));
            let t = match dt {
                DType::F32 => Tensor::from_vec(b16.map(|x| x.to_f32()).collect::<Vec<f32>>(), shape, &Device::Cpu)?,
                DType::F16 => Tensor::from_vec(b16.map(|x| half::f16::from_f32(x.to_f32())).collect::<Vec<_>>(), shape, &Device::Cpu)?,
                DType::BF16 => Tensor::from_vec(b16.collect::<Vec<_>>(), shape, &Device::Cpu)?,
                d => anyhow::bail!("drafter weights in {d:?}: F32, F16 or BF16"),
            };
            // Every tensor on the device: the recurrent head's token table kept on the host (103 MB less) made
            // each draft 2.6 times slower on the Mac (`dev7`, a row copied to the device a draft).
            w.insert(k, t.to_device(dev)?);
        }
        Self::from_weights(w, cfg, dev, dtype)
    }

    /// The drafter from its tensors by name, as `mtp.safetensors` holds them: rank-1 tensors and `fuse_weight` kept
    /// in f32, the matrices in `dtype`.
    pub fn from_tensors(raw: HashMap<String, Tensor>, cfg: DraftConfig, dev: &Device, dtype: DType) -> anyhow::Result<Self> {
        let mut w = HashMap::new();
        for (k, t) in raw {
            let small = t.rank() == 1 || k == "fuse_weight";
            let dt = if small { DType::F32 } else { dtype };
            w.insert(k, t.to_dtype(dt)?.to_device(dev)?);
        }
        Self::from_weights(w, cfg, dev, dtype)
    }

    /// The drafter from its weights already in their dtypes on `dev`.
    fn from_weights(w: HashMap<String, Tensor>, cfg: DraftConfig, dev: &Device, dtype: DType) -> anyhow::Result<Self> {
        // Every name [`Self::wt`] reads, checked here: a file without one is refused at load, not at the first draft.
        let missing: Vec<String> = weight_names(&cfg).into_iter().filter(|n| !w.contains_key(n)).collect();
        anyhow::ensure!(missing.is_empty(), "drafter weights missing: {}", missing.join(", "));
        let get = |n: &str| w.get(n).ok_or_else(|| anyhow::anyhow!("drafter weight {n} missing"));
        let alpha = candle_nn::ops::softmax_last_dim(get("fuse_weight")?)?;
        let prep = Prep {
            inv: Tensor::from_vec(inv_freq(&cfg), (1, cfg.head_dim / 2), dev)?,
            mask_rows: get("mask_embed")?.to_dtype(dtype)?.reshape((1, cfg.hidden))?.broadcast_as((cfg.block - 1, cfg.hidden))?.contiguous()?,
            rpb: get("markov_head.rnn_proj.bias")?.to_dtype(dtype)?,
            hob: get("markov_head.hidden_out.bias")?.to_dtype(dtype)?,
        };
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
            prealloc: false,
            last: None,
            lever: DraftLever::Old,
            prep,
            #[cfg(llvq_cuda)]
            kernels: None,
            chain: None,
            seq: next_context(),
            card_q: crate::decode::card::CardMode::Host,
        })
    }

    /// The path the next calls take. `fused` compiles `ink_draft.cu` the first time, and is refused off CUDA and for
    /// matrices not in BF16 (the kernels read BF16).
    pub fn set_lever(&mut self, lever: DraftLever) -> Result<()> {
        if lever == DraftLever::Fused {
            if self.dtype != DType::BF16 {
                candle_core::bail!("draft lever fused: the kernels read BF16 matrices, the drafter holds {:?}", self.dtype);
            }
            #[cfg(llvq_cuda)]
            {
                if !self.dev.is_cuda() {
                    candle_core::bail!("draft lever fused: a CUDA path, the drafter is on {:?}", self.dev);
                }
                if self.kernels.is_none() {
                    self.kernels = Some(std::sync::Arc::new(super::draft_cuda::DraftKernels::new(&self.dev)?));
                }
            }
            #[cfg(not(llvq_cuda))]
            candle_core::bail!("draft lever fused: a CUDA path, and this build has no CUDA");
        }
        self.lever = lever;
        Ok(())
    }

    /// The path the calls take.
    pub fn lever(&self) -> DraftLever {
        self.lever
    }

    /// The sha256 of the `fused` unit NVRTC compiled, once compiled.
    pub fn fused_unit(&self) -> Option<String> {
        #[cfg(llvq_cuda)]
        return self.kernels.as_ref().map(|k| k.sha256.clone());
        #[cfg(not(llvq_cuda))]
        None
    }

    /// A second drafter on the same weights (shared, not copied) with an empty context and the `old` path: for
    /// comparing paths, each with its own context.
    pub fn fork(&self) -> Result<Self> {
        let e = Tensor::zeros((self.cfg.kv_heads, 0, self.cfg.head_dim), self.dtype, &self.dev)?;
        Ok(Self {
            cfg: self.cfg.clone(),
            w: self.w.clone(),
            alpha: self.alpha.clone(),
            dtype: self.dtype,
            dev: self.dev.clone(),
            keys: vec![e.clone(); self.cfg.layers],
            values: vec![e; self.cfg.layers],
            held: 0,
            prealloc: self.prealloc,
            last: None,
            lever: DraftLever::Old,
            prep: self.prep.clone(),
            #[cfg(llvq_cuda)]
            kernels: self.kernels.clone(),
            chain: None,
            seq: next_context(),
            card_q: crate::decode::card::CardMode::Host,
        })
    }

    /// Wait for the drafter's device to finish its queued work.
    pub fn device_sync(&self) -> Result<()> {
        self.dev.synchronize()
    }

    /// Drafts one block can make: the block's rows after the anchor.
    pub fn max_drafts(&self) -> usize {
        self.cfg.block - 1
    }

    /// Bytes of the weights on the device.
    pub fn weight_bytes(&self) -> usize {
        self.w.values().map(|t| t.elem_count() * t.dtype().size_in_bytes()).sum()
    }

    /// Commit into preallocated context buffers (`true`) or by concatenation (`false`, the default), from the next
    /// commit on: the same values either way. Refused while the context holds positions, so one sequence never mixes
    /// the two.
    pub fn set_context_prealloc(&mut self, on: bool) -> Result<()> {
        if self.held != 0 && on != self.prealloc {
            candle_core::bail!("set_context_prealloc: the context holds {} positions; reset first", self.held);
        }
        self.prealloc = on;
        Ok(())
    }

    /// Whether commits write into preallocated buffers ([`Self::set_context_prealloc`]).
    pub fn context_prealloc(&self) -> bool {
        self.prealloc
    }

    /// Bytes of the context cache, allocated (past `held` when preallocated).
    pub fn cache_bytes(&self) -> usize {
        self.keys.iter().chain(&self.values).map(|t| t.elem_count() * t.dtype().size_in_bytes()).sum()
    }

    /// Positions committed to the context.
    pub fn held(&self) -> usize {
        self.held
    }

    /// The context as it stands, for [`Self::rollback`].
    pub fn mark(&self) -> DrafterMark {
        DrafterMark { held: self.held, last: self.last.clone(), seq: self.seq }
    }

    /// Forget the positions committed since `m`, as if they had never been appended: the next commit writes at
    /// `m`'s position. Refused when the context holds fewer positions than `m` (a mark of another sequence, or one
    /// taken before a reset).
    pub fn rollback(&mut self, m: &DrafterMark) -> Result<()> {
        if !m.of(self.seq) {
            candle_core::bail!("drafter rollback to a mark of another context (taken before a reset, or in another drafter)");
        }
        if m.held > self.held {
            candle_core::bail!("drafter rollback to {} positions; it holds {}", m.held, self.held);
        }
        if !self.prealloc {
            for t in self.keys.iter_mut().chain(self.values.iter_mut()) {
                *t = t.narrow(1, 0, m.held)?.contiguous()?;
            }
        }
        self.held = m.held;
        self.last = m.last.clone();
        Ok(())
    }

    /// Forget the sequence.
    pub fn reset(&mut self) -> Result<()> {
        let e = Tensor::zeros((self.cfg.kv_heads, 0, self.cfg.head_dim), self.dtype, &self.dev)?;
        self.keys = vec![e.clone(); self.cfg.layers];
        self.values = vec![e; self.cfg.layers];
        self.held = 0;
        self.last = None;
        self.seq = next_context();
        Ok(())
    }

    fn wt(&self, name: &str) -> &Tensor {
        self.w.get(name).unwrap_or_else(|| panic!("drafter weight {name}, not among the names `weight_names` checks at load"))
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

    /// [`Self::rope`]'s tables for positions `p0..p0 + t`, from the inverse frequencies uploaded at load: the same
    /// ops on the same values.
    fn rope_tables(&self, p0: usize, t: usize) -> Result<(Tensor, Tensor)> {
        let pos = Tensor::arange(p0 as u32, (p0 + t) as u32, &self.dev)?.to_dtype(DType::F32)?.reshape((t, 1))?;
        let fr = pos.broadcast_mul(&self.prep.inv)?;
        Ok((fr.cos()?.to_dtype(self.dtype)?, fr.sin()?.to_dtype(self.dtype)?))
    }

    /// Commit the taps `[n, 4, H]` (f32) of the next `n` positions: their context keys and values on every layer.
    pub fn append(&mut self, taps: &Tensor) -> Result<()> {
        let dev = self.dev.clone();
        section(&dev, 6, || self.append_inner(taps))
    }

    fn append_inner(&mut self, taps: &Tensor) -> Result<()> {
        let n = taps.dim(0)?;
        if n == 0 {
            return Ok(());
        }
        let (kvh, hd) = (self.cfg.kv_heads, self.cfg.head_dim);
        let tables = if self.lever == DraftLever::Old { None } else { Some(self.rope_tables(self.held, n)?) };
        for i in 0..self.cfg.layers {
            let p = format!("layers.{i}.");
            let c = self.mix(taps, i, &format!("{p}dflare_norm.weight"))?;
            let k = lin(&c, self.wt(&format!("{p}self_attn.k_proj_ctx.weight")))?.reshape((n, kvh, hd))?;
            let v = lin(&c, self.wt(&format!("{p}self_attn.v_proj_ctx.weight")))?.reshape((n, kvh, hd))?;
            let k = rms(&k, self.wt(&format!("{p}self_attn.k_norm_ctx.weight")), self.cfg.eps)?.transpose(0, 1)?;
            let k = match &tables {
                None => self.rope(&k, self.held)?,
                Some((cs, sn)) => rope_with(&k, cs, sn)?,
            };
            let v = v.transpose(0, 1)?.contiguous()?;
            if self.prealloc {
                self.keys[i] = put(&self.keys[i], self.held, &k)?;
                self.values[i] = put(&self.values[i], self.held, &v)?;
            } else {
                self.keys[i] = Tensor::cat(&[&self.keys[i], &k], 1)?;
                self.values[i] = Tensor::cat(&[&self.values[i], &v], 1)?;
            }
        }
        self.held += n;
        self.last = Some(taps.narrow(0, n - 1, 1)?);
        Ok(())
    }

    /// The 3 layers on the block of an anchor at position `held` whose normed embedding is `anchor_emb [1, H]`;
    /// the final normed rows `[block, H]`.
    fn block(&self, anchor_emb: &Tensor) -> Result<Tensor> {
        match self.lever {
            DraftLever::Old => self.block_candle(anchor_emb, false),
            DraftLever::Prep => self.block_candle(anchor_emb, true),
            #[cfg(llvq_cuda)]
            DraftLever::Fused => self.block_fused(anchor_emb),
            #[cfg(not(llvq_cuda))]
            DraftLever::Fused => candle_core::bail!("draft lever fused without CUDA"),
        }
    }

    /// [`Self::block`] as candle ops; `prep`: the mask rows of load and one set of rope tables for the block.
    fn block_candle(&self, anchor_emb: &Tensor, prep: bool) -> Result<Tensor> {
        let c = &self.cfg;
        let (b, nh, kvh, hd) = (c.block, c.heads, c.kv_heads, c.head_dim);
        let p0 = self.held;
        let mut h = if prep {
            Tensor::cat(&[&anchor_emb.to_dtype(self.dtype)?, &self.prep.mask_rows], 0)?
        } else {
            let mask = self.wt("mask_embed").to_dtype(self.dtype)?.reshape((1, c.hidden))?;
            Tensor::cat(&[&anchor_emb.to_dtype(self.dtype)?, &mask.broadcast_as((b - 1, c.hidden))?.contiguous()?], 0)?
        };
        let tables = if prep { Some(self.rope_tables(p0, b)?) } else { None };
        for i in 0..c.layers {
            let p = format!("layers.{i}.");
            let res = h.clone();
            let xn = rms(&h, self.wt(&format!("{p}input_layernorm.weight")), c.eps)?;
            let q = lin(&xn, self.wt(&format!("{p}self_attn.q_proj.weight")))?.reshape((b, nh, hd))?;
            let k = lin(&xn, self.wt(&format!("{p}self_attn.k_proj.weight")))?.reshape((b, kvh, hd))?;
            let v = lin(&xn, self.wt(&format!("{p}self_attn.v_proj.weight")))?.reshape((b, kvh, hd))?;
            let q = rms(&q, self.wt(&format!("{p}self_attn.q_norm.weight")), c.eps)?.transpose(0, 1)?;
            let k = rms(&k, self.wt(&format!("{p}self_attn.k_norm.weight")), c.eps)?.transpose(0, 1)?;
            let (q, k) = match &tables {
                None => (self.rope(&q, p0)?, self.rope(&k, p0)?),
                Some((cs, sn)) => (rope_with(&q, cs, sn)?, rope_with(&k, cs, sn)?),
            }; // [nh, b, hd], [kvh, b, hd]
            let v = v.transpose(0, 1)?.contiguous()?;
            let o = self.attend(i, &q, &k, &v, None)?;
            h = (res + lin(&o, self.wt(&format!("{p}self_attn.o_proj.weight")))?)?;
            let res = h.clone();
            let mn = rms(&h, self.wt(&format!("{p}post_attention_layernorm.weight")), c.eps)?;
            let g = lin(&mn, self.wt(&format!("{p}mlp.gate_proj.weight")))?;
            let u = lin(&mn, self.wt(&format!("{p}mlp.up_proj.weight")))?;
            h = (res + lin(&(candle_nn::ops::silu(&g)? * u)?, self.wt(&format!("{p}mlp.down_proj.weight")))?)?;
        }
        rms(&h, self.wt("norm.weight"), c.eps)
    }

    /// Layer `i`'s attention of the block's queries `q [nh, b, hd]` over the context and the block's keys
    /// `k [kvh, b, hd]` and values `v [kvh, b, hd]`: `[b, nh * hd]`. `weights` replaces the chain from the scores to
    /// the BF16 weights (scale, cast, softmax, cast); `None` runs candle's.
    fn attend(&self, i: usize, q: &Tensor, k: &Tensor, v: &Tensor, weights: Option<RowsFn>) -> Result<Tensor> {
        let c = &self.cfg;
        let (b, nh, kvh, hd) = (c.block, c.heads, c.kv_heads, c.head_dim);
        let rep = nh / kvh;
        let p0 = self.held;
        // The context this layer sees: positions before the anchor, from `anchor - window` on a local layer.
        let lo = if c.local.contains(&i) { p0.saturating_sub(c.window) } else { 0 };
        let kc = self.keys[i].narrow(1, lo, p0 - lo)?;
        let vc = self.values[i].narrow(1, lo, p0 - lo)?;
        let keys = Tensor::cat(&[&kc, k], 1)?.contiguous()?; // [kvh, S, hd]
        let vals = Tensor::cat(&[&vc, v], 1)?.contiguous()?;
        // Head g * rep + j reads key head g: the query rows of a group as one matrix.
        let qg = q.contiguous()?.reshape((kvh, rep * b, hd))?;
        let s = qg.matmul(&keys.t()?)?;
        let pr = match weights {
            None => {
                let s = (s * (hd as f64).powf(-0.5))?;
                candle_nn::ops::softmax_last_dim(&s.to_dtype(DType::F32)?)?.to_dtype(self.dtype)?
            }
            Some(f) => f(&s)?,
        };
        pr.matmul(&vals)?.reshape((nh, b, hd))?.transpose(0, 1)?.reshape((b, nh * hd))
    }

    /// [`Self::block_candle`] with `prep`, its candle chains between the products replaced by the `fused` kernels.
    #[cfg(llvq_cuda)]
    fn block_fused(&self, anchor_emb: &Tensor) -> Result<Tensor> {
        let kn = self.kernels.as_ref().ok_or_else(|| candle_core::Error::msg("draft lever fused: kernels not compiled"))?;
        let c = &self.cfg;
        let (b, nh, kvh, hd) = (c.block, c.heads, c.kv_heads, c.head_dim);
        let p0 = self.held;
        // candle's `s * hd^-0.5` on BF16 scores multiplies by the scale cast to BF16.
        let mul = half::bf16::from_f64((hd as f64).powf(-0.5)).to_f32();
        let weights = |s: &Tensor| kn.softmax(s, mul);
        let mut h = Tensor::cat(&[&anchor_emb.to_dtype(self.dtype)?, &self.prep.mask_rows], 0)?;
        let (cs, sn) = self.rope_tables(p0, b)?;
        let mut pending: Option<Tensor> = None;
        for i in 0..c.layers {
            let p = format!("layers.{i}.");
            let (hn, xn) = kn.add_rms(&h, pending.as_ref(), self.wt(&format!("{p}input_layernorm.weight")), c.eps)?;
            h = hn;
            let q = lin(&xn, self.wt(&format!("{p}self_attn.q_proj.weight")))?;
            let k = lin(&xn, self.wt(&format!("{p}self_attn.k_proj.weight")))?;
            let v = lin(&xn, self.wt(&format!("{p}self_attn.v_proj.weight")))?;
            let (q, k, v) = kn.qkv(
                &q,
                &k,
                &v,
                self.wt(&format!("{p}self_attn.q_norm.weight")),
                self.wt(&format!("{p}self_attn.k_norm.weight")),
                &cs,
                &sn,
                (nh, kvh, hd),
                c.eps,
            )?;
            let o = self.attend(i, &q, &k, &v, Some(&weights))?;
            let (hn, mn) = kn.add_rms(&h, Some(&lin(&o, self.wt(&format!("{p}self_attn.o_proj.weight")))?), self.wt(&format!("{p}post_attention_layernorm.weight")), c.eps)?;
            h = hn;
            let g = lin(&mn, self.wt(&format!("{p}mlp.gate_proj.weight")))?;
            let u = lin(&mn, self.wt(&format!("{p}mlp.up_proj.weight")))?;
            pending = Some(lin(&(candle_nn::ops::silu(&g)? * u)?, self.wt(&format!("{p}mlp.down_proj.weight")))?);
        }
        Ok(kn.add_rms(&h, pending.as_ref(), self.wt("norm.weight"), c.eps)?.1)
    }

    /// Up to `k` drafts after `anchor`, the token the target chose for position `held`. `head` maps rows `[1, H]`
    /// (f32) to logits; `embed` is the target's normed embedding of a token, `[1, H]`. Needs at least one committed
    /// position. Under `fused`, the drafts of [`Self::begin`] and [`DraftRun::next`].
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
        if self.lever == DraftLever::Fused {
            let mut run = self.begin(anchor, embed)?;
            let h = DraftHead { capped: head, raw: None };
            return (0..k).map(|_| run.next_head(self, &h).map(|d| d.0)).collect();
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
        let (rpb, hob) = if self.lever == DraftLever::Old {
            (rpb.to_dtype(self.dtype)?, hob.to_dtype(self.dtype)?)
        } else {
            (self.prep.rpb.clone(), self.prep.hob.clone())
        };
        for s in 1..=k {
            let row = hb.narrow(0, s, 1)?;
            let inp = Tensor::cat(&[&state, &w1.narrow(0, prev as usize, 1)?, &row, &f_rnn], 1)?;
            let proj = lin(&inp, rp)?.broadcast_add(&rpb)?;
            let g = candle_nn::ops::sigmoid(&proj.narrow(1, 0, c.rank)?)?;
            let cc = proj.narrow(1, c.rank, c.rank)?.tanh()?;
            let o = proj.narrow(1, 2 * c.rank, c.rank)?.tanh()?;
            state = ((&g * &state)? + ((1.0 - &g)? * cc)?)?;
            let delta = lin(&o, ho)?.broadcast_add(&hob)?;
            let x = (row + delta)?.to_dtype(DType::F32)?;
            let logits = head(&x)?;
            let t = logits.argmax_keepdim(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
            out.push(t);
            prev = t;
        }
        Ok(out)
    }

    /// Up to `k` drafts after `anchor`, each with its probability under the drafter (the softmax of the head's logits
    /// at its pick), stopped by `go`: the draft whose probability `go` refuses is not kept, and no further draft is
    /// made. The candle ops of the `old` path, the probability taken as `1 / sum exp(l - max)` on the device: the
    /// chain the Mac's `--k auto` rule reads ([`crate::decode::AutoRule::Buckets`]). The same tokens as
    /// [`Self::draft`] up to the stop.
    pub fn draft_until(
        &self,
        anchor: u32,
        k: usize,
        go: &mut dyn FnMut(f32) -> bool,
        embed: &dyn Fn(u32) -> Result<Tensor>,
        head: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Vec<(u32, f32)>> {
        let c = &self.cfg;
        if k == 0 {
            return Ok(vec![]);
        }
        if k >= c.block {
            candle_core::bail!("draft: {k} drafts from a block of {}", c.block);
        }
        if self.lever != DraftLever::Old {
            candle_core::bail!("draft_until: the old path only, the drafter is on {}", self.lever.name());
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
            let logits = head(&x)?.to_dtype(DType::F32)?;
            let am = logits.argmax_keepdim(D::Minus1)?.to_dtype(DType::F32)?.flatten_all()?;
            let m = logits.max_keepdim(D::Minus1)?;
            let z = logits.broadcast_sub(&m)?.exp()?.sum_keepdim(D::Minus1)?;
            let p = z.recip()?.flatten_all()?;
            let both = Tensor::cat(&[&am, &p], 0)?.to_vec1::<f32>()?;
            let (t, pt) = (both[0] as u32, both[1]);
            if !go(pt) {
                break;
            }
            out.push((t, pt));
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
        let e = section(&self.dev, 0, || embed(anchor))?;
        let hb = section(&self.dev, 1, || self.block(&e))?;
        let f_rnn = section(&self.dev, 2, || self.mix(last, c.layers, "markov_head.dflare_norm.weight"))?;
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
        self.next_head(d, &DraftHead { capped: head, raw: None })
    }

    /// [`Self::next`] with the head's projection before the softcap at hand, which the `fused` pick reads.
    pub fn next_head(&mut self, d: &Drafter, head: &DraftHead) -> Result<(u32, f32)> {
        let c = &d.cfg;
        let s = self.s + 1;
        if s >= c.block {
            candle_core::bail!("draft: {s} drafts from a block of {}", c.block);
        }
        #[cfg(llvq_cuda)]
        if let (DraftLever::Fused, Some(kn), Some(raw)) = (d.lever, d.kernels.as_ref(), head.raw) {
            return self.next_fused(d, kn, raw);
        }
        let x = self.state_candle(d, s)?;
        let logits = section(&d.dev, 4, || (head.capped)(&x)?.to_dtype(DType::F32))?;
        let (tok, p) = section(&d.dev, 5, || {
            let m = logits.max_keepdim(D::Minus1)?;
            let z = logits.broadcast_sub(&m)?.exp()?.sum_keepdim(D::Minus1)?;
            let t = logits.argmax_keepdim(D::Minus1)?.to_dtype(DType::F32)?;
            let v = Tensor::cat(&[&t, &z], 1)?.flatten_all()?.to_vec1::<f32>()?;
            Ok((v[0] as u32, 1.0 / v[1]))
        })?;
        self.prev = tok;
        self.s = s;
        Ok((tok, p))
    }

    /// Slot `s`'s recurrent step on the candle ops, fed [`Self::prev`]: the row the head reads, `[1, H]` f32.
    fn state_candle(&mut self, d: &Drafter, s: usize) -> Result<Tensor> {
        let c = &d.cfg;
        let w1 = d.wt("markov_head.markov_w1.weight");
        let (rp, rpb) = (d.wt("markov_head.rnn_proj.weight"), d.wt("markov_head.rnn_proj.bias"));
        let (ho, hob) = (d.wt("markov_head.hidden_out.weight"), d.wt("markov_head.hidden_out.bias"));
        section(&d.dev, 3, || {
            let (rpb, hob) = if d.lever == DraftLever::Old {
                (rpb.to_dtype(d.dtype)?, hob.to_dtype(d.dtype)?)
            } else {
                (d.prep.rpb.clone(), d.prep.hob.clone())
            };
            let row = self.hb.narrow(0, s, 1)?;
            let inp = Tensor::cat(&[&self.state, &w1.narrow(0, self.prev as usize, 1)?, &row, &self.f_rnn], 1)?;
            let proj = lin(&inp, rp)?.broadcast_add(&rpb)?;
            let g = candle_nn::ops::sigmoid(&proj.narrow(1, 0, c.rank)?)?;
            let cc = proj.narrow(1, c.rank, c.rank)?.tanh()?;
            let o = proj.narrow(1, 2 * c.rank, c.rank)?.tanh()?;
            self.state = ((&g * &self.state)? + ((1.0 - &g)? * cc)?)?;
            let delta = lin(&o, ho)?.broadcast_add(&hob)?;
            (row + delta)?.to_dtype(DType::F32)
        })
    }

    /// The next slot's softcapped logits on the host (the head's `capped`, whatever the lever), the recurrent state
    /// fed [`Self::prev`] and advanced. [`Self::prev`] is left for the caller to set: the token the slot emits.
    fn slot_logits(&mut self, d: &Drafter, head: &DraftHead) -> Result<Vec<f32>> {
        let s = self.s + 1;
        if s >= d.cfg.block {
            candle_core::bail!("draft: {s} drafts from a block of {}", d.cfg.block);
        }
        #[cfg(llvq_cuda)]
        let x = match (d.lever, d.kernels.as_ref()) {
            (DraftLever::Fused, Some(kn)) => self.state_fused(d, kn, s)?,
            _ => self.state_candle(d, s)?,
        };
        #[cfg(not(llvq_cuda))]
        let x = self.state_candle(d, s)?;
        let l = section(&d.dev, 4, || (head.capped)(&x)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>())?;
        self.s = s;
        Ok(l)
    }

    /// Sampled decoding: the next draft drawn from the head's softcapped softmax over the vocabulary at the
    /// sampler's temperature ([`crate::decode::sample::q_dense`]), and the recurrent state fed the token drawn, so the
    /// slot after it is drafted given that token.
    pub fn next_sampled(&mut self, d: &Drafter, head: &DraftHead, s: &mut crate::repl::Sampler) -> Result<crate::decode::Draft> {
        use crate::decode::phases::{timed, Phase};
        if d.card_q != crate::decode::card::CardMode::Host {
            #[cfg(llvq_cuda)]
            if let Some(raw) = head.raw {
                return self.next_sampled_card(d, raw, s);
            }
            candle_core::bail!(
                "sampled head q on the card ({}): this load's head hands no projection before its softcap (a CUDA load with its int4 head)",
                d.card_q.name()
            );
        }
        let l = timed(Phase::DraftForward, || self.slot_logits(d, head))?;
        let draft = timed(Phase::DraftQ, || crate::decode::sample::draw_draft(crate::decode::sample::q_dense(&l, s.temp)?, s))?;
        self.prev = draft.token;
        Ok(draft)
    }

    /// [`Self::next_sampled`] with the head's `q` drawn on the card ([`crate::decode::card`], `hq_draw`): the
    /// projection before the softcap stays on the card, 40 bytes come back. One value of the stream, as the host's
    /// draw reads one. The draft's whole row of weights is read only when a residual needs it, by a second launch on
    /// the same projection, which must give the same draw. Under `check` the weights are read at once and the draw
    /// replayed on the host ([`crate::decode::card::fixed_draw`]): any difference is refused by name.
    #[cfg(llvq_cuda)]
    fn next_sampled_card(&mut self, d: &Drafter, (raw, vocab, cap): RawHead, s: &mut crate::repl::Sampler) -> Result<crate::decode::Draft> {
        use crate::decode::card::{fixed_draw, fixed_target, CardMode, FixedRow, HQ_TG};
        use crate::decode::phases::{timed, Phase};
        use super::headq_cuda::card_draw;
        let slot = self.s + 1;
        if slot >= d.cfg.block {
            candle_core::bail!("draft: {slot} drafts from a block of {}", d.cfg.block);
        }
        let l = timed(Phase::DraftForward, || -> Result<Tensor> {
            let x = match (d.lever, d.kernels.as_ref()) {
                (DraftLever::Fused, Some(kn)) => self.state_fused(d, kn, slot)?,
                _ => self.state_candle(d, slot)?,
            };
            section(&d.dev, 4, || raw(&x))
        })?;
        let (temp, u53) = (s.temp, s.next_u64() >> 11);
        let check = d.card_q == CardMode::Check;
        let (w, all) = timed(Phase::DraftQ, || card_draw(&l, vocab, cap, temp, u53, check))?;
        if w[4] != 0 {
            candle_core::bail!("sample: a NaN among the head's softcapped logits (sampled head q on the card)");
        }
        let (token, wx, total, wmax) = (w[0] as u32, w[1], w[2], w[3]);
        if let Some(all) = &all {
            let t: u64 = all.iter().sum();
            let replay = fixed_draw(all, fixed_target(u53, t), HQ_TG);
            let big = all.iter().copied().max().unwrap_or(0);
            if t != total || replay != Some(token) || all.get(token as usize) != Some(&wx) || big != wmax {
                candle_core::bail!(
                    "sampled head q check: the card drew {token} (W {wx}, total {total}, largest {wmax}), the host's replay of its weights {replay:?} (total {t}, largest {big})"
                );
            }
        }
        // The projection stays on the card with the draft: a draw on the card (`--sampled-draw`) recomputes the
        // draft's weights there instead of reading them.
        let proj: std::rc::Rc<dyn std::any::Any> = std::rc::Rc::new(super::headq_cuda::HeadqProj { l: l.clone(), vocab, cap, temp });
        let row = match all {
            Some(all) => FixedRow::on_card(move || Ok(all.clone()), proj),
            None => {
                let l = l.clone();
                FixedRow::on_card(
                    move || {
                        let (again, all) = card_draw(&l, vocab, cap, temp, u53, true)?;
                        if again != w {
                            candle_core::bail!("sampled head q: the card's second draw {again:?} is not its first {w:?}");
                        }
                        all.ok_or_else(|| candle_core::Error::msg("sampled head q: no weights read back"))
                    },
                    proj,
                )
            }
        };
        self.prev = token;
        self.s = slot;
        let q = crate::decode::DraftQ::Fixed { wx, total, wmax, row };
        Ok(crate::decode::Draft { token, conf: q.conf(), q })
    }

    /// The next slot's softcapped logits, the recurrent state then fed `token` whatever the logits say: teacher
    /// forcing, what the tests compare [`Self::next_sampled`] with.
    pub fn next_forced(&mut self, d: &Drafter, head: &DraftHead, token: u32) -> Result<Vec<f32>> {
        let l = self.slot_logits(d, head)?;
        self.prev = token;
        Ok(l)
    }

    /// [`Self::next_head`] on the `fused` kernels: the recurrent head's chains and the pick as kernels, its two
    /// products cuBLAS's as in the candle path.
    #[cfg(llvq_cuda)]
    fn next_fused(
        &mut self,
        d: &Drafter,
        kn: &super::draft_cuda::DraftKernels,
        (raw, vocab, cap): RawHead,
    ) -> Result<(u32, f32)> {
        let s = self.s + 1;
        let x = self.state_fused(d, kn, s)?;
        let l = section(&d.dev, 4, || raw(&x))?;
        let (tok, p) = section(&d.dev, 5, || kn.pick(&l, vocab, cap))?;
        self.prev = tok;
        self.s = s;
        Ok((tok, p))
    }

    /// Slot `s`'s recurrent step on the `fused` kernels, fed [`Self::prev`]: the row the head reads.
    #[cfg(llvq_cuda)]
    fn state_fused(&mut self, d: &Drafter, kn: &super::draft_cuda::DraftKernels, s: usize) -> Result<Tensor> {
        let c = &d.cfg;
        section(&d.dev, 3, || {
            let row = self.hb.narrow(0, s, 1)?;
            let inp = kn.rnn_in(&self.state, d.wt("markov_head.markov_w1.weight"), self.prev, &row, &self.f_rnn)?;
            let proj = kn.bias(&lin(&inp, d.wt("markov_head.rnn_proj.weight"))?, &d.prep.rpb)?;
            let g = candle_nn::ops::sigmoid(&proj.narrow(1, 0, c.rank)?)?;
            let (state, o) = kn.gate(&proj, &g, &self.state)?;
            self.state = state;
            kn.out(&lin(&o, d.wt("markov_head.hidden_out.weight"))?, &d.prep.hob, &row)
        })
    }
}

/// Every weight name the drafter reads ([`Drafter::wt`], [`Drafter::mix`], the load), by layer: all are read by every
/// commit and every draft, so a file without one cannot draft (audit S25).
fn weight_names(cfg: &DraftConfig) -> Vec<String> {
    let mut v: Vec<String> = [
        "fuse_weight",
        "mask_embed",
        "norm.weight",
        "markov_head.dflare_norm.weight",
        "markov_head.markov_w1.weight",
        "markov_head.rnn_proj.weight",
        "markov_head.rnn_proj.bias",
        "markov_head.hidden_out.weight",
        "markov_head.hidden_out.bias",
    ]
    .map(String::from)
    .into();
    for l in 0..cfg.layers {
        for n in [
            "dflare_norm",
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.k_proj_ctx",
            "self_attn.v_proj_ctx",
            "self_attn.o_proj",
            "self_attn.q_norm",
            "self_attn.k_norm",
            "self_attn.k_norm_ctx",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ] {
            v.push(format!("layers.{l}.{n}.weight"));
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::{DraftConfig, DraftHead, DraftLever, Drafter};
    use candle_core::{DType, Device, Tensor};
    use std::collections::HashMap;

    fn tiny() -> DraftConfig {
        DraftConfig {
            hidden: 64,
            layers: 3,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            intermediate: 96,
            rope_theta: 1e6,
            local: vec![0, 2],
            window: 5,
            block: 8,
            rank: 8,
            eps: 1e-6,
        }
    }

    const VOCAB: usize = 300;

    /// A drafter of random weights with the checkpoint's names and shapes.
    fn weights(c: &DraftConfig, seed: u64) -> HashMap<String, Tensor> {
        let mut st = seed;
        let mut t = |shape: &[usize], scale: f32, centre: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    centre + scale * (((st >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5)
                })
                .collect();
            Tensor::from_vec(v, shape, &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap()
        };
        let (h, nh, kvh, hd, i, r) = (c.hidden, c.heads, c.kv_heads, c.head_dim, c.intermediate, c.rank);
        let mut w = HashMap::new();
        w.insert("mask_embed".into(), t(&[h], 2.0, 0.0));
        w.insert("fuse_weight".into(), t(&[4, 4], 2.0, 0.0));
        w.insert("norm.weight".into(), t(&[h], 0.5, 1.0));
        for l in 0..c.layers {
            let p = format!("layers.{l}.");
            for n in ["dflare_norm", "input_layernorm", "post_attention_layernorm"] {
                w.insert(format!("{p}{n}.weight"), t(&[h], 0.5, 1.0));
            }
            for (n, rows) in [("q_proj", nh * hd), ("k_proj", kvh * hd), ("v_proj", kvh * hd), ("k_proj_ctx", kvh * hd), ("v_proj_ctx", kvh * hd)] {
                w.insert(format!("{p}self_attn.{n}.weight"), t(&[rows, h], 0.5, 0.0));
            }
            w.insert(format!("{p}self_attn.o_proj.weight"), t(&[h, nh * hd], 0.3, 0.0));
            for n in ["q_norm", "k_norm", "k_norm_ctx"] {
                w.insert(format!("{p}self_attn.{n}.weight"), t(&[hd], 0.5, 1.0));
            }
            w.insert(format!("{p}mlp.gate_proj.weight"), t(&[i, h], 0.5, 0.0));
            w.insert(format!("{p}mlp.up_proj.weight"), t(&[i, h], 0.5, 0.0));
            w.insert(format!("{p}mlp.down_proj.weight"), t(&[h, i], 0.3, 0.0));
        }
        w.insert("markov_head.dflare_norm.weight".into(), t(&[h], 0.5, 1.0));
        w.insert("markov_head.markov_w1.weight".into(), t(&[VOCAB, r], 1.0, 0.0));
        w.insert("markov_head.rnn_proj.weight".into(), t(&[3 * r, 2 * r + 2 * h], 0.4, 0.0));
        w.insert("markov_head.rnn_proj.bias".into(), t(&[3 * r], 0.4, 0.0));
        w.insert("markov_head.hidden_out.weight".into(), t(&[h, r], 0.4, 0.0));
        w.insert("markov_head.hidden_out.bias".into(), t(&[h], 0.4, 0.0));
        w.insert("head".into(), t(&[VOCAB, h], 1.0, 0.0).to_dtype(DType::F32).unwrap());
        w.insert("taps".into(), t(&[40, 4, h], 4.0, 0.0).to_dtype(DType::F32).unwrap());
        w.insert("embed".into(), t(&[VOCAB, h], 2.0, 0.0).to_dtype(DType::F32).unwrap());
        w
    }

    /// Per anchor of a sequence of commits (one position, then several, past the local window): the drafts and the
    /// bits of their probabilities under `lever`, by `begin`/`next` and by `draft`.
    fn chains(lever: DraftLever, dtype: DType) -> Vec<(super::Chain, Vec<u32>)> {
        let c = tiny();
        let mut w = weights(&c, 7);
        let (head, taps, embed) = (w.remove("head").unwrap(), w.remove("taps").unwrap(), w.remove("embed").unwrap());
        let mut d = Drafter::from_tensors(w, c, &Device::Cpu, dtype).unwrap();
        d.set_lever(lever).unwrap();
        let capped = |x: &Tensor| (x.matmul(&head.t()?)? / 30.0)?.tanh()? * 30.0;
        let emb = |t: u32| embed.narrow(0, t as usize, 1);
        let mut out = vec![];
        let mut at = 0;
        for (n, anchor) in [(1, 3u32), (2, 17), (4, 250), (1, 99), (3, 0), (5, 42), (1, 7)] {
            d.append(&taps.narrow(0, at, n).unwrap()).unwrap();
            at += n;
            let mut run = d.begin(anchor, &emb).unwrap();
            let h = DraftHead { capped: &capped, raw: None };
            let tp: super::Chain = (0..7).map(|_| run.next_head(&d, &h).map(|(t, p)| (t, p.to_bits())).unwrap()).collect();
            let dr = d.draft(anchor, 7, &emb, &capped).unwrap();
            out.push((tp, dr));
        }
        assert_eq!(d.held(), at);
        out
    }

    /// Sampled drafting feeds the recurrent head the token it drew, not its argmax: a sampled chain's logits at
    /// every slot are those of a chain teacher-forced on the drawn tokens, its `q` the softmax of those logits at the
    /// temperature, and forcing another token at slot 1 changes slot 2. At a temperature of 3 most draws are not the
    /// argmax, so a chain fed its argmax differs at once. Its mutant: `next_sampled` setting `prev` to the argmax.
    #[test]
    fn a_sampled_chain_feeds_the_token_it_drew() {
        let c = tiny();
        let mut w = weights(&c, 7);
        let (head, taps, embed) = (w.remove("head").unwrap(), w.remove("taps").unwrap(), w.remove("embed").unwrap());
        let mut d = Drafter::from_tensors(w, c, &Device::Cpu, DType::F32).unwrap();
        d.set_lever(DraftLever::Prep).unwrap();
        let capped = |x: &Tensor| (x.matmul(&head.t()?)? / 30.0)?.tanh()? * 30.0;
        let emb = |t: u32| embed.narrow(0, t as usize, 1);
        let h = DraftHead { capped: &capped, raw: None };
        d.append(&taps.narrow(0, 0, 6).unwrap()).unwrap();
        let (mut off_argmax, mut changed) = (0, 0);
        for seed in 0..40u64 {
            let mut s = crate::repl::Sampler { temp: 3.0, top_p: 1.0, state: seed };
            let mut run = d.begin(17, &emb).unwrap();
            let drawn: Vec<crate::decode::Draft> = (0..4).map(|_| run.next_sampled(&d, &h, &mut s).unwrap()).collect();
            let mut forced = d.begin(17, &emb).unwrap();
            for (i, x) in drawn.iter().enumerate() {
                let l = forced.next_forced(&d, &h, x.token).unwrap();
                assert_eq!(x.q, crate::decode::sample::q_dense(&l, 3.0).unwrap(), "seed {seed}, slot {}: not the teacher-forced q", i + 1);
                off_argmax += usize::from(x.token != crate::decode::first_max(&l));
            }
            // Slot 2 after two different tokens at slot 1.
            let mut a = d.begin(17, &emb).unwrap();
            let l1 = a.next_forced(&d, &h, drawn[0].token).unwrap();
            let other = (drawn[0].token + 1) % VOCAB as u32;
            let mut b = d.begin(17, &emb).unwrap();
            assert_eq!(b.next_forced(&d, &h, other).unwrap(), l1);
            changed += usize::from(a.next_forced(&d, &h, 0).unwrap() != b.next_forced(&d, &h, 0).unwrap());
        }
        assert!(off_argmax > 40, "only {off_argmax} draws off the argmax: the test would not see the feed");
        assert_eq!(changed, 40, "slot 2 does not read slot 1's token");
    }

    /// `prep` computes what `old` computes: the same drafts and the same probabilities, bit for bit, by both entry
    /// points, in f32 and in f16 (candle has no BF16 product on the CPU), across commits of one and several positions and past the local window.
    #[test]
    fn prep_drafts_what_old_drafts() {
        for dt in [DType::F32, DType::F16] {
            let old = chains(DraftLever::Old, dt);
            let prep = chains(DraftLever::Prep, dt);
            assert_eq!(old, prep, "{dt:?}");
            // the drafts of `draft` are those of `begin`/`next`, and the chains are not all one token
            for (tp, dr) in &old {
                assert_eq!(&tp.iter().map(|x| x.0).collect::<Vec<_>>(), dr, "{dt:?}");
            }
            let distinct: std::collections::BTreeSet<u32> = old.iter().flat_map(|(_, d)| d.clone()).collect();
            assert!(distinct.len() > 5, "{dt:?}: {distinct:?}");
        }
    }

    /// Preallocated context buffers (audit S24) draft what concatenation drafts, bit for bit, across commits of one
    /// and several positions, past the local window and past a buffer's growth (64 positions); refused mid-sequence.
    #[test]
    fn preallocated_context_drafts_what_concatenation_drafts() {
        let run = |prealloc: bool| {
            let c = tiny();
            let mut w = weights(&c, 11);
            let (head, taps, embed) = (w.remove("head").unwrap(), w.remove("taps").unwrap(), w.remove("embed").unwrap());
            let taps = Tensor::cat(&[&taps, &taps], 0).unwrap();
            let mut d = Drafter::from_tensors(w, c, &Device::Cpu, DType::F32).unwrap();
            d.set_context_prealloc(prealloc).unwrap();
            let capped = |x: &Tensor| (x.matmul(&head.t()?)? / 30.0)?.tanh()? * 30.0;
            let emb = |t: u32| embed.narrow(0, t as usize, 1);
            let (mut out, mut at) = (vec![], 0);
            for (i, n) in [1usize, 2, 4, 7, 3, 8, 5, 6, 1, 8, 7, 8, 4, 6].into_iter().enumerate() {
                d.append(&taps.narrow(0, at, n).unwrap()).unwrap();
                at += n;
                let mut run = d.begin((i * 37 % VOCAB) as u32, &emb).unwrap();
                let h = DraftHead { capped: &capped, raw: None };
                let chain: super::Chain = (0..7).map(|_| run.next_head(&d, &h).map(|(t, p)| (t, p.to_bits())).unwrap()).collect();
                out.push(chain);
            }
            assert!(at > 64, "past one growth");
            assert_eq!(d.held(), at);
            assert!(d.set_context_prealloc(!prealloc).is_err(), "refused mid-sequence");
            out
        };
        assert_eq!(run(true), run(false));
    }

    /// Every name the drafter reads is checked at load: the fixture holds exactly those (with the three test-only
    /// tensors), and a file without any one of them is refused by name instead of panicking at the first draft.
    #[test]
    fn a_missing_weight_is_refused_at_load() {
        let c = tiny();
        let full: HashMap<String, Tensor> =
            weights(&c, 3).into_iter().filter(|(k, _)| !["head", "taps", "embed"].contains(&k.as_str())).collect();
        let names = super::weight_names(&c);
        let mut held: Vec<&String> = full.keys().collect();
        held.sort();
        let mut want: Vec<&String> = names.iter().collect();
        want.sort();
        assert_eq!(held, want, "the fixture holds the names the drafter reads");
        for n in &names {
            let mut w = full.clone();
            w.remove(n);
            let e = Drafter::from_tensors(w, c.clone(), &Device::Cpu, DType::F32).err().expect("refused");
            assert!(e.to_string().contains(n.as_str()), "{n}: {e}");
        }
    }

    #[test]
    fn fused_is_refused_off_cuda_and_levers_parse() {
        let c = tiny();
        let w = weights(&c, 1).into_iter().filter(|(k, _)| !["head", "taps", "embed"].contains(&k.as_str())).collect();
        let mut d = Drafter::from_tensors(w, c, &Device::Cpu, DType::BF16).unwrap();
        assert!(d.set_lever(DraftLever::Fused).is_err());
        assert_eq!(d.lever(), DraftLever::Old);
        assert_eq!(DraftLever::parse_list("old,prep,fused").unwrap(), DraftLever::ALL.to_vec());
        for bad in ["prep", "old,old", "old,quick", "prep,old", ""] {
            assert!(DraftLever::parse_list(bad).is_err(), "{bad} accepted");
        }
    }

    /// A rollback forgets the positions after its mark, in both context modes: A, mark, B, rollback, then C drafts
    /// what A then C drafts on a fresh drafter, bit for bit; a mark past the context is refused.
    #[test]
    fn a_rollback_drafts_as_if_the_positions_never_came() {
        for prealloc in [false, true] {
            let c = tiny();
            let mut w = weights(&c, 13);
            let (head, taps, embed) = (w.remove("head").unwrap(), w.remove("taps").unwrap(), w.remove("embed").unwrap());
            let new = |w: HashMap<String, Tensor>| {
                let mut d = Drafter::from_tensors(w, tiny(), &Device::Cpu, DType::F32).unwrap();
                d.set_context_prealloc(prealloc).unwrap();
                d
            };
            let mut d = new(w.clone());
            let mut fresh = new(w);
            let capped = |x: &Tensor| (x.matmul(&head.t()?)? / 30.0)?.tanh()? * 30.0;
            let emb = |t: u32| embed.narrow(0, t as usize, 1);
            let chain = |d: &Drafter| -> super::Chain {
                let mut run = d.begin(17, &emb).unwrap();
                let h = DraftHead { capped: &capped, raw: None };
                (0..7).map(|_| run.next_head(d, &h).map(|(t, p)| (t, p.to_bits())).unwrap()).collect()
            };
            let (a, b, cc) = (taps.narrow(0, 0, 9).unwrap(), taps.narrow(0, 9, 6).unwrap(), taps.narrow(0, 20, 4).unwrap());
            d.append(&a).unwrap();
            let m = d.mark();
            d.append(&b).unwrap();
            let after_b = chain(&d);
            d.rollback(&m).unwrap();
            assert_eq!(d.held(), 9);
            d.append(&cc).unwrap();
            fresh.append(&a).unwrap();
            fresh.append(&cc).unwrap();
            assert_eq!(chain(&d), chain(&fresh), "prealloc {prealloc}");
            assert_ne!(chain(&d), after_b, "the rolled-back positions changed nothing to undo");
            // drafting right after a rollback reads the mark's last taps: the context of A alone
            d.rollback(&m).unwrap();
            let mut only_a = new(weights(&tiny(), 13).into_iter().filter(|(k, _)| !["head", "taps", "embed"].contains(&k.as_str())).collect());
            only_a.append(&a).unwrap();
            assert_eq!(chain(&d), chain(&only_a), "prealloc {prealloc}");
            d.reset().unwrap();
            assert!(d.rollback(&m).is_err(), "a mark past the context is refused");
            // A mark taken before a reset stays refused once the context has regrown past it (audit 2026-12-13 A4),
            // and so does a mark of another drafter. Its mutant: the context number not checked.
            d.append(&taps.narrow(0, 0, 12).unwrap()).unwrap();
            let e = d.rollback(&m).expect_err("a mark from before the reset is refused");
            assert!(e.to_string().contains("another context"), "{e}");
            assert!(d.rollback(&fresh.mark()).is_err(), "a mark of another drafter is refused");
            assert!(d.rollback(&d.mark()).is_ok());
        }
    }
}
