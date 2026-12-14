//! Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini` @ ed40e7da), the text
//! model in Rust, read from the native checkpoint (NVFP4 experts in layers 0
//! to 19, MXFP8 in 20 to 23), in f32.
//!
//! The reference is transformers 046bdb8cc2,
//! `models/inkling2_loop/modeling_inkling2_loop.py`; every piece cites its
//! line. [`Inkling`] is the whole text model: the embedding, the pre-loop
//! layers 0 to 5, the loop layers 6 to 17 run three times with messages
//! between passes, the post-loop layers 18 to 23, `final_input`, the norm and
//! the output head with its softcap. It implements [`crate::lm::CausalLm`]
//! on [`InklingCache`], one [`SlotCache`] per layer visit (48).
//!
//! The MoE of each layer goes through one seam, [`layers::MoeSource`], chosen
//! per layer by [`LayerExperts`]: the native experts decoded one at a time
//! from the mapping (the default), the dense reconstructions of the lattice
//! codes ([`resident::HatExperts`], a reference arm), or the lattice codes
//! resident on the Metal device ([`resident::ResidentExperts`]).
//!
//! `tests/inkling_oracle.rs` compares the hidden states against f32 dumps of
//! the reference (`ops/inkling/dump_ref.py`).

pub mod attn_dense;
pub mod attn_q8;
pub mod attn_scores;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod attn_wgemm;
#[cfg(llvq_cuda)]
pub mod commit_cuda;
pub mod commit_table;
pub mod config;
pub mod dflash2;
pub mod draft;
pub mod drafters;
#[cfg(llvq_cuda)]
pub mod draft_cuda;
pub mod expert_codes;
pub mod expert_files;
pub mod experts_cpu;
pub mod glue;
pub mod head;
pub mod layers;
pub mod loader;
pub mod moe_act;
pub mod headq_cuda;
pub mod p1;
pub mod pick_cuda;
pub mod rows16;
pub mod tables;
pub mod units;
pub mod levers;
pub mod options;
pub use levers::{
    GlueSums, Levers, PassLevers, RowsLevers, RowsMax, ServedSpec, SpecRows, SpecRule, DEVICE_PICK_SERVED, GLUE_SUMS_SERVED,
};
#[cfg(test)]
mod levers_recorded;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod resident;
pub mod snapshot;
pub mod spec;
#[cfg(ink_glue)]
pub mod attn_bias;
#[cfg(llvq_cuda)]
pub mod resident_cuda;
#[cfg(llvq_cuda)]
pub mod rows_step;
#[cfg(llvq_cuda)]
pub mod spec_cuda;

use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};

/// The most rows one rows pass takes (stage fT of the draft route): the drafter's block of 8, an anchor and seven
/// drafts. The one Rust value of it: `inkrun`, the rows modules (`glue::ROWS_MAX`, the attention and score rows) and
/// the CUDA head read this constant, and every kernel's own copy is checked against it when this crate compiles
/// (`ROWS_MAX` of `ink_attn_rows.cu` and `ink_glue_rows.cu`, `Q8_ROWS_MAX` of `ink_attn_rows_q8.cu`, `HEAD_ROWS_MAX`
/// of `ink_head.cu`). The kernels stay as measured: their value is checked, not injected. Defined in the portable
/// half of the kernel runtime ([`crate::fused::ROWS_MAX`]), which the CUDA head reads without the model module.
pub use crate::fused::ROWS_MAX;

/// The value of `#define NAME <digits>` in a kernel source, at compile time; a missing or empty one stops the build.
const fn cu_define(src: &str, name: &str) -> usize {
    let (s, n, key) = (src.as_bytes(), name.as_bytes(), b"#define ".as_slice());
    let mut i = 0;
    while i + key.len() + n.len() < s.len() {
        let mut j = 0;
        while j < key.len() + n.len() {
            let want = if j < key.len() { key[j] } else { n[j - key.len()] };
            if s[i + j] != want {
                break;
            }
            j += 1;
        }
        if j == key.len() + n.len() && s[i + j] == b' ' {
            let (mut k, mut v) = (i + j + 1, 0usize);
            while k < s.len() && s[k].is_ascii_digit() {
                v = v * 10 + (s[k] - b'0') as usize;
                k += 1;
            }
            assert!(k > i + j + 1, "a #define without digits");
            return v;
        }
        i += 1;
    }
    panic!("no such #define in the kernel source")
}

// Each kernel's own rows bound is ROWS_MAX, and ROWS_MAX is 8: `ink_attn_rows.cu`'s finish takes the rows' log
// scales as eight arguments (`tau0..tau7`), and the drafter's block is 8.
const _: () = {
    assert!(ROWS_MAX == 8, "ink_attn_rows.cu names eight log scales; the drafter's block is 8");
    assert!(cu_define(include_str!("../../kernels/ink_attn_rows.cu"), "ROWS_MAX") == ROWS_MAX);
    assert!(cu_define(include_str!("../../kernels/ink_glue_rows.cu"), "ROWS_MAX") == ROWS_MAX);
    assert!(cu_define(include_str!("../../kernels/ink_attn_rows_q8.cu"), "Q8_ROWS_MAX") == ROWS_MAX);
    assert!(cu_define(include_str!("../../kernels/ink_head.cu"), "HEAD_ROWS_MAX") == ROWS_MAX);
};

// The 16-row units (`rows16`, `--rows-max 16`): one value of their bound, the kernel runtime's and the derivation's;
// the fused commit's table holds the history rows of a pass that long; the commit kernels' history arrays are sized
// by the 8-row bound and hold the taps (at most 8 history rows), not the pass's rows.
const _: () = {
    assert!(rows16::ROWS16 == crate::fused::ROWS16 && ROWS16 == 2 * ROWS_MAX);
    assert!(commit_table::COMMIT_K1_MAX >= ROWS_MAX);
};

/// The most rows of a pass of the 16-row units ([`crate::fused::ROWS16`], `--rows-max 16`).
pub use crate::fused::ROWS16;

// The fused commit's table (`commit_table`) is laid out and bounded as `ink_commit.cu` reads it.
const _: () = {
    assert!(cu_define(include_str!("../../kernels/ink_commit.cu"), "COMMIT_WORDS") == commit_table::COMMIT_WORDS);
    assert!(cu_define(include_str!("../../kernels/ink_commit.cu"), "COMMIT_K1_MAX") == commit_table::COMMIT_K1_MAX);
};

use config::InklingConfig;
use layers::{block_attn_res, LayerWeights, MoeSource, Routing, SlotCache, SlotMark};
use loader::NativeCheckpoint;

/// The embedding output and each pre-loop layer's output and routing.
pub struct PrefixOut {
    pub embed: Tensor,
    pub layers: Vec<Tensor>,
    pub routing: Vec<Routing>,
}

/// The pre-loop part of the model: embedding and layers `0..core_start`
/// (the first slice, kept for its oracle on 64 tokens).
pub struct InklingPrefix {
    pub cfg: InklingConfig,
    ck: NativeCheckpoint,
    layers: Vec<LayerWeights>,
    dev: Device,
}

impl InklingPrefix {
    /// Map `checkpoint` and load the dense weights of layers `0..n_layers`
    /// (`n_layers <= core_start`). Experts stay in the mapping and are
    /// decoded one at a time during the forward.
    pub fn load(config: &Path, checkpoint: &Path, n_layers: usize, dev: &Device) -> anyhow::Result<Self> {
        let cfg = InklingConfig::from_file(config)?;
        anyhow::ensure!(
            n_layers <= cfg.loop_config.core_start,
            "{n_layers} layers asked, the pre-loop part has {}",
            cfg.loop_config.core_start
        );
        let ck = NativeCheckpoint::open(checkpoint)?;
        let layers = (0..n_layers)
            .map(|l| LayerWeights::load(&ck, &cfg, l, dev))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { cfg, ck, layers, dev: dev.clone() })
    }

    /// `Inkling2LoopTextModel.forward`, lines 1359-1376, on fresh caches: the
    /// embedding, then each loaded layer, the layer input appended to the
    /// block states after a boundary layer.
    pub fn forward(&self, ids: &[u32]) -> Result<PrefixOut> {
        let embed = layers::embed(&self.ck, &self.cfg, ids, &self.dev)?;
        let mut h = embed.clone();
        let mut block_states: Vec<Tensor> = vec![];
        let mut out = PrefixOut { embed, layers: vec![], routing: vec![] };
        for lw in &self.layers {
            let experts = self.ck.experts(lw.index)?;
            let (next, routing) =
                lw.forward(&self.cfg, &h, &block_states, None, &experts, &mut SlotCache::default())?;
            if lw.boundary {
                block_states.push(h.clone());
            }
            h = next;
            out.layers.push(h.clone());
            out.routing.push(routing);
        }
        Ok(out)
    }

    pub fn checkpoint(&self) -> &NativeCheckpoint {
        &self.ck
    }
}

/// One layer visit of a forward: the layer, its pass (0 outside the loop, 1
/// to 3 inside), the hidden state after it and the routing of its MoE.
pub struct Visit {
    pub layer: usize,
    pub pass: usize,
    pub hidden: Tensor,
    pub routing: Routing,
}

/// What [`Inkling::forward`] returns.
pub struct ForwardOut {
    /// The normed embedding, `[T, H]`.
    pub embed: Tensor,
    /// The 48 visits in execution order; empty unless asked for.
    pub visits: Vec<Visit>,
    /// Softcapped logits, `[T, vocab]` (or `[1, vocab]` for the last
    /// position only), over the unpadded vocabulary.
    pub logits: Tensor,
    /// The final normed states of every position, `[T, H]`, what the head
    /// reads: only when the visits are recorded (a block drafter's fourth tap).
    pub final_normed: Option<Tensor>,
    /// The four states a block drafter reads at every position, `[T, 4, H]`
    /// in f32: the inputs of visits 5, 23 and 41, then the final normed
    /// state. Only when [`Inkling::set_taps`] is on; copies, the forward is
    /// unchanged.
    pub taps: Option<Tensor>,
}

/// The visits whose input a block drafter reads (`mtp_config.target_layer_ids` 5, 23, 41; the fourth, 48, is the
/// final normed state). Visit `v`'s input is visit `v - 1`'s output when `v` does not start a pass.
pub const DRAFT_TAP_INPUTS: [usize; 3] = [5, 23, 41];

/// Whether a stacked call (`Inkling::forward_rows_exact` with the rows kernels on) leaves its rows pending
/// for [`InklingCache::commit_rows`] (`true`), or keeps them all at once (`false`, the default). For a process.
static DEFER_ROWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turn [`DEFER_ROWS`] on or off.
pub fn set_defer_rows(on: bool) {
    DEFER_ROWS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Per-visit caches of one sequence (48 slots), and the tokens they hold.
#[derive(Debug, Clone)]
pub struct InklingCache {
    slots: Vec<SlotCache>,
    len: usize,
    tokens: Vec<u32>,
    /// Per slot, the convolution inputs of the last stacked call (`Inkling::forward_rows_exact` with the rows
    /// kernels on), for [`Self::advance_rows`]; empty otherwise.
    #[cfg_attr(not(all(ink_glue, target_os = "macos", feature = "metal")), allow(dead_code))]
    rows_in: Vec<[layers::RowIn; 4]>,
    /// Rows of the last stacked call not yet pushed into the rings ([`Self::commit_rows`]); 0 otherwise.
    #[cfg_attr(not(all(ink_glue, target_os = "macos", feature = "metal")), allow(dead_code))]
    pending: usize,
    /// Why the cache is unusable: a rows commit failed after some slots moved ([`Self::commit_slots`]). Every
    /// forward refuses a poisoned cache by naming this.
    poisoned: Option<String>,
}

/// A rows pass on a cache that is not committed yet (stage fT,
/// `Inkling::forward_rows`): it holds the cache, and dropped before
/// [`Self::disarm`] it rolls every slot back to the length the cache had
/// ([`layers::discard_rows`]). So an error between the pass and its commit, or
/// inside the pass, leaves the cache as it was instead of `T` keys past its
/// length in every slot.
#[cfg(any(test, llvq_cuda))]
pub struct RowsUndo<'c> {
    cache: Option<&'c mut InklingCache>,
    len0: usize,
}

#[cfg(any(test, llvq_cuda))]
impl<'c> RowsUndo<'c> {
    /// Armed on `cache` at its current length.
    pub fn new(cache: &'c mut InklingCache) -> Self {
        let len0 = cache.len;
        Self { cache: Some(cache), len0 }
    }

    /// The length the cache had, what a drop rolls back to.
    pub fn len0(&self) -> usize {
        self.len0
    }

    /// The cache, still armed.
    pub fn cache(&mut self) -> &mut InklingCache {
        self.cache.as_deref_mut().expect("armed until disarm")
    }

    /// The cache, no longer rolled back: the commit owns it from here.
    pub fn disarm(mut self) -> &'c mut InklingCache {
        self.cache.take().expect("armed until disarm")
    }
}

#[cfg(any(test, llvq_cuda))]
impl Drop for RowsUndo<'_> {
    fn drop(&mut self) {
        if let Some(c) = self.cache.take() {
            if let Err(e) = layers::discard_rows(&mut c.slots, self.len0) {
                // Unreachable after `SlotCache::check_rows`. A cache past its length must not be used again: it is
                // poisoned, as a failed commit poisons it (audit S2: a panic in `Drop` would kill a serving thread).
                c.poisoned = Some(format!("rows undo failed: the cache cannot go back to {} positions: {e}", self.len0));
            }
        }
    }
}

/// What [`crate::lm::CausalLm::mark`] keeps for [`Inkling`]: the tokens held
/// and, per slot, the positions and the four convolution states.
#[derive(Debug, Clone)]
pub struct InklingMark {
    tokens: Vec<u32>,
    slots: Vec<SlotMark>,
}

impl InklingMark {
    /// Tokens held at the mark.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

impl InklingCache {
    /// Tokens held.
    pub fn len(&self) -> usize {
        self.len
    }

    /// The token ids held, in order.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Make room for `positions` tokens in every slot before the next growth
    /// of its key and value buffers. Nothing held changes. A bounded sliding
    /// slot ([`Inkling::set_kv_window`]) ignores it.
    pub fn reserve(&mut self, positions: usize) -> Result<()> {
        self.slots.iter_mut().try_for_each(|s| s.reserve(positions))
    }

    /// Positions the key and value buffers of every slot are allocated for, summed.
    pub fn allocated_positions(&self) -> usize {
        self.slots.iter().map(SlotCache::capacity).sum()
    }

    /// The state needed to come back here.
    pub fn mark(&self) -> InklingMark {
        InklingMark { tokens: self.tokens.clone(), slots: self.slots.iter().map(SlotCache::mark).collect() }
    }

    /// Cut the cache back to `m`. Refused, with the cache unchanged, when the
    /// tokens of `m` are not a prefix of the tokens the cache holds.
    pub fn rollback(&mut self, m: &InklingMark) -> Result<()> {
        if m.slots.len() != self.slots.len() {
            candle_core::bail!("rollback: a mark of {} slots on a cache of {}", m.slots.len(), self.slots.len());
        }
        let n = m.tokens.len();
        if n > self.len || self.tokens[..n] != m.tokens[..] {
            candle_core::bail!("rollback: the {n} tokens of the mark are not a prefix of the {} the cache holds", self.len);
        }
        if let Some(s) = self.slots.iter().find(|s| s.len() < n) {
            candle_core::bail!("rollback: a slot holds {} positions, the mark {n}", s.len());
        }
        // Every slot accepts before any moves: a bounded sliding slot refuses a rollback deeper than its slack.
        for (i, (s, sm)) in self.slots.iter().zip(&m.slots).enumerate() {
            s.check_rollback(sm).map_err(|e| candle_core::Error::msg(format!("rollback: slot {i}: {e}")))?;
        }
        for (s, sm) in self.slots.iter_mut().zip(&m.slots) {
            s.rollback(sm)?;
        }
        self.len = n;
        self.tokens.truncate(n);
        Ok(())
    }

    /// Why the cache is unusable, when a rows commit failed part way ([`Self::commit_slots`]).
    pub fn poisoned(&self) -> Option<&str> {
        self.poisoned.as_deref()
    }

    /// Run a commit that moves the slots one by one. When it fails, some slots may have moved and others not: the
    /// cache is poisoned (every later forward refuses it by name) and the error returned. Smaller than an atomic
    /// commit, which would need every slot's state copied before the first move.
    #[cfg_attr(not(any(test, llvq_cuda, all(ink_glue, target_os = "macos", feature = "metal"))), allow(dead_code))]
    pub(crate) fn commit_slots(&mut self, what: &str, f: impl FnOnce(&mut [SlotCache]) -> Result<()>) -> Result<()> {
        if let Err(e) = f(&mut self.slots) {
            self.poisoned = Some(format!("{what} failed part way at {} tokens: {e}", self.len));
            return Err(e);
        }
        Ok(())
    }

    /// After a stacked call made with [`set_defer_rows`] on: keep its first `keep` rows, as `keep` one-row
    /// steps would have left the cache, and forget the others. No mark, no read again. A slot that fails poisons
    /// the cache ([`Self::commit_slots`]).
    #[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
    pub fn commit_rows(&mut self, keep: usize) -> Result<()> {
        let n = self.pending;
        if n == 0 || self.rows_in.len() != self.slots.len() {
            candle_core::bail!("commit_rows: no stacked call is pending");
        }
        if keep > n {
            candle_core::bail!("commit_rows: keep {keep} of {n} rows");
        }
        let rows_in = std::mem::take(&mut self.rows_in);
        self.commit_slots("commit_rows", |slots| slots.iter_mut().zip(&rows_in).try_for_each(|(s, r)| s.commit_rows(r, keep, n)))?;
        self.len -= n - keep;
        self.tokens.truncate(self.len);
        self.pending = 0;
        Ok(())
    }

    /// Take back the last `drop` positions of the last call (a draft verify
    /// pass whose last rows were refused). The call must have read at least
    /// `drop` rows with [`layers::set_keep_rows`] on; refused otherwise, the
    /// cache unchanged.
    pub fn cut_last(&mut self, drop: usize) -> Result<()> {
        if drop == 0 {
            return Ok(());
        }
        if drop > self.len {
            candle_core::bail!("cut: {drop} of {} positions", self.len);
        }
        let slots = self.slots.iter().map(|s| s.mark_cut(drop)).collect::<Result<Vec<_>>>()?;
        let m = InklingMark { tokens: self.tokens[..self.len - drop].to_vec(), slots };
        self.rollback(&m)
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Write the whole state in the format of [`snapshot`]: the tokens held,
    /// then every slot. [`Inkling::read_cache`] makes a cache that holds the
    /// same. Nothing changes.
    pub fn write_state(&self, w: &mut dyn std::io::Write) -> Result<()> {
        use snapshot::put_u64;
        w.write_all(snapshot::MAGIC).map_err(|e| candle_core::Error::msg(format!("cache state: {e}")))?;
        put_u64(w, snapshot::VERSION)?;
        put_u64(w, self.slots.len() as u64)?;
        put_u64(w, self.len as u64)?;
        put_u64(w, self.tokens.len() as u64)?;
        let toks: Vec<u8> = self.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        w.write_all(&toks).map_err(|e| candle_core::Error::msg(format!("cache state: {e}")))?;
        self.slots.iter().try_for_each(|s| s.write_state(w))
    }

    /// The slot of every visit, for inspection.
    pub fn slots(&self) -> &[SlotCache] {
        &self.slots
    }
}

/// Where the experts of one layer come from.
pub enum LayerExperts {
    /// The native checkpoint, one expert decoded at a time (NVFP4 or MXFP8).
    Native,
    /// Any other source, owned: the dense reconstructions
    /// (`resident::HatExperts`) or the resident lattice codes
    /// (`resident::ResidentExperts`).
    Source(Box<dyn MoeSource>),
}

/// The whole Inkling 2 Mini text model. Dense weights resident on the
/// device (about 3 GB in f32, the output head in BF16), experts in the
/// mapping.
pub struct Inkling {
    pub cfg: InklingConfig,
    ck: NativeCheckpoint,
    layers: Vec<LayerWeights>,
    /// `message_input.query`, `[4, H]` per loop layer: query, key, value, MLP.
    message_queries: Vec<Tensor>,
    /// `final_input.query` (`attn_res.output_query`), `[1, H]`.
    final_query: Tensor,
    norm: Tensor,
    /// `embed_norm.weight` in f32 on the device, read once at load: the RMS
    /// norm after the embedding row used to read, widen and upload it from
    /// the mapping on every forward call.
    embed_norm: Tensor,
    /// `unembed.weight` rows `0..unpadded_vocab_size`, BF16, `[V, H]`;
    /// `None` when [`LoadOptions::int4_head`] chose the int4 head at load.
    unembed: Option<Tensor>,
    dev: Device,
    /// One entry per layer; [`LayerExperts::Native`] unless set.
    experts: Vec<LayerExperts>,
    /// The layers [`Self::set_expert_files`] took from `native` or `int4`
    /// files, ascending: reference sources, not resident.
    file_layers: Vec<(usize, expert_files::ExpertForm)>,
    /// When set, the wall time of every MoE call, `(layer, seconds)`, the
    /// device synchronized on both sides. Off by default.
    moe_timing: std::sync::Mutex<Option<Vec<(usize, f64)>>>,
    /// The output projection, when set: `head` takes its logits instead of
    /// the BF16 `unembed` rows (plan item D4). `None` unless set.
    pub out_proj: Option<Box<dyn head::OutputProjection>>,
    /// The embedding rows of the sealed file, when set: `forward` takes its rows instead of the
    /// checkpoint's BF16 ones ([`tables`]). `None` unless set.
    pub embed_table: Option<tables::EmbedTable>,
    /// Query rows of one attention score tensor ([`layers::DEFAULT_ATTN_CHUNK`]; `0`: one chunk).
    attn_chunk: usize,
    /// Tokens of a prompt one call of [`Self::forward`] reads ([`Self::set_prefill_piece`]; `0`: the whole prompt).
    prefill_piece: usize,
    /// The slack of the sliding slots of a new cache, when they are bounded ([`Self::set_kv_window`]).
    kv_slack: Option<usize>,
    /// Called after every layer visit when set: a measurement reads the device memory there.
    visit_probe: std::sync::Mutex<Option<VisitProbe>>,
    /// The fused glue kernels, when [`Self::set_glue`] chose them: a one-row
    /// forward then runs [`layers::LayerWeights::forward_fused`].
    #[cfg(ink_glue)]
    glue: Option<std::sync::Arc<glue::Glue>>,
    /// The attention chosen at load ([`Self::load_with_attn`]).
    attn: AttnKind,
    /// The int8 form of the dense attention ([`Self::set_attention_q8`]).
    attn_q8: attn_q8::Q8Mode,
    /// Whether a fused one-row visit hands its routing to the MoE on the
    /// device ([`Self::set_routing_on_device`]); on by default.
    routing_on_device: bool,
    /// Phase 1 ([`Self::set_phase1`]): the BF16 copies of each layer's router
    /// and gates (`bf16w`), and the message queries of every loop layer as
    /// one `[4 n_loop, H]` tensor (`msghoist`); built on first use, kept.
    #[cfg(llvq_cuda)]
    p1_layers: Vec<Option<glue::P1Layer>>,
    #[cfg(llvq_cuda)]
    p1_queries: Option<Tensor>,
    /// Whether [`Self::forward`] copies out the drafter's taps ([`ForwardOut::taps`]).
    taps: std::sync::atomic::AtomicBool,
    /// This model's CUDA levers ([`levers`]): read once at the start of each forward call and handed down to every
    /// call that chooses a kernel. [`Levers::SERVED`] unless set.
    levers: std::sync::Mutex<Levers>,
    /// How the server's speculative loop runs on this model ([`ServedSpec`]); [`ServedSpec::SERVED`] unless set.
    served_spec: std::sync::Mutex<ServedSpec>,
}

/// The small steps of a one-row visit: candle's operations (the default) or
/// the fused glue kernels of [`glue`] (Metal only, class B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlueKind {
    Candle,
    Fused,
}

impl GlueKind {
    pub fn name(self) -> &'static str {
        match self {
            GlueKind::Candle => "candle",
            GlueKind::Fused => "fused",
        }
    }
}

impl std::str::FromStr for GlueKind {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s {
            "candle" => Ok(GlueKind::Candle),
            "fused" => Ok(GlueKind::Fused),
            o => anyhow::bail!("glue {o}: candle or fused"),
        }
    }
}

/// The attention products of a one-row visit: candle's operations on f32
/// matrices (the default), the kernels of [`attn_dense`] on the BF16
/// matrices as the file stores them (Metal and CUDA, class B), or the CPU
/// kernels of `tetra_cpu` on those BF16 matrices held on the host
/// ([`AttnKind::Cpu`]). Chosen at load ([`Inkling::load_with_attn`]):
/// it decides which copy of the matrices the device holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AttnKind {
    #[default]
    Candle,
    Fused,
    /// [`AttnKind::Fused`], and the scores of the row over the cache through
    /// the one launch of [`attn_scores`] (class B too).
    FusedScores,
    /// The seven attention matrices in BF16 on the host, their products
    /// through `tetra_cpu::bf16_matvec` for one row and a few, widened for
    /// candle's matmul on a longer prompt ([`layers::CpuAttnProj`]). The CPU
    /// only; the same products as [`AttnKind::Candle`] to rounding.
    Cpu,
}

impl AttnKind {
    pub fn name(self) -> &'static str {
        match self {
            AttnKind::Candle => "candle",
            AttnKind::Fused => "fused",
            AttnKind::FusedScores => "fused+scores",
            AttnKind::Cpu => "cpu",
        }
    }
}

impl std::str::FromStr for AttnKind {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s {
            "candle" => Ok(AttnKind::Candle),
            "fused" => Ok(AttnKind::Fused),
            "fused+scores" => Ok(AttnKind::FusedScores),
            "cpu" => Ok(AttnKind::Cpu),
            o => anyhow::bail!("attn {o}: candle, fused, fused+scores or cpu"),
        }
    }
}

/// What [`Inkling::load_with`] does beyond the dense weights.
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// The int4 g64 output table (`bin/inktable`'s `unembed.q4g64.llvqraw`):
    /// the head runs through [`head::Q4MetalHead`] and the BF16 `unembed`
    /// rows are never put on the device (plan item D4). Metal, CUDA, or the
    /// CPU ([`head::Q4CpuHead`]). `None`:
    /// the BF16 head, as [`Inkling::load`].
    pub int4_head: Option<std::path::PathBuf>,
    /// A directory of attention records (`bin/inkwh`'s `*.llvqrec`): those
    /// matrices are decoded at load in place of the checkpoint's, which must
    /// not hold them ([`loader::NativeCheckpoint::open_with_attention`]).
    /// `None`: every attention matrix comes from the checkpoint.
    pub attention: Option<std::path::PathBuf>,
}

/// Prompt rows one launch of the resident lattice kernel takes in the
/// Inkling runtime ([`resident_runtime`]): the f32 rows kernel of plan item
/// P1, each row bit for bit the one-row matvec's.
pub const DEFAULT_PREFILL_ROWS: usize = 8;

pub use crate::kernel_profile::{count_launch, probe_begin, probe_charge, probe_end, take_kernel_launches, take_kernel_times};

/// Turn cudarc's event tracking off on the device's context: two events an
/// allocation and one a use, which order nothing while the context holds one
/// stream, candle's (the reasons are at the served door of
/// `fused_cuda::load_resolved`). Call it before the first upload: a slice
/// created while tracking was on keeps recording. Refused on several streams
/// and on another device.
#[cfg(llvq_cuda)]
pub fn cuda_events_off(dev: &Device) -> Result<()> {
    let ctx = dev.as_cuda_device()?.cuda_stream().context().clone();
    if ctx.is_in_multi_stream_mode() {
        candle_core::bail!("events off: the context holds several streams, and that is only safe on one");
    }
    // SAFETY: cudarc's conditions (no free or use across streams before the
    // other stream's work ends, no concurrent writes) are vacuous on one
    // stream, and the context is not in multi-stream mode (checked above).
    // What this safe `pub` function cannot check: that nothing creates a
    // second stream on this context afterwards, which would leave every
    // slice made from here on untracked across streams. Nothing in this crate
    // does (the same argument as `fused_cuda::load_resolved`'s door).
    unsafe { ctx.disable_event_tracking() };
    Ok(())
}

#[cfg(not(llvq_cuda))]
pub fn cuda_events_off(_: &Device) -> Result<()> {
    candle_core::bail!("events off: a CUDA switch, on a CUDA build")
}

/// Plan item K2: compute encoders candle puts in one Metal command buffer on
/// the device Inkling is served on (candle's default is 50). 30 shortens a
/// decode step by 1.88 %, median of 5 alternated rounds [1.31, 3.52], logits
/// byte for byte; every value from 5 to 1,000 reads within the spread of one
/// run (`docs/mesures/inkling-mac-decode-2026-11-26.txt`).
pub const METAL_COMPUTE_PER_BUFFER: &str = "30";

/// The Metal device Inkling is served on, with [`METAL_COMPUTE_PER_BUFFER`].
/// candle reads `CANDLE_METAL_COMPUTE_PER_BUFFER` once, when the device is
/// made; a value already in the environment wins, and an unset variable is
/// unset again afterwards, so no other device of the process sees it. Call it
/// before the process starts reading its environment from other threads.
pub fn new_metal_device() -> Result<Device> {
    const VAR: &str = "CANDLE_METAL_COMPUTE_PER_BUFFER";
    let unset = std::env::var_os(VAR).is_none();
    // SAFETY (open), no `unsafe` block here because this crate is on edition
    // 2021, where `set_var` and `remove_var` are safe functions; on 2024 they
    // are `unsafe` for this reason. Writing the environment while another
    // thread reads it (`getenv` in libc, the allocator, a logger) is a data
    // race on POSIX. The doc above asks callers to run this before other
    // threads read the environment, but it is a safe `pub` function and the
    // runtime calls it inside the running server (BUG-16).
    if unset {
        std::env::set_var(VAR, METAL_COMPUTE_PER_BUFFER);
    }
    let dev = Device::new_metal(0);
    if unset {
        std::env::remove_var(VAR);
    }
    dev
}

/// The runtime the resident experts launch through: the served tables and
/// tile, with `prefill_rows` rows a prompt launch (1: one matvec a row, the
/// path before P1; 2, 4 or 8: the f32 rows kernel).
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn resident_runtime(dev: &Device, prefill_rows: usize) -> Result<std::sync::Arc<crate::fused_metal::MetalRuntime>> {
    let rt = resident::served_runtime(dev)?;
    if prefill_rows == 1 {
        return Ok(rt);
    }
    let mut rt = std::sync::Arc::try_unwrap(rt)
        .map_err(|_| candle_core::Error::msg("served_runtime handed a shared runtime"))?;
    let t = rt.tuning();
    rt.set_tuning(crate::fused_metal::MetalTuning { prefill_rows, ..t })?;
    Ok(std::sync::Arc::new(rt))
}

/// What [`Inkling::set_visit_probe`] takes.
pub type VisitProbe = Box<dyn FnMut() + Send>;

/// A source whose calls are timed, the device drained before and after.
struct TimedMoe<'a> {
    inner: &'a dyn MoeSource,
    dev: &'a Device,
    layer: usize,
    out: &'a std::sync::Mutex<Option<Vec<(usize, f64)>>>,
}

impl MoeSource for TimedMoe<'_> {
    fn moe(&self, x: &Tensor, routing: &Routing, cfg: &InklingConfig) -> Result<Tensor> {
        self.dev.synchronize()?;
        let t = std::time::Instant::now();
        let y = self.inner.moe(x, routing, cfg)?;
        self.dev.synchronize()?;
        if let Some(v) = self.out.lock().expect("no panic holds this lock").as_mut() {
            v.push((self.layer, t.elapsed().as_secs_f64()));
        }
        Ok(y)
    }

    fn moe_with(&self, x: &Tensor, routing: &Routing, cfg: &InklingConfig, lv: &Levers) -> Result<Tensor> {
        self.dev.synchronize()?;
        let t = std::time::Instant::now();
        let y = self.inner.moe_with(x, routing, cfg, lv)?;
        self.dev.synchronize()?;
        if let Some(v) = self.out.lock().expect("no panic holds this lock").as_mut() {
            v.push((self.layer, t.elapsed().as_secs_f64()));
        }
        Ok(y)
    }

    fn moe_routed_on_device(
        &self,
        x: &Tensor,
        sel: &Tensor,
        experts: usize,
        cfg: &InklingConfig,
        lv: &Levers,
    ) -> Result<Option<Tensor>> {
        self.dev.synchronize()?;
        let t = std::time::Instant::now();
        let y = self.inner.moe_routed_on_device(x, sel, experts, cfg, lv)?;
        self.dev.synchronize()?;
        if y.is_some() {
            if let Some(v) = self.out.lock().expect("no panic holds this lock").as_mut() {
                v.push((self.layer, t.elapsed().as_secs_f64()));
            }
        }
        Ok(y)
    }

    fn moe_routed_rows_on_device(
        &self,
        x: &Tensor,
        sel: &Tensor,
        kper: usize,
        experts: usize,
        cfg: &InklingConfig,
    ) -> Result<Option<Tensor>> {
        self.inner.moe_routed_rows_on_device(x, sel, kper, experts, cfg)
    }

    fn take_launches(&self) -> usize {
        self.inner.take_launches()
    }
}

/// `(start, length)` of the calls a prompt of `t` tokens is read in, at most
/// `piece` tokens a call (`0`: one call). No piece holds a single token
/// unless the prompt does: a one-row call takes the decode path (the fused
/// glue and attention kernels where they are on), so a lone last token joins
/// the piece before it, which then holds `piece + 1`.
pub fn prefill_pieces(t: usize, piece: usize) -> Vec<(usize, usize)> {
    if piece == 0 || t <= piece {
        return vec![(0, t)];
    }
    let mut out = vec![];
    let mut start = 0;
    while start < t {
        let mut n = piece.min(t - start);
        if t - start - n == 1 {
            n += 1;
        }
        out.push((start, n));
        start += n;
    }
    out
}

/// Output-head rows widened to f32 per matmul: bounds the f32 copy to
/// `HEAD_CHUNK * H * 4` bytes (151 MB) whatever the vocabulary.
const HEAD_CHUNK: usize = 16384;

impl Inkling {
    /// Map `checkpoint` and load every dense weight onto `dev`.
    pub fn load(config: &Path, checkpoint: &Path, dev: &Device) -> anyhow::Result<Self> {
        Self::load_with(config, checkpoint, dev, &LoadOptions::default())
    }

    /// [`Self::load`] with `opts`: the int4 head in place of the BF16 one,
    /// whose rows are then never put on the device.
    pub fn load_with(config: &Path, checkpoint: &Path, dev: &Device, opts: &LoadOptions) -> anyhow::Result<Self> {
        Self::load_with_attn(config, checkpoint, dev, opts, AttnKind::Candle)
    }

    /// [`Self::load_with`] with the attention `attn`. [`AttnKind::Fused`]:
    /// every layer's attention matrices are read in BF16 into the kernels'
    /// buffers and held there only; a one-row forward runs the kernels, a
    /// several-row one widens a layer's matrices for its call. Metal only.
    pub fn load_with_attn(
        config: &Path,
        checkpoint: &Path,
        dev: &Device,
        opts: &LoadOptions,
        attn: AttnKind,
    ) -> anyhow::Result<Self> {
        let cfg = InklingConfig::from_file(config)?;
        let ck = NativeCheckpoint::open_with_attention(checkpoint, opts.attention.as_deref())?;
        ck.check_coded_attention(&cfg)?;
        let layers = Self::load_layers(&ck, &cfg, dev, attn)?;
        let n_loop = cfg.loop_config.core_end - cfg.loop_config.core_start;
        // Inkling2LoopMergeMessageQueries (core_model_loading.py 823-853): the file holds
        // [query, mlp] and [key, value] per loop layer; merged as [query, key, value, mlp].
        let qm = ck.f32("middle_cycle_cross_pass_queries", dev)?;
        let kv = ck.f32("middle_cycle_cross_pass_kv_queries", dev)?;
        anyhow::ensure!(
            qm.dims2()? == (2 * n_loop, cfg.hidden_size) && kv.dims2()? == (2 * n_loop, cfg.hidden_size),
            "message queries: {:?} and {:?}, expected [{}, {}]",
            qm.dims(),
            kv.dims(),
            2 * n_loop,
            cfg.hidden_size
        );
        let message_queries = (0..n_loop)
            .map(|i| {
                Tensor::cat(
                    &[qm.narrow(0, 2 * i, 1)?, kv.narrow(0, 2 * i, 2)?, qm.narrow(0, 2 * i + 1, 1)?],
                    0,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let final_query = ck.f32("attn_res.output_query", dev)?.unsqueeze(0)?;
        let norm = ck.f32("norm.weight", dev)?;
        let embed_norm = ck.f32("embed_norm.weight", dev)?;
        // Inkling2UnpadVocab: the first `unpadded_vocab_size` rows (lm_head, line 1477)
        let (unembed, out_proj) = match &opts.int4_head {
            None => {
                let unembed = ck.raw("unembed.weight", dev)?;
                anyhow::ensure!(unembed.dtype() == DType::BF16, "unembed.weight: {:?}, expected BF16", unembed.dtype());
                (Some(unembed.narrow(0, 0, cfg.unpadded_vocab_size)?), None)
            }
            Some(path) => (None, Some(Self::int4_head(path, &cfg, dev)?)),
        };
        let experts = (0..cfg.num_hidden_layers).map(|_| LayerExperts::Native).collect();
        Ok(Self {
            cfg,
            ck,
            layers,
            message_queries,
            final_query,
            norm,
            embed_norm,
            unembed,
            dev: dev.clone(),
            experts,
            file_layers: vec![],
            moe_timing: std::sync::Mutex::new(None),
            out_proj,
            embed_table: None,
            attn_chunk: layers::DEFAULT_ATTN_CHUNK,
            prefill_piece: 0,
            kv_slack: None,
            visit_probe: std::sync::Mutex::new(None),
            #[cfg(ink_glue)]
            glue: None,
            attn,
            attn_q8: attn_q8::Q8Mode::Off,
            routing_on_device: true,
            #[cfg(llvq_cuda)]
            p1_layers: vec![],
            #[cfg(llvq_cuda)]
            p1_queries: None,
            taps: std::sync::atomic::AtomicBool::new(false),
            levers: std::sync::Mutex::new(Levers::SERVED),
            served_spec: std::sync::Mutex::new(ServedSpec::SERVED),
        })
    }

    /// Every layer's dense weights, the attention as `attn` asks.
    fn load_layers(ck: &NativeCheckpoint, cfg: &InklingConfig, dev: &Device, attn: AttnKind) -> anyhow::Result<Vec<LayerWeights>> {
        let n = cfg.num_hidden_layers;
        match attn {
            AttnKind::Candle => Ok((0..n).map(|l| LayerWeights::load(ck, cfg, l, dev)).collect::<Result<Vec<_>>>()?),
            AttnKind::Cpu => {
                anyhow::ensure!(dev.is_cpu(), "the CPU attention runs on the CPU, the model is on {dev:?}");
                Ok((0..n).map(|l| LayerWeights::load_cpu(ck, cfg, l)).collect::<Result<Vec<_>>>()?)
            }
            #[cfg(ink_glue)]
            AttnKind::Fused | AttnKind::FusedScores => {
                anyhow::ensure!(
                    dev.is_metal() || dev.is_cuda(),
                    "the fused attention runs on Metal and on CUDA, the model is on {dev:?}"
                );
                let k = std::sync::Arc::new(attn_dense::AttnDense::new(dev)?);
                let row = match attn {
                    AttnKind::FusedScores => Some(std::sync::Arc::new(attn_scores::AttnRow::new(dev)?)),
                    _ => None,
                };
                Ok((0..n).map(|l| LayerWeights::load_dense(ck, cfg, l, dev, &k, row.as_ref())).collect::<Result<Vec<_>>>()?)
            }
            #[cfg(not(ink_glue))]
            AttnKind::Fused | AttnKind::FusedScores => {
                anyhow::bail!("the fused attention needs a macOS build with metal or a Linux build with cuda")
            }
        }
    }

    /// Measurement only (lever L1 of `inkling-150-etude-2026-12-11.txt`):
    /// every attention matrix the CUDA kernels `ad_products` and `ad_out`
    /// read (`wq`, `wr`, the sink, `gate_attn`, `wk`, `wv`, `wo`, and the
    /// key and value `weight_proj` of the dynamic layers) replaced by its
    /// int8 round trip: the BF16 value narrowed to binary16, quantized by
    /// [`crate::embedquant::quantize_affine`] at 8 bits in groups of 64 along
    /// the input, and decoded as [`llvq_artifact::RawTensor::to_f32`]
    /// decodes. Candle's attention only, whose matrices are f32 on the
    /// device; any other value than a widened BF16 is refused. Returns the
    /// SHA-256 of every decoded value in layer order (the order above, f32
    /// little-endian), the number of matrices, of weights, and of BF16 values
    /// that binary16 does not hold exactly.
    pub fn round_attention_q8(&mut self) -> anyhow::Result<(String, usize, usize, usize)> {
        anyhow::ensure!(
            self.attn == AttnKind::Candle,
            "the int8 round trip of the attention reads candle's f32 matrices; this model runs attention {}",
            self.attn.name()
        );
        let mut h = llvq_artifact::sha256::Sha256::new();
        let (mut mats, mut weights, mut inexact) = (0usize, 0usize, 0usize);
        for lw in self.layers.iter_mut() {
            let l = lw.index;
            let a = &mut lw.attn;
            let mut list: Vec<(&str, &mut Tensor)> = vec![
                ("wq", &mut a.wq),
                ("wr", &mut a.wr),
                ("sink", &mut a.sink),
                ("gate", &mut a.gate),
                ("wk", &mut a.wk),
                ("wv", &mut a.wv),
                ("wo", &mut a.wo),
            ];
            if let layers::KvConv::Dynamic { weight_proj, .. } = &mut a.k_conv {
                list.push(("k_weight_proj", weight_proj));
            }
            if let layers::KvConv::Dynamic { weight_proj, .. } = &mut a.v_conv {
                list.push(("v_weight_proj", weight_proj));
            }
            for (name, t) in list {
                let (rows, cols) = t.dims2().map_err(|e| anyhow::anyhow!("layer {l} {name}: {e}"))?;
                anyhow::ensure!(t.dtype() == DType::F32, "layer {l} {name}: {:?}, expected f32", t.dtype());
                let v = t.flatten_all()?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
                let mut bits = Vec::with_capacity(v.len());
                for &x in &v {
                    anyhow::ensure!(x.to_bits() & 0xffff == 0, "layer {l} {name}: {x} is not a widened BF16");
                    bits.push((x.to_bits() >> 16) as u16);
                }
                let p = attn_q8::pack(&format!("layers.{l}.{name}"), &bits, rows, cols)?;
                inexact += p.inexact;
                let back = attn_q8::decode(&p);
                h.update(&attn_q8::le_bytes(&back));
                *t = Tensor::from_vec(back, (rows, cols), t.device())?;
                mats += 1;
                weights += rows * cols;
            }
        }
        Ok((h.finish(), mats, weights, inexact))
    }

    /// Lever L1 on the dense kernels (CUDA): every layer's attention rows
    /// and `wo` put in int8 g64 by [`attn_q8::pack`], read back from the
    /// kernels' BF16 buffers. [`attn_q8::Q8Mode::On`] drops the BF16 buffers
    /// (the int8 form is then the only one, its VRAM is the candidate's);
    /// [`attn_q8::Q8Mode::Both`] keeps them, and [`Self::set_attention_q8_read`] picks
    /// the form at each launch (an A/B in one process). Returns the SHA-256 of the
    /// decoded values in the order of [`Self::round_attention_q8`] (the Mac
    /// reading's `d4cb2bf2...` on the native file), the matrices, weights,
    /// BF16 values inexact in binary16, and the int8 form's device bytes.
    pub fn set_attention_q8(&mut self, mode: attn_q8::Q8Mode) -> anyhow::Result<(String, attn_q8::Q8Stats)> {
        anyhow::ensure!(mode != attn_q8::Q8Mode::Off, "set_attention_q8: on or both");
        anyhow::ensure!(self.attn_q8 == attn_q8::Q8Mode::Off, "set_attention_q8: the int8 form is already built");
        #[cfg(llvq_cuda)]
        {
            anyhow::ensure!(
                matches!(self.attn, AttnKind::Fused | AttnKind::FusedScores),
                "the int8 kernels are the dense attention's; this model runs attention {}",
                self.attn.name()
            );
            let mut h = llvq_artifact::sha256::Sha256::new();
            let mut tot = attn_q8::Q8Stats::default();
            for lw in self.layers.iter_mut() {
                let l = lw.index;
                let Some(d) = lw.attn.dense.as_mut() else { anyhow::bail!("layer {l}: no dense attention") };
                let s = d.w.to_q8(&self.dev, mode == attn_q8::Q8Mode::Both, &mut h).map_err(|e| anyhow::anyhow!("layer {l}: {e}"))?;
                tot.matrices += s.matrices;
                tot.weights += s.weights;
                tot.inexact += s.inexact;
                tot.bytes += s.bytes;
            }
            self.dev.synchronize()?;
            self.attn_q8 = mode;
            self.set_attention_q8_read(mode == attn_q8::Q8Mode::On);
            Ok((h.finish(), tot))
        }
        #[cfg(not(llvq_cuda))]
        {
            anyhow::bail!("the int8 attention kernels need a Linux build with cuda")
        }
    }

    /// What [`Self::set_attention_q8`] built.
    pub fn attention_q8(&self) -> attn_q8::Q8Mode {
        self.attn_q8
    }

    /// Bytes the int8 attention kernels read a token, `(ad_products_q8,
    /// ad_out_q8)`, summed over the visits of [`Self::schedule`], when they
    /// read the int8 form; `None` otherwise.
    pub fn attention_q8_bytes_per_token(&self) -> Option<(usize, usize)> {
        #[cfg(ink_glue)]
        {
            let (mut p, mut o) = (0, 0);
            for (l, _) in self.schedule() {
                let (a, b) = self.layers[l].attn.dense.as_ref()?.w.q8_bytes()?;
                p += a;
                o += b;
            }
            Some((p, o))
        }
        #[cfg(not(ink_glue))]
        None
    }

    /// The attention the model was loaded with.
    pub fn attn(&self) -> AttnKind {
        self.attn
    }

    /// What the load decoded from attention records, as one line a load
    /// prints; `None` when every attention matrix came from the checkpoint.
    pub fn coded_attention(&self) -> Option<String> {
        let names = self.ck.coded_names();
        if names.is_empty() {
            return None;
        }
        let per: Vec<String> = loader::CODED_ATTENTION
            .iter()
            .filter_map(|m| {
                let n = names.iter().filter(|s| s.split('.').nth(3) == Some(m)).count();
                (n > 0).then(|| format!("{m} on {n} layers"))
            })
            .collect();
        Some(format!("attention: {} matrices decoded from records, rounded to BF16 ({})", names.len(), per.join(", ")))
    }

    /// Bytes of the seven attention matrices of every layer on the device:
    /// (as f32 tensors, as BF16: the GPU kernels' buffers or the CPU path's
    /// host matrices).
    pub fn attention_matrix_bytes(&self) -> (usize, usize) {
        let mut f32_bytes = 0;
        #[allow(unused_mut)]
        let mut bf16_bytes = 0;
        for lw in &self.layers {
            let a = &lw.attn;
            for t in [&a.wq, &a.wr, &a.sink, &a.gate, &a.wk, &a.wv, &a.wo] {
                if t.device().same_device(&self.dev) && t.dtype() == DType::F32 {
                    f32_bytes += 4 * t.elem_count();
                }
            }
            #[cfg(ink_glue)]
            if let Some(d) = &a.dense {
                bf16_bytes += d.w.held_bytes().0;
            }
            if let Some(c) = &a.cpu {
                bf16_bytes += c.bytes() as usize;
            }
        }
        (f32_bytes, bf16_bytes)
    }

    /// The int4 head of `path` on `dev`: Metal, CUDA or the CPU.
    #[allow(unused_variables)]
    fn int4_head(path: &Path, cfg: &InklingConfig, dev: &Device) -> anyhow::Result<Box<dyn head::OutputProjection>> {
        if dev.is_cpu() {
            return Ok(Box::new(head::Q4CpuHead::load(path, cfg.unpadded_vocab_size, cfg.hidden_size)?));
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if dev.is_metal() {
            let rt = resident::served_runtime(dev)?;
            let h = head::Q4MetalHead::load(rt, path, cfg.unpadded_vocab_size, cfg.hidden_size)?;
            return Ok(Box::new(h));
        }
        #[cfg(llvq_cuda)]
        if dev.is_cuda() {
            let rt = resident_cuda::served_runtime(dev, cfg)?;
            let h = head::Q4CudaHead::load(rt, path, cfg.unpadded_vocab_size, cfg.hidden_size)?;
            return Ok(Box::new(h));
        }
        anyhow::bail!("the int4 head runs on Metal, CUDA and the CPU; {} asked on {dev:?}", path.display())
    }

    /// Whether the BF16 output rows are on the device.
    pub fn has_bf16_head(&self) -> bool {
        self.unembed.is_some()
    }

    /// Run the small steps of every one-row forward from now on through
    /// `kind`. [`GlueKind::Fused`] compiles the kernels of [`glue`] and is
    /// refused off Metal. A prompt (several rows) always runs candle's.
    pub fn set_glue(&mut self, kind: GlueKind) -> Result<()> {
        match kind {
            GlueKind::Candle => {
                #[cfg(ink_glue)]
                {
                    self.glue = None;
                }
                Ok(())
            }
            #[cfg(ink_glue)]
            GlueKind::Fused => {
                if !(self.dev.is_metal() || self.dev.is_cuda()) {
                    candle_core::bail!("the fused glue runs on Metal and on CUDA, the model is on {:?}", self.dev);
                }
                self.glue = Some(std::sync::Arc::new(glue::Glue::new(&self.dev)?));
                Ok(())
            }
            #[cfg(not(ink_glue))]
            GlueKind::Fused => candle_core::bail!("the fused glue needs a macOS build with metal or a Linux build with cuda"),
        }
    }

    /// With the fused glue, hand the routing of a one-row visit to the MoE
    /// on the device instead of reading it back to the host (plan item D9,
    /// its first half): the same ids and weights reach the same kernels, so
    /// the logits are the same bits, and the host waits on nothing inside a
    /// visit. On by default; a forward that records its visits reads the
    /// routing back whatever this says. Off is the path before it, kept as
    /// the reference of its gate.
    pub fn set_routing_on_device(&mut self, on: bool) {
        self.routing_on_device = on;
    }

    /// Tell every layer's expert source to run the activation of its fused
    /// one-row path in one launch (`true`, the default of a resident layer)
    /// or through candle's operations, the reference of that launch's gate.
    pub fn set_moe_act(&mut self, on: bool) {
        for e in self.experts.iter_mut() {
            if let LayerExperts::Source(s) = e {
                s.set_fused_act(on);
            }
        }
    }

    /// Tell every layer's expert source to take the routed experts of one
    /// row in four launches (`true`, the default where the source has them)
    /// or one expert at a time, the reference of their gate.
    pub fn set_moe_four_launches(&mut self, on: bool) {
        for e in self.experts.iter_mut() {
            if let LayerExperts::Source(s) = e {
                s.set_four_launches(on);
            }
        }
    }

    /// Tell every layer's expert source to take a prompt's rows in one launch
    /// a step for the whole layer (`true`) or one expert and one chunk at a
    /// time (`false`, the default and the reference of the gate).
    pub fn set_moe_batch_rows(&mut self, on: bool) {
        for e in self.experts.iter_mut() {
            if let LayerExperts::Source(s) = e {
                s.set_batch_rows(on);
            }
        }
    }

    /// Turn the levers of phase 1 on (`mask`, [`p1`]) or off (0, the served
    /// path). Each is meant to keep every bit. Builds what the levers read
    /// on first use and keeps it, so a process can alternate the arms: the
    /// phase 1 glue unit, the BF16 copies of the routers and gates (refused
    /// unless exact), the hoisted message queries. Applies to one-row visits
    /// with the fused glue on CUDA; a non-zero mask is refused elsewhere.
    pub fn set_phase1(&mut self, mask: u32) -> Result<()> {
        if let Some(why) = (Levers { p1: mask, ..self.levers() }).refusal() {
            candle_core::bail!("{why}");
        }
        #[cfg(llvq_cuda)]
        {
            if mask != 0 {
                let Some(g) = &self.glue else {
                    candle_core::bail!("phase 1 levers want the fused glue (--glue fused)");
                };
                g.p1_kernels()?;
            }
            if mask & p1::BF16W != 0 && self.p1_layers.is_empty() {
                let mut v = Vec::with_capacity(self.layers.len());
                for lw in &self.layers {
                    let gates = lw.message_gates.as_ref().map(|g| {
                        [&g.q, &g.k, &g.v, &g.mlp].map(|m| [&m.down, &m.forget, &m.gain])
                    });
                    v.push(Some(glue::P1Layer::new(&lw.router_w, gates)?));
                }
                self.p1_layers = v;
            }
            if mask & p1::MSGHOIST != 0 && self.p1_queries.is_none() {
                for q in &self.message_queries {
                    if q.dim(0)? != 4 {
                        candle_core::bail!("msghoist: message queries {:?}, want 4 rows a layer", q.dims());
                    }
                }
                self.p1_queries = Some(Tensor::cat(&self.message_queries, 0)?.contiguous()?);
            }
            self.update_levers(|l| l.p1 = mask);
            Ok(())
        }
        #[cfg(not(llvq_cuda))]
        {
            if mask != 0 {
                candle_core::bail!("the phase 1 levers need a Linux build with cuda");
            }
            self.update_levers(|l| l.p1 = 0);
            Ok(())
        }
    }

    /// Copy out the drafter's taps at every forward from now on ([`ForwardOut::taps`]), or stop. Nothing the forward
    /// computes changes: the taps are copies of states it computes anyway.
    pub fn set_taps(&self, on: bool) {
        self.taps.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// This model's CUDA levers, as the next forward call reads them.
    pub fn levers(&self) -> Levers {
        *self.levers.lock().expect("no panic holds this lock")
    }

    fn update_levers(&self, f: impl FnOnce(&mut Levers)) {
        f(&mut self.levers.lock().expect("no panic holds this lock"));
    }

    /// The kernels of this model's rows passes from the next forward call on ([`RowsLevers`]); the default is the
    /// served path. Each keeps every bit. Takes `&self` so a bench switches them between the arms of one target.
    pub fn set_rows_levers(&self, rows: RowsLevers) {
        self.update_levers(|l| l.rows = rows);
    }

    /// The levers of this model's rows passes beyond their kernels from the next forward call on ([`PassLevers`]);
    /// the default is every one off. Each keeps every bit.
    pub fn set_pass_levers(&self, pass: PassLevers) {
        self.update_levers(|l| l.pass = pass);
    }

    /// Each routed expert decoded once for the slots naming it from the next forward call on
    /// ([`Levers::experts_lead`]); off by default. Keeps every bit.
    pub fn set_experts_lead(&self, on: bool) {
        self.update_levers(|l| l.experts_lead = on);
    }

    /// How the server's speculative loop runs on this model from now on ([`ServedSpec`]).
    pub fn set_served_spec(&self, spec: ServedSpec) {
        *self.served_spec.lock().expect("no panic holds this lock") = spec;
    }

    /// How the server's speculative loop runs on this model.
    pub fn served_spec(&self) -> ServedSpec {
        *self.served_spec.lock().expect("no panic holds this lock")
    }

    /// Run the glue's sums in the tree order ([`Levers::glue_tree`], `--glue-sums tree`) from the next forward call
    /// on, or in the served chain order (the default). CLASS B: other logits. Takes `&self` so a bench alternates the
    /// two orders between the arms of one target. On wants the fused glue on CUDA, and refuses the phase 1 levers
    /// whose kernels it replaces; it compiles the tree unit at once, so a bad source fails here and not mid-step.
    pub fn set_glue_tree(&self, on: bool) -> Result<()> {
        if on {
            #[cfg(llvq_cuda)]
            {
                let Some(g) = &self.glue else {
                    candle_core::bail!("--glue-sums tree wants the fused glue (--glue fused)");
                };
                g.tree_kernels()?;
            }
            #[cfg(not(llvq_cuda))]
            candle_core::bail!("--glue-sums tree: the tree glue has CUDA kernels only, and this build has none");
        }
        if let Some(why) = (Levers { glue_tree: on, ..self.levers() }).refusal() {
            candle_core::bail!("{why}");
        }
        self.update_levers(|l| l.glue_tree = on);
        Ok(())
    }

    /// Pick greedy tokens on the card ([`Levers::device_pick`]) from now on, or on the host (the default).
    pub fn set_device_pick(&self, on: bool) {
        self.update_levers(|l| l.device_pick = on);
    }

    /// Speculative sampling's card levers from now on ([`Levers::sampled_head_q`], [`Levers::sampled_row_p`]), both
    /// `Host` by default. A card mode is refused by name off CUDA, and for the head's `q` on a load whose head hands
    /// no projection before its softcap (the fused int4 head's, [`Self::head_raw`]).
    ///
    /// `draw` ([`Levers::sampled_draw`]): each pass's tests and draw on the card's integer `p`, no row read. It needs the
    /// head's `q` on the card to draw a head's draft there (a host `q` sends its pass to the host path, by name).
    pub fn set_sampled_card(&self, head_q: crate::decode::card::CardMode, row_p: crate::decode::card::CardMode, draw: crate::decode::card::CardMode) -> Result<()> {
        use crate::decode::card::CardMode;
        let card = head_q != CardMode::Host || row_p != CardMode::Host || draw != CardMode::Host;
        if card && !(cfg!(llvq_cuda) && self.dev.is_cuda()) {
            candle_core::bail!("speculative sampling on the card: a CUDA path, and this load is on {:?}", self.dev);
        }
        if head_q != CardMode::Host && self.head_raw().is_none() {
            candle_core::bail!("--sampled-head-q {}: this load's head hands no projection before its softcap", head_q.name());
        }
        self.update_levers(|l| {
            l.sampled_head_q = head_q;
            l.sampled_row_p = row_p;
            l.sampled_draw = draw;
        });
        Ok(())
    }

    /// Every row's first maximum of `logits`: on the card under [`Levers::device_pick`] on a CUDA build and device,
    /// else read to the host ([`crate::decode::pick::host_picks`]). The same tokens either way.
    pub fn picks(&self, logits: &Tensor) -> Result<Vec<u32>> {
        #[cfg(llvq_cuda)]
        if self.levers().device_pick && logits.device().is_cuda() {
            return pick_cuda::device_picks(logits);
        }
        crate::decode::pick::host_picks(logits)
    }

    /// Time every kernel of this model's forward calls on its own ([`crate::kernel_profile`]), or stop.
    pub fn set_kernel_profile(&self, on: bool) {
        self.update_levers(|l| l.kernel_profile = on);
    }

    /// With both attention forms held ([`attn_q8::Q8Mode::Both`]), read the int8 one in every layer of this model
    /// (`true`) or the BF16 one. A layer holding one form reads it whatever this says.
    pub fn set_attention_q8_read(&self, on: bool) {
        self.update_levers(|l| l.attn_q8 = on);
        #[cfg(llvq_cuda)]
        for lw in &self.layers {
            if let Some(d) = lw.attn.dense.as_ref() {
                d.w.set_read_q8(on);
            }
        }
    }

    /// Read the int8 attention four weight rows a warp ([`Levers::attn_quad`], `kernels/ink_attn_quad.cu`) in every
    /// layer of this model from the next forward call on, or with today's kernels (the default). The same bits either
    /// way; a layer that reads BF16 ignores it.
    pub fn set_attention_quad(&self, on: bool) {
        self.update_levers(|l| l.attn_quad = on);
        #[cfg(llvq_cuda)]
        for lw in &self.layers {
            if let Some(d) = lw.attn.dense.as_ref() {
                d.w.set_read_quad(on);
            }
        }
    }

    /// The normed embedding of `ids`, `[T, H]`, as [`Self::forward`] computes it.
    pub fn embed_normed(&self, ids: &[u32]) -> Result<Tensor> {
        let rows = match &self.embed_table {
            Some(t) => t.rows(ids, &self.dev)?,
            None => self.ck.embed_rows(ids, &self.dev)?,
        };
        layers::rms_norm(&rows, &self.embed_norm, self.cfg.rms_norm_eps)
    }

    /// The served head on states `h` `[T, H]` (final normed states, or a drafter's rows): softcapped logits.
    pub fn head_logits(&self, h: &Tensor) -> Result<Tensor> {
        let _census = crate::kernel_profile::scope(self.levers().kernel_profile);
        self.head(h)
    }

    /// Whether [`Self::set_routing_on_device`] is on.
    pub fn routing_on_device(&self) -> bool {
        self.routing_on_device
    }

    /// The glue a one-row forward runs.
    pub fn glue(&self) -> GlueKind {
        #[cfg(ink_glue)]
        if self.glue.is_some() {
            return GlueKind::Fused;
        }
        GlueKind::Candle
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    pub fn checkpoint(&self) -> &NativeCheckpoint {
        &self.ck
    }

    /// `(layer, pass)` of every visit in execution order (lines 1362-1440).
    pub fn schedule(&self) -> Vec<(usize, usize)> {
        let lc = &self.cfg.loop_config;
        let mut v: Vec<(usize, usize)> = (0..lc.core_start).map(|l| (l, 0)).collect();
        for p in 1..=lc.num_passes {
            v.extend((lc.core_start..lc.core_end).map(|l| (l, p)));
        }
        v.extend((lc.core_end..self.cfg.num_hidden_layers).map(|l| (l, 0)));
        v
    }

    /// The cache slot of visit `(layer, pass)`: each pass of a loop layer has
    /// its own (lines 1354-1357 and 1404-1405).
    pub fn slot(&self, layer: usize, pass: usize) -> usize {
        let lc = &self.cfg.loop_config;
        let n_loop = lc.core_end - lc.core_start;
        if layer < lc.core_start {
            layer
        } else if layer < lc.core_end {
            lc.core_start + (pass - 1) * n_loop + (layer - lc.core_start)
        } else {
            lc.core_start + lc.num_passes * n_loop + (layer - lc.core_end)
        }
    }

    pub fn n_slots(&self) -> usize {
        let lc = &self.cfg.loop_config;
        self.cfg.num_hidden_layers + (lc.num_passes - 1) * (lc.core_end - lc.core_start)
    }

    /// An empty cache, its sliding slots bounded when [`Self::set_kv_window`] asked.
    pub fn new_cache(&self) -> InklingCache {
        let mut slots = vec![SlotCache::default(); self.n_slots()];
        if let Some(slack) = self.kv_slack {
            for (layer, pass) in self.schedule() {
                if self.cfg.is_sliding(layer) {
                    slots[self.slot(layer, pass)]
                        .bound(self.cfg.sliding_window_size, slack)
                        .expect("a new slot is empty and the window is not 0");
                }
            }
        }
        InklingCache { slots, len: 0, tokens: vec![], rows_in: vec![], pending: 0, poisoned: None }
    }

    /// A cache that holds what [`InklingCache::write_state`] wrote, its slots
    /// on this model's device. Refused by name, with nothing returned, when
    /// the state is not this model's: another number of slots, a bound that
    /// is not the one [`Self::set_kv_window`] gives a new cache, a damaged
    /// record. The reads after it give the logits the reads after the saved
    /// cache gave, bit for bit.
    pub fn read_cache(&self, r: &mut dyn std::io::Read) -> Result<InklingCache> {
        use snapshot::{get_u64, get_usize};
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| candle_core::Error::msg(format!("cache state: {e}")))?;
        if &magic != snapshot::MAGIC {
            candle_core::bail!("cache state: not a cache state (magic {magic:?})");
        }
        let version = get_u64(r)?;
        if version != snapshot::VERSION {
            candle_core::bail!("cache state: version {version}, this build reads {}", snapshot::VERSION);
        }
        let mut c = self.new_cache();
        let n_slots = get_usize(r, "slots")?;
        if n_slots != c.slots.len() {
            candle_core::bail!("cache state: {n_slots} slots, the model has {}", c.slots.len());
        }
        let len = get_usize(r, "len")?;
        let n = get_usize(r, "tokens")?;
        if n != len {
            candle_core::bail!("cache state: {n} tokens for {len} positions");
        }
        let mut toks = vec![0u8; n.checked_mul(4).ok_or_else(|| candle_core::Error::msg("cache state: tokens"))?];
        r.read_exact(&mut toks).map_err(|e| candle_core::Error::msg(format!("cache state: {e}")))?;
        c.tokens = toks.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        for (i, s) in c.slots.iter_mut().enumerate() {
            s.read_state(r, &self.dev).map_err(|e| candle_core::Error::msg(format!("slot {i}: {e}")))?;
            if s.len() != len {
                candle_core::bail!("cache state: slot {i} holds {} positions, the cache {len}", s.len());
            }
        }
        c.len = len;
        Ok(c)
    }

    /// Bound the sliding slots of every cache made from now on
    /// (`Some(slack)`; [`layers::DEFAULT_KV_SLACK`] is the default slack), or
    /// keep every position in every slot (`None`, the default). A bounded
    /// slot keeps the last `window + slack` positions it has seen, in buffers
    /// of `window + 2 * slack`, and drops its oldest when they are full; the
    /// full slots keep every position. Its scores read the same visible keys
    /// at the same distances. A rollback deeper than `slack` positions is
    /// refused by name. Values: the same products over the visible keys; the
    /// candle path's softmax and value product then run over a shorter row,
    /// so they are not meant to be bit for bit those of a full slot; the
    /// one-row score kernel reads the same keys and is.
    pub fn set_kv_window(&mut self, slack: Option<usize>) {
        self.kv_slack = slack;
    }

    pub fn kv_window(&self) -> Option<usize> {
        self.kv_slack
    }

    /// The native experts of `layer`, decoded one expert at a time.
    pub fn experts(&self, layer: usize) -> Result<loader::NativeExperts<'_>> {
        self.ck.experts(layer)
    }

    /// Take the experts of `layer` from `src` from now on.
    pub fn set_experts(&mut self, layer: usize, src: LayerExperts) {
        self.experts[layer] = src;
    }

    /// Check the forms of every layer's experts ([`expert_files::expert_forms`]:
    /// a layer given twice or nowhere is refused by name) and take the layers
    /// of `native` and `int4` from their files. The lattice layers of `layers`
    /// are only checked here: the backend's loader makes them resident.
    /// Returns the line a load prints, `None` when neither directory is given
    /// and every layer is lattice or the checkpoint's, as before these files.
    pub fn set_expert_files(
        &mut self,
        layers: Option<&Path>,
        native: Option<&Path>,
        int4: Option<&Path>,
    ) -> anyhow::Result<Option<String>> {
        use expert_files::{native_file, ExpertForm, Int4Layer, NativeLayer};
        let n = self.cfg.num_hidden_layers;
        let ck = &self.ck;
        let forms = expert_files::expert_forms(n, layers, native, int4, &|l| ck.has_experts(l))?;
        if native.is_none() && int4.is_none() {
            return Ok(None);
        }
        let t = std::time::Instant::now();
        let (mut nat, mut i4, mut bytes) = (vec![], vec![], 0u64);
        for (l, &form) in forms.iter().enumerate() {
            let src: Box<dyn MoeSource> = match (form, native, int4) {
                (ExpertForm::Native, Some(d), _) => {
                    let path = native_file(d, l);
                    bytes += std::fs::metadata(&path)?.len();
                    let s = NativeLayer::open(&path, l, &self.cfg)?;
                    nat.push(format!("{l} {}", s.codec()));
                    Box::new(s)
                }
                (ExpertForm::Int4, _, Some(d)) => {
                    let s = Int4Layer::load_layer(d, l, &self.cfg)?;
                    bytes += s.bytes();
                    i4.push(l.to_string());
                    Box::new(s)
                }
                _ => continue,
            };
            self.experts[l] = LayerExperts::Source(src);
            self.file_layers.push((l, form));
        }
        let lattice = forms.iter().filter(|&&f| f == ExpertForm::Lattice).count();
        let ckpt = forms.iter().filter(|&&f| f == ExpertForm::Checkpoint).count();
        Ok(Some(format!(
            "experts: lattice on {lattice} layers, native on {} ({}), int4 g128 on {} ({}){}; {:.2} GB of native files mapped and \
             int4 records read in {:.1} s, decoded on the host one expert at a time (reference path)",
            nat.len(),
            nat.join(", "),
            i4.len(),
            i4.join(", "),
            if ckpt > 0 { format!(", the checkpoint's on {ckpt}") } else { String::new() },
            bytes as f64 / 1e9,
            t.elapsed().as_secs_f64()
        )))
    }

    /// The layers taken from `native` or `int4` files ([`Self::set_expert_files`]).
    pub fn file_layers(&self) -> &[(usize, expert_files::ExpertForm)] {
        &self.file_layers
    }

    /// The layers whose experts are not the native ones.
    pub fn substituted_layers(&self) -> Vec<usize> {
        (0..self.experts.len()).filter(|&l| !matches!(self.experts[l], LayerExperts::Native)).collect()
    }

    /// Start (`true`) or stop timing every MoE call. Timing drains the
    /// device around each call, so it slows the forward; the results do not
    /// change.
    pub fn set_moe_timing(&self, on: bool) {
        *self.moe_timing.lock().expect("no panic holds this lock") = if on { Some(vec![]) } else { None };
    }

    /// The `(layer, seconds)` of every MoE call since the last take.
    pub fn take_moe_timing(&self) -> Vec<(usize, f64)> {
        self.moe_timing.lock().expect("no panic holds this lock").as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Take the attention scores of a prompt `rows` query rows at a time
    /// (`0`: the whole prompt in one score tensor). Default
    /// [`layers::DEFAULT_ATTN_CHUNK`]. A prompt no longer than `rows` runs the
    /// operations of one call.
    pub fn set_attn_chunk(&mut self, rows: usize) {
        self.attn_chunk = rows;
    }

    pub fn attn_chunk(&self) -> usize {
        self.attn_chunk
    }

    /// Read a prompt `tokens` at a time ([`Self::forward_pieces`], and so
    /// [`crate::lm::CausalLm::prefill`]); `0`, the default, reads it in one
    /// call. Every transient of a prompt call is then bounded by the piece:
    /// the hidden-wide copies, the relative logits `[heads, T, extent]`, the
    /// rows the experts take. The cache holds the same positions either way.
    /// The logits are not meant to be bit for bit those of one call: the
    /// score products run over other lengths and the experts batch other rows.
    pub fn set_prefill_piece(&mut self, tokens: usize) {
        self.prefill_piece = tokens;
    }

    pub fn prefill_piece(&self) -> usize {
        self.prefill_piece
    }

    /// `ids` through [`Self::forward`] in the pieces of [`prefill_pieces`],
    /// each one appended to `cache` before the next is read. The logits of
    /// the last position, `[1, vocab]`, or of every position, `[T, vocab]`.
    pub fn forward_pieces(&self, ids: &[u32], cache: &mut InklingCache, all_logits: bool) -> Result<Tensor> {
        let pieces = prefill_pieces(ids.len(), self.prefill_piece);
        let mut logits = Vec::with_capacity(if all_logits { pieces.len() } else { 1 });
        for (start, n) in pieces {
            let out = self.forward(&ids[start..start + n], cache, false, all_logits)?;
            if !all_logits {
                logits.clear();
            }
            logits.push(out.logits);
        }
        if logits.len() == 1 {
            return Ok(logits.pop().expect("one piece"));
        }
        Tensor::cat(&logits, 0)
    }

    /// Call `probe` after every layer visit from now on (`None`: stop). It
    /// sees nothing of the forward; a measurement drains the device and reads
    /// its memory there.
    pub fn set_visit_probe(&self, probe: Option<VisitProbe>) {
        *self.visit_probe.lock().expect("no panic holds this lock") = probe;
    }

    /// The source set for `layer`, if any.
    pub fn layer_source(&self, layer: usize) -> Option<&dyn MoeSource> {
        match &self.experts[layer] {
            LayerExperts::Native => None,
            LayerExperts::Source(s) => Some(s.as_ref()),
        }
    }

    /// `Inkling2LoopTextModel.forward` (lines 1350-1443) then the head of
    /// `Inkling2LoopForCausalLM` (lines 1477-1478): `ids` at positions
    /// `cache.len()..`, appended to `cache`. `record` keeps every visit;
    /// `all_logits` computes the logits of every position, else the last.
    /// The experts of each layer are those [`Self::set_experts`] chose.
    /// Refuse a cache of another model, or a poisoned one ([`InklingCache::poisoned`]), by name.
    pub(crate) fn check_cache(&self, cache: &InklingCache, what: &str) -> Result<()> {
        if let Some(why) = &cache.poisoned {
            candle_core::bail!("{what}: the cache is poisoned ({why}); make a new one");
        }
        if cache.slots.len() != self.n_slots() {
            candle_core::bail!("{what}: cache has {} slots, the model {}", cache.slots.len(), self.n_slots());
        }
        Ok(())
    }

    pub fn forward(&self, ids: &[u32], cache: &mut InklingCache, record: bool, all_logits: bool) -> Result<ForwardOut> {
        Ok(self.forward_tapped(ids, cache, record, all_logits, &[])?.0)
    }

    /// [`Self::forward`] that also keeps the outputs of the visits `taps`
    /// (indices in [`Self::schedule`]'s order) and the final normed states,
    /// without recording: the path and its bits are the unrecorded forward's,
    /// the kept tensors are references to states it computes anyway (a plain
    /// step that still feeds a block drafter, `spec_cuda`). The kept list is
    /// `taps.len() + 1` tensors `[T, H]`, empty when `taps` is.
    pub fn forward_tapped(
        &self,
        ids: &[u32],
        cache: &mut InklingCache,
        record: bool,
        all_logits: bool,
        taps: &[usize],
    ) -> Result<(ForwardOut, Vec<Tensor>)> {
        let lv = self.levers();
        let _census = crate::kernel_profile::scope(lv.kernel_profile);
        let mut kept: Vec<Option<Tensor>> = vec![None; taps.len()];
        self.check_cache(cache, "forward")?;
        let lc = &self.cfg.loop_config;
        layers::phases::mark(&self.dev, layers::phases::Phase::Other)?;
        // `layers::embed` on either rows, with the weight kept from the load (one code path, audit S10).
        let embed = self.embed_normed(ids)?;
        layers::phases::mark(&self.dev, layers::phases::Phase::Embed)?;
        let mut visits = vec![];
        let mut h = embed.clone();
        let mut bs: Vec<Tensor> = vec![]; // block states, line 1360
        let mut pre: Option<(Tensor, Vec<Tensor>)> = None;
        let mut prev: Option<(Vec<Tensor>, Tensor)> = None;
        #[cfg(llvq_cuda)]
        let mut hoisted: Option<Tensor> = None;
        let want_taps = self.taps.load(std::sync::atomic::Ordering::Relaxed);
        let mut drafter_taps: Vec<Tensor> = vec![];
        for (visit, (layer, pass)) in self.schedule().into_iter().enumerate() {
            let lw = &self.layers[layer];
            if pass >= 2 && layer == lc.core_start {
                // lines 1398-1402: the previous pass's states past the first loop block feed the messages,
                // and this pass restarts from the pre-loop states
                let (pre_h, pre_bs) = pre.clone().expect("pre-loop states");
                prev = Some((bs[pre_bs.len() + 1..].to_vec(), h.clone()));
                h = pre_h;
                bs = pre_bs;
                // Phase 1, `msghoist`: the messages of every loop layer of this
                // pass in one launch; they read only what the pass starts from.
                #[cfg(llvq_cuda)]
                {
                    hoisted = None;
                    if let (Some(g), Some(q), true) = (&self.glue, &self.p1_queries, lv.p1_on(p1::MSGHOIST)) {
                        let (pbs, ph) = prev.as_ref().expect("set above");
                        if ids.len() == 1 && pbs.len() <= glue::MAX_STATES {
                            let states = pbs.iter().map(|s| s.contiguous()).collect::<Result<Vec<_>>>()?;
                            hoisted = Some(g.messages_x(q, &states, &ph.contiguous()?, lv.glue_tree)?);
                        }
                    }
                }
            }
            let messages = if pass >= 2 {
                let (pbs, ph) = prev.as_ref().expect("previous pass");
                // line 1407: `message_input`, the four queries of this loop layer
                let queries = &self.message_queries[layer - lc.core_start];
                #[cfg(llvq_cuda)]
                let from_hoist = match &hoisted {
                    Some(all) => {
                        let at = 4 * (layer - lc.core_start);
                        Some((0..4).map(|i| all.narrow(0, at + i, 1)).collect::<Result<Vec<_>>>()?)
                    }
                    None => None,
                };
                #[cfg(all(ink_glue, not(llvq_cuda)))]
                let from_hoist: Option<Vec<Tensor>> = None;
                #[cfg(ink_glue)]
                let m = match (&self.glue, from_hoist) {
                    (_, Some(m)) => m,
                    // One launch for the four queries, with the fused glue's sums (class B, as `pre`).
                    (Some(g), None) if ids.len() == 1 && pbs.len() <= glue::MAX_STATES => {
                        let states = pbs.iter().map(|s| s.contiguous()).collect::<Result<Vec<_>>>()?;
                        let out = g.messages_x(&queries.contiguous()?, &states, &ph.contiguous()?, lv.glue_tree)?;
                        (0..queries.dim(0)?).map(|i| out.narrow(0, i, 1)).collect::<Result<Vec<_>>>()?
                    }
                    _ => block_attn_res(queries, pbs, ph)?,
                };
                #[cfg(not(ink_glue))]
                let m = block_attn_res(queries, pbs, ph)?;
                layers::phases::mark(&self.dev, layers::phases::Phase::NormsGates)?;
                Some(m)
            } else {
                None
            };
            let native;
            let src: &dyn MoeSource = match &self.experts[layer] {
                LayerExperts::Native => {
                    native = self.ck.experts(layer)?;
                    &native
                }
                LayerExperts::Source(s) => s.as_ref(),
            };
            let timing_on = self.moe_timing.lock().expect("no panic holds this lock").is_some();
            let timed = TimedMoe { inner: src, dev: &self.dev, layer, out: &self.moe_timing };
            let src: &dyn MoeSource = if timing_on { &timed } else { src };
            let slot = &mut cache.slots[self.slot(layer, pass)];
            #[cfg(ink_glue)]
            let (next, routing) = match &self.glue {
                Some(g) if ids.len() == 1 => {
                    let want_routing = record || !self.routing_on_device;
                    #[cfg(llvq_cuda)]
                    let p1l = self.p1_layers.get(layer).and_then(|l| l.as_ref());
                    #[cfg(not(llvq_cuda))]
                    let p1l = None;
                    lw.forward_fused(&self.cfg, &h, &bs, messages.as_deref(), src, slot, g, want_routing, p1l, &lv)?
                }
                // Several rows: the routing stays on the device when that switch is on and nothing records it.
                g => {
                    let g = g.as_ref().filter(|_| !record && layers::rows_device_routing());
                    lw.forward_rows(&self.cfg, &h, &bs, messages.as_deref(), src, slot, self.attn_chunk, g, &lv)?
                }
            };
            #[cfg(not(ink_glue))]
            let (next, routing) =
                lw.forward_chunked(&self.cfg, &h, &bs, messages.as_deref(), src, slot, self.attn_chunk)?;
            if let Some(p) = self.visit_probe.lock().expect("no panic holds this lock").as_mut() {
                p();
            }
            if lw.boundary {
                bs.push(h.clone());
            }
            h = next;
            if want_taps && DRAFT_TAP_INPUTS.contains(&(visit + 1)) {
                // A copy in a buffer of its own: a later fused step may write where `h` lives.
                drafter_taps.push(h.to_dtype(DType::F32)?.copy()?);
            }
            if pass == 0 && layer + 1 == lc.core_start {
                pre = Some((h.clone(), bs.clone())); // line 1378
            }
            if record {
                visits.push(Visit { layer, pass, hidden: h.clone(), routing });
            }
            for (i, &v) in taps.iter().enumerate() {
                if v == visit {
                    kept[i] = Some(h.clone());
                }
            }
        }
        cache.len += ids.len();
        cache.tokens.extend_from_slice(ids);
        // line 1442-1443: `final_input` over the block states, then the norm
        let h = block_attn_res(&self.final_query, &bs, &h)?.remove(0);
        let h = layers::rms_norm(&h, &self.norm, self.cfg.rms_norm_eps)?;
        let final_normed = if record { Some(h.clone()) } else { None };
        let mut tapped = vec![];
        if !taps.is_empty() {
            for (k, v) in kept.into_iter().zip(taps) {
                tapped.push(k.ok_or_else(|| candle_core::Error::msg(format!("forward_tapped: no visit {v}")))?);
            }
            tapped.push(h.clone());
        }
        let drafter_taps = if want_taps {
            if drafter_taps.len() != DRAFT_TAP_INPUTS.len() {
                candle_core::bail!("taps: {} of {} visits seen", drafter_taps.len(), DRAFT_TAP_INPUTS.len());
            }
            drafter_taps.push(h.to_dtype(DType::F32)?.copy()?);
            Some(Tensor::stack(&drafter_taps, 1)?)
        } else {
            None
        };
        let h = if all_logits { h } else { h.narrow(0, h.dim(0)? - 1, 1)? };
        layers::phases::mark(&self.dev, layers::phases::Phase::NormsGates)?;
        let logits = self.head(&h)?;
        layers::phases::mark(&self.dev, layers::phases::Phase::Head)?;
        Ok((ForwardOut { embed, visits, logits, final_normed, taps: drafter_taps }, tapped))
    }

    /// The head's logits before the softcap, rows past the vocabulary
    /// allowed, the vocabulary and the softcap: what [`Self::head`] caps,
    /// when the head is `out_proj`. `None` on the BF16 rows.
    pub fn head_raw(&self) -> Option<(impl Fn(&Tensor) -> Result<Tensor> + '_, usize, f64)> {
        let p = self.out_proj.as_ref()?;
        let launch_rows = self.levers().head_launch_rows();
        Some((move |h: &Tensor| p.project_padded_rows(h, launch_rows), p.vocab(), self.cfg.final_logit_softcapping))
    }

    /// `ids` read as [`Self::forward`] would read them one at a time, in one
    /// pass over the 48 visits: every row's logits and states are, bit for
    /// bit, those of a one-row call at its position, the slots stepping one
    /// row after the other inside each visit. The rows of a visit go through
    /// [`layers::LayerWeights::forward_fused_rows`]. Fused glue only, never
    /// recorded; the logits of every row, `[T, vocab]`, and the drafter's
    /// taps when they are on.
    #[cfg(ink_glue)]
    pub fn forward_rows_exact(&self, ids: &[u32], cache: &mut InklingCache) -> Result<ForwardOut> {
        let lv = self.levers();
        let _census = crate::kernel_profile::scope(lv.kernel_profile);
        let g = self.glue.as_ref().ok_or_else(|| candle_core::Error::msg("forward_rows_exact: no fused glue"))?;
        self.check_cache(cache, "forward_rows_exact")?;
        if !self.routing_on_device {
            candle_core::bail!("forward_rows_exact: the routing must stay on the device");
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if ids.len() > 1 && layers::rows_kernels() {
            return self.forward_rows_stacked(ids, cache, g);
        }
        let lc = &self.cfg.loop_config;
        let n = ids.len();
        let mut embeds = Vec::with_capacity(n);
        for &id in ids {
            let rows = match &self.embed_table {
                Some(t) => t.rows(&[id], &self.dev)?,
                None => self.ck.embed_rows(&[id], &self.dev)?,
            };
            embeds.push(layers::rms_norm(&rows, &self.embed_norm, self.cfg.rms_norm_eps)?);
        }
        layers::phases::mark(&self.dev, layers::phases::Phase::Embed)?;
        let mut h: Vec<Tensor> = embeds.clone();
        let mut bs: Vec<Vec<Tensor>> = vec![vec![]; n];
        let mut pre: Vec<Option<(Tensor, Vec<Tensor>)>> = vec![None; n];
        let mut prev: Vec<Option<(Vec<Tensor>, Tensor)>> = vec![None; n];
        let want_taps = self.taps.load(std::sync::atomic::Ordering::Relaxed);
        let mut taps: Vec<Vec<Tensor>> = vec![vec![]; n];
        for (visit, (layer, pass)) in self.schedule().into_iter().enumerate() {
            let lw = &self.layers[layer];
            let mut messages: Vec<Option<Vec<Tensor>>> = Vec::with_capacity(n);
            for r in 0..n {
                if pass >= 2 && layer == lc.core_start {
                    let (pre_h, pre_bs) = pre[r].clone().expect("pre-loop states");
                    prev[r] = Some((bs[r][pre_bs.len() + 1..].to_vec(), h[r].clone()));
                    h[r] = pre_h;
                    bs[r] = pre_bs;
                }
                messages.push(if pass >= 2 {
                    let (pbs, ph) = prev[r].as_ref().expect("previous pass");
                    let queries = &self.message_queries[layer - lc.core_start];
                    let m = if pbs.len() <= glue::MAX_STATES {
                        let states = pbs.iter().map(|s| s.contiguous()).collect::<Result<Vec<_>>>()?;
                        let out = g.messages_x(&queries.contiguous()?, &states, &ph.contiguous()?, lv.glue_tree)?;
                        (0..queries.dim(0)?).map(|i| out.narrow(0, i, 1)).collect::<Result<Vec<_>>>()?
                    } else {
                        block_attn_res(queries, pbs, ph)?
                    };
                    Some(m)
                } else {
                    None
                });
            }
            layers::phases::mark(&self.dev, layers::phases::Phase::NormsGates)?;
            let native;
            let src: &dyn MoeSource = match &self.experts[layer] {
                LayerExperts::Native => {
                    native = self.ck.experts(layer)?;
                    &native
                }
                LayerExperts::Source(s) => s.as_ref(),
            };
            let slot = &mut cache.slots[self.slot(layer, pass)];
            let next = lw.forward_fused_rows(&self.cfg, &h, &bs, &messages, src, slot, g, &lv)?;
            for r in 0..n {
                if lw.boundary {
                    bs[r].push(h[r].clone());
                }
            }
            h = next;
            for r in 0..n {
                if want_taps && DRAFT_TAP_INPUTS.contains(&(visit + 1)) {
                    taps[r].push(h[r].to_dtype(DType::F32)?.copy()?);
                }
                if pass == 0 && layer + 1 == lc.core_start {
                    pre[r] = Some((h[r].clone(), bs[r].clone()));
                }
            }
        }
        cache.len += n;
        cache.tokens.extend_from_slice(ids);
        let mut logits = Vec::with_capacity(n);
        for r in 0..n {
            let hr = block_attn_res(&self.final_query, &bs[r], &h[r])?.remove(0);
            let hr = layers::rms_norm(&hr, &self.norm, self.cfg.rms_norm_eps)?;
            if want_taps {
                taps[r].push(hr.to_dtype(DType::F32)?.copy()?);
            }
            logits.push(self.head(&hr)?);
        }
        layers::phases::mark(&self.dev, layers::phases::Phase::Head)?;
        let taps = if want_taps {
            Some(Tensor::cat(&taps.into_iter().map(|t| Tensor::stack(&t, 1)).collect::<Result<Vec<_>>>()?, 0)?)
        } else {
            None
        };
        Ok(ForwardOut { embed: Tensor::cat(&embeds, 0)?, visits: vec![], logits: Tensor::cat(&logits, 0)?, final_normed: None, taps })
    }

    /// [`Self::forward_rows_exact`] with the rows held stacked through the visits and each step one launch
    /// for the rows ([`layers::LayerWeights::forward_fused_stacked`]). Meant to be the same bits.
    #[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
    fn forward_rows_stacked(&self, ids: &[u32], cache: &mut InklingCache, g: &std::sync::Arc<glue::Glue>) -> Result<ForwardOut> {
        let lc = &self.cfg.loop_config;
        let n = ids.len();
        let mut embeds = Vec::with_capacity(n);
        for &id in ids {
            let rows = match &self.embed_table {
                Some(t) => t.rows(&[id], &self.dev)?,
                None => self.ck.embed_rows(&[id], &self.dev)?,
            };
            embeds.push(layers::rms_norm(&rows, &self.embed_norm, self.cfg.rms_norm_eps)?);
        }
        layers::phases::mark(&self.dev, layers::phases::Phase::Embed)?;
        let mut h = Tensor::cat(&embeds, 0)?.to_dtype(DType::F32)?.contiguous()?;
        let mut bs: Vec<Tensor> = vec![];
        let mut pre: Option<(Tensor, Vec<Tensor>)> = None;
        let mut prev: Option<(Vec<Tensor>, Tensor)> = None;
        let want_taps = self.taps.load(std::sync::atomic::Ordering::Relaxed);
        let mut taps: Vec<Tensor> = vec![];
        let mut rows_in = vec![None; cache.slots.len()];
        for (visit, (layer, pass)) in self.schedule().into_iter().enumerate() {
            let lw = &self.layers[layer];
            if pass >= 2 && layer == lc.core_start {
                let (pre_h, pre_bs) = pre.clone().expect("pre-loop states");
                prev = Some((bs[pre_bs.len() + 1..].to_vec(), h.clone()));
                h = pre_h;
                bs = pre_bs;
            }
            let msgs = if pass >= 2 {
                let (pbs, ph) = prev.as_ref().expect("previous pass");
                let queries = &self.message_queries[layer - lc.core_start];
                if pbs.len() <= glue::MAX_STATES {
                    Some(g.messages_rows(&queries.contiguous()?, pbs, ph, n)?)
                } else {
                    let mut rows = Vec::with_capacity(n);
                    for r in 0..n {
                        let pr = pbs.iter().map(|s| s.narrow(0, r, 1)).collect::<Result<Vec<_>>>()?;
                        let m = block_attn_res(queries, &pr, &ph.narrow(0, r, 1)?)?;
                        rows.push(Tensor::cat(&m, 0)?);
                    }
                    Some(Tensor::stack(&rows, 0)?.contiguous()?)
                }
            } else {
                None
            };
            layers::phases::mark(&self.dev, layers::phases::Phase::NormsGates)?;
            let native;
            let src: &dyn MoeSource = match &self.experts[layer] {
                LayerExperts::Native => {
                    native = self.ck.experts(layer)?;
                    &native
                }
                LayerExperts::Source(s) => s.as_ref(),
            };
            let si = self.slot(layer, pass);
            let slot = &mut cache.slots[si];
            let (next, ins) = lw.forward_fused_stacked(&self.cfg, &h, &bs, msgs.as_ref(), src, slot, g)?;
            rows_in[si] = Some(ins);
            if lw.boundary {
                bs.push(h.clone());
            }
            h = next;
            if want_taps && DRAFT_TAP_INPUTS.contains(&(visit + 1)) {
                taps.push(h.copy()?);
            }
            if pass == 0 && layer + 1 == lc.core_start {
                pre = Some((h.clone(), bs.clone()));
            }
        }
        cache.len += n;
        cache.tokens.extend_from_slice(ids);
        cache.rows_in = rows_in.into_iter().collect::<Option<Vec<_>>>().ok_or_else(|| candle_core::Error::msg("a slot not visited"))?;
        cache.pending = n;
        if !DEFER_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
            cache.commit_rows(n)?;
        }
        let mut finals = Vec::with_capacity(n);
        for r in 0..n {
            let br = bs.iter().map(|s| s.narrow(0, r, 1)).collect::<Result<Vec<_>>>()?;
            let hr = block_attn_res(&self.final_query, &br, &h.narrow(0, r, 1)?)?.remove(0);
            finals.push(layers::rms_norm(&hr, &self.norm, self.cfg.rms_norm_eps)?);
        }
        // One head call for the rows (`inkverify xident` holds it to the one-row step's bits).
        let hn = Tensor::cat(&finals, 0)?;
        let logits = vec![self.head(&hn)?];
        let finals: Vec<Tensor> =
            if want_taps { finals.iter().map(|t| t.to_dtype(DType::F32)?.copy()).collect::<Result<_>>()? } else { vec![] };
        layers::phases::mark(&self.dev, layers::phases::Phase::Head)?;
        let taps = if want_taps {
            taps.push(Tensor::cat(&finals, 0)?);
            Some(Tensor::stack(&taps, 1)?)
        } else {
            None
        };
        Ok(ForwardOut { embed: Tensor::cat(&embeds, 0)?, visits: vec![], logits: Tensor::cat(&logits, 0)?, final_normed: None, taps })
    }

    /// `lm_head` then the softcap (lines 1477-1478 and 751-757), the BF16
    /// rows widened to f32 a chunk at a time, or the logits of `out_proj`
    /// when it is set.
    fn head(&self, h: &Tensor) -> Result<Tensor> {
        self.head_rows(h, &self.levers())
    }

    /// [`Self::head`] under the levers `lv` of the forward call that reads it: the rows kernels choose how many
    /// rows a launch of the int4 head takes, each row's logits unchanged.
    fn head_rows(&self, h: &Tensor, lv: &Levers) -> Result<Tensor> {
        if layers::phases::switch("skip_head") {
            return Tensor::zeros((h.dim(0)?, self.cfg.unpadded_vocab_size), DType::F32, h.device());
        }
        let logits = self.head_rows_uncapped(h, lv)?;
        let cap = self.cfg.final_logit_softcapping;
        (logits / cap)?.tanh()? * cap
    }

    /// The served head on states `h` `[T, H]` before its softcap: logits `[T, vocab]` over the unpadded vocabulary,
    /// the values [`Self::head_logits`] caps. What a drafter that softcaps after its own correction reads (DFlash2,
    /// [`dflash2`]).
    pub fn head_logits_uncapped(&self, h: &Tensor) -> Result<Tensor> {
        let _census = crate::kernel_profile::scope(self.levers().kernel_profile);
        self.head_rows_uncapped(h, &self.levers())
    }

    /// [`Self::head_rows`] before the softcap.
    fn head_rows_uncapped(&self, h: &Tensor, lv: &Levers) -> Result<Tensor> {
        if let Some(p) = &self.out_proj {
            return p.project_rows(h, lv.head_launch_rows());
        }
        let Some(unembed) = &self.unembed else {
            candle_core::bail!("no output head: the BF16 rows were not loaded and no projection is set")
        };
        let v = unembed.dim(0)?;
        let mut parts = vec![];
        let mut start = 0;
        while start < v {
            let n = HEAD_CHUNK.min(v - start);
            let w = unembed.narrow(0, start, n)?.to_dtype(DType::F32)?;
            parts.push(layers::linear(h, &w)?);
            start += n;
        }
        Tensor::cat(&parts, 1)
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl Inkling {
    /// Make resident on the device every layer of `layers_dir` (`D/layers`)
    /// whose `VERIFIED` file exists; the others keep their native experts.
    /// Returns the resident layers and what each upload cost. The model must
    /// live on the Metal device of `rt`.
    pub fn make_resident(
        &mut self,
        layers_dir: &Path,
        rt: std::sync::Arc<crate::fused_metal::MetalRuntime>,
    ) -> Result<Vec<(usize, resident::UploadStats)>> {
        let mut out = vec![];
        for l in resident::verified_layers(layers_dir, self.cfg.num_hidden_layers) {
            let dir = layers_dir.join(format!("L{l:02}"));
            let r = resident::ResidentExperts::load(rt.clone(), &self.dev, &dir, l, &self.cfg)?;
            out.push((l, r.stats.clone()));
            self.experts[l] = LayerExperts::Source(Box::new(r));
        }
        Ok(out)
    }

    /// Take the experts of each layer of `layers` from the dense
    /// reconstructions beside its codes (`Lxx/w13_hat`, `Lxx/w2_hat`).
    pub fn use_reconstructions(&mut self, layers_dir: &Path, layers: &[usize]) -> Result<()> {
        for &l in layers {
            let h = resident::HatExperts::open(&layers_dir.join(format!("L{l:02}")), &self.cfg)?;
            self.experts[l] = LayerExperts::Source(Box::new(h));
        }
        Ok(())
    }
}

impl Inkling {
    /// Lattice-kernel launches of every substituted layer since the last
    /// call, and reset.
    pub fn take_launches(&self) -> usize {
        self.experts
            .iter()
            .map(|e| match e {
                LayerExperts::Native => 0,
                LayerExperts::Source(s) => s.take_launches(),
            })
            .sum()
    }
}

impl crate::lm::CausalLm for Inkling {
    type Cache = InklingCache;
    type Mark = InklingMark;

    // The logits have the unpadded rows only (`Inkling2UnpadVocab`); the
    // config's `vocab_size` is the padded embedding, 201,024.
    #[allow(clippy::misnamed_getters)]
    fn vocab_size(&self) -> usize {
        self.cfg.unpadded_vocab_size
    }

    fn new_cache(&self) -> Self::Cache {
        Inkling::new_cache(self)
    }

    fn prefill(&self, tokens: &[u32], cache: &mut Self::Cache) -> Result<Tensor> {
        let logits = self.forward_pieces(tokens, cache, false)?;
        logits.reshape((1, 1, self.cfg.unpadded_vocab_size))
    }

    fn step(&self, token: u32, offset: usize, cache: &mut Self::Cache) -> Result<Tensor> {
        if offset != cache.len() {
            candle_core::bail!("step at offset {offset}, the cache holds {} tokens", cache.len());
        }
        let out = self.forward(&[token], cache, false, false)?;
        out.logits.reshape((1, 1, self.cfg.unpadded_vocab_size))
    }

    fn mark(&self, cache: &Self::Cache) -> Self::Mark {
        cache.mark()
    }

    fn rollback(&self, cache: &mut Self::Cache, mark: &Self::Mark) -> Result<()> {
        cache.rollback(mark)
    }
}

#[cfg(test)]
mod tests {
    //! A tiny whole model, the one of `tests/inkling_wave1.rs`: 12 layers, the
    //! loop of layers 6 to 11 run three times (24 visits), a sliding window of
    //! 4 and a relative extent of 6, every layer on dense experts.

    use super::*;
    use crate::lm::CausalLm;
    use layers::ExpertSource;

    /// splitmix64, mapped to `[-a, a)`.
    struct Gen(u64);

    impl Gen {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn uniform(&mut self, a: f32) -> f32 {
            let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
            (2.0 * u - 1.0) * a
        }

        fn tensor(&mut self, shape: &[usize], a: f32) -> Tensor {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|_| self.uniform(a)).collect();
            Tensor::from_vec(v, shape, &Device::Cpu).expect("host tensor")
        }

        fn norm(&mut self, n: usize) -> Tensor {
            let v: Vec<f32> = (0..n).map(|_| 1.0 + self.uniform(0.1)).collect();
            Tensor::from_vec(v, n, &Device::Cpu).expect("host tensor")
        }
    }

    struct DenseExperts(Vec<(Tensor, Tensor)>);

    impl ExpertSource for DenseExperts {
        fn count(&self) -> usize {
            self.0.len()
        }
        fn expert(&self, e: usize, _dev: &Device) -> Result<(Tensor, Tensor)> {
            Ok(self.0[e].clone())
        }
    }

    /// The tiny model on the CPU, written to a directory of its own and loaded by [`Inkling::load`].
    fn tiny_model() -> Inkling {
        static CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("inkling_mod_tiny_{}_{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.json");
        let json = serde_json::json!({
            "hidden_size": 48, "num_hidden_layers": 12, "vocab_size": 64, "unpadded_vocab_size": 60,
            "num_attention_heads": 6, "num_key_value_heads": 2, "head_dim": 8,
            "swa_head_dim": 8, "swa_num_attention_heads": 6, "swa_num_key_value_heads": 2,
            "sliding_window_size": 4, "d_rel": 4, "rel_extent": 6,
            "log_scaling_n_floor": 16, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8.0, "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 6,
            "n_routed_experts": 8, "num_experts_per_tok": 2, "intermediate_size": 32,
            "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 2.5,
            "loop_config": {"core_start": 6, "core_end": 12, "num_passes": 3, "gate_rank": 4}
        });
        std::fs::write(&cfg_path, json.to_string()).unwrap();
        let cfg = InklingConfig::from_file(&cfg_path).unwrap();
        let mut g = Gen(0x5eed_1a71);
        let (h, k, rank) = (cfg.hidden_size, cfg.sconv_kernel_size, cfg.loop_config.gate_rank);
        let mut t: Vec<(String, Tensor)> = vec![];
        let mut put = |name: String, x: Tensor| t.push((format!("model.llm.{name}"), x));
        for l in 0..cfg.num_hidden_layers {
            let p = |s: &str| format!("layers.{l}.{s}");
            let sliding = cfg.is_sliding(l);
            let (nh, nkv, hd) = cfg.attn_shape(l);
            let ext = cfg.layer_rel_extent(l);
            let wa = 1.0 / (h as f32).sqrt();
            put(p("attn.wq_du.weight"), g.tensor(&[nh * hd, h], wa));
            put(p("attn.q_l2_clip.scale"), g.tensor(&[nh, hd], 1.0));
            put(p("attn.wk_dv.weight"), g.tensor(&[nkv * hd, h], wa));
            put(p("attn.wv_dv.weight"), g.tensor(&[nkv * hd, h], wa));
            for which in ["k", "v"] {
                if sliding {
                    put(p(&format!("attn.{which}_sconv.weight")), g.tensor(&[nkv * hd, 1, k], 0.5));
                } else {
                    put(p(&format!("attn.{which}_sconv.static_w")), g.tensor(&[k, nkv * hd], 0.5));
                    put(p(&format!("attn.{which}_sconv.weight_proj")), g.tensor(&[nkv * k, h], wa));
                }
            }
            put(p("attn.gate_attn.weight"), g.tensor(&[nh * hd, h], wa));
            put(p("attn.wo_ud.weight"), g.tensor(&[h, nh * hd], 1.0 / ((nh * hd) as f32).sqrt()));
            put(p("attn.attn_sink_proj.weight"), g.tensor(&[nh, h], wa));
            put(p("attn.wr_du.weight"), g.tensor(&[nh * cfg.d_rel, h], wa));
            put(p("attn.rel_l2_clip.scale"), g.tensor(&[nh, cfg.d_rel], 1.0));
            put(p("attn.rel_logits_proj.proj"), g.tensor(&[cfg.d_rel, ext], 1.0));
            if l > 0 {
                put(format!("attn_res.attn_queries.{}", l - 1), g.tensor(&[if sliding { 1 } else { 3 }, h], 1.0));
            }
            if sliding {
                put(p("attn_norm.weight"), g.norm(h));
            } else {
                for n in ["q_input_norm", "k_input_norm", "v_input_norm"] {
                    put(p(&format!("{n}.weight")), g.norm(h));
                }
            }
            if cfg.is_loop_layer(l) {
                for which in ["attn", "k", "v", "mlp"] {
                    put(p(&format!("controllers.{which}.down_weight")), g.tensor(&[rank, 2 * h], 0.2));
                    put(p(&format!("controllers.{which}.forget_weight")), g.tensor(&[h, rank], 0.3));
                    put(p(&format!("controllers.{which}.gain_weight")), g.tensor(&[h, rank], 0.3));
                }
            }
            put(format!("attn_res.mlp_queries.{l}"), g.tensor(&[h], 1.0));
            put(p("mlp_norm.weight"), g.norm(h));
            put(p("attn_sconv.weight"), g.tensor(&[h, 1, k], 0.5));
            put(p("mlp_sconv.weight"), g.tensor(&[h, 1, k], 0.5));
            put(p("mlp.gate.weight"), g.tensor(&[cfg.n_routed_experts, h], wa));
            put(p("mlp.gate.bias"), g.tensor(&[cfg.n_routed_experts], 0.05));
        }
        let n_loop = cfg.loop_config.core_end - cfg.loop_config.core_start;
        put("middle_cycle_cross_pass_queries".into(), g.tensor(&[2 * n_loop, h], 1.0));
        put("middle_cycle_cross_pass_kv_queries".into(), g.tensor(&[2 * n_loop, h], 1.0));
        put("attn_res.output_query".into(), g.tensor(&[h], 1.0));
        put("norm.weight".into(), g.norm(h));
        put("embed_norm.weight".into(), g.norm(h));
        put("embed.weight".into(), g.tensor(&[cfg.vocab_size, h], 1.0).to_dtype(DType::BF16).unwrap());
        put("unembed.weight".into(), g.tensor(&[cfg.vocab_size, h], 1.0).to_dtype(DType::BF16).unwrap());
        let ck_path = dir.join("model.safetensors");
        let map: std::collections::HashMap<String, Tensor> = t.into_iter().collect();
        candle_core::safetensors::save(&map, &ck_path).unwrap();
        let mut m = Inkling::load(&cfg_path, &ck_path, &Device::Cpu).unwrap();
        let i = cfg.intermediate_size;
        let mut g = Gen(0xe4be_7500);
        for l in 0..cfg.num_hidden_layers {
            let ex = (0..cfg.n_routed_experts)
                .map(|_| (g.tensor(&[2 * i, h], 1.0 / (h as f32).sqrt()), g.tensor(&[h, i], 1.0 / (i as f32).sqrt())))
                .collect();
            m.set_experts(l, LayerExperts::Source(Box::new(DenseExperts(ex))));
        }
        let _ = std::fs::remove_dir_all(&dir);
        m
    }

    fn prompt(n: usize) -> Vec<u32> {
        let mut g = Gen(0x7070);
        (0..n).map(|_| (g.next() % 60) as u32).collect()
    }

    fn row(logits: &Tensor) -> Vec<f32> {
        logits.flatten_all().unwrap().to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap()
    }

    fn argmax(v: &[f32]) -> u32 {
        (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b }) as u32
    }

    /// Every position's logits of a prompt read in pieces of `piece` tokens
    /// on `cache`, then `steps` greedy steps: one row a position.
    fn prompt_then_steps(m: &mut Inkling, cache: &mut InklingCache, ids: &[u32], piece: usize, steps: usize) -> Vec<Vec<f32>> {
        m.set_prefill_piece(piece);
        let logits = m.forward_pieces(ids, cache, true).unwrap();
        assert_eq!(cache.len(), ids.len());
        let mut rows: Vec<Vec<f32>> = (0..logits.dim(0).unwrap()).map(|r| row(&logits.narrow(0, r, 1).unwrap())).collect();
        for _ in 0..steps {
            let pos = cache.len();
            let l = CausalLm::step(m, argmax(rows.last().unwrap()), pos, cache).unwrap();
            rows.push(row(&l));
        }
        rows
    }

    /// The largest gap between two sets of rows, and the largest magnitude.
    fn gap(a: &[Vec<f32>], b: &[Vec<f32>]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let (mut d, mut s) = (0f32, 0f32);
        for (x, y) in a.iter().zip(b) {
            for (u, v) in x.iter().zip(y) {
                d = d.max((u - v).abs());
                s = s.max(v.abs());
            }
        }
        (d, s)
    }

    /// The normed embedding `forward` hands out, on the checkpoint's rows and
    /// on a sealed table's, is bit for bit `layers::embed`, which reads
    /// `embed_norm.weight` from the checkpoint at the call: the weight the
    /// model keeps from its load is the file's.
    #[test]
    fn the_embedding_norm_is_the_checkpoints_on_both_arms() {
        let mut m = tiny_model();
        let ids = prompt(9);
        let bits = |t: &Tensor| row(t).iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let reference = bits(&layers::embed(&m.ck, &m.cfg, &ids, &m.dev).unwrap());
        let checkpoint_arm = m.forward(&ids, &mut m.new_cache(), false, false).unwrap();
        assert_eq!(bits(&checkpoint_arm.embed), reference, "checkpoint rows");

        let vocab = m.cfg.vocab_size;
        let all: Vec<u32> = (0..vocab as u32).collect();
        let rows = row(&m.ck.embed_rows(&all, &Device::Cpu).unwrap());
        m.embed_table = Some(tables::EmbedTable::from_rows(rows, vocab, m.cfg.hidden_size).unwrap());
        let table_arm = m.forward(&ids, &mut m.new_cache(), false, false).unwrap();
        assert_eq!(bits(&table_arm.embed), reference, "table rows");
    }

    #[test]
    fn prefill_pieces_cover_the_prompt_without_a_lone_token() {
        assert_eq!(prefill_pieces(10, 0), vec![(0, 10)]);
        assert_eq!(prefill_pieces(10, 16), vec![(0, 10)]);
        assert_eq!(prefill_pieces(10, 4), vec![(0, 4), (4, 4), (8, 2)]);
        assert_eq!(prefill_pieces(9, 4), vec![(0, 4), (4, 5)]);
        assert_eq!(prefill_pieces(1, 4), vec![(0, 1)]);
        for (t, p) in [(70, 16), (70, 23), (5, 2), (1000, 7)] {
            let v = prefill_pieces(t, p);
            assert_eq!(v.iter().map(|x| x.1).sum::<usize>(), t);
            assert!(v.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
            assert!(v.iter().all(|x| x.1 >= 2 && x.1 <= p + 1), "{t} by {p}: {v:?}");
        }
    }

    /// A 70-token prompt (far past the window of 4 and the extent of 6) read
    /// in pieces of 16 and of 23 (its lone last token joins the piece before)
    /// gives every position's logits, and the 6 steps after, within 1e-5 of
    /// one call: the convolution states, the cache positions and the block
    /// states carry across the pieces.
    #[test]
    fn prompt_in_pieces_matches_one_call() {
        let mut m = tiny_model();
        let ids = prompt(70);
        let mut cache = m.new_cache();
        let one = prompt_then_steps(&mut m, &mut cache, &ids, 0, 6);
        for piece in [16, 23] {
            let mut cache = m.new_cache();
            let pieces = prompt_then_steps(&mut m, &mut cache, &ids, piece, 6);
            let (d, s) = gap(&pieces, &one);
            println!("pieces of {piece}: largest gap {d:e} over {s:e}");
            assert!(d <= 1e-5 * s, "pieces of {piece} drift from one call: {d:e} of {s:e}");
        }
    }

    /// Bounded sliding slots (window 4, slack 2: 6 positions kept in buffers
    /// of 8) against full slots: a 70-token prompt, in one call and in pieces
    /// of 16, then 12 steps, give every row within 1e-5; the sliding slots
    /// have dropped their oldest positions and the full ones kept them all.
    #[test]
    fn bounded_sliding_slots_match_full_slots() {
        let mut m = tiny_model();
        let ids = prompt(70);
        let steps = 12;
        let w = m.cfg.sliding_window_size;
        for piece in [0, 16] {
            m.set_kv_window(None);
            let mut full = m.new_cache();
            let want = prompt_then_steps(&mut m, &mut full, &ids, piece, steps);
            m.set_kv_window(Some(2));
            let mut bounded = m.new_cache();
            let got = prompt_then_steps(&mut m, &mut bounded, &ids, piece, steps);
            let (d, s) = gap(&got, &want);
            let same = got.iter().flatten().zip(want.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("pieces of {piece}: bounded against full, largest gap {d:e} over {s:e}, bit for bit {same}");
            assert!(d <= 1e-5 * s, "pieces of {piece}: bounded slots drift from full ones: {d:e} of {s:e}");
            let mut n_bounded = 0;
            for (layer, pass) in m.schedule() {
                let slot = &bounded.slots()[m.slot(layer, pass)];
                assert_eq!(slot.len(), ids.len() + steps);
                if m.cfg.is_sliding(layer) {
                    n_bounded += 1;
                    assert!(slot.is_bounded(), "visit ({layer}, {pass}) is not bounded");
                    assert!(slot.capacity() <= w + 4, "visit ({layer}, {pass}): {} positions", slot.capacity());
                    assert!(slot.base() > 0, "visit ({layer}, {pass}) dropped nothing");
                } else {
                    assert!(!slot.is_bounded() && slot.base() == 0 && slot.capacity() >= slot.len());
                }
            }
            assert!(n_bounded > 0 && n_bounded < m.n_slots());

            // Right after the prompt, before any step: a sliding slot has already given back what the prompt took.
            let mut c = m.new_cache();
            m.forward_pieces(&ids, &mut c, false).unwrap();
            for (layer, pass) in m.schedule() {
                let slot = &c.slots()[m.slot(layer, pass)];
                if m.cfg.is_sliding(layer) {
                    assert!(slot.capacity() <= w + 4, "after the prompt, visit ({layer}, {pass}): {}", slot.capacity());
                }
            }
        }
    }

    /// A bounded cache accepts a rollback within its slack, and the steps
    /// after it give the rows of a full cache that ran the same; it refuses
    /// a deeper one by name, unchanged; a rollback to the empty cache is
    /// always accepted.
    #[test]
    fn bounded_slot_refuses_a_rollback_deeper_than_its_slack() {
        let mut m = tiny_model();
        let ids = prompt(40);
        let within = |m: &Inkling| -> Vec<Vec<f32>> {
            let mut c = m.new_cache();
            m.forward_pieces(&ids, &mut c, false).unwrap();
            CausalLm::step(m, 9, 40, &mut c).unwrap();
            let mk = c.mark();
            CausalLm::step(m, 7, 41, &mut c).unwrap();
            CausalLm::step(m, 8, 42, &mut c).unwrap();
            c.rollback(&mk).unwrap();
            assert_eq!(c.len(), 41);
            let mut rows = vec![row(&CausalLm::step(m, 3, 41, &mut c).unwrap())];
            for p in 42..46 {
                rows.push(row(&CausalLm::step(m, argmax(rows.last().unwrap()), p, &mut c).unwrap()));
            }
            rows
        };
        m.set_kv_window(None);
        let want = within(&m);
        m.set_kv_window(Some(2));
        let got = within(&m);
        let (d, s) = gap(&got, &want);
        assert!(d <= 1e-5 * s, "the steps after a rollback within the slack drift: {d:e} of {s:e}");

        // A mark at 40, then 10 steps: the sliding slots have dropped keys a row at 40 sees.
        let mut c = m.new_cache();
        let empty = c.mark();
        m.forward_pieces(&ids, &mut c, false).unwrap();
        let mk = c.mark();
        for p in 40..50 {
            CausalLm::step(&m, (p % 60) as u32, p, &mut c).unwrap();
        }
        let before = c.clone();
        let err = c.rollback(&mk).expect_err("a rollback deeper than the slack was accepted").to_string();
        assert!(err.contains("too deep for a bounded sliding slot"), "{err}");
        assert_eq!(c.len(), 50);
        assert_eq!(c.tokens(), before.tokens());
        let mut b = before;
        let a = row(&CausalLm::step(&m, 5, 50, &mut c).unwrap());
        let r = row(&CausalLm::step(&m, 5, 50, &mut b).unwrap());
        assert!(a.iter().zip(&r).all(|(x, y)| x.to_bits() == y.to_bits()), "a refused rollback moved the cache");
        c.rollback(&empty).unwrap();
        assert_eq!(c.len(), 0);
        assert!(c.slots().iter().all(|s| s.base() == 0));
    }

    /// A rows pass dropped before its commit leaves the cache as it was: the
    /// slots hold `T` rows past the cache's length (as `forward_rows` leaves
    /// them), the undo goes out of scope, and the next one-row steps write the
    /// logits of a cache that never saw the pass, bit for bit, on a full and on
    /// a bounded cache. Disarmed, the rows stay.
    #[test]
    fn a_commit_that_fails_part_way_poisons_the_cache() {
        let m = tiny_model();
        let ids = prompt(20);
        let mut c = m.new_cache();
        m.forward_pieces(&ids, &mut c, false).unwrap();
        assert_eq!(c.poisoned(), None);
        // Any failure inside the commit poisons: the closure may have moved slots. Refusals that move nothing are
        // checked before it (commit_rows: the count, the pending call).
        c.commit_slots("commit", |_| candle_core::bail!("refused")).unwrap_err();
        assert!(c.poisoned().is_some());
        let mut c = m.new_cache();
        m.forward_pieces(&ids, &mut c, false).unwrap();
        c.commit_slots("commit", |_| Ok(())).unwrap();
        assert_eq!(c.poisoned(), None);
        CausalLm::step(&m, 7, 20, &mut c).unwrap();
        // The first slot moves, the second fails: torn.
        let e = c
            .commit_slots("commit_rows", |slots| {
                slots[0].push_zero_rows_for_test(1)?;
                candle_core::bail!("slot 1 refused")
            })
            .unwrap_err();
        assert!(e.to_string().contains("slot 1 refused"));
        let why = c.poisoned().expect("poisoned").to_string();
        assert!(why.contains("commit_rows failed part way at 21 tokens"), "{why}");
        for e in [
            CausalLm::step(&m, 7, 21, &mut c).unwrap_err(),
            m.forward(&[7], &mut c, false, false).err().expect("refused"),
            m.forward_pieces(&[7, 8], &mut c, false).unwrap_err(),
        ] {
            assert!(e.to_string().contains("the cache is poisoned"), "{e}");
        }
    }

    #[test]
    fn uncommitted_rows_pass_is_undone_on_drop() {
        let mut m = tiny_model();
        let ids = prompt(20);
        for slack in [None, Some(7)] {
            m.set_kv_window(slack);
            let steps = |c: &mut InklingCache| -> Vec<Vec<f32>> { (20..24).map(|p| row(&CausalLm::step(&m, (p % 50) as u32, p, c).unwrap())).collect() };
            let mut want_c = m.new_cache();
            m.forward_pieces(&ids, &mut want_c, false).unwrap();
            let want = steps(&mut want_c);

            let mut c = m.new_cache();
            m.forward_pieces(&ids, &mut c, false).unwrap();
            {
                let mut undo = RowsUndo::new(&mut c);
                assert_eq!(undo.len0(), 20);
                for s in undo.cache().slots.iter_mut() {
                    s.push_zero_rows_for_test(5).unwrap();
                }
                assert!(undo.cache().slots.iter().all(|s| s.len() == 25));
            }
            assert!(c.slots.iter().all(|s| s.len() == 20), "slack {slack:?}: the rows were not undone");
            let got = steps(&mut c);
            for (g, w) in got.iter().zip(&want) {
                assert!(g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()), "slack {slack:?}: the steps after an undone pass drift");
            }

            let mut c = m.new_cache();
            m.forward_pieces(&ids, &mut c, false).unwrap();
            let mut undo = RowsUndo::new(&mut c);
            for s in undo.cache().slots.iter_mut() {
                s.push_zero_rows_for_test(3).unwrap();
            }
            let c = undo.disarm();
            assert!(c.slots.iter().all(|s| s.len() == 23), "slack {slack:?}: a disarmed undo rolled back");
        }
    }

    /// An undo that cannot roll a slot back (a bounded slot cut deeper than its slack, which `check_rows` refuses
    /// before a real pass) poisons the cache instead of panicking in `Drop` (audit S2); the next forward refuses it.
    #[test]
    fn a_failed_undo_poisons_the_cache() {
        let mut m = tiny_model();
        m.set_kv_window(Some(1));
        let mut c = m.new_cache();
        m.forward_pieces(&prompt(20), &mut c, false).unwrap();
        {
            let mut undo = RowsUndo::new(&mut c);
            for s in undo.cache().slots.iter_mut() {
                s.push_zero_rows_for_test(12).unwrap();
            }
        }
        let why = c.poisoned().expect("a failed undo poisons the cache").to_string();
        assert!(why.contains("rows undo failed"), "{why}");
        let e = CausalLm::step(&m, 3, 20, &mut c).expect_err("a poisoned cache is refused");
        assert!(e.to_string().contains("rows undo failed"), "{e}");
    }
}

