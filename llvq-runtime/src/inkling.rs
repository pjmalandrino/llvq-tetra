//! Inkling 2 Mini in the server: the local file that names its parts, and
//! its engine.
//!
//! The published model is a library entry (`library.json`); a copy on disk is
//! served without a pull through this file. A small JSON file
//! ([`LocalModel`]) names the parts `inkchat` and `inkgsm` load: the config,
//! the checkpoint, the layers' codes, the tokenizer and the two tables.
//! `llvq serve --local <file>` registers it in the store under its name, with
//! the family `inkling2`, and every route then finds it as it finds a pulled
//! model.
//!
//! The engine owns the model, the template and the cache of the last
//! conversation, on the engine's thread, as the Qwen3 engine does.
//!
//! - The prompt is the checkpoint's template through `llvq_llm::inkchat`, with
//!   ids. The reasoning effort is OpenAI's `reasoning_effort` when the client
//!   sends one; otherwise `none`, the setting of our GSM8K runs, or the
//!   template's default (0.9) when an Ollama client asks to think.
//! - The model's turn is parsed by its ids (`inkchat::TurnParser`): thinking
//!   goes to the reasoning, text to the content, and each call to the content
//!   in the form [`crate::tools::inkling2::call_text`] writes, which the
//!   routes' parser reads back as a call.
//! - Prefix reuse. The cache is held as segments, each with a mark of the
//!   model's cache after it ([`TurnLm::mark`]). A segment is a stretch of the
//!   rendered prompt between two assistant turns, or one answer of the model.
//!   An answer is held as the ids the model wrote, and keyed by the ids the
//!   template renders for the message the client sends back. A request reads
//!   only what follows the last segment it starts with; the cache is rolled
//!   back to that segment's mark first.
//! - Greedy by default (temperature 0), as our measured runs. A temperature
//!   above zero samples (`repl::Sampler`).
//! - An answer cut by its cap, by a stop string, by a client that left, or by
//!   a turn the template's parser refuses, is dropped from the cache: the
//!   next request reads it again as the client renders it.
//! - The prefix cache on disk ([`crate::prefix`], `llvq serve --prefix-cache`):
//!   the first read of a prompt whose static block (system prompt and tools)
//!   is long saves the cache at the last piece boundary of that block; a later
//!   prompt that starts with the same tokens, in a new conversation or after a
//!   restart, loads it instead of reading them. The read after a load cuts the
//!   prompt where a read from 0 does, so its logits are those of a read from 0.

use crate::chat::{self, Msg, Role, Scan};
use crate::engine::{nanos, total, EngineInfo, Event, Job, Prompt, State, Stats, DEFAULT_TOP_P};
use crate::library::{Backend, Configs, ModelName};
use crate::store::{Manifest, Store};
use crate::tools::inkling2;
use llvq_llm::candle::{DType, Device, Tensor};
use llvq_llm::inkchat::{Delta, InkChat, Json, Part, TurnParser};
use llvq_llm::repl::Sampler;
use serde::{Deserialize, Serialize};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant, SystemTime};

/// The family a local file serves.
pub const FAMILY: &str = "inkling2";

/// Positions served when the local file names none: the target of
/// `docs/plan-inkling2-mini.md` J7. The KV cache costs 1.24 GB there in f16
/// (*computed*, same plan).
pub const DEFAULT_CONTEXT: usize = 32_768;

// ---------------------------------------------------------------------------
// The local file.
// ---------------------------------------------------------------------------

/// A model served from files on this machine. Relative paths are read from
/// the file's own directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalModel {
    /// The name it is served under, `name:tag`.
    pub name: String,
    /// `inkling2`.
    pub family: String,
    /// The text model's `config.json`.
    pub config: PathBuf,
    /// The text model's `model.safetensors`.
    pub checkpoint: PathBuf,
    /// The directory of the attention records, for a file set that codes
    /// some attention matrices: they are decoded at load, and the checkpoint
    /// must not hold them. Absent: every attention matrix is the checkpoint's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention: Option<PathBuf>,
    /// The directory of the experts' lattice codes. Absent: no layer is
    /// lattice (LLVQ_XXL), and every layer is given by `native` or `int4`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<PathBuf>,
    /// The directory of the layers whose experts are the native checkpoint's
    /// own tensors, `Lxx.safetensors` (`llvq_llm::inkling::expert_files`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native: Option<PathBuf>,
    /// The directory of the layers whose experts are int4 g128 records,
    /// `Lxx/codes/eNNN.llvqrec`. A layer is given in exactly one of
    /// `layers`, `native` and `int4`; one given twice or nowhere is refused
    /// by name at load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub int4: Option<PathBuf>,
    /// `tokenizer.json` of the checkpoint.
    pub tokenizer: PathBuf,
    /// The directory of the sealed file's two int4 tables. Required on a CPU
    /// build, and by the fused stack unless the local file names that stack
    /// explicitly: `"stack": "fused"` without tables takes the embedding and
    /// the output head in BF16 from the checkpoint (LLVQ_XXL).
    #[serde(default)]
    pub tables: Option<PathBuf>,
    /// `fused` (default): the stack `inkrun` and `inkgsm --stack fused`
    /// measure. `candle`: the reference path, slower. A CPU build serves
    /// its own stack whatever this says (`experts_cpu::load_served`).
    #[serde(default)]
    pub stack: Option<String>,
    /// Positions served; default [`DEFAULT_CONTEXT`].
    #[serde(default)]
    pub context: Option<usize>,
    /// Layers whose experts must be resident; default every layer.
    #[serde(default)]
    pub require_layers: Option<usize>,
    /// Shown by `/api/tags` and `/api/show`.
    #[serde(default)]
    pub parameter_size: Option<String>,
    #[serde(default)]
    pub bits_per_param: Option<String>,
    /// The block drafter's weights (`mtp.safetensors`), read only by the
    /// speculative loop (on CUDA by default, `llvq serve --speculative`). Not part of the prefix cache's key: the
    /// drafter changes no bit of the cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp: Option<PathBuf>,
    /// The drafter's `config.json` (the checkpoint's own, with its
    /// `mtp_config`), beside [`Self::mtp`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_config: Option<PathBuf>,
    /// The DFlash2 drafter's weights (`model.safetensors` of
    /// `incoai/Inkling-2-Mini-DFlash2`), read only by the speculative loop
    /// when [`Self::drafter`] names it. Out of the prefix cache's key, as
    /// [`Self::mtp`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dflash2: Option<PathBuf>,
    /// DFlash2's `config.json`, beside [`Self::dflash2`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dflash2_config: Option<PathBuf>,
    /// The drafter of the speculative loop: `head` (default, the files of
    /// [`Self::mtp`]) or `dflash2` (the files of [`Self::dflash2`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<String>,
}

/// The drafter a local file names for the speculative loop, with its two
/// files: its weights and its `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub enum DrafterFiles {
    /// The block drafter of the checkpoint (`mtp`, `mtp_config`).
    Head(PathBuf, PathBuf),
    /// DFlash2 (`dflash2`, `dflash2_config`).
    DFlash2(PathBuf, PathBuf),
}

impl LocalModel {
    /// Read and check a local file, its paths made absolute.
    pub fn read(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        let mut m: LocalModel = serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        anyhow::ensure!(
            m.family == FAMILY,
            "{}: family {:?}; a local file serves the family {FAMILY:?} only",
            path.display(),
            m.family
        );
        ModelName::parse(&m.name).map_err(|e| anyhow::anyhow!("{}: name: {e}", path.display()))?;
        m.fused().map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
        anyhow::ensure!(m.context != Some(0), "{}: context 0 holds no position", path.display());
        let dir = path.parent().unwrap_or(Path::new("."));
        let abs = |p: &mut PathBuf| {
            if p.is_relative() {
                *p = dir.join(&*p);
            }
        };
        abs(&mut m.config);
        abs(&mut m.checkpoint);
        abs(&mut m.tokenizer);
        for p in [m.layers.as_mut(), m.native.as_mut(), m.int4.as_mut()].into_iter().flatten() {
            abs(p);
        }
        if let Some(t) = m.tables.as_mut() {
            abs(t);
        }
        if let Some(a) = m.attention.as_mut() {
            abs(a);
        }
        for p in [m.mtp.as_mut(), m.mtp_config.as_mut(), m.dflash2.as_mut(), m.dflash2_config.as_mut()].into_iter().flatten() {
            abs(p);
        }
        anyhow::ensure!(
            m.mtp.is_some() == m.mtp_config.is_some(),
            "{}: the drafter needs both \"mtp\" and \"mtp_config\"",
            path.display()
        );
        anyhow::ensure!(
            m.dflash2.is_some() == m.dflash2_config.is_some(),
            "{}: DFlash2 needs both \"dflash2\" and \"dflash2_config\"",
            path.display()
        );
        match m.drafter.as_deref() {
            None | Some("head") => {}
            Some("dflash2") => anyhow::ensure!(
                m.dflash2.is_some(),
                "{}: drafter \"dflash2\": name its files in \"dflash2\" and \"dflash2_config\"",
                path.display()
            ),
            Some(o) => anyhow::bail!("{}: drafter {o:?}: head or dflash2", path.display()),
        }
        Ok(m)
    }

    /// The drafter [`Self::drafter`] chooses, when its files are named.
    pub fn drafter_files(&self) -> Option<DrafterFiles> {
        match self.drafter.as_deref() {
            Some("dflash2") => Some(DrafterFiles::DFlash2(self.dflash2.clone()?, self.dflash2_config.clone()?)),
            _ => Some(DrafterFiles::Head(self.mtp.clone()?, self.mtp_config.clone()?)),
        }
    }

    /// Whether the stack is the fused one, or why the file is refused.
    pub fn fused(&self) -> Result<bool, String> {
        match self.stack.as_deref() {
            None => match self.tables {
                Some(_) => Ok(true),
                None => Err("the fused stack reads the int4 tables: name their directory in \"tables\", or name the stack \
                             \"fused\" to take the BF16 tables of the checkpoint"
                    .into()),
            },
            Some("fused") => Ok(true),
            Some("candle") => Ok(false),
            Some(o) => Err(format!("stack {o:?}: fused or candle")),
        }
    }

    /// Every path the load reads, named, so a missing one is refused before
    /// anything loads.
    fn paths(&self) -> Vec<(&'static str, &Path)> {
        let mut v = vec![("config", self.config.as_path()), ("checkpoint", self.checkpoint.as_path())];
        if let Some(l) = &self.layers {
            v.push(("layers", l.as_path()));
        }
        v.push(("tokenizer", self.tokenizer.as_path()));
        if let Some(n) = &self.native {
            v.push(("native", n.as_path()));
        }
        if let Some(i) = &self.int4 {
            v.push(("int4", i.as_path()));
        }
        if let Some(t) = &self.tables {
            v.push(("tables", t.as_path()));
        }
        if let Some(a) = &self.attention {
            v.push(("attention", a.as_path()));
        }
        v
    }

    /// The drafter's two files, when named: checked at registration, kept
    /// out of [`Self::paths`] and so out of the prefix cache's key.
    fn drafter_paths(&self) -> Vec<(&'static str, &Path)> {
        let mut v = vec![];
        if let (Some(w), Some(c)) = (&self.mtp, &self.mtp_config) {
            v.extend([("mtp", w.as_path()), ("mtp_config", c.as_path())]);
        }
        if let (Some(w), Some(c)) = (&self.dflash2, &self.dflash2_config) {
            v.extend([("dflash2", w.as_path()), ("dflash2_config", c.as_path())]);
        }
        v
    }
}

/// Register the local file `path` in `store` under its name: a manifest of
/// the family `inkling2` whose `file` is the local file and whose digest is
/// the local file's. Nothing is copied. The model loads on first use, as a
/// pulled one does.
pub fn register(store: &Store, path: &Path) -> anyhow::Result<(ModelName, Manifest)> {
    let path = std::fs::canonicalize(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
    let m = LocalModel::read(&path)?;
    for (what, p) in m.paths().into_iter().chain(m.drafter_paths()) {
        anyhow::ensure!(p.exists(), "{}: {what} {} does not exist", path.display(), p.display());
    }
    let name = ModelName::parse(&m.name).map_err(anyhow::Error::msg)?;
    let file = path.to_str().ok_or_else(|| anyhow::anyhow!("{}: not UTF-8", path.display()))?.to_string();
    let manifest = Manifest {
        schema: 1,
        sha256: crate::store::sha256_file(&path)?,
        size: std::fs::metadata(&m.checkpoint)?.len(),
        repo: "local".into(),
        revision: "local".into(),
        file,
        family: FAMILY.into(),
        parameter_size: m.parameter_size.clone().unwrap_or_default(),
        bits_per_param: m.bits_per_param.clone().unwrap_or_default(),
        configs: Configs { cuda: None, metal: None, cpu: None, cuda_batch: None, cuda_eager: None },
        modified_at: crate::store::now_secs(),
    };
    store.write_manifest(&name, &manifest)?;
    Ok((name, manifest))
}

// ---------------------------------------------------------------------------
// The model behind the engine.
// ---------------------------------------------------------------------------

/// One sequence on a model: what the engine drives. Implemented for Inkling 2
/// here, and for scripted models in the tests.
pub trait TurnLm {
    /// What [`Self::mark`] keeps.
    type Mark: Clone;
    /// Feed `ids` after what the cache holds. The logits of the last one.
    fn feed(&mut self, ids: &[u32]) -> anyhow::Result<Tensor>;
    /// Positions the cache holds.
    fn held(&self) -> usize;
    /// The state needed to come back here.
    fn mark(&self) -> Self::Mark;
    /// Back to `m`, a mark of what the cache holds now.
    fn rollback(&mut self, m: &Self::Mark) -> anyhow::Result<()>;
    /// An empty cache.
    fn reset(&mut self);
    /// Write the cache's whole state, for the prefix cache. Not every model can.
    fn save_state(&self, _w: &mut dyn std::io::Write) -> anyhow::Result<()> {
        anyhow::bail!("this model does not write its cache")
    }
    /// Replace the cache by a state [`Self::save_state`] wrote, reading all of
    /// it. On an error the cache may hold anything: the caller resets it.
    fn load_state(&mut self, _r: &mut dyn std::io::Read) -> anyhow::Result<()> {
        anyhow::bail!("this model does not read a cache")
    }
    /// Whether a greedy answer goes through [`Self::decode_greedy`] instead
    /// of one [`Self::feed`] a token. False unless the model says otherwise.
    fn speculative(&self) -> bool {
        false
    }
    /// Greedy decoding after the prompt the cache holds, several tokens a
    /// pass, the tokens one feed a token would pick: `first` the pick after
    /// the prompt, `text` the prompt's ids, at most `max_new` tokens, ended
    /// before a token of `stop` (not handed). Each pass's tokens go to `sink`
    /// before the next pass; a `false` from it ends the decoding there, and
    /// the cache may then hold tokens past the ones taken, so the caller
    /// rolls back. Returns whether a token of `stop` ended it. The cache
    /// afterwards holds what one feed a token would have fed: every token
    /// handed, but the last one when `max_new` ended it.
    fn decode_greedy(
        &mut self,
        _first: u32,
        _text: &[u32],
        _max_new: usize,
        _stop: &[u32],
        _sink: &mut dyn FnMut(&[u32]) -> bool,
    ) -> anyhow::Result<bool> {
        anyhow::bail!("this model decodes one token a feed")
    }
    /// Whether an answer at a temperature above zero goes through
    /// [`Self::decode_sampled`]. False unless the model says otherwise.
    fn speculative_sampling(&self) -> bool {
        false
    }
    /// Sampled decoding after the prompt the cache holds, several tokens a
    /// pass: [`Self::decode_greedy`]'s contract, the tokens drawn under
    /// `sampler` (its settings and its stream, `first` its draw after the
    /// prompt) by speculative sampling, so they follow the distribution of one
    /// feed and one draw a token, not its tokens.
    fn decode_sampled(
        &mut self,
        _first: u32,
        _text: &[u32],
        _max_new: usize,
        _stop: &[u32],
        _sampler: &mut Sampler,
        _sink: &mut dyn FnMut(&[u32]) -> bool,
    ) -> anyhow::Result<bool> {
        anyhow::bail!("this model samples one token a feed")
    }
}

/// The block drafter of `--speculative on` beside a cache (the head or
/// DFlash2, whichever the local file names), its context the cache's
/// positions since it was last cut. `None`: one feed a token. The three
/// functions below are all the server does with it outside a decoding, the
/// same for every drafter kind.
type DraftSlot = Option<Box<dyn llvq_llm::inkling::drafters::InkDrafter>>;

/// The drafter forgets its context: its drafts get weaker, the tokens do not
/// change (every draft is verified). A drafter that cannot is dropped.
fn cut_drafter(slot: &mut DraftSlot) {
    if let Some(d) = slot.as_mut() {
        if let Err(e) = d.reset() {
            eprintln!("llvq: the drafter could not forget its context, the answers decode one token a step: {e:#}");
            *slot = None;
        }
    }
}

/// The drafter's half of a cache mark.
fn drafter_mark(slot: &DraftSlot) -> Option<llvq_llm::inkling::draft::DrafterMark> {
    slot.as_ref().map(|d| d.mark())
}

/// The drafter back to its half of a cache mark, or cut when it cannot go
/// there (a mark taken before a cut, or positions DFlash2's ring overwrote).
fn drafter_rollback(slot: &mut DraftSlot, m: &Option<llvq_llm::inkling::draft::DrafterMark>) {
    let back = match (slot.as_mut(), m) {
        (Some(d), Some(dm)) => d.rollback(dm).is_ok(),
        (Some(_), None) => false,
        (None, _) => true,
    };
    if !back {
        cut_drafter(slot);
    }
}

struct InklingLm {
    model: llvq_llm::inkling::Inkling,
    cache: llvq_llm::inkling::InklingCache,
    drafter: DraftSlot,
    /// Whether sampled answers decode speculatively when the drafter is there (`--speculative-sampling`).
    sampling: bool,
}

impl TurnLm for InklingLm {
    type Mark = (llvq_llm::inkling::InklingMark, Option<llvq_llm::inkling::draft::DrafterMark>);

    fn feed(&mut self, ids: &[u32]) -> anyhow::Result<Tensor> {
        // In pieces when the model is set to read a prompt so (`set_prefill_piece`), in one call otherwise; the
        // same pieces and the same bits with the drafter's taps kept.
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        if let Some(d) = self.drafter.as_mut() {
            return Ok(self.model.feed_tapped(&mut self.cache, d.as_mut(), ids)?);
        }
        Ok(self.model.forward_pieces(ids, &mut self.cache, false)?)
    }

    fn held(&self) -> usize {
        self.cache.len()
    }

    fn mark(&self) -> Self::Mark {
        (self.cache.mark(), drafter_mark(&self.drafter))
    }

    fn rollback(&mut self, m: &Self::Mark) -> anyhow::Result<()> {
        self.cache.rollback(&m.0)?;
        // A mark taken before the drafter's context was cut (a prefix load): it starts again from here.
        drafter_rollback(&mut self.drafter, &m.1);
        Ok(())
    }

    fn reset(&mut self) {
        self.cache = self.model.new_cache();
        cut_drafter(&mut self.drafter);
    }

    fn save_state(&self, w: &mut dyn std::io::Write) -> anyhow::Result<()> {
        Ok(self.cache.write_state(w)?)
    }

    fn load_state(&mut self, r: &mut dyn std::io::Read) -> anyhow::Result<()> {
        // The old cache goes first, so the device never holds both. The saved state holds no drafter context: the
        // drafter reads from here on, at positions counted from here (weaker drafts, the same tokens).
        cut_drafter(&mut self.drafter);
        self.cache = self.model.new_cache();
        self.cache = self.model.read_cache(r)?;
        Ok(())
    }

    fn speculative(&self) -> bool {
        self.drafter.is_some()
    }

    #[cfg(all(target_os = "linux", feature = "cuda"))]
    fn decode_greedy(
        &mut self,
        first: u32,
        text: &[u32],
        max_new: usize,
        stop: &[u32],
        sink: &mut dyn FnMut(&[u32]) -> bool,
    ) -> anyhow::Result<bool> {
        let d = self.drafter.as_mut().ok_or_else(|| anyhow::anyhow!("decode_greedy without a drafter"))?;
        let g = self.model.decode_served_spec(&mut self.cache, d.as_mut(), first, text, max_new, stop, sink)?;
        Ok(g.stopped)
    }

    fn speculative_sampling(&self) -> bool {
        // `decode_sampled` is written for the CUDA model only, as `decode_greedy` is.
        cfg!(all(target_os = "linux", feature = "cuda")) && self.sampling && self.drafter.is_some()
    }

    #[cfg(all(target_os = "linux", feature = "cuda"))]
    fn decode_sampled(
        &mut self,
        first: u32,
        text: &[u32],
        max_new: usize,
        stop: &[u32],
        sampler: &mut Sampler,
        sink: &mut dyn FnMut(&[u32]) -> bool,
    ) -> anyhow::Result<bool> {
        let d = self.drafter.as_mut().ok_or_else(|| anyhow::anyhow!("decode_sampled without a drafter"))?;
        let g = self.model.decode_served_spec_sampled(&mut self.cache, d.as_mut(), first, text, max_new, stop, sampler, sink)?;
        eprintln!("llvq: {}", sampled_line(&g));
        Ok(g.stopped)
    }
}

/// The server's log line of one sampled answer of the plain loop: its picks, and the mean `ln p` of those after the
/// first, the stop token left out ([`sampled_line`]'s figure for the other path).
fn plain_sampled_line(picks: usize, lp_sum: f64, lp_n: usize, s: f64) -> String {
    format!("plain sampling: {picks} picks, mean ln p {:.5} over {lp_n} tokens, {s:.3} s", lp_sum / lp_n.max(1) as f64)
}

#[cfg_attr(not(all(target_os = "linux", feature = "cuda")), allow(dead_code))]
/// The server's log line of one answer decoded by speculative sampling: what a card job reads for the tokens a
/// pass, the drafts verified and kept, and the copies among them.
fn sampled_line(g: &llvq_llm::decode::GenOut) -> String {
    let emitted = g.tokens.len();
    format!(
        "speculative sampling: {emitted} tokens in {} passes ({:.3} a pass), {} drafts verified, {} accepted, copies {} of {}, mean ln p {:.5} over {} tokens, {:.3} s",
        g.passes,
        emitted as f64 / g.passes.max(1) as f64,
        g.drafted,
        g.accepted,
        g.copy_accepted,
        g.copy_drafted,
        g.logp.iter().map(|&x| f64::from(x)).sum::<f64>() / g.logp.len().max(1) as f64,
        g.logp.len(),
        g.decode_s
    )
}

#[allow(unused_variables, clippy::match_single_binding)]
fn make_resident(model: &mut llvq_llm::inkling::Inkling, layers: &Path, dev: &Device) -> anyhow::Result<()> {
    match dev {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        Device::Metal(_) => {
            let rt = llvq_llm::inkling::resident_runtime(dev, llvq_llm::inkling::DEFAULT_PREFILL_ROWS)?;
            model.make_resident(layers, rt)?;
        }
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        Device::Cuda(_) => {
            let rt = llvq_llm::inkling::resident_cuda::served_runtime(dev, &model.cfg)?;
            llvq_llm::inkling::resident_cuda::make_resident(model, layers, rt)?;
        }
        _ => eprintln!("llvq: no resident path on this device; every layer keeps its native experts"),
    }
    Ok(())
}

/// The model as `inkgsm --stack fused` loads it (or `--stack candle`), and on
/// CUDA a prompt's rows through the experts in one launch a step
/// (`Inkling::set_moe_batch_rows`, byte-identical values). Returns the lines
/// the load prints.
/// Tokens of a prompt one forward call reads, on CUDA and on Metal.
const PROMPT_PIECE: usize = 512;
/// Query rows of one attention score tensor, on CUDA and on Metal.
const SCORE_ROWS: usize = 128;
/// Positions past its window a bounded sliding slot keeps, and so the deepest
/// rollback it accepts.
const KV_SLACK: usize = 1024;

// The CPU load sets the same three settings itself (`experts_cpu::load_served`): one value for both.
const _: () = assert!(
    PROMPT_PIECE == llvq_llm::inkling::experts_cpu::PROMPT_PIECE
        && SCORE_ROWS == llvq_llm::inkling::experts_cpu::SCORE_ROWS
        && KV_SLACK == llvq_llm::inkling::experts_cpu::KV_SLACK
);

/// Whether a model loaded on `backend` reads a long prompt with the settings
/// above, and where its score bias is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LongPrompt {
    /// One call a prompt, every position in every slot (the candle stack on a GPU).
    Off,
    /// The pieces, the chunked scores and the bounded slots, the bias built on
    /// the host: on Metal, and on the CPU, where the host is the device.
    BiasOnHost,
    /// The same, the bias built on the card (`attn_bias::set_on_device`).
    BiasOnCard,
}

/// The three settings depend on no device: they cut a prompt's calls, its
/// score tensors and its sliding slots. Only the bias kernel is CUDA's. On the
/// CPU every load is `experts_cpu::load_served`, whatever the local file's
/// stack, and it sets the three; a CPU build has no bias kernel
/// (`attn_bias` is compiled for CUDA and Metal only), so the bias is the host
/// tables of `layers::score_bias_host`.
fn long_prompt(backend: Backend, fused: bool) -> LongPrompt {
    match (backend, fused) {
        (Backend::Cuda, true) => LongPrompt::BiasOnCard,
        (Backend::Metal, true) => LongPrompt::BiasOnHost,
        (Backend::Cpu, _) => LongPrompt::BiasOnHost,
        _ => LongPrompt::Off,
    }
}

/// What `llvq serve --attn-window` sets: whether the sliding layers of Inkling
/// 2 score every key their slot holds (`full`, the default and what is
/// served) or only the keys their window sees (`narrow`,
/// `layers::set_window_scores`). The arm is class B: its logits differ, its
/// greedy tokens and its perplexity band held on Metal under the fused stack
/// (`docs/mesures/inkling-mac-fenetre-2026-11-27.txt`), and it has been read
/// nowhere else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AttnWindow {
    #[default]
    Full,
    Narrow,
}

impl AttnWindow {
    pub fn label(self) -> &'static str {
        match self {
            AttnWindow::Full => "full",
            AttnWindow::Narrow => "narrow",
        }
    }
}

/// `full` or `narrow`; any other value refused by name.
pub fn parse_attn_window(v: &str) -> Result<AttnWindow, String> {
    match v {
        "full" => Ok(AttnWindow::Full),
        "narrow" => Ok(AttnWindow::Narrow),
        o => Err(format!("--attn-window {o:?}: full or narrow")),
    }
}

static ATTN_WINDOW: std::sync::OnceLock<AttnWindow> = std::sync::OnceLock::new();

/// Set the arm of this process, once, before any model loads.
pub fn set_attn_window(a: AttnWindow) {
    let _ = ATTN_WINDOW.set(a);
}

/// The arm of this process: the one [`set_attn_window`] set, or `full`.
pub fn attn_window() -> AttnWindow {
    ATTN_WINDOW.get().copied().unwrap_or_default()
}

/// `on` or `off`; any other value refused by name.
pub fn parse_speculative(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--speculative {o:?}: on or off")),
    }
}

/// Whether greedy answers of Inkling 2 decode speculatively when
/// `--speculative` is not given, on a load that can (CUDA, fused stack, the
/// drafter named in the local file). A load that cannot decodes one token a
/// step, and its log says why. On since the operator's go of 2026-12-13; the
/// tokens are those of the plain loop, so the answers do not change.
/// `--speculative off` gets the plain loop back.
pub const SPECULATIVE_SERVED_ON_CUDA: bool = true;

static SPECULATIVE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();

/// Set what `--speculative` asked for this process (`None`: not given), once,
/// before any model loads.
pub fn set_speculative(asked: Option<bool>) {
    let _ = SPECULATIVE.set(asked);
}

/// What [`set_speculative`] set, else `None`.
pub fn speculative_asked() -> Option<bool> {
    SPECULATIVE.get().copied().flatten()
}

/// Why a load on `backend` and its stack, `drafter` whether its local file
/// names the drafter's two files, cannot decode speculatively, or `None`: the
/// rows step and the fused drafter are CUDA's, under the fused stack.
fn speculative_refusal(backend: Backend, fused: bool, drafter: bool) -> Option<String> {
    if backend != Backend::Cuda {
        return Some(format!("the rows step runs on CUDA only, and this build is {}", backend.label()));
    }
    if !fused {
        return Some("the rows step runs under the fused stack, and this local file names candle".into());
    }
    if !drafter {
        return Some(
            "the local file names no drafter: name its files in \"mtp\" and \"mtp_config\", or \"drafter\": \"dflash2\" with \"dflash2\" and \"dflash2_config\""
                .into(),
        );
    }
    None
}

/// `on` or `off` for `--speculative-sampling`; any other value refused by name.
pub fn parse_speculative_sampling(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--speculative-sampling {o:?}: on or off")),
    }
}

static SPECULATIVE_SAMPLING: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();

/// Set what `--speculative-sampling` asked for this process (`None`: not
/// given), once, before any model loads.
pub fn set_speculative_sampling(asked: Option<bool>) {
    let _ = SPECULATIVE_SAMPLING.set(asked);
}

/// Whether answers at a temperature above zero go through the speculative
/// loop when it is on: speculative sampling (`llvq_llm::decode::sample`),
/// whose tokens follow the plain sampler's distribution, not its tokens. On
/// unless `--speculative-sampling off`.
pub fn speculative_sampling_on() -> bool {
    SPECULATIVE_SAMPLING.get().copied().flatten() != Some(false)
}

/// Whether a load decodes greedy answers speculatively, and the line its log
/// prints when the default could not be served. Asked `on`, a load that cannot
/// is refused by name; asked `off`, the plain loop; not asked,
/// [`SPECULATIVE_SERVED_ON_CUDA`] where the load can, and otherwise the plain
/// loop with the reason named (on CUDA, where the default would have served
/// it), never in silence.
pub fn speculative_for(asked: Option<bool>, backend: Backend, fused: bool, drafter: bool) -> Result<(bool, Option<String>), String> {
    let why = speculative_refusal(backend, fused, drafter);
    match (asked, why) {
        (Some(true), Some(w)) => Err(format!("--speculative on: {w}")),
        (Some(true), None) => Ok((true, None)),
        (Some(false), _) => Ok((false, None)),
        (None, None) => Ok((SPECULATIVE_SERVED_ON_CUDA, None)),
        (None, Some(w)) if SPECULATIVE_SERVED_ON_CUDA && backend == Backend::Cuda => {
            Ok((false, Some(format!("speculative: off, the plain loop, although it is the default on CUDA: {w}"))))
        }
        (None, Some(_)) => Ok((false, None)),
    }
}

/// What `llvq serve --attn-q8` sets: the attention weights the dense kernels
/// of Inkling 2 read, `on` for int8 g64 (`llvq_llm::inkling::attn_q8`, the
/// BF16 buffers dropped, `Q8Mode::On`), `off` for BF16. The int8 read is class
/// B: its logits differ from BF16's, its quality was read against the
/// perplexity tolerance of `docs/ETAT.md` §4
/// (`docs/mesures/inkling-attn-int8-mac-2026-12-11.txt`) and as a KL on the card
/// (`docs/mesures/inkling-attn-q8-cuda-2026-12-11.txt`). `on` or `off`; any
/// other value refused by name.
pub fn parse_attn_q8(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--attn-q8 {o:?}: on (int8 g64) or off (BF16)")),
    }
}

/// The attention form Inkling 2 serves when `--attn-q8` is not given, on a
/// load that has the int8 kernels (CUDA, fused stack): int8 g64 since the
/// operator's go of 2026-12-13, not bit for bit with BF16 and served under the
/// tolerance of `docs/ETAT.md` §4. `--attn-q8 off` reads BF16. Every other load
/// reads BF16, the only form it has kernels for.
pub const ATTN_Q8_SERVED_ON_CUDA: bool = true;

static ATTN_Q8: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();

/// Set what `--attn-q8` asked for this process (`None`: not given), once,
/// before any model loads.
pub fn set_attn_q8(asked: Option<bool>) {
    let _ = ATTN_Q8.set(asked);
}

/// What [`set_attn_q8`] set, else `None`.
pub fn attn_q8_asked() -> Option<bool> {
    ATTN_Q8.get().copied().flatten()
}

/// Whether a load on `backend` and its stack reads the int8 attention. Asked
/// `on`, the load must have the int8 kernels (CUDA under the fused stack), and
/// is refused by name otherwise, never read as BF16 in silence: on Metal the
/// int8 read exists only as `inkrun`'s measurement switch (`--attn-q8 on` under
/// `--attn candle`, a round trip in f32 with no memory saved), and `inkrun
/// --attn-q8 on` under the fused attention refuses a build other than CUDA.
/// Not asked, [`ATTN_Q8_SERVED_ON_CUDA`] on a load with the kernels, BF16 on
/// every other.
pub fn attn_q8_for(asked: Option<bool>, backend: Backend, fused: bool) -> Result<bool, String> {
    let kernels = backend == Backend::Cuda && fused;
    match asked {
        Some(true) if kernels => Ok(true),
        Some(true) => Err(format!(
            "--attn-q8 on: the int8 attention kernels are CUDA's, under the fused stack, and this load is {}, stack {}",
            backend.label(),
            stack_name(backend, fused)
        )),
        Some(false) => Ok(false),
        None => Ok(kernels && ATTN_Q8_SERVED_ON_CUDA),
    }
}

/// What `llvq serve --p1` sets: the phase 1 levers of the CUDA decode step
/// (`llvq_llm::inkling::p1`), `none` or `five`, the set `inkrun --p1 five`
/// measured. Each lever is meant to keep every bit; `five` wrote the logits of
/// `none` byte for byte on the card (`docs/mesures/inkling-phase1-l4-2026-12-11.txt`,
/// `docs/mesures/inkling-nuit-cuda-2026-12-12.txt`). Any other value, single
/// lever names included, refused by name: the server serves the measured set.
pub fn parse_p1(v: &str) -> Result<u32, String> {
    match v {
        "none" => Ok(0),
        "five" => Ok(llvq_llm::inkling::p1::FIVE),
        o => Err(format!("--p1 {o:?}: none or five")),
    }
}

static P1: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

/// Set the phase 1 mask of this process, once, before any model loads.
pub fn set_p1(mask: u32) {
    let _ = P1.set(mask);
}

/// What [`set_p1`] set, else 0, the served path.
pub fn p1() -> u32 {
    P1.get().copied().unwrap_or(0)
}

/// The phase 1 mask a load on `backend` and its stack runs: any mask on CUDA
/// under the fused stack (the levers switch the fused glue's launches), only
/// 0 on every other load, the rest refused by name.
pub fn p1_for(mask: u32, backend: Backend, fused: bool) -> Result<u32, String> {
    if mask == 0 || (backend == Backend::Cuda && fused) {
        return Ok(mask);
    }
    Err(format!(
        "--p1 {}: the phase 1 levers are launches of the CUDA fused glue, and this load is {}, stack {}",
        llvq_llm::inkling::p1::name(mask),
        backend.label(),
        stack_name(backend, fused)
    ))
}

/// What `llvq serve --spec-rows` sets: the rows kernels of Inkling 2's
/// speculative passes on CUDA (`llvq_llm::inkling::SpecRows`), `wide` or
/// `shared`. Both keep the tokens of the plain loop; they differ in time.
/// Any other value refused by name.
pub fn parse_spec_rows(v: &str) -> Result<llvq_llm::inkling::SpecRows, String> {
    llvq_llm::inkling::SpecRows::parse(v).ok_or_else(|| format!("--spec-rows {v:?}: wide or shared"))
}

static SPEC_ROWS: std::sync::OnceLock<Option<llvq_llm::inkling::SpecRows>> = std::sync::OnceLock::new();

/// Set what `--spec-rows` asked for this process (`None`: not given), once,
/// before any model loads.
pub fn set_spec_rows(asked: Option<llvq_llm::inkling::SpecRows>) {
    let _ = SPEC_ROWS.set(asked);
}

/// What `llvq serve --device-pick` sets: every greedy pick of Inkling 2's
/// speculative loop on CUDA taken on the card (`on`, one u32 a row read
/// back, `kernels/ink_pick.cu`) or on the host (`off`, the rows of logits
/// read back). The same tokens either way. Greedy answers only: an answer at
/// a temperature above zero reads its rows on the host whatever this says.
/// `on` or `off`; any other value refused by name.
pub fn parse_device_pick(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--device-pick {o:?}: on or off")),
    }
}

static DEVICE_PICK: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();

/// Set what `--device-pick` asked for this process (`None`: not given),
/// once, before any model loads.
pub fn set_device_pick(asked: Option<bool>) {
    let _ = DEVICE_PICK.set(asked);
}

/// What `llvq serve --spec-rule` sets: the auto rule of Inkling 2's
/// speculative loop (`llvq_llm::inkling::SpecRule`), `tuned` (the published
/// rule) or `steady` (the same, the first step after the prompt not priced).
/// Both keep the tokens. Any other value refused by name.
pub fn parse_spec_rule(v: &str) -> Result<llvq_llm::inkling::SpecRule, String> {
    llvq_llm::inkling::SpecRule::parse(v).ok_or_else(|| format!("--spec-rule {v:?}: tuned or steady"))
}

static SPEC_RULE: std::sync::OnceLock<Option<llvq_llm::inkling::SpecRule>> = std::sync::OnceLock::new();

/// Set what `--spec-rule` asked for this process (`None`: not given), once,
/// before any model loads.
pub fn set_spec_rule(asked: Option<llvq_llm::inkling::SpecRule>) {
    let _ = SPEC_RULE.set(asked);
}

/// The options of the speculative loop this process was given, by name:
/// `--spec-rows`, `--device-pick`, `--spec-rule`, `--speculative-sampling on`.
fn spec_options_asked() -> Vec<&'static str> {
    let mut v = vec![];
    if SPEC_ROWS.get().copied().flatten().is_some() {
        v.push("--spec-rows");
    }
    if DEVICE_PICK.get().copied().flatten().is_some() {
        v.push("--device-pick");
    }
    if SPEC_RULE.get().copied().flatten().is_some() {
        v.push("--spec-rule");
    }
    if SPECULATIVE_SAMPLING.get().copied().flatten() == Some(true) {
        v.push("--speculative-sampling on");
    }
    v
}

/// Refused by name when a load decodes one token a step (`why`) while an
/// option of the speculative loop was asked: the option would be ignored in
/// silence. `--speculative off` with one of them is refused before the load
/// (`llvq serve`); this covers the default that falls back to the plain loop
/// (audit 2026-12-13 B1).
pub fn spec_options_without_loop(asked: &[&str], why: &str) -> Result<(), String> {
    match asked {
        [] => Ok(()),
        _ => Err(format!("{}: asked, but this load decodes one token a step ({why})", asked.join(", "))),
    }
}

/// How this process's speculative loop runs: each option asked, else the
/// field of `ServedSpec::SERVED`. Read by a load that decodes speculatively.
pub fn served_spec() -> llvq_llm::inkling::ServedSpec {
    let mut s = llvq_llm::inkling::ServedSpec::SERVED;
    if let Some(r) = SPEC_ROWS.get().copied().flatten() {
        s.rows = r;
    }
    if let Some(p) = DEVICE_PICK.get().copied().flatten() {
        s.device_pick = p;
    }
    if let Some(r) = SPEC_RULE.get().copied().flatten() {
        s.rule = r;
    }
    s
}

/// The speculative form as a load's line names it, `sources` the draft
/// sources' name.
pub fn spec_line(s: &llvq_llm::inkling::ServedSpec, sources: &str) -> String {
    let a = s.rule.auto();
    let c = a.calibration().expect("the served rules are calibrated");
    format!(
        "auto rule {} ({},{},{},{},{},{},{},{}), sources {}, rows kernels {}, greedy picks {}",
        s.rule.name().to_uppercase(),
        a.kmax,
        c.stop_p,
        c.plain_run,
        c.kmin,
        c.prior,
        c.count_draft as u8,
        c.ledger,
        c.steady_plain as u8,
        sources,
        s.rows.name(),
        if s.device_pick { "on the card (sampled answers on the host)" } else { "on the host" }
    )
}

/// The settings of a load that change the state it computes, beyond its
/// files and its stack: what the prefix cache's key names besides them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ServeForm {
    pub window: AttnWindow,
    /// The int8 g64 attention ([`attn_q8_for`]).
    pub attn_q8: bool,
    /// The phase 1 mask ([`p1_for`]).
    pub p1: u32,
}

impl ServeForm {
    /// The form a load on `backend` and its stack serves, from this process's
    /// options; refused by name when an option asks what the load cannot run.
    fn of_process(backend: Backend, fused: bool) -> anyhow::Result<Self> {
        Ok(ServeForm {
            window: attn_window(),
            attn_q8: attn_q8_for(attn_q8_asked(), backend, fused).map_err(anyhow::Error::msg)?,
            p1: p1_for(p1(), backend, fused).map_err(anyhow::Error::msg)?,
        })
    }

    /// The attention form as the prefix key names it.
    pub fn attn_weights(&self) -> &'static str {
        if self.attn_q8 {
            "int8g64"
        } else {
            crate::prefix::BF16_ATTN
        }
    }
}

/// Whether a load on `backend` and its stack turns the window scores on:
/// `narrow` on Metal under the fused stack, the only place the arm was read;
/// refused by name on every other load. `full` never turns them on.
fn window_scores_for(a: AttnWindow, backend: Backend, fused: bool) -> anyhow::Result<bool> {
    match (a, backend, fused) {
        (AttnWindow::Full, _, _) => Ok(false),
        (AttnWindow::Narrow, Backend::Metal, true) => Ok(true),
        (AttnWindow::Narrow, _, _) => anyhow::bail!(
            "--attn-window narrow: the window scores have been read on Metal under the fused stack only, and this load is {}, stack {}",
            backend.label(),
            stack_name(backend, fused)
        ),
    }
}

/// A model of another family than Inkling 2 (a Qwen3 of the store) under the
/// arm `a`: `full` loads, `narrow` is refused by name.
pub fn window_off_inkling(a: AttnWindow, name: &ModelName, family: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        a == AttnWindow::Full,
        "--attn-window {}: the window scores are Inkling 2's, and {name} is of the family {family:?}",
        a.label()
    );
    Ok(())
}

/// The stack a model loaded on `backend` runs, as the prefix cache's key and
/// the load's lines name it.
fn stack_name(backend: Backend, fused: bool) -> &'static str {
    match (backend, fused) {
        (Backend::Cpu, _) => "cpu",
        (_, true) => "fused",
        (_, false) => "candle",
    }
}

/// The model on the CPU: `experts_cpu::load_served`, the load `inkcpu`
/// measures. One stack whatever the local file's `stack` says: the attention
/// matrices in BF16 through the CPU kernels, the glue on candle in f32, the
/// int4 head and embedding of `tables`, the experts from their codes.
fn load_model_cpu(l: &LocalModel) -> anyhow::Result<(llvq_llm::inkling::Inkling, Vec<String>)> {
    let Some(tables) = &l.tables else {
        anyhow::bail!("the CPU stack reads the int4 tables: name their directory in \"tables\"");
    };
    let Some(layers) = &l.layers else {
        anyhow::bail!("the CPU stack reads lattice layers: name their directory in \"layers\"");
    };
    let (mut model, mut lines) = llvq_llm::inkling::experts_cpu::load_served_with(
        &l.config,
        &l.checkpoint,
        l.attention.as_deref(),
        layers,
        tables,
        llvq_llm::inkling::AttnKind::Cpu,
    )?;
    lines.extend(model.set_expert_files(Some(layers), l.native.as_deref(), l.int4.as_deref())?);
    let held = model.substituted_layers();
    let need = l.require_layers.unwrap_or(model.cfg.num_hidden_layers);
    anyhow::ensure!(held.len() >= need, "{} layers held, {need} required", held.len());
    lines.push(format!(
        "stack cpu, {} layers on the CPU experts, glue {}, attention {}",
        held.len() - model.file_layers().len(),
        model.glue().name(),
        model.attn().name()
    ));
    model.take_launches();
    Ok((model, lines))
}

fn load_model(l: &LocalModel, dev: &Device, form: ServeForm) -> anyhow::Result<(llvq_llm::inkling::Inkling, Vec<String>)> {
    use llvq_llm::inkling::{tables, Inkling, LoadOptions};
    if dev.is_cpu() {
        return load_model_cpu(l);
    }
    let fused = l.fused().map_err(anyhow::Error::msg)?;
    let mut lines = Vec::new();
    let attention = l.attention.clone();
    let mut model = match (&l.tables, fused) {
        (Some(d), true) => {
            let opts = LoadOptions { int4_head: Some(d.join(tables::UNEMBED_FILE)), attention };
            Inkling::load_with_attn(&l.config, &l.checkpoint, dev, &opts, "fused+scores".parse()?)?
        }
        (None, true) => {
            // No int4 tables: the BF16 head on the device and the BF16 embedding rows of the mapping.
            lines.push("tables: none, the embedding and the output head in BF16 from the checkpoint".into());
            let opts = LoadOptions { int4_head: None, attention };
            Inkling::load_with_attn(&l.config, &l.checkpoint, dev, &opts, "fused+scores".parse()?)?
        }
        _ => Inkling::load_with(&l.config, &l.checkpoint, dev, &LoadOptions { int4_head: None, attention })?,
    };
    lines.extend(model.coded_attention());
    if form.attn_q8 {
        // Where `inkrun --attn-q8 on` builds it: after the dense load, before the experts go resident.
        let (digest, q) = model.set_attention_q8(llvq_llm::inkling::attn_q8::Q8Mode::On)?;
        lines.push(format!(
            "attention: int8 g64 (--attn-q8 on, class B), {} matrices, {:.3} GB on the device, the BF16 rows dropped, decoded sha256 {}",
            q.matrices,
            q.bytes as f64 / 1e9,
            &digest[..16]
        ));
    } else if !dev.is_cpu() {
        lines.push("attention: BF16".into());
    }
    // Refused by name before any upload: a layer given twice or nowhere.
    lines.extend(model.set_expert_files(l.layers.as_deref(), l.native.as_deref(), l.int4.as_deref())?);
    if let Some(layers) = &l.layers {
        make_resident(&mut model, layers, dev)?;
    }
    if fused {
        model.set_glue("fused".parse()?)?;
        model.set_routing_on_device(true);
        model.set_moe_act(true);
        model.set_moe_four_launches(true);
    }
    if form.p1 != 0 {
        model.set_phase1(form.p1)?;
        lines.push(format!("phase 1: levers {} (--p1), each meant to keep every bit", llvq_llm::inkling::p1::name(form.p1)));
    }
    if let Some(d) = &l.tables {
        if fused {
            // The int4 head reads its own table: no dense head is built to be dropped.
            let t = tables::load_embed(d, &model.cfg, false)?;
            lines.push(format!("tables: embed {}, unembed {}", &t.embed_sha256[..16], &t.unembed_sha256[..16]));
            model.embed_table = Some(t.embed);
        } else {
            let t = tables::load(d, &model.cfg, dev)?;
            lines.push(format!("tables: embed {}, unembed {}", &t.embed_sha256[..16], &t.unembed_sha256[..16]));
            model.embed_table = Some(t.embed);
            model.out_proj = Some(Box::new(t.head));
        }
    }
    if matches!(dev, Device::Cuda(_)) {
        model.set_moe_batch_rows(true);
        lines.push("experts: a prompt's rows in one launch a step".into());
    }
    let backend = if dev.is_cuda() { Backend::Cuda } else { Backend::Metal };
    let long = long_prompt(backend, fused);
    if long != LongPrompt::Off {
        // The long-prompt settings measured on CUDA on 2026-11-24 (9,000 tokens: 12.0 GB at the peak against
        // 19.5, read in 23.85 s against 55.89 on an L40S), and on Metal on 2026-11-26
        // (`docs/mesures/inkling-mac-serve-2026-11-26.txt`). The pieces change values inside the perplexity band
        // (-0.042 %); the bounded slots and the chunked scores add no difference. The slack is what a rollback
        // may undo: an answer longer than it is read again from the start (`Worker::back_to`).
        model.set_prefill_piece(PROMPT_PIECE);
        model.set_attn_chunk(SCORE_ROWS);
        model.set_kv_window(Some(KV_SLACK));
        #[cfg(all(target_os = "linux", feature = "cuda"))]
        if long == LongPrompt::BiasOnCard {
            llvq_llm::inkling::attn_bias::set_on_device(Some(dev))?;
        }
        let bias = if long == LongPrompt::BiasOnCard { "bias on the card" } else { "bias on the host" };
        lines.push(format!(
            "prompt: pieces of {PROMPT_PIECE} tokens, scores in chunks of {SCORE_ROWS} rows, sliding slots bounded with a slack of {KV_SLACK}, {bias}"
        ));
    }
    let resident = model.substituted_layers();
    let need = l.require_layers.unwrap_or(model.cfg.num_hidden_layers);
    anyhow::ensure!(resident.len() >= need, "{} layers resident, {need} required", resident.len());
    lines.push(format!(
        "stack {}, {} layers resident, glue {}, attention {}",
        if fused { "fused" } else { "candle" },
        resident.len() - model.file_layers().len(),
        model.glue().name(),
        model.attn().name()
    ));
    model.take_launches();
    dev.synchronize()?;
    Ok((model, lines))
}

/// What the load line of the speculative loop says of sampled answers.
#[cfg(all(target_os = "linux", feature = "cuda"))]
fn sampled_words() -> &'static str {
    if speculative_sampling_on() {
        " and for sampled answers (speculative sampling)"
    } else {
        ", sampled answers one token a step (--speculative-sampling off)"
    }
}

/// The drafter of `--speculative on` the local file chooses, with the rows
/// units compiled: nothing compiles inside the first answer. The head on its
/// fused path; DFlash2 on its candle path.
#[cfg(all(target_os = "linux", feature = "cuda"))]
fn load_drafter(
    l: &LocalModel,
    model: &llvq_llm::inkling::Inkling,
    dev: &Device,
    lines: &mut Vec<String>,
) -> anyhow::Result<Box<dyn llvq_llm::inkling::drafters::InkDrafter>> {
    use llvq_llm::inkling::dflash2::{DFlash2, DFlash2Config};
    use llvq_llm::inkling::draft::{DraftConfig, DraftLever, Drafter};
    use llvq_llm::inkling::drafters::InkDrafter as _;
    let Some(files) = l.drafter_files() else {
        anyhow::bail!("--speculative on: name the drafter's files in \"mtp\" and \"mtp_config\" of the local file");
    };
    let spec = served_spec();
    if let Some(why) = model.rows_refusal() {
        anyhow::bail!("--speculative on: the rows step refuses this model: {why}");
    }
    let (w, c) = match files {
        DrafterFiles::Head(w, c) => (w, c),
        DrafterFiles::DFlash2(w, c) => {
            let d = DFlash2::load(&w, DFlash2Config::from_config(&c)?, dev, DType::BF16)?;
            d.check_target(model.cfg.hidden_size, model.cfg.unpadded_vocab_size)?;
            model.set_served_spec(spec);
            model.warm_rows()?;
            lines.push(format!(
                "speculative: on for greedy answers{}, drafter dflash2 {:.3} GB in BF16 on the candle path, {}",
                sampled_words(),
                d.weight_bytes() as f64 / 1e9,
                spec_line(&spec, llvq_llm::inkling::Inkling::served_spec_sources().name())
            ));
            return Ok(Box::new(d));
        }
    };
    anyhow::ensure!(
        model.head_raw().is_some(),
        "--speculative on: the fused drafter picks through the int4 head, and this local file names no \"tables\""
    );
    let mut d = Drafter::load(&w, DraftConfig::from_config(&c)?, dev, DType::BF16)?;
    d.set_lever(DraftLever::Fused)?;
    model.set_served_spec(spec);
    model.warm_rows()?;
    lines.push(format!(
        "speculative: on for greedy answers{}, drafter {:.3} GB in BF16 on the fused path, {}",
        sampled_words(),
        d.weight_bytes() as f64 / 1e9,
        spec_line(&spec, llvq_llm::inkling::Inkling::served_spec_sources().name())
    ));
    Ok(Box::new(d))
}

#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn load_drafter(
    _l: &LocalModel,
    _model: &llvq_llm::inkling::Inkling,
    _dev: &Device,
    _lines: &mut Vec<String>,
) -> anyhow::Result<Box<dyn llvq_llm::inkling::drafters::InkDrafter>> {
    anyhow::bail!("--speculative on: the rows step runs on CUDA only")
}

/// What identifies the files a local model loads, for the prefix cache's key:
/// the sha256 of every file under its parts, each as its part, its canonical
/// path, its size and its modification time, in the order of the paths. The
/// local file's own digest does not identify them: files sealed again keep
/// their paths, and a pulled set writes the same local file for two releases.
/// Nothing of a file is read, so 8 GB of weights cost a few hundred `stat`.
pub fn files_id(l: &LocalModel) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    fn walk(p: &Path, out: &mut Vec<(PathBuf, u64, u128)>) -> anyhow::Result<()> {
        let m = std::fs::metadata(p).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))?;
        if m.is_dir() {
            for e in std::fs::read_dir(p).map_err(|e| anyhow::anyhow!("{}: {e}", p.display()))? {
                walk(&e?.path(), out)?;
            }
            return Ok(());
        }
        let at = m.modified()?.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        out.push((p.to_path_buf(), m.len(), at));
        Ok(())
    }
    let mut h = Sha256::new();
    for (what, p) in l.paths() {
        let root = std::fs::canonicalize(p).map_err(|e| anyhow::anyhow!("{what} {}: {e}", p.display()))?;
        let mut files = Vec::new();
        walk(&root, &mut files)?;
        files.sort();
        for (path, len, at) in files {
            h.update(format!("{what}\0{}\0{len}\0{at}\n", path.display()));
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Whether the prefix cache is on when `llvq serve` is not told: on Metal,
/// and on the CPU, where a static block of 2,316 tokens gave its first token
/// after 20.3 s from the file against 141.0 s cold, the answer unchanged
/// (`docs/mesures/inkling-cpu-prefix-held-2026-11-26.txt`). Off on CUDA, where
/// it has not run.
fn prefix_on_by_default(backend: Backend) -> bool {
    matches!(backend, Backend::Metal | Backend::Cpu)
}

/// The prefix cache of a model loaded on `backend` from the local file
/// `path`, in `<store>/prefix`, as the options of `llvq serve` ask: on by
/// default where [`prefix_on_by_default`] says, refused by name when asked for
/// on a load without the long-prompt settings (its save point is a boundary of
/// their pieces).
fn prefix_cache(
    store: &Store,
    path: &Path,
    local: &LocalModel,
    backend: Backend,
    fused: bool,
    long: LongPrompt,
    form: ServeForm,
) -> anyhow::Result<Option<crate::prefix::PrefixCache>> {
    let o = crate::prefix::options();
    let on = o.enabled.unwrap_or(prefix_on_by_default(backend));
    if !on {
        return Ok(None);
    }
    if long == LongPrompt::Off {
        anyhow::ensure!(
            o.enabled != Some(true),
            "--prefix-cache on: the prefix cache saves at a boundary of the prompt's pieces, and this load ({}, stack {}) \
             reads a prompt in one call; it serves the fused stack on Metal or CUDA, and the CPU",
            backend.label(),
            stack_name(backend, fused)
        );
        return Ok(None);
    }
    let exe = std::env::current_exe()?;
    let key = prefix_key(
        crate::store::sha256_file(path)?,
        files_id(local)?,
        crate::store::sha256_file(&exe)?,
        backend,
        fused,
        long,
        form,
    );
    Ok(Some(crate::prefix::PrefixCache::new(store.root().join("prefix"), o.max_bytes, key)))
}

/// The key of a prefix file: the model's files, the build, and every setting
/// that changes a bit of the state. A file is loaded only under the backend
/// and the stack that wrote it, and under the arm of `--attn-window`, the
/// attention form of `--attn-q8` and the levers of `--p1` that wrote it.
fn prefix_key(
    model_sha256: String,
    files_sha256: String,
    build_sha256: String,
    backend: Backend,
    fused: bool,
    long: LongPrompt,
    form: ServeForm,
) -> crate::prefix::Key {
    crate::prefix::Key {
        format: crate::prefix::FORMAT,
        family: FAMILY.into(),
        model_sha256,
        files_sha256,
        build_sha256,
        backend: backend.label().into(),
        stack: stack_name(backend, fused).into(),
        prompt_piece: PROMPT_PIECE,
        score_rows: SCORE_ROWS,
        kv_slack: KV_SLACK,
        bias: if long == LongPrompt::BiasOnCard { "card" } else { "host" }.into(),
        attn_window: form.window.label().into(),
        attn_weights: form.attn_weights().into(),
        phase1: llvq_llm::inkling::p1::name(form.p1),
    }
}

/// Measurement only (`src/bin/inkverify.rs`): the model a local file names,
/// loaded as [`load_local`] loads it (the served door, the device, the stack
/// and its long-prompt settings), with its template and the load's lines.
/// The server never calls it.
pub fn load_for_measurement(path: &Path) -> anyhow::Result<(llvq_llm::inkling::Inkling, Device, InkChat, Vec<String>)> {
    llvq_llm::served::check_door("the measured model", |v| std::env::var(v).ok()).map_err(anyhow::Error::msg)?;
    let local = LocalModel::read(path)?;
    let dev = match Backend::of_build() {
        Backend::Cuda => Device::new_cuda(0)?,
        Backend::Metal => llvq_llm::inkling::new_metal_device()?,
        Backend::Cpu => Device::Cpu,
    };
    let tok = llvq_llm::tokenizers::Tokenizer::from_file(&local.tokenizer)
        .map_err(|e| anyhow::anyhow!("{}: {e}", local.tokenizer.display()))?;
    let chat = InkChat::new(tok)?;
    let backend = Backend::of_build();
    let fused = !dev.is_cpu() && local.fused().map_err(anyhow::Error::msg)?;
    let (model, lines) = load_model(&local, &dev, ServeForm::of_process(backend, fused)?)?;
    Ok((model, dev, chat, lines))
}

/// Load the model a local file names, on this build's device.
pub fn load_local(name: &ModelName, path: &Path, store: &Store) -> anyhow::Result<InkEngine> {
    // The served door the Qwen3 engine keeps with its config: the expert
    // kernels read `LLVQ_KERNEL_DIR`, `LLVQ_TILE_BLOCKS` and `LLVQ_PREFILL` on
    // CUDA and `LLVQ_METAL_KERNEL` on Metal, which would change the served
    // object with no word.
    llvq_llm::served::check_door(&format!("the served model {name}"), |v| std::env::var(v).ok())
        .map_err(anyhow::Error::msg)?;
    let local = LocalModel::read(path)?;
    let backend = Backend::of_build();
    eprintln!("llvq: loading {name} (inkling2, {}) on {}", path.display(), backend.label());
    let dev = match backend {
        Backend::Cuda => Device::new_cuda(0)?,
        Backend::Metal => llvq_llm::inkling::new_metal_device()?,
        Backend::Cpu => Device::Cpu,
    };
    let tok = llvq_llm::tokenizers::Tokenizer::from_file(&local.tokenizer)
        .map_err(|e| anyhow::anyhow!("{}: {e}", local.tokenizer.display()))?;
    let chat = InkChat::new(tok)?;
    // `inkchat` was written against one template: a checkpoint that carries
    // another is refused rather than prompted in a format it does not read.
    let template = local.tokenizer.with_file_name("chat_template.jinja");
    let mut first = vec![match template.exists() {
        true => {
            let sha = crate::store::sha256_file(&template)?;
            anyhow::ensure!(
                sha == llvq_llm::inkchat::TEMPLATE_SHA256,
                "{}: sha256 {sha}, the template llvq_llm::inkchat renders is {}",
                template.display(),
                llvq_llm::inkchat::TEMPLATE_SHA256
            );
            "template: chat_template.jinja beside the tokenizer is the one inkchat renders".to_string()
        }
        false => format!(
            "template: no chat_template.jinja beside the tokenizer; inkchat renders sha256 {}",
            &llvq_llm::inkchat::TEMPLATE_SHA256[..16]
        ),
    }];
    let fused = !dev.is_cpu() && local.fused().map_err(anyhow::Error::msg)?;
    // Refused before a weight is read; turned on only once the model is loaded.
    let form = ServeForm::of_process(backend, fused)?;
    let narrow = window_scores_for(form.window, backend, fused)?;
    let prefix = prefix_cache(store, path, &local, backend, fused, long_prompt(backend, fused), form)?;
    let asked = speculative_asked();
    let (spec, fallback) = speculative_for(asked, backend, fused, local.drafter_files().is_some()).map_err(anyhow::Error::msg)?;
    let (model, mut lines) = load_model(&local, &dev, form)?;
    first.append(&mut lines);
    let mut plain_why = fallback.clone().unwrap_or_else(|| "the speculative loop is off on this load".into());
    first.extend(fallback);
    let drafter = match (spec, asked) {
        (true, Some(true)) => Some(load_drafter(&local, &model, &dev, &mut first)?),
        // The default: a drafter the load refuses leaves the plain loop, named in the log.
        (true, _) => match load_drafter(&local, &model, &dev, &mut first) {
            Ok(d) => Some(d),
            Err(e) => {
                plain_why = format!("speculative: off, the plain loop, although it is the default on CUDA: {e:#}");
                first.push(plain_why.clone());
                None
            }
        },
        (false, _) => None,
    };
    if drafter.is_none() {
        spec_options_without_loop(&spec_options_asked(), &plain_why).map_err(anyhow::Error::msg)?;
    }
    if narrow {
        llvq_llm::inkling::layers::set_window_scores(true);
        first.push("attention: the sliding layers score the keys of their window only (--attn-window narrow, class B)".into());
    }
    first.push(match &prefix {
        Some(p) => format!(
            "prefix cache: on, in {}, cap {:.1} GiB, key {}",
            p.dir().display(),
            p.max_bytes() as f64 / (1u64 << 30) as f64,
            p.key().id()
        ),
        None => "prefix cache: off".into(),
    });
    let lines = first;
    for l in &lines {
        eprintln!("llvq: {name}: {l}");
    }
    let lm = InklingLm { cache: model.new_cache(), model, drafter, sampling: speculative_sampling_on() };
    let config = path.file_name().map(|f| f.to_string_lossy().into_owned());
    Ok(InkEngine::with_prefix(lm, chat, local.context.unwrap_or(DEFAULT_CONTEXT), backend.label(), config, prefix))
}

// ---------------------------------------------------------------------------
// The engine.
// ---------------------------------------------------------------------------

/// An Inkling engine, built and ready: what [`crate::engine::Built`] carries.
pub struct InkEngine(Box<dyn Turns>);

trait Turns {
    fn ready(&self) -> State;
    fn run(&mut self, job: &Job, load: Duration);
}

impl InkEngine {
    /// The engine over `lm`, with the template of `chat`, serving `context`
    /// positions. `backend` and `config` are what `/api/ps` shows.
    pub fn new<M: TurnLm + 'static>(lm: M, chat: InkChat, context: usize, backend: &str, config: Option<String>) -> Self {
        Self::with_prefix(lm, chat, context, backend, config, None)
    }

    /// [`Self::new`] with the prefix cache `prefix` ([`crate::prefix`]).
    pub fn with_prefix<M: TurnLm + 'static>(
        lm: M,
        chat: InkChat,
        context: usize,
        backend: &str,
        config: Option<String>,
        prefix: Option<crate::prefix::PrefixCache>,
    ) -> Self {
        InkEngine(Box::new(Worker { lm, chat, context, backend: backend.into(), config, held: Vec::new(), prefix }))
    }
}

/// Serve the jobs of `rx` until the channel closes: the batch-1 loop of the
/// Qwen3 engine, with its panic handling.
pub(crate) fn serve(
    mut e: InkEngine,
    rx: &std::sync::mpsc::Receiver<Job>,
    inf: &EngineInfo,
    name: &ModelName,
    load: Duration,
) {
    *inf.state.lock().expect("state lock") = e.0.ready();
    let mut load = Some(load);
    while let Ok(job) = rx.recv() {
        inf.take_job();
        let l = load.take().unwrap_or_default();
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| e.0.run(&job, l)));
        if let Err(p) = ran {
            let msg = format!("the engine of {name} panicked: {}", crate::engine::panic_message(&*p));
            // The weights go now, as in the Qwen3 engine, and the engine
            // fails without waiting on a client that stopped reading.
            drop(e);
            crate::outbox::fail_after_panic(job, rx, inf, msg);
            return;
        }
        *inf.expires.lock().expect("expires lock") = job.keep_alive.until(SystemTime::now());
        inf.busy.store(false, Ordering::SeqCst);
    }
}

/// A stretch of the cache: the rendered ids a request must start with to
/// reuse it (an answer has one key, the message the client sends back), and
/// the cache's length and mark after it.
struct Held<K> {
    keys: Vec<Vec<u32>>,
    len: usize,
    mark: K,
    /// The logits of its last position, as [`pick`] reads them (f32 on the
    /// host), when the segment ended a prompt: a request whose whole prompt is
    /// held samples from them, with no read. 200,058 f32 (0.8 MB) for Inkling.
    last: Option<Tensor>,
}

/// A logits row as [`pick`] reads it: flat, f32, on the host. Kept so, a
/// row picks the token the same row picks on its device.
fn host_row(logits: &Tensor) -> anyhow::Result<Tensor> {
    Ok(logits.flatten_all()?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?)
}

struct Worker<M: TurnLm> {
    lm: M,
    chat: InkChat,
    context: usize,
    backend: String,
    config: Option<String>,
    held: Vec<Held<M::Mark>>,
    prefix: Option<crate::prefix::PrefixCache>,
}

fn refusal(status: u16, message: impl Into<String>) -> Event {
    Event::Error { status, message: message.into() }
}

/// The length of the key each held segment matched, in order, while `ids`
/// starts with one of its keys.
pub fn reuse(keys: &[&[Vec<u32>]], ids: &[u32]) -> Vec<usize> {
    let mut at = 0;
    let mut out = Vec::new();
    for ks in keys {
        match ks.iter().find(|k| !k.is_empty() && ids[at..].starts_with(k)) {
            Some(k) => {
                at += k.len();
                out.push(k.len());
            }
            None => break,
        }
    }
    out
}

/// The pieces `from..end` of a rendered prompt is fed in: cut at the start
/// and the end of every assistant turn, so each answer is a segment of its
/// own.
pub fn pieces(spans: &[Range<usize>], from: usize, end: usize) -> Vec<Range<usize>> {
    let mut cuts: Vec<usize> =
        spans.iter().flat_map(|s| [s.start, s.end]).filter(|&p| p > from && p < end).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut out = Vec::with_capacity(cuts.len() + 1);
    let mut a = from;
    for c in cuts.into_iter().chain([end]) {
        if c > a {
            out.push(a..c);
            a = c;
        }
    }
    out
}

/// Where the static block of a prompt ends: the length of the common prefix
/// of `ids` (the rendering of `msgs`) and of the rendering of the leading
/// system messages of `msgs` alone, with the same tools and effort. `None`
/// when every message is a system one, or when that rendering is refused.
pub fn static_end(chat: &InkChat, msgs: &[Json], tools: &[Json], effort: &Json, ids: &[u32]) -> Option<usize> {
    let k = msgs.iter().take_while(|m| m.get("role").and_then(Json::as_str) == Some("system")).count();
    if k == msgs.len() {
        return None;
    }
    let r = chat.render(&msgs[..k], tools, Some(effort)).ok()?;
    Some(crate::prefix::common_prefix(ids, &r.ids))
}

/// Whether a prompt of `len` ids whose first piece ends at `first_cut` (its
/// first assistant turn, or its end) can be cut at `b` with the pieces of a
/// read from 0 unchanged: `b` is a boundary of the forward pieces of `piece`
/// tokens, and the rest of that first piece is not a lone token (a lone last
/// token joins the piece before it, `llvq_llm::inkling::prefill_pieces`).
pub fn cut_keeps_pieces(b: usize, piece: usize, first_cut: usize, len: usize) -> bool {
    piece > 0 && b > 0 && b.is_multiple_of(piece) && b < len && (first_cut == b || first_cut >= b + 2)
}

/// The ids the template renders for the assistant message a client sends
/// back after streaming `parts`: the text as the content, with the trailing
/// whitespace the routes drop before a call dropped, and the calls with
/// their arguments. The reasoning is not sent back: the routes do not read it.
pub fn answer_key(chat: &InkChat, parts: &[Part]) -> Option<Vec<u32>> {
    let mut text = String::new();
    let mut calls = Vec::new();
    for p in parts {
        match p {
            Part::Thinking { .. } => {}
            Part::Text { text: t, .. } => text.push_str(t),
            Part::ToolCall(c) => calls.push(c),
        }
    }
    let mut kv = vec![("role".to_string(), Json::str("assistant"))];
    match calls.is_empty() {
        true => kv.push(("content".into(), Json::Str(text))),
        false => {
            kv.push(("content".into(), Json::str(text.trim_end())));
            let calls = calls
                .iter()
                .map(|c| {
                    Json::Object(vec![
                        ("type".into(), Json::str("function")),
                        (
                            "function".into(),
                            Json::Object(vec![("name".into(), Json::str(&c.name)), ("arguments".into(), c.arguments.clone())]),
                        ),
                    ])
                })
                .collect();
            kv.push(("tool_calls".into(), Json::Array(calls)));
        }
    }
    let r = chat.render(&[Json::Object(kv)], &[], None).ok()?;
    let span = r.assistant_spans.first()?;
    Some(r.ids[span.clone()].to_vec())
}

/// The effort the template writes for a request.
fn effort(e: Option<&str>, think: bool) -> Json {
    match e {
        Some(s) if s.trim().parse::<f64>().is_ok() => Json::parse(s.trim()).unwrap_or_else(|_| Json::str(s)),
        Some(s) => Json::str(s),
        // the template's default, 0.9
        None if think => Json::Null,
        None => Json::str("none"),
    }
}

/// The first maximum at temperature zero, the sampler's draw above it.
fn pick(logits: &Tensor, sampler: &mut Sampler) -> anyhow::Result<u32> {
    Ok(pick_logp(logits, sampler)?.0)
}

/// [`pick`], and above temperature zero the drawn token's `ln p` under the distribution it was drawn from: the
/// sampler's own weights ([`Sampler::weights`] then [`Sampler::draw`], what [`Sampler::pick`] does), so the token
/// and the stream are [`pick`]'s.
fn pick_logp(logits: &Tensor, sampler: &mut Sampler) -> anyhow::Result<(u32, Option<f64>)> {
    let row = host_row(logits)?;
    #[cfg(test)]
    tests::PICKED.with(|p| p.borrow_mut().push(row.to_vec1::<f32>().expect("a host row").iter().map(|x| x.to_bits()).collect()));
    if sampler.temp > 0.0 {
        sampler.check()?;
        let p = llvq_llm::decode::sample::Dist::of(sampler, &row.to_vec1::<f32>()?)?;
        let x = p.draw(sampler);
        return Ok((x, Some(p.p(x).ln())));
    }
    let v = row.to_vec1::<f32>()?;
    let (mut best, mut at) = (f32::NEG_INFINITY, 0usize);
    for (i, &x) in v.iter().enumerate() {
        if x > best {
            best = x;
            at = i;
        }
    }
    anyhow::ensure!(best.is_finite(), "logits without a finite maximum");
    Ok((at as u32, None))
}

/// How a turn ended.
#[derive(PartialEq)]
enum End {
    /// `<|content_model_end_sampling|>`.
    Turn,
    /// A stop string.
    Stop,
    Length,
    /// The template's parser refused the turn.
    Refused,
    /// The client left.
    Gone,
}

impl<M: TurnLm> Turns for Worker<M> {
    fn ready(&self) -> State {
        State::Ready {
            backend: self.backend.clone(),
            config: self.config.clone(),
            context: self.context,
            greedy_only: false,
            pool_bytes: 0,
        }
    }

    fn run(&mut self, job: &Job, load: Duration) {
        let started = Instant::now();
        let tx = &job.events;
        if tx.is_closed() {
            return;
        }
        // A send waits for a client that reads late, up to its send timeout.
        let out = std::cell::RefCell::new(crate::outbox::Outbox::new(job));
        let send = |e: Event| out.borrow_mut().send(e);
        if let Err(e) = self.run_inner(job, started, load, &send) {
            // The cache may hold half a feed: the next request starts empty.
            self.lm.reset();
            self.held.clear();
            send(refusal(500, format!("{e:#}")));
        }
    }
}

impl<M: TurnLm> Worker<M> {
    fn run_inner(&mut self, job: &Job, started: Instant, load: Duration, send: &dyn Fn(Event) -> bool) -> anyhow::Result<()> {
        let req = &job.request;
        let o = &req.options;
        let (msgs, tools) = match &req.prompt {
            Prompt::Load => {
                send(Event::Accepted { prompt_tokens: 0, cached: 0 });
                send(Event::Done(Stats {
                    done_reason: "load".into(),
                    total_duration: nanos(total(job, started, load)),
                    load_duration: nanos(load),
                    ..Stats::default()
                }));
                return Ok(());
            }
            Prompt::Chat(m) => (inkling2::chat_messages(m), Vec::new()),
            Prompt::ToolChat(p) => match inkling2::messages(&p.tools, &p.msgs) {
                Ok((t, m)) => (m, t),
                Err(e) => {
                    send(refusal(400, e));
                    return Ok(());
                }
            },
            Prompt::Templated { system, prompt } => {
                let mut m = Vec::new();
                if let Some(s) = system {
                    m.push(Msg { role: Role::System, content: s.clone() });
                }
                m.push(Msg { role: Role::User, content: prompt.clone() });
                (inkling2::chat_messages(&m), Vec::new())
            }
            Prompt::Raw(_) => {
                send(refusal(400, "raw prompts are not served for the inkling2 family: send messages"));
                return Ok(());
            }
        };
        let temp = o.temperature.unwrap_or(0.0);
        if !(0.0..=100.0).contains(&temp) {
            send(refusal(400, format!("temperature {temp}: between 0 and 100")));
            return Ok(());
        }
        let top_p = o.top_p.unwrap_or(DEFAULT_TOP_P);
        if !(0.0..=1.0).contains(&top_p) {
            send(refusal(400, format!("top_p {top_p}: between 0 and 1")));
            return Ok(());
        }
        let limit = match o.num_ctx {
            Some(n) if n > self.context => {
                send(refusal(400, format!("num_ctx {n}: this model serves at most {} positions here", self.context)));
                return Ok(());
            }
            Some(0) => {
                send(refusal(400, "num_ctx 0: a context of no position"));
                return Ok(());
            }
            Some(n) => n,
            None => self.context,
        };
        let eff = effort(o.effort.as_deref(), req.think);
        let r = match self.chat.render(&msgs, &tools, Some(&eff)) {
            Ok(r) => r,
            Err(e) => {
                send(refusal(400, format!("{e:#}")));
                return Ok(());
            }
        };

        // What the cache already holds of this prompt.
        let keys: Vec<&[Vec<u32>]> = self.held.iter().map(|h| h.keys.as_slice()).collect();
        let mut matched = reuse(&keys, &r.ids);
        let mut from: usize = matched.iter().sum();
        // The logits of the prompt's last position, when the cache holds them.
        let mut ready = None;
        if from == r.ids.len() {
            // The whole prompt is held. Its last segment ended a prompt and kept the logits of its last position:
            // the cache goes back to that segment's mark and the answer is sampled from them. Otherwise that
            // segment is read again for them.
            match matched.len().checked_sub(1).and_then(|i| self.held[i].last.clone()) {
                Some(l) => ready = Some(l),
                None => from -= matched.pop().unwrap_or(0),
            }
        }
        let kept = matched.len();
        let base = match kept {
            0 => 0,
            n => self.held[n - 1].len,
        };
        // Back to what is kept, before anything is counted: a bounded sliding slot refuses a rollback deeper than
        // its slack, and the whole prompt is then read again.
        let (kept, from, base) = if kept < self.held.len() || self.lm.held() != base {
            let back = match kept {
                0 => {
                    self.lm.reset();
                    Ok(())
                }
                n => self.lm.rollback(&self.held[n - 1].mark),
            };
            match back {
                Ok(()) => {
                    self.held.truncate(kept);
                    (kept, from, base)
                }
                Err(e) => {
                    eprintln!("llvq: the cache could not go back to its kept prefix, the prompt is read again: {e:#}");
                    self.lm.reset();
                    self.held.clear();
                    ready = None;
                    (0, 0, 0)
                }
            }
        } else {
            (kept, from, base)
        };
        let _ = kept;
        // The prefix cache: a saved state longer than what memory keeps is loaded in its place.
        let first_cut = pieces(&r.assistant_spans, 0, r.ids.len()).first().map_or(r.ids.len(), |p| p.end);
        let n_ids = r.ids.len();
        let fits = |b: usize, piece: usize| cut_keeps_pieces(b, piece, first_cut, n_ids);
        // Whether the read from `from` cuts the prompt where a read from 0 does: what a save needs.
        let mut aligned = from == 0;
        let (from, base) = match self.prefix.clone() {
            Some(pc) => match self.load_prefix(pc.clone(), &r.ids, from, &|b| fits(b, pc.piece())) {
                Some(b) => {
                    aligned = true;
                    (b, b)
                }
                None if self.held.is_empty() && self.lm.held() == 0 => {
                    aligned = true;
                    (0, 0)
                }
                None => (from, base),
            },
            None => (from, base),
        };
        let save_at = match (&self.prefix, aligned) {
            (Some(pc), true) => static_end(&self.chat, &msgs, &tools, &eff, &r.ids)
                .and_then(|l| pc.save_point(l))
                .filter(|&b| b > from && fits(b, pc.piece())),
            _ => None,
        };
        let room = limit.saturating_sub(base + (r.ids.len() - from) + 1);
        if room == 0 {
            send(refusal(
                400,
                format!(
                    "the prompt is {} tokens and leaves no room for an answer in a context of {limit} positions",
                    r.ids.len()
                ),
            ));
            return Ok(());
        }
        let max_new = match o.num_predict {
            Some(n) if n > 0 => (n as usize).min(room),
            _ => room,
        };
        if !send(Event::Accepted { prompt_tokens: r.ids.len(), cached: from }) {
            return Ok(());
        }

        let t_prompt = Instant::now();
        let mut logits = ready;
        for p in pieces(&r.assistant_spans, from, r.ids.len()) {
            // The save point cuts the piece it falls in; the forward pieces stay those of the read without it.
            let parts = match save_at {
                Some(s) if p.start < s && s < p.end => vec![p.start..s, s..p.end],
                _ => vec![p.clone()],
            };
            for q in parts {
                logits = Some(self.lm.feed(&r.ids[q])?);
                if let (Some(s), Some(pc)) = (save_at, &self.prefix) {
                    if self.lm.held() == s {
                        self.save_prefix(pc, &r.ids, s);
                    }
                }
            }
            // The segment that ends the prompt keeps the logits of its last position, for a request sent again.
            let last = match (p.end == r.ids.len(), &logits) {
                (true, Some(l)) => Some(host_row(l)?),
                _ => None,
            };
            let ids = &r.ids[p];
            self.held.push(Held { keys: vec![ids.to_vec()], len: self.lm.held(), mark: self.lm.mark(), last });
        }
        let mut logits = logits.ok_or_else(|| anyhow::anyhow!("nothing of the prompt was fed"))?;
        let prompt_eval = t_prompt.elapsed();

        let seed = o.seed.unwrap_or_else(|| {
            SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
        });
        let mut sampler = Sampler { temp, top_p, state: seed ^ 0x5EED_5EED_5EED_5EED };
        let end_sampling = self.chat.end_sampling;
        let t_eval = Instant::now();
        let mut parser = TurnParser::new(&self.chat);
        let mut out = Out { stops: &o.stop, text: String::new(), sent: 0, clean: 0 };
        let mut said: Vec<u32> = Vec::new();
        // One picked token through the parser and out to the client: how the turn ends there, or `None` to go on.
        // Both decoding paths hand every token to it, in order.
        let mut take = |next: u32| -> Option<End> {
            let deltas = match parser.push_ids(&[next]) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("llvq: the model's turn broke the template's format, the answer ends there: {e:#}");
                    return Some(End::Refused);
                }
            };
            if next == end_sampling {
                return Some(End::Turn);
            }
            said.push(next);
            match out.deltas(deltas, send) {
                None => return Some(End::Gone),
                Some(true) => return Some(End::Stop),
                // Nothing to send is not nobody to send to: a call's body
                // streams nothing until its `<|end_message|>`, so no send can
                // fail while it is written, and the channel is asked.
                Some(false) if job.events.is_closed() => return Some(End::Gone),
                Some(false) => {}
            }
            if said.len() >= max_new {
                return Some(End::Length);
            }
            None
        };
        // Speculative sampling for a temperature above zero, unless its settings are refused by name: the plain loop
        // then, with one line in the log.
        let sampled_spec = temp > 0.0
            && self.lm.speculative_sampling()
            && match llvq_llm::decode::sample::refusal(&sampler) {
                None => true,
                Some(why) => {
                    eprintln!("llvq: speculative sampling refuses this request, one token a step: {why}");
                    false
                }
            };
        let end = if sampled_spec {
            // Several tokens a pass, each drawn so that the answer follows the plain loop's distribution.
            let first = pick(&logits, &mut sampler)?;
            let mut end = None;
            let stopped = self.lm.decode_sampled(first, &r.ids, max_new, &[end_sampling], &mut sampler, &mut |ids: &[u32]| {
                for &t in ids {
                    end = take(t);
                    if end.is_some() {
                        return false;
                    }
                }
                true
            })?;
            match end {
                Some(e) => e,
                None if stopped => take(end_sampling).unwrap_or(End::Refused),
                None => anyhow::bail!("the speculative sampling ended with no stop token and under max_new"),
            }
        } else if temp == 0.0 && self.lm.speculative() {
            // Several tokens a pass, each verified: the tokens of the loop below, handed as each pass ends. The
            // model stops before `end_sampling` without handing it, so it goes to `take` after.
            let first = pick(&logits, &mut sampler)?;
            let mut end = None;
            let stopped = self.lm.decode_greedy(first, &r.ids, max_new, &[end_sampling], &mut |ids: &[u32]| {
                for &t in ids {
                    end = take(t);
                    if end.is_some() {
                        return false;
                    }
                }
                true
            })?;
            match end {
                Some(e) => e,
                None if stopped => take(end_sampling).unwrap_or(End::Refused),
                None => anyhow::bail!("the speculative decoding ended with no stop token and under max_new"),
            }
        } else {
            // Above temperature zero, `ln p` of every token after the first but the stop token, as the sampled
            // decoding of the engine counts it (`GenOut::logp`): the server's log line a card job reads.
            let (mut lp_sum, mut lp_n, mut picks) = (0.0f64, 0usize, 0usize);
            let t_loop = Instant::now();
            let end = loop {
                let (next, lp) = pick_logp(&logits, &mut sampler)?;
                picks += 1;
                if let Some(l) = lp.filter(|_| picks > 1 && next != end_sampling) {
                    lp_sum += l;
                    lp_n += 1;
                }
                if let Some(e) = take(next) {
                    break e;
                }
                logits = self.lm.feed(&[next])?;
            };
            if temp > 0.0 {
                eprintln!("llvq: {}", plain_sampled_line(picks, lp_sum, lp_n, t_loop.elapsed().as_secs_f64()));
            }
            end
        };
        if end == End::Gone {
            self.drop_answer()?;
            return Ok(());
        }
        let eval = t_eval.elapsed();
        if end != End::Stop && !out.flush(send) {
            self.drop_answer()?;
            return Ok(());
        }
        let done_reason = match end {
            End::Length => "length",
            _ => "stop",
        };
        send(Event::Done(Stats {
            done_reason: done_reason.into(),
            total_duration: nanos(total(job, started, load)),
            load_duration: nanos(load),
            prompt_eval_count: r.ids.len(),
            prompt_eval_cached_count: from,
            prompt_eval_duration: nanos(prompt_eval),
            eval_count: said.len(),
            eval_duration: nanos(eval),
        }));
        // A whole turn stays in the cache, closed as the template closes it,
        // keyed by what the client will send back. Anything else goes.
        let key = match end {
            End::Turn => answer_key(&self.chat, parser.parts()),
            _ => None,
        };
        match key {
            Some(key) => {
                self.lm.feed(&[end_sampling])?;
                self.held.push(Held { keys: vec![key], len: self.lm.held(), mark: self.lm.mark(), last: None });
            }
            None => self.drop_answer()?,
        }
        Ok(())
    }

    /// Load the longest saved prefix of `ids` longer than `keep`, the tokens
    /// the cache in memory keeps of them, and that `fits`. Its length, the
    /// cache then holding it as one held segment; `None` with nothing changed
    /// when there is none or every one is refused, or with the cache emptied
    /// when a load failed half way. Every refusal goes to the log by name.
    fn load_prefix(&mut self, pc: crate::prefix::PrefixCache, ids: &[u32], keep: usize, fits: &dyn Fn(usize) -> bool) -> Option<usize> {
        for f in pc.find(ids, keep, fits) {
            let t = Instant::now();
            let v = match pc.verify(&f, ids) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("llvq: prefix cache: {} refused, the prompt is read without it: {e:#}", f.name());
                    continue;
                }
            };
            let t_verify = t.elapsed();
            self.lm.reset();
            self.held.clear();
            match pc.load(&v, &mut |r| self.lm.load_state(r)) {
                Ok(()) if self.lm.held() == f.b => {
                    self.held.push(Held { keys: vec![ids[..f.b].to_vec()], len: f.b, mark: self.lm.mark(), last: None });
                    eprintln!(
                        "llvq: prefix cache: loaded {} tokens from {} in {:.2} s (checked in {:.2} s)",
                        f.b,
                        f.name(),
                        t.elapsed().as_secs_f64(),
                        t_verify.as_secs_f64()
                    );
                    return Some(f.b);
                }
                Ok(()) => {
                    eprintln!("llvq: prefix cache: {} loaded {} positions, not {}; the prompt is read from its start", f.name(), self.lm.held(), f.b);
                }
                Err(e) => {
                    eprintln!("llvq: prefix cache: {} failed to load, the prompt is read from its start: {e:#}", f.name());
                }
            }
            self.lm.reset();
            self.held.clear();
            return None;
        }
        None
    }

    /// Save the cache, which holds `ids[..b]`, as a prefix. A failure is
    /// logged and costs nothing else.
    fn save_prefix(&self, pc: &crate::prefix::PrefixCache, ids: &[u32], b: usize) {
        let t = Instant::now();
        match pc.save(ids, b, &mut |w| self.lm.save_state(w)) {
            Ok((path, bytes)) => eprintln!(
                "llvq: prefix cache: saved {b} tokens, {bytes} bytes, in {:.2} s: {}",
                t.elapsed().as_secs_f64(),
                path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()
            ),
            Err(e) => eprintln!("llvq: prefix cache: the save of {b} tokens failed, nothing kept: {e:#}"),
        }
    }

    /// Back to the end of the prompt: the answer is not kept.
    fn drop_answer(&mut self) -> anyhow::Result<()> {
        let back = match self.held.last() {
            Some(h) => self.lm.rollback(&h.mark),
            None => {
                self.lm.reset();
                Ok(())
            }
        };
        if let Err(e) = back {
            // An answer longer than a bounded slot's slack: nothing is kept, the next prompt is read from its start.
            eprintln!("llvq: the cache could not drop the answer, it starts empty again: {e:#}");
            self.lm.reset();
            self.held.clear();
        }
        Ok(())
    }
}

/// The answer as it streams: reasoning at once, text up to a stop string,
/// each call whole.
struct Out<'a> {
    stops: &'a [String],
    /// The text since the last call.
    text: String,
    /// Bytes of `text` sent.
    sent: usize,
    /// Bytes of `text` scanned with no stop string in them: the next scan
    /// looks only at what a new delta can complete (PERF-RT-01).
    clean: usize,
}

impl Out<'_> {
    /// Send what `deltas` made visible. `None` when the client left,
    /// `Some(true)` when a stop string ended the answer.
    fn deltas(&mut self, deltas: Vec<Delta>, send: &dyn Fn(Event) -> bool) -> Option<bool> {
        for d in deltas {
            let (content, thinking) = match d {
                Delta::Thinking(t) => (String::new(), t),
                Delta::Text(t) => {
                    self.text.push_str(&t);
                    let (upto, stop) = match chat::scan_from(&self.text, self.clean, self.stops) {
                        Scan::Safe(n) => {
                            self.clean = self.text.len();
                            (n, false)
                        }
                        Scan::Stop(n) => (n, true),
                    };
                    let c = self.text.get(self.sent..upto.max(self.sent)).unwrap_or("").to_string();
                    self.sent = upto.max(self.sent);
                    if !c.is_empty() && !send(Event::Delta { content: c, thinking: String::new() }) {
                        return None;
                    }
                    if stop {
                        return Some(true);
                    }
                    continue;
                }
                Delta::ToolCall(c) => {
                    if !self.flush(send) {
                        return None;
                    }
                    self.text.clear();
                    self.sent = 0;
                    self.clean = 0;
                    (inkling2::call_text(&c.name, &c.arguments), String::new())
                }
                Delta::End => continue,
            };
            if !send(Event::Delta { content, thinking }) {
                return None;
            }
        }
        Some(false)
    }

    /// Send the text held back for a stop string that never came. False
    /// when the client left.
    fn flush(&mut self, send: &dyn Fn(Event) -> bool) -> bool {
        let c = self.text[self.sent..].to_string();
        self.sent = self.text.len();
        c.is_empty() || send(Event::Delta { content: c, thinking: String::new() })
    }
}

#[cfg(test)]
#[path = "../tests/common/ink.rs"]
mod test_ink;

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        /// Every row [`pick`] read on this thread, as bits.
        pub(super) static PICKED: RefCell<Vec<Vec<u32>>> = const { RefCell::new(Vec::new()) };
    }

    const WORDS: &str = "<|message_model|><|content_text|>the cat sat<|end_message|><|content_model_end_sampling|>";

    /// A scripted model whose logits carry noise drawn from a counter of its
    /// feeds: the turn `WORDS` wins every row, and no two reads, even of the
    /// same ids, give the same bits. Every feed is recorded with the cache's
    /// length before it and the row it returned.
    struct Noisy {
        ctx: Vec<u32>,
        words: Vec<u32>,
        n: u64,
        feeds: Vec<(usize, Vec<u32>, Vec<u32>)>,
        refuse: bool,
    }

    impl TurnLm for Noisy {
        type Mark = usize;

        fn feed(&mut self, ids: &[u32]) -> anyhow::Result<Tensor> {
            let before = self.ctx.len();
            self.ctx.extend_from_slice(ids);
            let i = (1..self.words.len()).rev().find(|&i| self.ctx.ends_with(&self.words[..i])).unwrap_or(0);
            let mut v: Vec<f32> = (0..test_ink::VOCAB)
                .map(|j| {
                    let mut z = (self.n * test_ink::VOCAB as u64 + j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    z = (z ^ (z >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    (z >> 40) as f32 / (1u64 << 24) as f32
                })
                .collect();
            v[self.words[i] as usize] = 10.0;
            self.n += 1;
            self.feeds.push((before, ids.to_vec(), v.iter().map(|x| x.to_bits()).collect()));
            Ok(Tensor::from_vec(v, (1, test_ink::VOCAB), &Device::Cpu)?)
        }

        fn held(&self) -> usize {
            self.ctx.len()
        }

        fn mark(&self) -> usize {
            self.ctx.len()
        }

        fn rollback(&mut self, m: &usize) -> anyhow::Result<()> {
            anyhow::ensure!(*m <= self.ctx.len(), "a mark past the cache");
            anyhow::ensure!(!(self.refuse && *m < self.ctx.len()), "too deep for a bounded sliding slot");
            self.ctx.truncate(*m);
            Ok(())
        }

        fn reset(&mut self) {
            self.ctx.clear();
        }
    }

    fn noisy_worker() -> Worker<Noisy> {
        let chat = InkChat::new(test_ink::byte_tokenizer()).unwrap();
        let words = chat.tokenizer().encode(WORDS, false).unwrap().get_ids().to_vec();
        let lm = Noisy { ctx: Vec::new(), words, n: 0, feeds: Vec::new(), refuse: false };
        Worker { lm, chat, context: 4096, backend: "script".into(), config: None, held: Vec::new(), prefix: None }
    }

    /// One request of `msgs` at temperature 0: the text, the cached count, and
    /// every row `pick` read for it.
    fn ask(w: &mut Worker<Noisy>, msgs: &[(Role, &str)]) -> (String, usize, Vec<Vec<u32>>) {
        let (tx, mut rx) = tokio::sync::mpsc::channel(100_000);
        let msgs = msgs.iter().map(|(role, c)| Msg { role: *role, content: c.to_string() }).collect();
        let job = Job {
            request: crate::engine::Request { prompt: Prompt::Chat(msgs), think: false, options: Default::default() },
            events: tx,
            keep_alive: crate::engine::KeepAlive::Forever,
            queued_at: Instant::now(),
            patience: None,
        };
        PICKED.with(|p| p.borrow_mut().clear());
        w.run(&job, Duration::ZERO);
        let (mut text, mut cached) = (String::new(), usize::MAX);
        while let Ok(e) = rx.try_recv() {
            match e {
                Event::Accepted { cached: c, .. } => cached = c,
                Event::Delta { content, .. } => text.push_str(&content),
                Event::Error { message, .. } => panic!("{message}"),
                Event::Done(_) => {}
            }
        }
        (text, cached, PICKED.with(|p| p.borrow().clone()))
    }

    const FIRST: [(Role, &str); 2] = [(Role::System, "You are terse."), (Role::User, "Say something.")];

    #[test]
    fn a_prompt_sent_again_samples_from_the_logits_of_its_first_read() {
        let mut w = noisy_worker();
        let (text, cached, rows) = ask(&mut w, &FIRST);
        assert_eq!(text, "the cat sat");
        assert_eq!(cached, 0);
        let (len, prompt, row) = w.lm.feeds[0].clone();
        assert_eq!(len, 0);
        assert!(prompt.len() > 1, "the prompt in one feed");
        assert_eq!(rows[0], row, "the first answer is sampled from its prompt's logits");
        let n = w.lm.feeds.len();

        let (again, cached, rows2) = ask(&mut w, &FIRST);
        assert_eq!(again, text);
        assert_eq!(cached, prompt.len(), "the whole prompt is held");
        assert_eq!(rows2[0], row, "the logits handed back are those of the first read, bit for bit");
        let fed = &w.lm.feeds[n..];
        assert!(fed.iter().all(|(_, ids, _)| ids.len() == 1), "the prompt was read again: {:?}", fed.first());
        assert_eq!(fed[0].0, prompt.len(), "the answer before was not dropped: the cache is not back at the prompt's mark");
        // and a third time, from the same logits again
        let (third, _, rows3) = ask(&mut w, &FIRST);
        assert_eq!((third, &rows3[0]), (text, &row));
    }

    #[test]
    fn a_segment_without_kept_logits_is_read_again() {
        let mut w = noisy_worker();
        let (text, _, first) = ask(&mut w, &FIRST);
        let i = w.held.iter().position(|h| h.last.is_some()).expect("the prompt's segment keeps its logits");
        w.held[i].last = None;
        let n = w.lm.feeds.len();
        let (again, cached, rows) = ask(&mut w, &FIRST);
        assert_eq!(again, text);
        assert_eq!(cached, 0, "the prompt of one segment is read again from its start");
        let (len, ids, row) = w.lm.feeds[n].clone();
        assert_eq!((len, ids.len()), (0, w.lm.feeds[0].1.len()), "the prompt is read again");
        assert_eq!(rows[0], row, "sampled from the new read");
        assert_ne!(rows[0], first[0], "two reads give two noises: the test sees which one was used");
    }

    #[test]
    fn a_refused_rollback_falls_back_to_the_full_read() {
        let mut w = noisy_worker();
        let (text, _, first) = ask(&mut w, &FIRST);
        w.lm.refuse = true;
        let n = w.lm.feeds.len();
        let (again, cached, rows) = ask(&mut w, &FIRST);
        assert_eq!(again, text);
        assert_eq!(cached, 0);
        let (len, ids, row) = w.lm.feeds[n].clone();
        assert_eq!((len, ids.len()), (0, w.lm.feeds[0].1.len()), "the whole prompt is read from an empty cache");
        assert_eq!(rows[0], row);
        assert_ne!(rows[0], first[0]);
    }

    #[test]
    fn the_logits_handed_back_are_the_last_segments() {
        let mut w = noisy_worker();
        let (t1, _, r1) = ask(&mut w, &FIRST);
        let second = [FIRST[0], FIRST[1], (Role::Assistant, t1.as_str()), (Role::User, "Again.")];
        let n = w.lm.feeds.len();
        let (t2, cached, r2) = ask(&mut w, &second);
        assert!(cached > w.lm.feeds[0].1.len(), "the first turn and its answer are reused: cached {cached}");
        assert_eq!(w.lm.feeds[n].1.len() + cached, w.lm.feeds[n].0 + w.lm.feeds[n].1.len());
        assert_eq!(w.held.iter().filter(|h| h.last.is_some()).count(), 2, "both prompts' segments keep their logits");
        let (t3, cached3, r3) = ask(&mut w, &second);
        assert_eq!(t3, t2);
        assert_eq!(r3[0], r2[0], "the logits of the second prompt's end");
        assert_ne!(r3[0], r1[0]);
        assert!(cached3 > cached);
    }

    /// A scripted model that writes the opening of a tool call, then one
    /// byte of its body forever, and hangs up for the client: it drops the
    /// request's receiver at its first decode step.
    struct Caller {
        script: Vec<u32>,
        filler: u32,
        ctx: usize,
        /// Decode steps (feeds of one id) since the prompt.
        steps: usize,
        rx: Option<tokio::sync::mpsc::Receiver<Event>>,
    }

    impl TurnLm for Caller {
        type Mark = usize;

        fn feed(&mut self, ids: &[u32]) -> anyhow::Result<Tensor> {
            self.ctx += ids.len();
            if ids.len() == 1 {
                self.steps += 1;
                self.rx = None;
            } else {
                self.steps = 0;
            }
            let next = self.script.get(self.steps).copied().unwrap_or(self.filler);
            let mut v = vec![0f32; test_ink::VOCAB];
            v[next as usize] = 10.0;
            Ok(Tensor::from_vec(v, (1, test_ink::VOCAB), &Device::Cpu)?)
        }

        fn held(&self) -> usize {
            self.ctx
        }

        fn mark(&self) -> usize {
            self.ctx
        }

        fn rollback(&mut self, m: &usize) -> anyhow::Result<()> {
            self.ctx = *m;
            Ok(())
        }

        fn reset(&mut self) {
            self.ctx = 0;
        }
    }

    /// While the model writes a call's body nothing streams, because the call
    /// goes out whole at its `<|end_message|>`, so no send can fail. The
    /// engine asks the channel instead of decoding to `num_predict` for
    /// nobody while every other request waits.
    #[test]
    fn a_client_that_leaves_during_a_tool_call_stops_the_engine() {
        let chat = InkChat::new(test_ink::byte_tokenizer()).unwrap();
        let enc = |s: &str| chat.tokenizer().encode(s, false).unwrap().get_ids().to_vec();
        let script = enc(r#"<|message_model|>list_dir<|content_invoke_tool_json|>{"name":"list_dir","args":{"path":""#);
        let filler = enc("a")[0];
        let (tx, rx) = tokio::sync::mpsc::channel(100_000);
        let lm = Caller { script, filler, ctx: 0, steps: 0, rx: Some(rx) };
        let mut w = Worker { lm, chat, context: 4096, backend: "script".into(), config: None, held: Vec::new(), prefix: None };
        let msgs = FIRST.iter().map(|(role, c)| Msg { role: *role, content: c.to_string() }).collect();
        let job = Job {
            request: crate::engine::Request {
                prompt: Prompt::Chat(msgs),
                think: false,
                options: crate::engine::Options { num_predict: Some(400), ..Default::default() },
            },
            events: tx,
            keep_alive: crate::engine::KeepAlive::Forever,
            queued_at: Instant::now(),
            patience: None,
        };
        w.run(&job, Duration::ZERO);
        assert!(w.lm.steps <= 2, "the engine decoded {} steps of a call nobody receives", w.lm.steps);
    }

    /// A client that holds its channel and never reads is given up after its
    /// send timeout, as one that left: the answer stops where the channel
    /// filled and the engine returns. The worker runs on its own thread so
    /// that an engine still waiting fails the test instead of holding it.
    #[test]
    fn a_client_that_stops_reading_is_given_up_after_its_send_timeout() {
        let chat = InkChat::new(test_ink::byte_tokenizer()).unwrap();
        let enc = |s: &str| chat.tokenizer().encode(s, false).unwrap().get_ids().to_vec();
        let (script, filler) = (enc("<|message_model|><|content_text|>"), enc("a")[0]);
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let lm = Caller { script, filler, ctx: 0, steps: 0, rx: None };
        let mut w = Worker { lm, chat, context: 4096, backend: "script".into(), config: None, held: Vec::new(), prefix: None };
        let msgs = FIRST.iter().map(|(role, c)| Msg { role: *role, content: c.to_string() }).collect();
        let job = Job {
            request: crate::engine::Request {
                prompt: Prompt::Chat(msgs),
                think: false,
                options: crate::engine::Options { num_predict: Some(1000), ..Default::default() },
            },
            events: tx,
            keep_alive: crate::engine::KeepAlive::Forever,
            queued_at: Instant::now(),
            patience: Some(Duration::from_millis(50)),
        };
        let (done, ran) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            w.run(&job, Duration::ZERO);
            let _ = done.send(w.lm.steps);
        });
        let steps = ran.recv_timeout(Duration::from_secs(30)).expect("the engine still waits on a client that stopped reading");
        assert!(steps < 10, "the engine decoded {steps} steps for a client that read nothing");
        assert_eq!(rx.len(), 4, "the events that fit before the client stopped reading");
    }

    #[test]
    fn reuse_follows_the_held_keys_until_one_differs() {
        let a = vec![vec![1, 2, 3]];
        let b = vec![vec![9, 9], vec![4, 5]];
        let c = vec![vec![6]];
        let keys: Vec<&[Vec<u32>]> = vec![&a, &b, &c];
        assert_eq!(reuse(&keys, &[1, 2, 3, 4, 5, 6, 7]), vec![3, 2, 1]);
        assert_eq!(reuse(&keys, &[1, 2, 3, 4, 5, 8]), vec![3, 2]);
        assert_eq!(reuse(&keys, &[1, 2, 4]), Vec::<usize>::new());
        assert_eq!(reuse(&keys, &[1, 2, 3]), vec![3]);
        let empty = vec![Vec::new()];
        assert_eq!(reuse(&[&empty], &[1]), Vec::<usize>::new(), "an empty key never matches");
    }

    #[test]
    fn long_prompt_settings_follow_the_stack_not_only_cuda() {
        assert_eq!(long_prompt(Backend::Cuda, true), LongPrompt::BiasOnCard);
        assert_eq!(long_prompt(Backend::Metal, true), LongPrompt::BiasOnHost);
        assert_eq!(long_prompt(Backend::Cuda, false), LongPrompt::Off);
        assert_eq!(long_prompt(Backend::Metal, false), LongPrompt::Off);
        // The CPU load sets the three settings on every stack (`experts_cpu::load_served`), the bias on the host.
        assert_eq!(long_prompt(Backend::Cpu, false), LongPrompt::BiasOnHost);
        assert_eq!(long_prompt(Backend::Cpu, true), LongPrompt::BiasOnHost);
    }

    #[test]
    fn a_prefix_key_names_the_backend_and_the_stack_that_wrote_it() {
        let key = |b: Backend, fused: bool| prefix_key("m".into(), "f".into(), "x".into(), b, fused, long_prompt(b, fused), ServeForm::default());
        let cpu = key(Backend::Cpu, false);
        assert_eq!((cpu.backend.as_str(), cpu.stack.as_str(), cpu.bias.as_str()), ("cpu", "cpu", "host"));
        assert_eq!(cpu.prompt_piece, llvq_llm::inkling::experts_cpu::PROMPT_PIECE);
        assert_eq!(cpu.score_rows, llvq_llm::inkling::experts_cpu::SCORE_ROWS);
        assert_eq!(cpu.kv_slack, llvq_llm::inkling::experts_cpu::KV_SLACK);
        let metal = key(Backend::Metal, true);
        assert_eq!((metal.backend.as_str(), metal.stack.as_str(), metal.bias.as_str()), ("metal", "fused", "host"));
        let cuda = key(Backend::Cuda, true);
        assert_eq!((cuda.backend.as_str(), cuda.bias.as_str()), ("cuda", "card"));
        // Same files and build, another backend: another key, and the backend is named among the differences.
        assert_ne!(cpu.id(), metal.id());
        assert!(cpu.differing(&metal).iter().any(|d| d.starts_with("backend ")), "{:?}", cpu.differing(&metal));
        let mut stack_only = metal.clone();
        stack_only.stack = cpu.stack.clone();
        assert!(cpu.differing(&stack_only).iter().any(|d| d.starts_with("backend ")), "the backend alone tells a CPU file");
        assert!(prefix_on_by_default(Backend::Metal));
        assert!(prefix_on_by_default(Backend::Cpu));
        assert!(!prefix_on_by_default(Backend::Cuda));
    }

    #[test]
    fn a_prefix_key_names_the_attention_window_that_wrote_it() {
        let key = |w: AttnWindow| prefix_key("m".into(), "f".into(), "x".into(), Backend::Metal, true, LongPrompt::BiasOnHost, ServeForm { window: w, ..ServeForm::default() });
        let (full, narrow) = (key(AttnWindow::Full), key(AttnWindow::Narrow));
        assert_eq!((full.attn_window.as_str(), narrow.attn_window.as_str()), ("full", "narrow"));
        // A file of one arm is never found, nor verified, under the other.
        assert_ne!(full, narrow);
        assert_ne!(full.id(), narrow.id());
        let d = full.differing(&narrow);
        assert!(d.len() == 1 && d[0].starts_with("attn_window "), "{d:?}");
        // The default arm's key writes no field: the bytes of the key before the switch.
        assert!(!serde_json::to_string(&full).unwrap().contains("attn_window"));
        assert_eq!(AttnWindow::default(), AttnWindow::Full);
        assert_eq!(attn_window(), AttnWindow::Full, "no test sets the arm: unset reads full");
    }

    #[test]
    fn a_prefix_key_names_the_attention_form_that_wrote_it() {
        let key = |attn_q8: bool, p1: u32| {
            let form = ServeForm { attn_q8, p1, ..ServeForm::default() };
            prefix_key("m".into(), "f".into(), "x".into(), Backend::Cuda, true, LongPrompt::BiasOnCard, form)
        };
        let (bf16, int8) = (key(false, 0), key(true, 0));
        assert_eq!((bf16.attn_weights.as_str(), int8.attn_weights.as_str()), ("bf16", "int8g64"));
        // A state computed under one attention form is never found, nor verified, under the other.
        assert_ne!(bf16, int8);
        assert_ne!(bf16.id(), int8.id());
        let d = bf16.differing(&int8);
        assert!(d.len() == 1 && d[0].starts_with("attn_weights "), "{d:?}");
        // The phase 1 levers too, though each is meant to keep every bit.
        let five = key(false, llvq_llm::inkling::p1::FIVE);
        assert_eq!(five.phase1, "five");
        let d = bf16.differing(&five);
        assert!(d.len() == 1 && d[0].starts_with("phase1 "), "{d:?}");
        assert_ne!(key(true, llvq_llm::inkling::p1::FIVE).id(), int8.id());
        // BF16 and no lever write no field: the bytes of the key before the options.
        let j = serde_json::to_string(&bf16).unwrap();
        assert!(!j.contains("attn_weights") && !j.contains("phase1"), "{j}");
    }

    #[test]
    fn the_attention_form_and_phase1_parse_or_are_refused_by_name() {
        assert_eq!(parse_attn_q8("on"), Ok(true));
        assert_eq!(parse_attn_q8("off"), Ok(false));
        for bad in ["", "On", "int8", "bf16", "both"] {
            let e = parse_attn_q8(bad).unwrap_err();
            assert!(e.contains("--attn-q8"), "{bad}: {e}");
        }
        assert_eq!(parse_p1("none"), Ok(0));
        assert_eq!(parse_p1("five"), Ok(llvq_llm::inkling::p1::FIVE));
        // The server serves the measured set only: single levers and the bench's aliases are refused.
        for bad in ["", "base", "gate1", "gate1+top8", "all", "Five"] {
            let e = parse_p1(bad).unwrap_err();
            assert!(e.contains("--p1"), "{bad}: {e}");
        }
        assert_eq!(attn_q8_asked(), None, "no test sets the option: unset reads not asked");
        assert_eq!(p1(), 0);
    }

    /// The three options of the speculative loop parse by name or are refused by name; unset, the load runs the
    /// served form; the load's line names every choice, the rule with all eight of its knobs.
    #[test]
    fn the_speculative_options_parse_and_name_the_form() {
        use llvq_llm::inkling::{ServedSpec, SpecRows, SpecRule};
        assert_eq!(parse_spec_rows("wide"), Ok(SpecRows::Wide));
        assert_eq!(parse_spec_rows("shared"), Ok(SpecRows::Shared));
        assert_eq!(parse_device_pick("on"), Ok(true));
        assert_eq!(parse_device_pick("off"), Ok(false));
        assert_eq!(parse_spec_rule("tuned"), Ok(SpecRule::Tuned));
        assert_eq!(parse_spec_rule("steady"), Ok(SpecRule::Steady));
        for bad in ["", "slot", "union", "both", "Wide", "on"] {
            assert!(parse_spec_rows(bad).unwrap_err().contains("--spec-rows"), "{bad}");
        }
        for bad in ["", "On", "device", "host"] {
            assert!(parse_device_pick(bad).unwrap_err().contains("--device-pick"), "{bad}");
        }
        for bad in ["", "TUNED", "auto", "5,0.8,0,0,8,0"] {
            assert!(parse_spec_rule(bad).unwrap_err().contains("--spec-rule"), "{bad}");
        }
        assert_eq!(served_spec(), ServedSpec::SERVED, "no test sets the options: unset reads the served form");
        let old = ServedSpec { rows: SpecRows::Shared, device_pick: false, rule: SpecRule::Tuned };
        assert_eq!(
            spec_line(&old, "copy-gate+head"),
            "auto rule TUNED (5,0.8,0,0,8,0,0,0), sources copy-gate+head, rows kernels shared, greedy picks on the host"
        );
        let new = ServedSpec { rows: SpecRows::Wide, device_pick: true, rule: SpecRule::Steady };
        assert_eq!(
            spec_line(&new, "copy-gate+head"),
            "auto rule STEADY (5,0.8,0,0,8,0,0,1), sources copy-gate+head, rows kernels wide, greedy picks on the card (sampled answers on the host)"
        );
    }

    /// An option of the speculative loop on a load that decodes one token a step is refused by name, with the
    /// load's reason, and nothing asked passes (audit 2026-12-13 B1). Its mutant: the function that always passes.
    #[test]
    fn a_spec_option_on_a_plain_load_is_refused_by_name() {
        assert_eq!(spec_options_without_loop(&[], "no drafter"), Ok(()));
        let e = spec_options_without_loop(&["--spec-rows", "--device-pick"], "the local file names no drafter").unwrap_err();
        assert!(e.contains("--spec-rows, --device-pick") && e.contains("the local file names no drafter"), "{e}");
        assert!(spec_options_without_loop(&["--speculative-sampling on"], "candle").is_err());
    }

    #[test]
    fn int8_attention_is_read_where_its_kernels_are_and_refused_elsewhere() {
        // Asked on: CUDA under the fused stack only, refused by name everywhere else, never read as BF16 in silence.
        assert_eq!(attn_q8_for(Some(true), Backend::Cuda, true), Ok(true));
        for (b, fused, names) in [
            (Backend::Cuda, false, "cuda, stack candle"),
            (Backend::Metal, true, "metal, stack fused"),
            (Backend::Metal, false, "metal, stack candle"),
            (Backend::Cpu, false, "cpu, stack cpu"),
        ] {
            let e = attn_q8_for(Some(true), b, fused).unwrap_err();
            assert!(e.contains("--attn-q8 on") && e.contains(names), "{b:?} {fused}: {e}");
        }
        // Asked off: BF16 everywhere. Not asked: the served default where the kernels are, BF16 elsewhere.
        for (b, fused) in [(Backend::Cuda, true), (Backend::Cuda, false), (Backend::Metal, true), (Backend::Cpu, false)] {
            assert_eq!(attn_q8_for(Some(false), b, fused), Ok(false), "{b:?} {fused}");
            let kernels = b == Backend::Cuda && fused;
            assert_eq!(attn_q8_for(None, b, fused), Ok(kernels && ATTN_Q8_SERVED_ON_CUDA), "{b:?} {fused}");
        }
        // The phase 1 levers: CUDA under the fused stack only; `none` loads everywhere.
        let five = llvq_llm::inkling::p1::FIVE;
        assert_eq!(p1_for(five, Backend::Cuda, true), Ok(five));
        for (b, fused) in [(Backend::Cuda, false), (Backend::Metal, true), (Backend::Cpu, false)] {
            let e = p1_for(five, b, fused).unwrap_err();
            assert!(e.contains("--p1 five") && e.contains(b.label()), "{b:?} {fused}: {e}");
            assert_eq!(p1_for(0, b, fused), Ok(0));
        }
    }

    /// The served form on CUDA under the fused stack is the int8 attention (the operator's go of 2026-12-13);
    /// `--attn-q8 off` reads BF16 back, and a load without the int8 kernels keeps BF16.
    #[test]
    fn cuda_serves_the_int8_attention_by_default() {
        assert_eq!(attn_q8_for(None, Backend::Cuda, true), Ok(true));
        assert_eq!(attn_q8_for(Some(false), Backend::Cuda, true), Ok(false));
        assert_eq!(attn_q8_for(None, Backend::Cuda, false), Ok(false));
        assert_eq!(attn_q8_for(None, Backend::Metal, true), Ok(false));
        assert_eq!(attn_q8_for(None, Backend::Cpu, false), Ok(false));
    }

    /// Greedy answers on CUDA under the fused stack decode speculatively by default when the local file names the
    /// drafter (the operator's go of 2026-12-13); without it the plain loop, said once in the log, by name;
    /// `--speculative off` the plain loop, silently, as asked.
    #[test]
    fn cuda_decodes_speculatively_by_default_when_the_drafter_is_named() {
        assert_eq!(speculative_for(None, Backend::Cuda, true, true), Ok((true, None)));
        let (on, line) = speculative_for(None, Backend::Cuda, true, false).unwrap();
        assert!(!on);
        let line = line.expect("the plain loop on CUDA by default is named in the log");
        assert!(line.contains("speculative: off") && line.contains("\"mtp\""), "{line}");
        let (on, line) = speculative_for(None, Backend::Cuda, false, true).unwrap();
        assert!(!on && line.is_some_and(|l| l.contains("candle")));
        assert_eq!(speculative_for(Some(false), Backend::Cuda, true, true), Ok((false, None)));
    }

    #[test]
    fn the_speculative_loop_resolves_by_load_and_refuses_on_without_a_drafter() {
        // Forced off: the plain loop, with or without a drafter, and no line.
        for drafter in [true, false] {
            assert_eq!(speculative_for(Some(false), Backend::Cuda, true, drafter), Ok((false, None)));
        }
        // Forced on: served where it can be, refused by name otherwise.
        assert_eq!(speculative_for(Some(true), Backend::Cuda, true, true), Ok((true, None)));
        for (b, fused, drafter, names) in [
            (Backend::Cuda, true, false, "\"mtp\""),
            (Backend::Cuda, false, true, "candle"),
            (Backend::Metal, true, true, "metal"),
            (Backend::Cpu, false, true, "cpu"),
        ] {
            let e = speculative_for(Some(true), b, fused, drafter).unwrap_err();
            assert!(e.contains("--speculative on") && e.contains(names), "{b:?} {fused} {drafter}: {e}");
        }
        // Not asked, a drafter on CUDA fused: the served default.
        assert_eq!(speculative_for(None, Backend::Cuda, true, true), Ok((SPECULATIVE_SERVED_ON_CUDA, None)));
        // Not asked, no drafter on CUDA: the plain loop, and the log says why when the default is on.
        let (on, line) = speculative_for(None, Backend::Cuda, true, false).unwrap();
        assert!(!on);
        assert_eq!(line.is_some(), SPECULATIVE_SERVED_ON_CUDA, "{line:?}");
        if let Some(l) = line {
            assert!(l.contains("speculative: off") && l.contains("\"mtp\""), "{l}");
        }
        // Not asked off CUDA: the plain loop, as before the option, no line.
        assert_eq!(speculative_for(None, Backend::Metal, true, true), Ok((false, None)));
        assert_eq!(speculative_for(None, Backend::Cpu, false, true), Ok((false, None)));
        assert_eq!(speculative_asked(), None, "no test sets the option: unset reads not asked");
    }

    #[test]
    fn the_attention_window_parses_or_is_refused_by_name() {
        assert_eq!(parse_attn_window("full"), Ok(AttnWindow::Full));
        assert_eq!(parse_attn_window("narrow"), Ok(AttnWindow::Narrow));
        for bad in ["", "Narrow", "window", "on"] {
            let e = parse_attn_window(bad).unwrap_err();
            assert!(e.contains("--attn-window"), "{bad}: {e}");
        }
    }

    #[test]
    fn narrow_turns_the_window_on_on_metal_fused_and_is_refused_elsewhere() {
        // The one load the arm was read on turns it on.
        assert!(window_scores_for(AttnWindow::Narrow, Backend::Metal, true).unwrap());
        // `full` turns nothing on, anywhere.
        for (b, fused) in [(Backend::Metal, true), (Backend::Metal, false), (Backend::Cuda, true), (Backend::Cuda, false), (Backend::Cpu, false)] {
            assert!(!window_scores_for(AttnWindow::Full, b, fused).unwrap(), "{b:?} {fused}");
        }
        // Every other load refuses `narrow`, naming the switch, the backend and the stack.
        for (b, fused, names) in [
            (Backend::Metal, false, "metal, stack candle"),
            (Backend::Cuda, true, "cuda, stack fused"),
            (Backend::Cuda, false, "cuda, stack candle"),
            (Backend::Cpu, false, "cpu, stack cpu"),
        ] {
            let e = format!("{:#}", window_scores_for(AttnWindow::Narrow, b, fused).unwrap_err());
            assert!(e.contains("--attn-window narrow") && e.contains(names), "{b:?} {fused}: {e}");
        }
    }

    #[test]
    fn narrow_is_refused_on_a_model_of_another_family() {
        let name = ModelName::parse("qwen3:4b").unwrap();
        assert!(window_off_inkling(AttnWindow::Full, &name, "qwen3").is_ok());
        let e = format!("{:#}", window_off_inkling(AttnWindow::Narrow, &name, "qwen3").unwrap_err());
        assert!(e.contains("--attn-window narrow") && e.contains("qwen3:4b"), "{e}");
    }

    #[test]
    fn pieces_cut_at_every_assistant_turn() {
        let spans = [4..7, 9..12];
        assert_eq!(pieces(&spans, 0, 15), vec![0..4, 4..7, 7..9, 9..12, 12..15]);
        assert_eq!(pieces(&spans, 7, 15), vec![7..9, 9..12, 12..15]);
        assert_eq!(pieces(&spans, 5, 12), vec![5..7, 7..9, 9..12]);
        assert_eq!(pieces(&[], 3, 8), vec![3..8]);
    }

    #[test]
    fn the_effort_is_the_clients_or_none() {
        assert_eq!(effort(None, false), Json::str("none"));
        assert_eq!(effort(None, true), Json::Null);
        assert_eq!(effort(Some("high"), false), Json::str("high"));
        assert_eq!(effort(Some("0.5"), false), Json::Float(0.5));
        assert_eq!(effort(Some("0"), false), Json::Int("0".into()));
    }

    /// A local file over real files: a config, a checkpoint, a tokenizer, and
    /// two directories with one file each.
    fn local_set(dir: &Path) -> LocalModel {
        for d in ["textonly", "layers/L00", "native", "tables"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        // One modification time for every file of every set: two sets then differ by their paths alone.
        let stamp = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        for f in ["textonly/config.json", "textonly/model.safetensors", "layers/L00/codes.bin", "native/tokenizer.json", "tables/embed.q4"] {
            std::fs::write(dir.join(f), f.as_bytes()).unwrap();
            std::fs::File::options().write(true).open(dir.join(f)).unwrap().set_modified(stamp).unwrap();
        }
        let p = dir.join("inkling.json");
        std::fs::write(
            &p,
            r#"{"name": "inkling2-mini:local", "family": "inkling2", "config": "textonly/config.json",
                "checkpoint": "textonly/model.safetensors", "layers": "layers", "tokenizer": "native/tokenizer.json",
                "tables": "tables"}"#,
        )
        .unwrap();
        LocalModel::read(&p).unwrap()
    }

    #[test]
    fn the_files_id_follows_every_part_and_not_the_local_file_alone() {
        let root = std::env::temp_dir().join(format!("llvq-files-id-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (a, b) = (root.join("a"), root.join("b"));
        let la = local_set(&a);
        let id = files_id(&la).unwrap();
        assert_eq!(files_id(&la).unwrap(), id, "the same files give another id");
        // the same local file, byte for byte, over another copy of the files: another id
        let lb = local_set(&b);
        assert_eq!(std::fs::read(a.join("inkling.json")).unwrap(), std::fs::read(b.join("inkling.json")).unwrap());
        assert_ne!(files_id(&lb).unwrap(), id, "two sets with one local file share an id");
        // a file of each part written again, its path kept: another id each time
        let mut seen = vec![id];
        for f in ["textonly/config.json", "textonly/model.safetensors", "layers/L00/codes.bin", "native/tokenizer.json", "tables/embed.q4"] {
            std::fs::write(a.join(f), format!("{f} sealed again")).unwrap();
            let now = files_id(&la).unwrap();
            assert!(!seen.contains(&now), "{f} written again and the id did not move");
            seen.push(now);
        }
        // the same bytes at a later time: another id (the content is not read)
        let f = a.join("layers/L00/codes.bin");
        let later = SystemTime::now() + Duration::from_secs(5);
        std::fs::File::options().write(true).open(&f).unwrap().set_modified(later).unwrap();
        assert!(!seen.contains(&files_id(&la).unwrap()), "a later modification time and the id did not move");
        // a set that codes its attention: the records are a part like the others
        std::fs::create_dir_all(a.join("attention")).unwrap();
        std::fs::write(a.join("attention/wq.llvqrec"), b"codes").unwrap();
        let text = std::fs::read_to_string(a.join("inkling.json")).unwrap().replace(r#""tables": "tables""#, r#""tables": "tables", "attention": "attention""#);
        std::fs::write(a.join("inkling.json"), text).unwrap();
        let coded = LocalModel::read(&a.join("inkling.json")).unwrap();
        assert_eq!(coded.attention, Some(a.join("attention")));
        assert!(coded.paths().contains(&("attention", a.join("attention").as_path())));
        let with = files_id(&coded).unwrap();
        assert_ne!(with, files_id(&la).unwrap(), "the attention records are not in the id");
        std::fs::write(a.join("attention/wq.llvqrec"), b"other codes").unwrap();
        assert_ne!(files_id(&coded).unwrap(), with, "a record written again and the id did not move");
        // a set without records writes no such key: its local file is the one every release wrote
        assert!(!serde_json::to_string(&la).unwrap().contains("attention"));
        assert!(serde_json::to_string(&coded).unwrap().contains(r#""attention""#));
        // a part that is gone is an error that names it
        std::fs::remove_dir_all(a.join("attention")).unwrap();
        assert!(format!("{:#}", files_id(&coded).unwrap_err()).contains("attention"));
        std::fs::remove_dir_all(a.join("tables")).unwrap();
        assert!(format!("{:#}", files_id(&la).unwrap_err()).contains("tables"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_local_file_reads_relative_paths_from_its_directory() {
        let dir = std::env::temp_dir().join(format!("llvq-local-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("inkling.json");
        std::fs::write(
            &p,
            r#"{"name": "inkling2-mini:local", "family": "inkling2", "config": "textonly/config.json",
                "checkpoint": "textonly/model.safetensors", "layers": "layers", "tokenizer": "native/tokenizer.json",
                "tables": "tables"}"#,
        )
        .unwrap();
        let m = LocalModel::read(&p).unwrap();
        assert_eq!(m.config, dir.join("textonly/config.json"));
        assert_eq!(m.tables, Some(dir.join("tables")));
        assert_eq!(m.fused(), Ok(true));
        std::fs::write(&p, r#"{"name": "x:y", "family": "qwen3", "config": "c", "checkpoint": "k", "layers": "l", "tokenizer": "t"}"#)
            .unwrap();
        assert!(format!("{:#}", LocalModel::read(&p).unwrap_err()).contains("inkling2"));
        std::fs::write(&p, r#"{"name": "x:y", "family": "inkling2", "config": "c", "checkpoint": "k", "layers": "l", "tokenizer": "t"}"#)
            .unwrap();
        assert!(format!("{:#}", LocalModel::read(&p).unwrap_err()).contains("tables"));
        // nothing on disk: registering refuses by name
        std::fs::write(&p, r#"{"name": "x:y", "family": "inkling2", "stack": "candle", "config": "c", "checkpoint": "k", "layers": "l", "tokenizer": "t"}"#)
            .unwrap();
        let store = Store::at(dir.join("home"));
        assert!(format!("{:#}", register(&store, &p).unwrap_err()).contains("config"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The drafter a local file chooses: the head by default (its `mtp` files), DFlash2 when `drafter` names it (its
    /// `dflash2` files, which it then requires); any other drafter, or one file of a pair alone, refused by name. The
    /// files of both are checked at registration, and stay out of the prefix cache's key. A file without these keys
    /// writes none of them.
    #[test]
    fn a_local_file_chooses_its_drafter() {
        let dir = std::env::temp_dir().join(format!("llvq-local-drafter-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("tables")).unwrap();
        for f in ["config.json", "model.safetensors", "tokenizer.json", "mtp.safetensors", "mtp.json", "df.safetensors"] {
            std::fs::write(dir.join(f), f).unwrap();
        }
        let p = dir.join("inkling.json");
        let base = r#""name": "inkling2:mini", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
                      "tokenizer": "tokenizer.json", "tables": "tables""#;
        let head = r#", "mtp": "mtp.safetensors", "mtp_config": "mtp.json""#;
        let df = r#", "dflash2": "df.safetensors", "dflash2_config": "df.json""#;
        let read = |extra: &str| {
            std::fs::write(&p, format!("{{{base}{extra}}}")).unwrap();
            LocalModel::read(&p)
        };
        let m = read(head).unwrap();
        assert_eq!(m.drafter_files(), Some(DrafterFiles::Head(dir.join("mtp.safetensors"), dir.join("mtp.json"))));
        let text = serde_json::to_string(&m).unwrap();
        assert!(!text.contains("dflash2") && !text.contains(r#""drafter""#), "{text}");
        let m = read(&format!("{head}{df}")).unwrap();
        assert!(matches!(m.drafter_files(), Some(DrafterFiles::Head(..))), "the head unless DFlash2 is named");
        let m = read(&format!(r#"{head}{df}, "drafter": "dflash2""#)).unwrap();
        assert_eq!(m.drafter_files(), Some(DrafterFiles::DFlash2(dir.join("df.safetensors"), dir.join("df.json"))));
        assert_eq!(m.paths(), read(head).unwrap().paths(), "the drafters stay out of the prefix cache's key");
        // registering checks DFlash2's files by name: df.json is not on disk
        read(&format!(r#"{head}{df}, "drafter": "dflash2""#)).unwrap();
        let store = Store::at(dir.join("home"));
        assert!(format!("{:#}", register(&store, &p).unwrap_err()).contains("dflash2_config"));
        std::fs::write(dir.join("df.json"), "{}").unwrap();
        assert!(register(&store, &p).is_ok());
        for (extra, word) in [
            (r#", "drafter": "dflash2""#.to_string(), "\"dflash2\""),
            (format!(r#"{head}, "drafter": "dflash2""#), "\"dflash2\""),
            (r#", "dflash2": "df.safetensors""#.to_string(), "dflash2_config"),
            (format!(r#"{df}, "drafter": "dflash3""#), "dflash3"),
        ] {
            let e = format!("{:#}", read(&extra).unwrap_err());
            assert!(e.contains(word), "{extra}: {e}");
        }
        // DFlash2 alone, named: the speculative loop has its drafter
        assert!(read(&format!(r#"{df}, "drafter": "dflash2""#)).unwrap().drafter_files().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The local file of a larger size: `native` and `int4` read from its
    /// directory, parts of the load and of the files id; no `layers` when no
    /// layer is lattice; the fused stack named without tables takes the
    /// checkpoint's BF16 tables, and left unnamed is still refused. A local
    /// file without these keys writes none of them.
    #[test]
    fn a_larger_size_names_its_native_and_int4_layers() {
        let dir = std::env::temp_dir().join(format!("llvq-local-range-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for d in ["native", "int4/L20/codes"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        for f in ["config.json", "model.safetensors", "tokenizer.json", "native/L19.safetensors", "int4/L20/VERIFIED"] {
            std::fs::write(dir.join(f), f).unwrap();
        }
        let p = dir.join("inkling.json");
        let xxl = r#"{"name": "inkling2:mini-xxl", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
                      "tokenizer": "tokenizer.json", "native": "native", "int4": "int4", "stack": "fused"}"#;
        std::fs::write(&p, xxl).unwrap();
        let m = LocalModel::read(&p).unwrap();
        assert_eq!((m.layers.as_ref(), m.native.as_ref(), m.int4.as_ref()), (None, Some(&dir.join("native")), Some(&dir.join("int4"))));
        assert_eq!((m.tables.as_ref(), m.fused()), (None, Ok(true)));
        let names: Vec<&str> = m.paths().iter().map(|(w, _)| *w).collect();
        assert_eq!(names, ["config", "checkpoint", "tokenizer", "native", "int4"]);
        let id = files_id(&m).unwrap();
        std::fs::write(dir.join("native/L19.safetensors"), "written again").unwrap();
        assert_ne!(files_id(&m).unwrap(), id, "a native layer file written again and the id did not move");
        let id = files_id(&m).unwrap();
        std::fs::write(dir.join("int4/L20/VERIFIED"), "written again").unwrap();
        assert_ne!(files_id(&m).unwrap(), id, "an int4 layer file written again and the id did not move");
        let text = serde_json::to_string(&m).unwrap();
        assert!(text.contains(r#""native""#) && text.contains(r#""int4""#) && !text.contains(r#""layers""#), "{text}");
        // registering refuses a part that is not there, by name
        std::fs::remove_dir_all(dir.join("int4")).unwrap();
        let store = Store::at(dir.join("home"));
        assert!(format!("{:#}", register(&store, &p).unwrap_err()).contains("int4"));
        // the default stack without tables is still refused
        std::fs::write(&p, xxl.replace(r#", "stack": "fused""#, "")).unwrap();
        assert!(format!("{:#}", LocalModel::read(&p).unwrap_err()).contains("tables"));
        // a local file of LLVQ_S writes none of the new keys
        let s = local_set(&dir.join("s"));
        let text = serde_json::to_string(&s).unwrap();
        assert!(!text.contains(r#""native""#) && !text.contains(r#""int4""#) && text.contains(r#""layers""#), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `Out` as it shipped: every text delta rescans the whole text.
    struct OldOut<'a> {
        stops: &'a [String],
        text: String,
        sent: usize,
    }

    impl OldOut<'_> {
        fn deltas(&mut self, deltas: Vec<Delta>, send: &dyn Fn(Event) -> bool) -> Option<bool> {
            for d in deltas {
                let (content, thinking) = match d {
                    Delta::Thinking(t) => (String::new(), t),
                    Delta::Text(t) => {
                        self.text.push_str(&t);
                        let (upto, stop) = match chat::reference::scan(&self.text, self.stops) {
                            Scan::Safe(n) => (n, false),
                            Scan::Stop(n) => (n, true),
                        };
                        let c = self.text.get(self.sent..upto.max(self.sent)).unwrap_or("").to_string();
                        self.sent = upto.max(self.sent);
                        if !c.is_empty() && !send(Event::Delta { content: c, thinking: String::new() }) {
                            return None;
                        }
                        if stop {
                            return Some(true);
                        }
                        continue;
                    }
                    Delta::ToolCall(c) => {
                        if !self.flush(send) {
                            return None;
                        }
                        self.text.clear();
                        self.sent = 0;
                        (inkling2::call_text(&c.name, &c.arguments), String::new())
                    }
                    Delta::End => continue,
                };
                if !send(Event::Delta { content, thinking }) {
                    return None;
                }
            }
            Some(false)
        }

        fn flush(&mut self, send: &dyn Fn(Event) -> bool) -> bool {
            let c = self.text[self.sent..].to_string();
            self.sent = self.text.len();
            c.is_empty() || send(Event::Delta { content: c, thinking: String::new() })
        }
    }

    /// Every event of an Inkling answer, `Out` as it runs now against `Out` as
    /// it shipped (PERF-RT-01): text deltas that split stop strings and
    /// characters' worth of text anywhere, reasoning, tool calls that reset
    /// the text, a client that leaves, and the flush at the end.
    #[test]
    fn out_sends_what_it_sent_before_perf_rt_01() {
        use chat::reference::{self, Rng};
        let mut stopped = 0;
        for seed in 0..2000u64 {
            let mut rng = Rng(seed ^ 0x1A2B_3C4D);
            let stops = reference::stops(&mut rng);
            // The client leaves at this send, or never.
            let leave = match rng.below(4) {
                0 => rng.below(40),
                _ => usize::MAX,
            };
            let mut batches = Vec::new();
            for _ in 0..1 + rng.below(30) {
                let mut b = Vec::new();
                for _ in 0..1 + rng.below(3) {
                    b.push(match rng.below(20) {
                        0 => Delta::Thinking("th\u{e9}".into()),
                        1 => Delta::ToolCall(llvq_llm::inkchat::ToolCall { name: "f".into(), arguments: Json::Object(Vec::new()) }),
                        2 => Delta::End,
                        _ => {
                            let bytes: Vec<u8> = reference::ids(&mut rng, 4).into_iter().map(|b| b as u8).collect();
                            Delta::Text(String::from_utf8_lossy(&bytes).into_owned())
                        }
                    });
                }
                batches.push(b);
            }
            let run = |new: bool| {
                let events = RefCell::new(Vec::new());
                let send = |e: Event| {
                    let mut ev = events.borrow_mut();
                    ev.push(e);
                    ev.len() <= leave
                };
                let mut results = Vec::new();
                let mut out = Out { stops: &stops, text: String::new(), sent: 0, clean: 0 };
                let mut old = OldOut { stops: &stops, text: String::new(), sent: 0 };
                let mut ended = false;
                for b in batches.clone() {
                    let r = match new {
                        true => out.deltas(b, &send),
                        false => old.deltas(b, &send),
                    };
                    results.push(r);
                    if r != Some(false) {
                        ended = true;
                        break;
                    }
                }
                let flushed = match (ended, new) {
                    (true, _) => None,
                    (false, true) => Some(out.flush(&send)),
                    (false, false) => Some(old.flush(&send)),
                };
                (results, flushed, events.into_inner())
            };
            let (want, got) = (run(false), run(true));
            assert_eq!(got, want, "seed {seed}, stops {stops:?}");
            stopped += usize::from(want.0.last() == Some(&Some(true)));
        }
        assert!(stopped > 200, "only {stopped} answers met a stop string");
    }

    // -----------------------------------------------------------------------
    // The speculative path (`llvq serve --speculative on`) against the plain one.
    // -----------------------------------------------------------------------

    use llvq_llm::decode::{self as engine_decode, AutoK, Committed, DraftSource, Exactness, Policy, Sources, Target};
    use std::rc::Rc;

    /// A model's pick after a history.
    type NextFn = Rc<dyn Fn(&[u32]) -> u32>;

    /// The model that writes `answer` after any prompt: the pick after a history is the token of `answer` after the
    /// longest stretch of its start the history ends with, its first token when none. One-hot logits.
    fn scripted(answer: Vec<u32>) -> NextFn {
        Rc::new(move |h: &[u32]| {
            let i = (1..answer.len()).rev().find(|&i| h.ends_with(&answer[..i])).unwrap_or(0);
            answer[i]
        })
    }

    /// Seconds of a plain step and of a rows pass of T rows (the L40S's base ratios, rounded): a clock that moves
    /// by fixed costs, so every decision of the auto rule is reproducible.
    const STEP_S: f64 = 1.0;
    const ROWS_S: [f64; 9] = [0.0, 1.33, 1.55, 1.75, 1.79, 1.95, 2.1, 2.25, 2.4];

    /// What the speculative path did over a worker's life.
    #[derive(Default, Debug)]
    struct SpecCount {
        /// One-row steps, by `feed` of one id or by the engine.
        steps: usize,
        /// Rows passes, and the drafts they kept.
        passes: usize,
        accepted: usize,
        /// Calls of `decode_greedy` and `decode_sampled`.
        calls: usize,
        /// Chains the drafter of [`HostInk`] started.
        chains: usize,
    }

    /// [`scripted`] as a [`TurnLm`]: the cache is the history. With `spec`, greedy answers go through the decode
    /// engine on [`HostTarget`] with the served sources, as the CUDA model's do: with [`HostHead`], or with the
    /// drafter in `drafter` behind [`HostInk`], marked, rolled back and cut by the functions [`InklingLm`] calls.
    struct Scripted {
        next: NextFn,
        ctx: Vec<u32>,
        spec: bool,
        n: SpecCount,
        /// Dropped at the first decoding call: the client leaves.
        rx: Option<tokio::sync::mpsc::Receiver<Event>>,
        drafter: DraftSlot,
        tables: Option<Rc<InkTables>>,
        /// `--speculative-sampling`: whether a sampled answer goes through the engine when `spec` is on.
        sampling: bool,
    }

    impl Scripted {
        /// The logits of the scripted model after `h`: 10 on its next token, 0 elsewhere. Under the server's default
        /// nucleus (0.9) at a temperature of 1 or less, the next token's weight is above 0.9 of the row, so a sampled
        /// answer is the script's; above, every token can come out.
        fn logits(next: &NextFn, h: &[u32]) -> Vec<f32> {
            let mut v = vec![0f32; test_ink::VOCAB];
            v[next(h) as usize] = 10.0;
            v
        }
    }

    impl TurnLm for Scripted {
        type Mark = (usize, Option<llvq_llm::inkling::draft::DrafterMark>);

        fn feed(&mut self, ids: &[u32]) -> anyhow::Result<Tensor> {
            // As `feed_tapped` does on CUDA: the drafter reads the taps of every position the cache takes.
            if let (Some(d), Some(t)) = (self.drafter.as_mut(), self.tables.as_ref()) {
                d.append(&t.taps(ids)?)?;
            }
            self.ctx.extend_from_slice(ids);
            if ids.len() == 1 {
                self.n.steps += 1;
                self.rx = None;
            }
            let v = Scripted::logits(&self.next, &self.ctx);
            Ok(Tensor::from_vec(v, (1, test_ink::VOCAB), &Device::Cpu)?)
        }

        fn held(&self) -> usize {
            self.ctx.len()
        }

        fn mark(&self) -> Self::Mark {
            (self.ctx.len(), drafter_mark(&self.drafter))
        }

        fn rollback(&mut self, m: &Self::Mark) -> anyhow::Result<()> {
            anyhow::ensure!(m.0 <= self.ctx.len(), "a mark past the cache");
            self.ctx.truncate(m.0);
            drafter_rollback(&mut self.drafter, &m.1);
            Ok(())
        }

        fn reset(&mut self) {
            self.ctx.clear();
            cut_drafter(&mut self.drafter);
        }

        fn speculative(&self) -> bool {
            self.spec
        }

        fn decode_greedy(
            &mut self,
            first: u32,
            text: &[u32],
            max_new: usize,
            stop: &[u32],
            sink: &mut dyn FnMut(&[u32]) -> bool,
        ) -> anyhow::Result<bool> {
            self.n.calls += 1;
            self.rx = None;
            let tables = self.tables.clone();
            let mut t = HostTarget { next: self.next.clone(), ctx: &mut self.ctx, stop: stop.to_vec(), clock: 0.0, n: &mut self.n, tables: tables.clone() };
            let policy = Policy::Auto(AutoK::TUNED, Sources::parse("copy-gate+head").unwrap());
            if let (Some(d), Some(tables)) = (self.drafter.as_mut(), tables) {
                let mut src = HostInk { d: d.as_mut(), tables, chains: 0 };
                let g = engine_decode::decode_stream(&mut t, &mut src, first, text, max_new, policy, sink)?;
                t.n.chains += src.chains;
                return Ok(g.stopped);
            }
            let mut head = HostHead { next: t.next.clone(), chain: vec![] };
            Ok(engine_decode::decode_stream(&mut t, &mut head, first, text, max_new, policy, sink)?.stopped)
        }

        fn speculative_sampling(&self) -> bool {
            self.spec && self.sampling
        }

        fn decode_sampled(
            &mut self,
            first: u32,
            text: &[u32],
            max_new: usize,
            stop: &[u32],
            sampler: &mut Sampler,
            sink: &mut dyn FnMut(&[u32]) -> bool,
        ) -> anyhow::Result<bool> {
            self.n.calls += 1;
            self.rx = None;
            let tables = self.tables.clone();
            let mut t = HostTarget { next: self.next.clone(), ctx: &mut self.ctx, stop: stop.to_vec(), clock: 0.0, n: &mut self.n, tables: tables.clone() };
            let policy = Policy::Auto(AutoK::TUNED, Sources::parse("copy-gate+head").unwrap());
            if let (Some(d), Some(tables)) = (self.drafter.as_mut(), tables) {
                let mut src = HostInk { d: d.as_mut(), tables, chains: 0 };
                let g = engine_decode::decode_sampled(&mut t, &mut src, first, text, max_new, policy, sampler, sink)?;
                t.n.chains += src.chains;
                return Ok(g.stopped);
            }
            let mut head = HostHead { next: t.next.clone(), chain: vec![] };
            Ok(engine_decode::decode_sampled(&mut t, &mut head, first, text, max_new, policy, sampler, sink)?.stopped)
        }
    }

    /// The scripted model as a decode target: a rows pass reads each row's pick off the history it would see.
    struct HostTarget<'a> {
        next: NextFn,
        ctx: &'a mut Vec<u32>,
        stop: Vec<u32>,
        clock: f64,
        n: &'a mut SpecCount,
        /// The taps the target hands its drafter; `None`: an empty tensor.
        tables: Option<Rc<InkTables>>,
    }

    impl HostTarget<'_> {
        fn taps(&self, ids: &[u32]) -> llvq_llm::candle::Result<Tensor> {
            match &self.tables {
                Some(t) => t.taps(ids),
                None => Tensor::zeros((ids.len(), 4, 1), llvq_llm::candle::DType::F32, &Device::Cpu),
            }
        }
    }

    impl Target for HostTarget<'_> {
        type Taps = Tensor;
        type Mark = usize;

        fn feed(&mut self, prompt: &[u32], taps: bool) -> llvq_llm::candle::Result<(u32, Vec<Tensor>)> {
            let tp = if taps { vec![self.taps(prompt)?] } else { vec![] };
            self.ctx.extend_from_slice(prompt);
            Ok(((self.next)(self.ctx), tp))
        }
        fn step(&mut self, id: u32, taps: bool) -> llvq_llm::candle::Result<(u32, Option<Tensor>)> {
            let tp = if taps { Some(self.taps(&[id])?) } else { None };
            self.ctx.push(id);
            self.clock += STEP_S;
            self.n.steps += 1;
            Ok(((self.next)(self.ctx), tp))
        }
        fn max_rows(&self) -> usize {
            8
        }
        fn exactness(&self) -> Exactness {
            Exactness::BitIdentical
        }
        fn rows(
            &mut self,
            rows: &[u32],
            taps: bool,
            gate: &dyn Fn(&[u32]) -> (usize, usize),
        ) -> llvq_llm::candle::Result<(Vec<u32>, usize, Option<Tensor>)> {
            let mut h = self.ctx.clone();
            let picks: Vec<u32> = rows
                .iter()
                .map(|&r| {
                    h.push(r);
                    (self.next)(&h)
                })
                .collect();
            let (a, c) = gate(&picks);
            engine_decode::check_gate(a, c, rows.len())?;
            // The taps of the rows the pass keeps, as the CUDA rows step hands them.
            let tp = if taps { Some(self.taps(&rows[..c])?) } else { None };
            self.ctx.extend_from_slice(&rows[..c]);
            self.clock += ROWS_S[rows.len()];
            self.n.passes += 1;
            self.n.accepted += a;
            Ok((picks, a, tp))
        }
        fn hands_logits(&self) -> bool {
            true
        }
        fn step_logits(&mut self, id: u32, taps: bool) -> llvq_llm::candle::Result<(Vec<f32>, Option<Tensor>)> {
            let tp = if taps { Some(self.taps(&[id])?) } else { None };
            self.ctx.push(id);
            self.clock += STEP_S;
            self.n.steps += 1;
            Ok((Scripted::logits(&self.next, self.ctx), tp))
        }
        fn rows_logits(&mut self, rows: &[u32], taps: bool, judge: engine_decode::Judge) -> llvq_llm::candle::Result<(usize, Option<Tensor>)> {
            let (next, base) = (self.next.clone(), self.ctx.clone());
            let (a, c) = judge(&mut |i: usize| {
                let mut h = base.clone();
                h.extend_from_slice(&rows[..=i]);
                Ok(Scripted::logits(&next, &h))
            })?;
            engine_decode::check_gate(a, c, rows.len())?;
            let tp = if taps { Some(self.taps(&rows[..c])?) } else { None };
            self.ctx.extend_from_slice(&rows[..c]);
            self.clock += ROWS_S[rows.len()];
            self.n.passes += 1;
            self.n.accepted += a;
            Ok((a, tp))
        }
        fn mark(&self) -> usize {
            self.ctx.len()
        }
        fn rollback(&mut self, m: &usize) -> llvq_llm::candle::Result<()> {
            self.ctx.truncate(*m);
            Ok(())
        }
        fn reset(&mut self) -> llvq_llm::candle::Result<()> {
            Ok(())
        }
        fn stop_tokens(&self) -> &[u32] {
            &self.stop
        }
        fn now(&self) -> f64 {
            self.clock
        }
    }

    /// A block drafter on the host: right three times in four, confident when right.
    struct HostHead {
        next: NextFn,
        chain: Vec<u32>,
    }

    impl<'a> DraftSource<HostTarget<'a>> for HostHead {
        fn needs_taps(&self) -> bool {
            true
        }
        fn reset(&mut self) -> llvq_llm::candle::Result<()> {
            Ok(())
        }
        fn observe(&mut self, _t: &mut HostTarget<'a>, _taps: Option<Tensor>, _at: Committed) -> llvq_llm::candle::Result<()> {
            Ok(())
        }
        fn begin(&mut self, t: &mut HostTarget<'a>, anchor: u32) -> llvq_llm::candle::Result<()> {
            self.chain = t.ctx.clone();
            self.chain.push(anchor);
            t.clock += 0.02;
            Ok(())
        }
        fn next(&mut self, t: &mut HostTarget<'a>) -> llvq_llm::candle::Result<(u32, f32)> {
            let right = (self.next)(&self.chain);
            let wrong = self.chain.len() % 4 == 3;
            let tok = if wrong { (right + 1) % 256 } else { right };
            self.chain.push(tok);
            t.clock += 0.05;
            Ok((tok, if wrong { 0.4 } else { 0.95 }))
        }
        fn block(&mut self, _t: &mut HostTarget<'a>, _text: &[u32], _anchor: u32, _k: usize, _room: usize) -> llvq_llm::candle::Result<Vec<u32>> {
            Ok(vec![])
        }
    }

    /// The target's side of a drafter of Inkling on the host: the tables of the DFlash2 fixture
    /// (`llvq-llm/tests/fixtures/dflash2-tiny`, hidden 64), and taps of a token drawn once per token id.
    struct InkTables {
        embed: Tensor,
        head: Tensor,
        taps: Tensor,
    }

    impl InkTables {
        fn fixture() -> Self {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../llvq-llm/tests/fixtures/dflash2-tiny");
            let t = llvq_llm::candle::safetensors::load(dir.join("inputs.safetensors"), &Device::Cpu).expect("the fixture");
            let mut x = 11u64;
            let v: Vec<f32> = (0..test_ink::VOCAB * 4 * 64)
                .map(|i| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((x >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0;
                    u * [3.0, 6.0, 10.0, 1.0][(i / 64) % 4]
                })
                .collect();
            let taps = Tensor::from_vec(v, (test_ink::VOCAB, 4, 64), &Device::Cpu).unwrap();
            InkTables { embed: t["embed"].clone(), head: t["head"].clone(), taps }
        }

        fn taps(&self, ids: &[u32]) -> llvq_llm::candle::Result<Tensor> {
            let i = Tensor::new(ids, &Device::Cpu)?;
            self.taps.index_select(&i, 0)
        }

        /// The [`InkFns`](llvq_llm::inkling::drafters::InkFns) of these tables, handed to `f`.
        fn with_fns<R>(&self, f: impl FnOnce(&llvq_llm::inkling::drafters::InkFns) -> R) -> R {
            let rows = self.embed.dim(0).unwrap();
            let embed = |t: u32| self.embed.narrow(0, t as usize % rows, 1);
            let uncapped = |h: &Tensor| h.matmul(&self.head.t()?);
            let capped = |h: &Tensor| (h.matmul(&self.head.t()?)? / 30.0)?.tanh()? * 30.0;
            let fns = llvq_llm::inkling::drafters::InkFns {
                embed: &embed,
                head: llvq_llm::inkling::draft::DraftHead { capped: &capped, raw: None },
                uncapped: &uncapped,
            };
            f(&fns)
        }
    }

    /// A drafter of Inkling (`dyn InkDrafter`, here DFlash2) as a draft source of the host target: what
    /// `spec_cuda::CudaHead` is to the CUDA model, its taps committed by `observe`.
    struct HostInk<'d> {
        d: &'d mut dyn llvq_llm::inkling::drafters::InkDrafter,
        tables: Rc<InkTables>,
        chains: usize,
    }

    impl<'a> DraftSource<HostTarget<'a>> for HostInk<'_> {
        fn needs_taps(&self) -> bool {
            true
        }
        fn reset(&mut self) -> llvq_llm::candle::Result<()> {
            self.d.reset()
        }
        fn observe(&mut self, _t: &mut HostTarget<'a>, taps: Option<Tensor>, _at: Committed) -> llvq_llm::candle::Result<()> {
            match taps {
                Some(x) => self.d.append(&x),
                None => Ok(()),
            }
        }
        fn begin(&mut self, t: &mut HostTarget<'a>, anchor: u32) -> llvq_llm::candle::Result<()> {
            self.chains += 1;
            t.clock += 0.02;
            let d = &mut *self.d;
            self.tables.with_fns(|f| d.start_chain(f, anchor))
        }
        fn next(&mut self, t: &mut HostTarget<'a>) -> llvq_llm::candle::Result<(u32, f32)> {
            t.clock += 0.05;
            let d = &mut *self.d;
            self.tables.with_fns(|f| d.next_draft(f))
        }
        fn next_sampled(&mut self, t: &mut HostTarget<'a>, s: &mut Sampler) -> llvq_llm::candle::Result<llvq_llm::decode::Draft> {
            t.clock += 0.05;
            let d = &mut *self.d;
            self.tables.with_fns(|f| d.next_sampled(f, s))
        }
        fn block(&mut self, _t: &mut HostTarget<'a>, _text: &[u32], anchor: u32, k: usize, _room: usize) -> llvq_llm::candle::Result<Vec<u32>> {
            self.chains += 1;
            let d = &mut *self.d;
            self.tables.with_fns(|f| d.block(f, anchor, k))
        }
    }

    /// The DFlash2 fixture as the drafter of a [`Scripted`] model, its ring long enough that no rollback of these
    /// conversations is refused.
    fn fixture_drafter() -> DraftSlot {
        use llvq_llm::inkling::dflash2::{DFlash2, DFlash2Config};
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../llvq-llm/tests/fixtures/dflash2-tiny");
        let cfg = DFlash2Config::from_config(&dir.join("config.json")).unwrap();
        let mut d = DFlash2::load(&dir.join("model.safetensors"), cfg, &Device::Cpu, llvq_llm::candle::DType::F32).unwrap();
        d.set_ring_slack(8192).unwrap();
        Some(Box::new(d))
    }

    /// A text of `n` bytes of short words that does not repeat for long.
    fn prose(n: usize, seed: u64) -> String {
        const W: [&str; 12] = ["fn", "let", "map", "the", "cat", "sat", "on", "a", "mat", "when", "it", "rains"];
        let mut x = seed;
        let mut s = String::new();
        while s.len() < n {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s.push_str(W[(x >> 33) as usize % W.len()]);
            s.push(if (x >> 20).is_multiple_of(7) { '\n' } else { ' ' });
        }
        s
    }

    /// The case `name`: the user's message and the model's answer. `edit` writes the message back with every `cat`
    /// renamed `dog`; `chat` writes prose of its own.
    fn spec_case(name: &str) -> (String, String) {
        let file = prose(600, 3);
        match name {
            "edit" => (format!("Rename cat to dog:\n{file}"), file.replace("cat", "dog")),
            _ => ("Say something.".into(), prose(300, 9)),
        }
    }

    fn scripted_worker(answer: &str, spec: bool) -> Worker<Scripted> {
        scripted_worker_with(answer, spec, false)
    }

    /// [`scripted_worker`], with the DFlash2 fixture as its drafter when `dflash2`.
    fn scripted_worker_with(answer: &str, spec: bool, dflash2: bool) -> Worker<Scripted> {
        let chat = InkChat::new(test_ink::byte_tokenizer()).unwrap();
        let words = format!("<|message_model|><|content_text|>{answer}<|end_message|><|content_model_end_sampling|>");
        let ids = chat.tokenizer().encode(words.as_str(), false).unwrap().get_ids().to_vec();
        let (drafter, tables) = if dflash2 { (fixture_drafter(), Some(Rc::new(InkTables::fixture()))) } else { (None, None) };
        let lm = Scripted { next: scripted(ids), ctx: Vec::new(), spec, n: SpecCount::default(), rx: None, drafter, tables, sampling: true };
        Worker { lm, chat, context: 8192, backend: "script".into(), config: None, held: Vec::new(), prefix: None }
    }

    /// One request: every event as text, then the deltas (their count is how the answer streamed).
    fn ask_events(w: &mut Worker<Scripted>, msgs: &[(Role, String)], options: crate::engine::Options) -> (Vec<String>, String, usize) {
        let (tx, mut rx) = tokio::sync::mpsc::channel(100_000);
        let msgs = msgs.iter().map(|(role, c)| Msg { role: *role, content: c.clone() }).collect();
        let job = Job {
            request: crate::engine::Request { prompt: Prompt::Chat(msgs), think: false, options },
            events: tx,
            keep_alive: crate::engine::KeepAlive::Forever,
            queued_at: Instant::now(),
            patience: None,
        };
        w.run(&job, Duration::ZERO);
        let (mut ev, mut text, mut deltas) = (vec![], String::new(), 0);
        while let Ok(e) = rx.try_recv() {
            match e {
                Event::Accepted { prompt_tokens, cached } => ev.push(format!("accepted {prompt_tokens} {cached}")),
                Event::Delta { content, thinking } => {
                    text.push_str(&content);
                    text.push_str(&thinking);
                    deltas += 1;
                }
                Event::Error { status, message } => ev.push(format!("error {status} {message}")),
                Event::Done(s) => ev.push(format!(
                    "done {} eval {} prompt {} cached {}",
                    s.done_reason, s.eval_count, s.prompt_eval_count, s.prompt_eval_cached_count
                )),
            }
        }
        (ev, text, deltas)
    }

    /// Two turns of one conversation under `options`: per turn the events, the text, the cache after it and the
    /// lengths of the held segments; the worker's counts.
    #[allow(clippy::type_complexity)]
    fn conversation(name: &str, spec: bool, options: &crate::engine::Options) -> (Vec<(Vec<String>, String, Vec<u32>, Vec<usize>)>, SpecCount, usize) {
        let (turns, n, deltas, _) = conversation_with(name, spec, false, options);
        (turns, n, deltas)
    }

    /// [`conversation`], with the DFlash2 fixture as the drafter when `dflash2`; also the drafter's held positions
    /// after each turn.
    #[allow(clippy::type_complexity)]
    fn conversation_with(
        name: &str,
        spec: bool,
        dflash2: bool,
        options: &crate::engine::Options,
    ) -> (Vec<(Vec<String>, String, Vec<u32>, Vec<usize>)>, SpecCount, usize, Vec<Option<usize>>) {
        let (user, answer) = spec_case(name);
        let mut w = scripted_worker_with(&answer, spec, dflash2);
        let mut drafter_held = vec![];
        let mut msgs = vec![(Role::System, "You are terse.".to_string()), (Role::User, user)];
        let mut turns = vec![];
        let mut deltas = 0;
        for _ in 0..2 {
            let (ev, text, d) = ask_events(&mut w, &msgs, options.clone());
            deltas += d;
            turns.push((ev, text.clone(), w.lm.ctx.clone(), w.held.iter().map(|h| h.len).collect()));
            drafter_held.push(w.lm.drafter.as_ref().map(|d| d.held()));
            msgs.push((Role::Assistant, text));
            msgs.push((Role::User, "Again.".into()));
        }
        (turns, std::mem::take(&mut w.lm.n), deltas, drafter_held)
    }

    /// Greedy answers on the speculative path are the plain path's: the same events (text, done reason, eval count,
    /// cached count), the same cache after each turn and the same held segments, over two turns, under a token cap
    /// (1, 5, 37 and none) and a stop string; on an edit the passes keep drafts, and the answer streams in many
    /// deltas.
    #[test]
    fn speculative_answers_are_the_plain_answers() {
        let caps: [Option<i64>; 4] = [None, Some(1), Some(5), Some(37)];
        let mut stopped = 0;
        for name in ["edit", "chat"] {
            for cap in caps {
                for stop in [vec![], vec!["dog".to_string()], vec!["rains".to_string()]] {
                    let options = crate::engine::Options { num_predict: cap, stop: stop.clone(), ..Default::default() };
                    let (want, plain, _) = conversation(name, false, &options);
                    let (got, n, deltas) = conversation(name, true, &options);
                    assert_eq!(got, want, "{name} cap {cap:?} stop {stop:?}");
                    if cap.is_none() && stop.iter().any(|t| spec_case(name).1.contains(t.as_str())) {
                        assert!(want[0].0.last().unwrap().starts_with("done stop"), "{:?}", want[0].0);
                        assert!(want[0].1.len() < spec_case(name).1.len(), "{name} {stop:?}: the stop string never came");
                        stopped += 1;
                    }
                    assert_eq!((plain.calls, plain.passes), (0, 0));
                    assert_eq!(n.calls, 2, "{name} cap {cap:?} stop {stop:?}: both turns decode speculatively");
                    if name == "edit" && cap.is_none() && stop.is_empty() {
                        assert!(n.accepted > 400, "{name}: {n:?}");
                        assert!(n.steps + n.passes < plain.steps / 3, "{name}: {n:?} against {} steps", plain.steps);
                        assert!(deltas > 100, "{name}: the answer came in {deltas} deltas");
                    }
                }
            }
        }
        assert!(stopped >= 3, "{stopped} answers met a stop string");
    }

    /// Sampled answers on the speculative path, with the head and with DFlash2 drafting: the scripted model's row
    /// is a point mass under the server's nucleus at T = 0.7 and T = 1, so the plain sampled loop answers the script
    /// whatever the seed, and the speculative one must give the same events, cache and held segments over two turns,
    /// under token caps and stop strings, streamed pass by pass, the drafter holding the cache's positions after each
    /// turn. Drafts the target refuses are drawn again from the residual, which is the target's token here.
    #[test]
    fn sampled_speculative_answers_are_the_plain_answers() {
        let mut chains = 0;
        for dflash2 in [false, true] {
            for (temp, seed) in [(0.7f32, 1u64), (1.0, 2)] {
                for name in ["edit", "chat"] {
                    for cap in [None, Some(1), Some(5)] {
                        for stop in [vec![], vec!["dog".to_string()]] {
                            let options = crate::engine::Options {
                                temperature: Some(temp),
                                seed: Some(seed),
                                num_predict: cap,
                                stop: stop.clone(),
                                ..Default::default()
                            };
                            let (want, plain, _, _) = conversation_with(name, false, dflash2, &options);
                            let (got, n, deltas, held) = conversation_with(name, true, dflash2, &options);
                            let what = format!("{name} T {temp} dflash2 {dflash2} cap {cap:?} stop {stop:?}");
                            assert_eq!(got, want, "{what}");
                            assert_eq!(plain.calls, 0);
                            assert_eq!(n.calls, 2, "{what}: both turns decode speculatively");
                            if dflash2 {
                                for (turn, h) in got.iter().zip(&held) {
                                    assert_eq!(*h, Some(turn.2.len()), "{what}: the drafter holds the cache's positions");
                                }
                            }
                            if cap.is_none() && stop.is_empty() {
                                assert!(deltas > 50, "{what}: the answer came in {deltas} deltas");
                                if name == "edit" && !dflash2 {
                                    assert!(n.accepted > 400, "{what}: {n:?}");
                                }
                            }
                            chains += n.chains;
                        }
                    }
                }
            }
        }
        assert!(chains > 100, "DFlash2 drafted {chains} chains");
    }

    /// Off the speculative path for a sampled answer: `--speculative-sampling off` and a model with no speculative
    /// loop answer by the plain loop. Every setting the server takes (temperature in 0..=100, `top_p` in 0..=1) is
    /// one the method covers: what it refuses (a non-finite setting) the server refuses first with a 400, so the
    /// guard in `run_inner` is never reached from a request.
    #[test]
    fn a_sampled_answer_stays_plain_when_asked_or_refused() {
        let (user, answer) = spec_case("chat");
        let msgs = [(Role::User, user)];
        for (spec, sampling) in [(true, false), (false, true)] {
            let mut w = scripted_worker(&answer, spec);
            w.lm.sampling = sampling;
            let options = crate::engine::Options { temperature: Some(0.7), num_predict: Some(20), ..Default::default() };
            let (ev, _, _) = ask_events(&mut w, &msgs, options);
            assert!(ev.last().unwrap().starts_with("done length eval 20"), "{ev:?}");
            assert_eq!((w.lm.n.calls, w.lm.n.passes), (0, 0), "spec {spec} sampling {sampling}: {ev:?}");
        }
        let mut w = scripted_worker(&answer, true);
        let options = crate::engine::Options { temperature: Some(0.7), top_p: Some(f32::INFINITY), ..Default::default() };
        let (ev, _, _) = ask_events(&mut w, &msgs, options);
        assert!(ev[0].starts_with("error 400"), "{ev:?}");
    }

    /// The plain loop's pick with its `ln p` draws what [`Sampler::pick`] draws, from the same stream, and its
    /// `ln p` is the token's share of the nucleus.
    #[test]
    fn a_pick_with_its_logp_is_the_samplers_pick() {
        let v: Vec<f32> = (0..300).map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * 8.0).collect();
        let t = Tensor::from_vec(v.clone(), (1, 300), &Device::Cpu).unwrap();
        for (temp, top_p) in [(1.0f32, 1.0f32), (0.7, 0.9), (1.3, 0.5)] {
            for seed in 0..20u64 {
                let mut a = Sampler { temp, top_p, state: seed };
                let mut b = Sampler { temp, top_p, state: seed };
                for _ in 0..5 {
                    let (x, lp) = pick_logp(&t, &mut a).unwrap();
                    assert_eq!(x, b.pick(&Tensor::new(v.as_slice(), &Device::Cpu).unwrap()).unwrap());
                    let w = b.weights(&v).unwrap();
                    let mass: f64 = w.iter().map(|e| f64::from(e.1)).sum();
                    let want = (f64::from(w.iter().find(|e| e.0 == x).unwrap().1) / mass).ln();
                    assert!((lp.unwrap() - want).abs() < 1e-12);
                }
            }
        }
        let mut g = Sampler { temp: 0.0, top_p: 0.9, state: 0 };
        assert_eq!(pick_logp(&t, &mut g).unwrap().1, None);
    }

    #[test]
    fn speculative_sampling_takes_on_or_off() {
        assert_eq!(parse_speculative_sampling("on"), Ok(true));
        assert_eq!(parse_speculative_sampling("off"), Ok(false));
        assert!(parse_speculative_sampling("auto").unwrap_err().contains("on or off"));
    }

    /// A client that leaves stops the speculative sampling at the pass it left in, and the answer is not kept.
    #[test]
    fn a_client_that_leaves_stops_the_speculative_sampling() {
        let (user, answer) = spec_case("edit");
        let mut w = scripted_worker_with(&answer, true, true);
        let (tx, rx) = tokio::sync::mpsc::channel(100_000);
        w.lm.rx = Some(rx);
        let msgs = vec![Msg { role: Role::User, content: user }];
        let options = crate::engine::Options { temperature: Some(1.0), seed: Some(4), ..Default::default() };
        let job = Job {
            request: crate::engine::Request { prompt: Prompt::Chat(msgs), think: false, options },
            events: tx,
            keep_alive: crate::engine::KeepAlive::Forever,
            queued_at: Instant::now(),
            patience: None,
        };
        w.run(&job, Duration::ZERO);
        assert_eq!(w.lm.n.calls, 1);
        assert!(w.lm.n.steps + w.lm.n.passes <= 2, "the engine decoded {:?} for nobody", w.lm.n);
        assert_eq!(w.lm.ctx.len(), w.held.last().unwrap().len, "the answer was dropped");
        assert_eq!(w.lm.drafter.as_ref().map(|d| d.held()), Some(w.lm.ctx.len()), "the drafter was rolled back with it");
    }

    /// A client that leaves stops the speculative decoding at the pass it left in, and the answer is not kept.
    #[test]
    fn a_client_that_leaves_stops_the_speculative_decoding() {
        let (user, answer) = spec_case("edit");
        let mut w = scripted_worker(&answer, true);
        let (tx, rx) = tokio::sync::mpsc::channel(100_000);
        w.lm.rx = Some(rx);
        let msgs = vec![Msg { role: Role::User, content: user }];
        let job = Job {
            request: crate::engine::Request { prompt: Prompt::Chat(msgs), think: false, options: Default::default() },
            events: tx,
            keep_alive: crate::engine::KeepAlive::Forever,
            queued_at: Instant::now(),
            patience: None,
        };
        w.run(&job, Duration::ZERO);
        assert_eq!(w.lm.n.calls, 1);
        assert!(w.lm.n.steps + w.lm.n.passes <= 2, "the engine decoded {:?} for nobody", w.lm.n);
        assert_eq!(w.lm.ctx.len(), w.held.last().unwrap().len, "the answer was dropped");
    }

    // -----------------------------------------------------------------------
    // The server with DFlash2 as its drafter: the same loop, the drafter behind `dyn InkDrafter`.
    // -----------------------------------------------------------------------

    /// With DFlash2 drafting (the fixture's random weights: its drafts are mostly refused, and every one is
    /// verified), greedy answers are the plain path's over two turns, under a token cap and a stop string, through the
    /// served sources (the copy gate, then the drafter) and the auto rule; the answer streams pass by pass; after each
    /// turn the drafter holds exactly the positions the cache holds, so every rollback of the server's loop (the
    /// tail of an answer cut at a stop, the second turn's prompt) reached it. Its mutants: `drafter_rollback` that does
    /// not roll the drafter back, and `cut_drafter` that does not cut it.
    #[test]
    fn dflash2_answers_are_the_plain_answers() {
        let mut chains = 0;
        for name in ["edit", "chat"] {
            for cap in [None, Some(5)] {
                for stop in [vec![], vec!["dog".to_string()]] {
                    let options = crate::engine::Options { num_predict: cap, stop: stop.clone(), ..Default::default() };
                    let (want, _, _) = conversation(name, false, &options);
                    let (got, n, deltas, held) = conversation_with(name, true, true, &options);
                    assert_eq!(got, want, "{name} cap {cap:?} stop {stop:?}");
                    assert_eq!(n.calls, 2, "{name} cap {cap:?} stop {stop:?}: both turns decode speculatively");
                    for (turn, h) in got.iter().zip(&held) {
                        assert_eq!(*h, Some(turn.2.len()), "{name} cap {cap:?} stop {stop:?}: the drafter holds the cache's positions");
                    }
                    if cap.is_none() && stop.is_empty() {
                        assert!(deltas > 50, "{name}: the answer came in {deltas} deltas");
                    }
                    chains += n.chains;
                }
            }
        }
        assert!(chains > 100, "DFlash2 drafted {chains} chains");
    }

    /// A client that leaves stops the decoding with DFlash2 at the pass it left in; the answer is not kept, and the
    /// drafter is rolled back with the cache.
    #[test]
    fn a_client_that_leaves_stops_the_dflash2_decoding() {
        let (user, answer) = spec_case("edit");
        let mut w = scripted_worker_with(&answer, true, true);
        let (tx, rx) = tokio::sync::mpsc::channel(100_000);
        w.lm.rx = Some(rx);
        let msgs = vec![Msg { role: Role::User, content: user }];
        let job = Job {
            request: crate::engine::Request { prompt: Prompt::Chat(msgs), think: false, options: Default::default() },
            events: tx,
            keep_alive: crate::engine::KeepAlive::Forever,
            queued_at: Instant::now(),
            patience: None,
        };
        w.run(&job, Duration::ZERO);
        assert_eq!(w.lm.n.calls, 1);
        assert!(w.lm.n.steps + w.lm.n.passes <= 2, "the engine decoded {:?} for nobody", w.lm.n);
        assert_eq!(w.lm.ctx.len(), w.held.last().unwrap().len, "the answer was dropped");
        assert_eq!(w.lm.drafter.as_ref().map(|d| d.held()), Some(w.lm.ctx.len()), "the drafter was rolled back with it");
    }

    /// The drafter's bookkeeping, as the server does it for any drafter kind, on DFlash2: a mark and a rollback bring
    /// its context back; a reset cuts it; a mark taken before a cut (a prefix load) cuts it again instead of failing,
    /// and its drafts are those of a fresh drafter fed the same positions.
    #[test]
    fn the_server_marks_rolls_back_and_cuts_dflash2() {
        let tables = InkTables::fixture();
        let mut slot = fixture_drafter();
        let mut fresh = fixture_drafter();
        let feed = |slot: &mut DraftSlot, ids: &[u32]| slot.as_mut().unwrap().append(&tables.taps(ids).unwrap()).unwrap();
        let chain = |slot: &mut DraftSlot| {
            let d = slot.as_mut().unwrap();
            tables.with_fns(|f| d.block(f, 7, 7)).unwrap()
        };
        feed(&mut slot, &[1, 2, 3, 4, 5]);
        let m = drafter_mark(&slot);
        feed(&mut slot, &[9, 9, 9]);
        drafter_rollback(&mut slot, &m);
        assert_eq!(slot.as_ref().unwrap().held(), 5);
        feed(&mut slot, &[6, 7]);
        feed(&mut fresh, &[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(chain(&mut slot), chain(&mut fresh), "after a rollback, the drafts of a drafter that never saw 9 9 9");
        cut_drafter(&mut slot);
        assert_eq!(slot.as_ref().unwrap().held(), 0, "a cut forgets the context");
        feed(&mut slot, &[1, 2]);
        drafter_rollback(&mut slot, &m);
        assert_eq!(slot.as_ref().unwrap().held(), 0, "a mark from before the cut cuts again");
        assert!(slot.is_some(), "the drafter stays");
        let mut none: DraftSlot = None;
        drafter_rollback(&mut none, &m);
        cut_drafter(&mut none);
        assert!(drafter_mark(&none).is_none());
    }
}
