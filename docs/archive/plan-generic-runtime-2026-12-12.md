# One decode engine for every served model: design study

Read-only study, 2026-12-12, worktree `inkling-nuit-refacto` (branch `debit/inkling-nuit-refacto-2026-12-12`, HEAD
`6b933876`). Nothing was built, run or changed. Line counts are `wc -l`. Every `file:line` is in this worktree unless a
branch is named. Figures from journals are labelled as the journals label them; every gain proposed here is
*estimated*.

## 0. Findings that shape everything else

1. **No model is served with speculative decoding today.** `llvq-runtime/src` holds no drafter, no rows pass and no
   copy source (`grep spec\|draft` is empty). Inkling's lossless decode lives in benches only: `inkrun --spec`
   (`llvq-llm/src/bin/inkrun.rs:1481-1827`) on CUDA, and `inkspec` on the Mac branch. Qwen's lives in `specrun` and
   `specbench`. A generic engine in the runtime is therefore the first time *any* user gets these gains, Inkling's
   included.
2. **Half the seam already exists, three times.**
   - `llvq_llm::lm::CausalLm` (`llvq-llm/src/lm.rs:15-45`): prefill, step, mark, rollback. Implemented by `Qwen3`
     (`lm.rs:53-97`) and `Inkling` (`inkling/mod.rs:1670-1704`). Used by tests only.
   - `llvq_runtime::inkling::TurnLm` (`llvq-runtime/src/inkling.rs:235-257`): feed, held, mark, rollback, reset,
     save/load state. Implemented by Inkling only; the Qwen worker (`engine.rs:475-1468`) does not use it.
   - `inkling::spec_auto::AutoTarget` (`inkling/spec_auto.rs:99-112`): plain step, rows pass with a gate, head chain,
     clock. Its loop `auto_loop` (`spec_auto.rs:220-419`) touches no Inkling type: it is generic code already, filed
     under `inkling/`. It is tested against a fake model (`spec_auto.rs:421-893`).
   - On the Qwen side: `speculative::speculative_greedy` and `lookup_greedy` (`llvq-llm/src/speculative.rs:90-288`),
     closure-based, and `llvq_cuda::spec_loop::{Drafter, Verifier, run}` (`llvq-cuda/src/spec_loop.rs:48-165`), the
     tree loop.
3. **The copy drafter exists three times.** `speculative::lookup_draft` (`speculative.rs:169-188`) and
   `inkling::copy::propose` (`inkling/copy.rs:42-62`) are the same function: longest n first, most recent occurrence,
   up to k tokens. With `CopyConfig { n_min, n_max, follow: false }`, `lookup_draft(t,k,a,b) ==
   propose(t,k,cfg).map(|c| c.tokens).unwrap_or_default()` by reading (the scans `i in (0..len-n).rev()` and
   `end in (n..len).rev()` are the same with `end = i + n`). A third copy sits on `debit/inkling-recopie-2026-12-12`
   (`inkling/copy.rs`, 209 lines, without the gate).
4. **The Inkling speculative loop exists twice, on two unmerged branches.** CUDA (this branch): `spec_auto.rs` +
   `spec_cuda.rs`, verify by `Inkling::forward_rows` -> `RowsOut` -> `commit_rows(out, n)` (`inkling/rows_step.rs:74,
   188`). Mac (`debit/inkling-recopie-2026-12-12`): `inkling/spec.rs` (599 lines) with its own `GenOut`, its own
   `AutoK` (`tau`, probability buckets, `AutoState`), its own `DraftSource` enum, verify by `forward_rows_exact` +
   `InklingCache::commit_rows(keep)` / `cut_last` and a process-wide `set_defer_rows`. Two rules, two verify APIs, one
   model. This must be reconciled before or while anything is generalised, or the generic layer inherits the fork.
5. **The identity contract differs by verifier**, and it decides what "lossless" means:
   - Inkling `forward_rows` on CUDA: each row is the one-row step bit for bit, by construction (`rows_step.rs:1-8`).
   - Inkling `forward_rows_exact` on Metal: same claim (branch), the `Prompt` path is not exact (`spec.rs`, `Verify`).
   - Qwen 4E chain verify (`persist4e_cuda/decode.rs:333`, `P4V_KMAX = 4` at `llvq-cuda/src/pers/verify.rs:10`):
     each row is 4E's token bit for bit (`speculative.rs:10-13`).
   - Qwen tree pass (`persist4e_cuda/tree*.rs`): its own greedy, not 4E's. 177 of 200 GSM8K prompts identical to 4E
     (*measured*, `docs/mesures/spec-loop-sp8-2026-11-11.txt:140`). This is what stopped the fast profile
     (`docs/ETAT.md` section 5).
   - Qwen on Metal: `matvec_rows` exists (`fused_metal/port.rs:76-108`) for the prefill, but no verify-and-commit API
     and no rows-vs-step identity gate.

## 1. Feature map

Class (a): generic logic that only needs a model interface. (b): generic in principle, tied to a kernel family.
(c): model-specific. "Lines" are the file or the named range; tests counted apart where they are a trailing module.

| feature | Inkling side | Qwen side | class | state |
|---|---|---|---|---|
| Token gate (keep the drafts equal to the target's picks) | `spec_auto.rs:198-200` `kept`, repeated inline in `spec_cuda.rs:229` | `speculative.rs:131`, `:259`, `spec_loop.rs` | (a) | 4 copies of one line of logic |
| Greedy speculative loop, fixed k | `spec_cuda.rs:182-248` `greedy_drafted` (67) | `speculative.rs:90-161` `speculative_greedy` (72) | (a) | duplicated; Inkling's is also a special case of `auto_loop` |
| Adaptive rule (`--spec-k auto`), cost model, copy rate | `spec_auto.rs:113-419` (306) + `AutoK` `draft.rs:707-765` (59); Mac branch `spec.rs:262-599` (~340, a different rule) | `LookupPolicy` probe `speculative.rs:190-227` (38) | (a) | two rules for Inkling, a third, cruder, for Qwen |
| Draft sources enum/parse | `spec_auto.rs:16-62` `DraftSource` (47); Mac `spec.rs` `DraftSource` enum | `specrun` arms `lookup-n<N>p<P>` | (a) | three vocabularies |
| Copy source (prompt lookup), follow, gate | `copy.rs:1-142` (142, tests 180); Mac branch copy.rs (209) | `speculative.rs:163-188` `lookup_draft` (26) | (a) | same function, three copies |
| Plain greedy loop with stop and cap | `spec_cuda.rs:160-179` | `served_decode::chunked_greedy` (`:507`), `Session::answer` (`session.rs:197-330`) | (a) | three forms |
| Generation record (`GenOut`, `SpecStats`) | `spec_auto.rs:64-97` (34); Mac `spec.rs:63-110` | `speculative.rs:28-64` `SpecStats`, `spec_loop::LoopOut` | (a) | three structs, same counters |
| Host argmax (`first_max`, `host_picks`) | `spec_cuda.rs:24-40`; Mac `spec.rs:20-48` | `runtime/inkling.rs:944` `pick`; 4E argmax on card | (a) | duplicated |
| Prompt files for benches | JSON `{stop, prompts:[{kind,id,ids}]}` read inline `inkrun.rs:1492-1502` | JSONL text `spec_prompts.rs` (126) | (a) | two formats |
| Bench harness: arms, rotated rounds, median [min,max], JSON dump, token gate vs plain | `inkrun.rs:1481-1827` (347); Mac `inkspec.rs` (342), `inkverify.rs` (1,204) | `specrun.rs` (557), `specbench.rs` (750) | (a) | four harnesses |
| Stop tokens, stop strings, cap, cancel | `runtime/inkling.rs` Worker `:1006-1409` | `runtime/engine.rs` Worker `:586-1468`, `session.rs` | (a) | two workers, same request checks (temperature, top_p, num_ctx, refusals) |
| Prefix reuse across turns (memo, segments) | `runtime/inkling.rs:837-930` (`reuse`, `pieces`, `answer_key`) | `runtime/chat.rs` memo, `Session::reuse_prefix` (`session.rs:153`) | (a) | two mechanisms |
| Chat formatting hook | `inkchat.rs` (1,280, template-specific) | `chatfmt.rs` (127), `runtime/chat.rs` (778) | hook (a), body (c) | `tools.rs` already has the seam `ToolFormat` |
| Prefill in pieces | `inkling/mod.rs:697-716` `prefill_pieces`, `forward_pieces` | `Qwen3::prefill_chunked`, `prefill_rows` | (a) | trivially shared |
| Launch counters, probes | `inkling/mod.rs:510-600` (~90) | `dflash_profile.rs`, `LLVQ_TIME_*` | (a) | instrumentation, separate |
| Multi-row verify, rows pass | `rows_step.rs` (202), `glue_rows.rs` (564), `attn_dense_rows.rs` (431), `attn_scores_rows.rs` (156), `layers/decoder.rs:514-603`, `layers/attn.rs:567`; kernels `ink_*rows*.cu` | 4E chain verify `persist4e_cuda/decode.rs:333-430`; tree `persist4e_cuda/tree.rs` (738) + `tree_launch.rs` (343); `specbench`, `vtreebench` (800) | (b) | protocol generic, kernels family-bound |
| Commit / rollback of a cache | `InklingCache::mark/rollback`, `RowsUndo` (`mod.rs:191-340`, ~150) | `KvCache::truncate`, `set_len`; `lm.rs:76-96` | (b) | protocol identical, storage differs |
| Cache to disk (prefix cache) | `snapshot.rs` (143), `runtime/prefix.rs` (891) | none | (b) | Inkling only |
| KV store, int8 KV | slots, windows, conv rings `layers/cache.rs` (672) | `kvq.rs` (694), `model/cache.rs` (316), `LLVQ_KV=q8` | (b) | different stores |
| "int8 attention" | `attn_q8.rs` (278): BF16 attention **weights** to int8 g64; kernels `ink_attn_q8.cu`, `ink_attn_rows_q8.cu` | Qwen attention weights are already Tetra codes; nothing to port | (c) | not the same lever as Qwen's int8 KV |
| Int4 output head seam | `head.rs` (294) `OutputProjection` | `model/` `Head` int4 g64, `dflash_q4.rs` | (b) | two seams for one table format |
| Draft head (the model's own drafter) | `draft.rs:1-706` block drafter (MTP), `draft_cuda.rs` (263), `ink_draft.cu` | `dflash.rs` (1,119), `dflash_spec.rs` (198), the 0.6B drafter | (c) | architecture-specific by nature |
| Draft lever paths, lever check, trace | `draft.rs` `DraftLever`, `spec_cuda.rs:258-389` | `dflash_profile.rs` | (c) | bench of one drafter |
| Phase-1 levers | `p1.rs` (104), `ink_p1.cu` | none | (c) | expert and glue launches |
| Experts, routing, glue, loop schedule | `glue.rs`, `resident*.rs`, `experts_cpu.rs`, `moe_act.rs`, `expert_*`, `layers/moe.rs`, `tables.rs`, `loader.rs`, `config.rs` | `model/block.rs`, `proj.rs` | (c) | the models themselves |
| Persistent decode (4E), chain prefill | none | `persist4e_cuda/` (2,943) | (c) | Qwen 4B/8B/14B shapes |

**Share of the Inkling module that is generic logic.** `llvq-llm/src/inkling/*.rs` holds 15,196 lines, 18,010 with
`layers/`. Class (a), non-test: `spec_auto.rs` 420, `copy.rs` 142, `AutoK` 59, the generic parts of `spec_cuda.rs`
(argmax, plain and fixed-k loops, `greedy_auto` driver) about 125, `prefill_pieces` and the probes about 110, the byte
helpers of `snapshot.rs` about 90: **about 950 lines, 6 % of 15,196** (5 % of 18,010), plus 653 lines of tests that
travel with them (`spec_auto.rs:421-893`, `copy.rs:143-322`). Class (b) protocol code (rows guard and commit, mark,
rollback, the head seam, the int8 packer) is about 800 more. The rest, about 13,400 lines, is the model and its
kernels and stays where it is. Outside the module, the Inkling *runtime* worker (`llvq-runtime/src/inkling.rs`,
2,081 with tests from 1,410) is mostly (a): its `TurnLm` trait and `Worker<M: TurnLm>` are already generic over the
model, and duplicate the Qwen worker of `engine.rs`.

So the problem is not that the Inkling module is full of generic code. It is that the 950 generic lines are the
*valuable* ones (the auto rule, the gated copy), that they are filed where Qwen cannot reach them, and that their
Qwen and Mac equivalents were written again instead of reused.

## 2. The interface

Smallest set: two traits and one enum. Static dispatch in the decode loop (generic parameters, monomorphised), one
`dyn` at request level in the runtime (`Built`). Signatures follow `AutoTarget`, `TurnLm` and `CausalLm`, which are
already bit-for-bit tested.

```rust
// llvq-llm/src/decode/mod.rs

/// What a rows pass owes the one-row step. Stated by the model, checked by its gate, printed in every dump.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exactness {
    /// Every row of `rows` is the one-row step bit for bit (Inkling forward_rows on CUDA, Qwen 4E chain verify).
    BitIdentical,
    /// The rows are the verifier's own greedy, not the served step's (Qwen tree pass: 177/200 GSM8K prompts).
    OwnGreedy,
}

/// A model the engine decodes. One sequence, one cache.
pub trait Target {
    /// What a draft source of this model reads from the target (hidden-state taps). `()` for none.
    type Taps;
    type Mark: Clone;

    /// Positions the cache holds.
    fn held(&self) -> usize;
    /// Feed `ids` after the cache (prompt, or a sampled token); the last row's logits on the host, f32.
    /// `taps`: also return the taps of every fed position.
    fn feed(&mut self, ids: &[u32], taps: bool) -> Result<(Vec<f32>, Option<Self::Taps>)>;
    /// One greedy step of `id`: the target's pick. The served one-row step (4E keeps its argmax on the card).
    fn step(&mut self, id: u32, taps: bool) -> Result<(u32, Option<Self::Taps>)>;
    /// Most rows one `rows` call takes (Inkling 8, Qwen chain 4, Qwen tree 16); 1 = no verify pass.
    fn max_rows(&self) -> usize;
    fn exactness(&self) -> Exactness;
    /// One rows pass: `rows[0]` the pending token, then the drafts. Every row's pick is read, `gate(picks)` drafts
    /// are kept, and the anchor and those drafts are committed (`kept + 1` rows); the rest are forgotten.
    /// Returns the picks, the drafts kept, and the taps of the committed rows when asked.
    fn rows(&mut self, rows: &[u32], taps: bool, gate: &dyn Fn(&[u32]) -> usize)
        -> Result<(Vec<u32>, usize, Option<Self::Taps>)>;
    /// Relative cost of a rows pass of `t` rows over a step, before the loop has timed one.
    fn rows_prior(&self, t: usize) -> f64;
    fn mark(&self) -> Self::Mark;
    fn rollback(&mut self, m: &Self::Mark) -> Result<()>;
    fn reset(&mut self) -> Result<()>;
    fn stop_tokens(&self) -> &[u32];
    /// Prefix cache on disk; refused by default.
    fn save_state(&self, _w: &mut dyn std::io::Write) -> Result<()> { bail!("no cache state") }
    fn load_state(&mut self, _r: &mut dyn std::io::Read) -> Result<()> { bail!("no cache state") }
}

/// Where drafts come from. Generic over the target, so a head drafter can read that target's taps and head.
pub trait DraftSource<T: Target> {
    /// Whether this source reads taps (the copy source does not: the target then computes none).
    fn needs_taps(&self) -> bool;
    /// Taps of committed positions, oldest first: the prompt, each step, each pass's kept rows.
    fn observe(&mut self, taps: &T::Taps) -> Result<()>;
    fn reset(&mut self) -> Result<()>;
    /// Start a proposal after `anchor`, `text` the prompt and every emitted token.
    fn begin(&mut self, target: &T, text: &[u32], anchor: u32, room: usize) -> Result<Proposal>;
    /// Next draft of a `Proposal::Chain` and the source's probability of it.
    fn next(&mut self, target: &T) -> Result<(u32, f32)>;
}

pub enum Proposal {
    None,
    /// A block known whole and free to make (the copy source): the rule prices it by the copy rate.
    Block { tokens: Vec<u32>, from: usize },
    /// Pulled one draft at a time with `next` (a head): the rule stops when the calibrated chance falls.
    Chain,
}

/// How many drafts a pass verifies. Not a trait: three rules, all host arithmetic.
pub enum Policy { Plain, Fixed(usize), Auto(AutoK) }

/// The one loop. `auto_loop` of spec_auto.rs, with `src: &[&mut dyn DraftSource<T>]` replaced by a list of
/// sources tried in order (copy behind its gate, then the head), and ROWS_MAX replaced by `t.max_rows()`.
pub fn decode<T: Target>(t: &mut T, sources: &mut Sources<T>, first: u32, prompt: &[u32], max_new: usize,
                         policy: Policy, gate: Option<CopyGate>, clock: &dyn Clock) -> Result<GenOut>;
```

`Sources<T>` is `{ copy: Option<CopySource>, head: Option<Box<dyn DraftSource<T>>> }`: the head is called a few
times a pass (one call a draft, each a device chain of its own), so one virtual call there costs nothing measurable.
The copy source is concrete. The target is never behind a `dyn` inside `decode`.

### How each existing implementation fits

| implementation | fits as | what it lacks |
|---|---|---|
| Inkling CUDA (`CudaTarget`, `spec_cuda.rs:69-126`) | `Target` with `Taps = Tensor [n, 4, H]`; `rows` = `forward_rows` + `commit_rows` as now; `step` = `forward` or `plain_tapped`; `max_rows` 8; `BitIdentical` | nothing: `AutoTarget::plain/rows` map one to one. `head_begin/head_next` move to the drafter |
| Inkling block drafter (`Drafter`, `draft.rs:152-706`) | `DraftSource<InklingTarget>`: `observe` = `append`, `begin` = `begin` with `embed_normed`, `next` = `next_head` | nothing |
| Inkling Metal (branch `spec.rs`) | `Target` with `rows` = `forward_rows_exact` then `cache.commit_rows(keep)`, or rollback and replay when not stacked | one verify API: today `set_defer_rows` and `set_taps` are process-wide switches set around the call; they become the impl's business |
| Inkling runtime (`TurnLm`, `InklingLm`) | `feed`, `held`, `mark`, `rollback`, `reset`, `save/load_state` are `Target`'s | `step`/`rows` with picks; it calls `forward_pieces` for every token today |
| Qwen 4E chain verify (`continue_speculative`, `served_decode.rs:210-265`) | `Target` with `Taps = ()`; `step` = `rt.decode(c,pos,tok,1,eos)`; `rows` = `rt.verify` then `set_len(pos + kept + 1)` on every layer; `max_rows` 4; `BitIdentical` | `feed` with logits on the host (4E is greedy only; feed goes through the eager prefill as `Session` does) |
| Qwen 0.6B drafter (`specrun`) | `DraftSource<QwenTarget>` holding its own `Decoder` and caches; `Chain` with p = 1.0 (4E drafts by argmax, no probability) | a probability per draft for the auto rule; without one the rule degenerates to fixed k. The 0.6B row of ETAT section 6 is closed (x0.595 to x0.629) |
| Qwen tree pass (`tree_launch.rs`, `spec_loop::Verifier`) | `Target` with chains as degenerate trees (`chain_path`, `spec_loop.rs:280`), `max_rows` 16, `OwnGreedy`; the deferred move of accepted rows (`n_move`) kept inside the impl | the operator's decision that the tree's greedy is the served object; 4B only |
| DFlash (`DFlashSpec`, `dflash_spec.rs:188`) | `DraftSource<QwenTree>` with `Taps = Vec<u16>` (5 layers) | it drafts trees (`(token, parent)`), the engine drafts chains; chain-only use loses its tree; memory 4.87 b/param (*computed*) |
| Qwen eager (CPU, Metal) | `Target` with `max_rows` 1 | no rows pass; Metal `matvec_rows` never gated against the step |
| `CausalLm` (`lm.rs`) | superseded by `Target` (its `prefill`/`step`/`mark`/`rollback` are a subset) | used by tests only; becomes the tiny-model test double |

### What the Qwen family is missing

- **CUDA, multi-row verify: present, two kinds.** 4E's chain verify carries `P4V_KMAX = 4` rows (k <= 3), bit for bit
  with 4E, at 0.74 of a token a row on 2026-11-08 (*measured*, `spec-final-2026-11-08.txt`, before v9). The tree pass
  carries 16 rows for 1.728 tokens of 4E (*measured*, `verify-tree-n11-2026-11-10.txt:74`), but its greedy is not 4E's.
  The tree pass serves the 4B only (ETAT section 2). Missing: a `rows` that commits immediately (the tree pass defers
  the move to the next launch; the impl must hold it), and priors for 4 and 16 rows.
- **Metal: no verify pass.** The Rust Metal engine has a rows matvec for prefill; nothing says row r equals the step.
  First a host gate (rows logits against steps, bit for bit) on the Mac at 0 $; without it, Metal Qwen gets
  `max_rows = 1` and no speculative gain. The served Mac 4B is the MLX door, outside this engine.
- **CPU: rows exist** (`fused_cpu.rs:286`, `PREFILL_ROWS`), identity unknown; same gate.
- **A drafter.** The copy source is free and needs nothing. A head: DFlash on the 4B (public, x2.30 GSM8K on the tree
  pass, *measured*, but 4.87 b/param and set aside by the operator on 2026-11-11), the 0.6B (closed). No drafter for
  8B and 14B. So for Qwen the copy source with its gate is the only drafter that keeps 2.73 b/param.

## 3. Where the engine lives

**In `llvq-llm`, as a new module `llvq_llm::decode`**, not in `llvq-runtime` and not in a new crate.

- The implementations of `Target` (Qwen3 + `Decoder`, Inkling) and of the head sources live in `llvq-llm`. The
  benches that must run the served loop (`inkrun`, `specrun`, `specbench`, `inkgsm`, `gsm8k`) are `llvq-llm`
  binaries, and `llvq-llm` cannot depend on `llvq-runtime`. Putting the loop in the runtime would recreate the
  bench/serve split the repository has fought twice already (`session.rs:1-5`, `repl.rs:1-6`: "two copies of a loop
  are two loops").
- The module is host logic only: no `unsafe`, no device type, `candle_core::Result` or `anyhow`. It obeys the rules
  of CLAUDE.md as it stands. It does not belong in a core crate: the five core crates are the lattice and the format.
- A new dependency-free crate (`llvq-decode`) would let `llvq-cuda::spec_loop` share the gate and the stats without a
  candle dependency. Not worth a crate now: `spec_loop` is the tree loop and keeps its own form (section 5).
- `llvq-runtime` keeps HTTP, store, library, tool formats, and becomes the owner of **one** worker:
  `Worker<M: Target>` (today's `inkling.rs:960-1409`, generalised), with a per-family `ChatFormat` (render, turn
  parser, tool format: `tools.rs` already has the seam). `engine.rs`'s Qwen worker and `Session` move behind it.
  The batch engine (`LLVQ_BATCH`, `engine.rs:58-208`) stays Qwen-only and outside `Target`: it is a different
  object (many sequences, no cache across turns).

How the binaries collapse:

| binary | becomes |
|---|---|
| `llvq run` / `llvq serve` | the only interactive front end, both families, speculative opt-in by config |
| `chat` (149), `metalrun chat` | thin front ends of `decode` through `Session`, or retired in favour of `llvq run` |
| `inkchat` (489) | thin front end, or retired in favour of `llvq run --local` |
| `specrun` (557), `specbench` (750), `inkrun --spec` (347 of 2,363), Mac `inkspec` (342) | **one** bench, `specbench`, generic over `Target`: arms plain / k / auto x sources, rotated rounds, token gate against plain, one JSON dump, one prompt format |
| `fusedrun`, `vtreebench`, `inkrun` (all but `--spec`), Mac `inkverify`, `inkcpu`, `dflashcheck` | stay benches: they measure kernels and identity of one family |

## 4. Migration plan

Every step: `cargo test` and `cargo clippy --all-targets` green, no `.cu` or `.metal` source touched unless stated,
so the six NVRTC units keep their sha256 (glue 83b2073f, phase-1 glue e7013f96, attn 52fcac0a, attn q8 bd8772a9,
attn rows cc33d1d4, draft b1702bfa) by construction; the check is `git diff --stat -- llvq-llm/kernels` empty plus
the host composition digest the preregs already use. Token identity is checked on the prompt files the journals
used: Inkling `--spec-prompts` set (reasoning, code, chat, edit; the copy-gate job's file), Qwen
`ops/data/spec-prompts-v1.jsonl` and `ops/data/spec-gsm8k-200.jsonl`.

| # | step | files touched | lines (estimated) | proof nothing changed | card | effort |
|---|---|---|---|---|---|---|
| 0 | Reconcile the two Inkling loops before the Mac branch merges: one `copy.rs` (this branch's, which has the gate), one rule (CUDA's `auto_loop`; the Mac `AutoState` rule kept as a second `Policy` variant only if a measurement asks for it), one `GenOut` | Mac branch `spec.rs`, `copy.rs`, `inkspec.rs` | -300 to -450 on the branch | Mac `inkspec ident`: tokens equal to plain on the branch's prompts, before and after | no, 0 $ | 1 d |
| 1 | Create `llvq_llm::decode`; move `copy.rs`, `kept`, `first_max`/`host_picks`, `GenOut`, `AutoK`, `DraftSource`, `Costs`, `auto_loop`; `pub use` from the old paths so no caller changes | `inkling/{spec_auto,copy,spec_cuda,draft}.rs`, new `decode/` | ~700 moved, ~650 test lines moved, 0 deleted | the moved unit tests pass unchanged (fake-model `auto_loop` tests, copy tests); clippy | no | 0.5 d |
| 2 | Replace `ROWS_PRIOR: [f64; ROWS_MAX+1]` by `Target::rows_prior` and `ROWS_MAX` by `max_rows()`; Inkling returns today's constants | `decode/auto.rs`, `inkling/spec_cuda.rs` | ~40 | same tests; a test that Inkling's prior table equals the old constant | no | 0.5 d |
| 3 | Split `AutoTarget` into `Target` + `DraftSource`; `CudaTarget` -> `impl Target for InklingCuda`, `Drafter` -> `impl DraftSource`; `greedy_drafted` becomes `decode(.., Policy::Fixed(k))` only if its chain is the head's `next_head` chain (it calls `Drafter::draft`, a block path: compare, else keep it as is) | `decode/`, `inkling/spec_cuda.rs`, `inkling/draft.rs`, `bin/inkrun.rs` | ~250 changed, ~100 deleted | fake-model tests; then one card run of `inkrun --spec` arms plain, auto, auto-copy-gate+head on the copy-gate prompt file: tokens and `pass_log` (rows, kept) equal to the 2026-12-12 dumps | L4, about 0.3 $ | 1.5 d |
| 4 | Qwen: `lookup_draft` -> `decode::copy::propose`; `speculative_greedy` and `lookup_greedy` -> `decode` with `impl Target for Qwen4eChain` (`rt.decode`, `rt.verify`, `set_len`), `LookupPolicy` kept as `Policy::Fixed` plus probe | `speculative.rs`, `served_decode.rs:202-315`, `bin/specrun.rs` | ~200 deleted, ~120 added | host: property test `lookup_draft == propose` on random texts before deletion; toy-model tests of `speculative.rs` (moved); card: `specrun lookup` tokens equal to 4E's greedy on spec-prompts-v1, as before | L40S, about 0.5 $ | 1.5 d |
| 5 | **First benefit for Qwen.** `specrun`/`fusedrun` arm `auto` with source `copy-gate` on 4E's chain verify, 4B/8B/14B, bit for bit with 4E | `bin/specrun.rs`, a prereg | ~80 | token identity with 4E on spec-prompts-v1 + an edit set; prereg timestamped first | L40S, about 1 $ | 1 d |
| 6 | Runtime: one `Worker<M: Target>`; `TurnLm` folds into `Target`; Qwen's `Session` behind it; a served config field `"speculative": {"k": "auto", "source": "copy-gate+head"}`, absent = plain, refused under sampling | `llvq-runtime/src/{engine,inkling}.rs`, `session.rs`, `configs/` | -600 to -900 (two request paths become one) | runtime tests on the tiny Qwen3 and the scripted `Noisy` model unchanged; Inkling greedy answers identical spec on and off (CUDA, Mac) | L4, about 0.5 $ | 3 d |
| 7 | Inkling Metal behind `Target` (`forward_rows_exact`, deferred rows) after the branch merges; Qwen Metal and CPU rows-identity gate (rows logits against steps), `max_rows` raised only if it passes | `inkling/` Mac verify, `fused_metal/port.rs` test | ~150 | `inkspec ident`; new host gate | no, 0 $ | 2 d |
| 8 | Qwen tree pass as a `Target` (`OwnGreedy`, 16 rows, deferred move inside), copy-gate + auto on it | `persist4e_cuda/tree_launch.rs`, `decode/` | ~200 | tokens equal to the tree pass's own greedy (`specbench` null-drafter arm), as SP8 checked; needs the operator's go on serving `OwnGreedy` | L40S, about 2 $ | 3 d |
| 9 | Collapse the benches: `specbench` generic; `inkrun --spec`, `specrun`, Mac `inkspec` deleted; one prompt format (JSONL with `ids` or `prompt`) | bins, `spec_prompts.rs` | -1,200 to -1,500 | each family's last dumps reproduced by the generic bench (tokens, arms, round order) | L4 + L40S, about 1 $ | 2 d |

Total: about 16 days, about 6 $ (*estimated*), steps 0 to 4 at about 0.8 $.

### What Qwen can expect, and when

- **Step 5 (first benefit, bit for bit with 4E).** Copy-gate on the 4-row chain verify. Inputs: 0.74 of a token per
  extra row (2026-11-08, pre-v9, *measured*); plain lookup without gate read x0.92 to x0.96 on chat, code, summary and
  x1.108 on retrieval at 4B (*measured*, `spec-final-2026-11-08.txt`, ETAT section 6). The gate turns the losses into
  x1.000 (it stays closed: Inkling x1.000 on reasoning, x0.996 to x1.027 elsewhere, *measured*,
  `inkling-copy-gate-2026-12-12.txt:75-87`). On an edit at copy acceptance 0.9, a 4-row pass costs 1 + 3 x 0.74 = 3.22
  steps for 3.44 tokens. **Estimated: x1.00 off-edit, x1.03 to x1.11 on edit and retrieval**, 0 bytes, 2.73 b/param.
  Small, but it removes the reason lookup was closed (losses off-edit) and costs one day once steps 1 to 4 land.
- **Step 8 (tree pass).** 16 rows for 1.728 steps. Inkling's gated copy copied 735 of 1,279 tokens on the TypeScript
  edit (*measured*); a copy pass that keeps 6 drafts on the tree pass delivers 7 tokens for about 1.4 to 1.7 steps.
  **Estimated: x1.5 to x2.5 on whole-file edits at 4B, x1.00 elsewhere, at 0 bytes**, against DFlash's x1.09 to x2.30
  at 4.87 b/param. Gated by the identity decision (OwnGreedy) and 4B-only.
- **Step 6 for Inkling users.** The gains measured in benches reach `llvq serve`: x1.865 reasoning, x1.435 code,
  x1.163 chat over plain on the L40S under q8+five, x2.555 on the edit with the gate (*measured*,
  `inkling-nuit-cuda-2026-12-12.txt:244`, `inkling-copy-gate-2026-12-12.txt:90`). That is the largest delivered
  benefit of the whole plan, and it is Inkling's, not Qwen's.

## 5. Risks, and what not to generalise

Risks.

- **The hot path.** The per-token loop must stay generic over `T` (monomorphised). One `&dyn Fn` gate a pass (already
  there) and one `dyn DraftSource` call a draft are host calls beside a device pass of 10 to 30 ms. A `dyn Target` in
  the loop would be cheap too, but it blocks associated types (`Taps`); keep it static.
- **Process-wide switches.** Inkling's levers are globals read at each launch (`fused_cuda::set_rows_wide`,
  `set_moe_rows_union`, `p1::store`, `attn_q8::set_on`, Mac `set_defer_rows`, `set_taps`; `inkrun.rs:1618-1641`). A
  generic engine that serves two models in one process (the runtime loads several) cannot carry them. They must become
  fields of the model or of its `Target` impl before step 6, or two loaded models fight over one switch. This is the
  largest hidden cost of the plan.
- **Identity is per verifier, not per engine.** `Exactness` must be in every dump and every config; the runtime must
  refuse to call an `OwnGreedy` target "lossless". Else the tree pass slips into the served path under the Inkling
  contract, which is what the operator stopped on 2026-11-15.
- **Priors are card- and model-specific.** `ROWS_PRIOR` is the L4 Inkling estimate; on Qwen's tree pass a 16-row
  pass costs 1.73 steps, far below it. A wrong prior makes the first passes of every answer choose wrong; the rule
  recovers (`Costs::fit`), but short answers pay. Priors come from `Target::rows_prior`, from the model's journal.
- **Two unmerged branches.** The Mac branch rewrote the same loop. Step 0 first, or the refactor merges a conflict
  into a generic module.
- **Greedy only.** 4E keeps its argmax on the card, and the lossless loops are greedy. Sampling stays on the plain
  path; `Policy` is refused above temperature 0, as `check_served_chat` refuses 4E today.

Not generalised, with the reason.

- **Draft head architectures** (Inkling MTP block drafter, DFlash, the 0.6B): each reads its target's taps in its own
  layout. They implement `DraftSource<T>` for one `T`; nothing of their insides is shared.
- **Tree drafting and tree verify.** Inkling's tree replay gives at most +0.7 % on reasoning, +7.1 % at a ceiling
  (*computed*, `inkling-tree-replay-2026-12-12.txt`). The tree stays a Qwen-4B verifier that receives chains.
- **Phase-1 levers, expert routing, MoE rows modes (`slot`, `union`, `wide`, `shared`).** Their gain is the experts'.
- **`attn_q8`.** It quantizes Inkling's BF16 attention weights; Qwen's are already Tetra codes. Qwen's int8 lever is
  the KV cache (`kvq.rs`), a different object.
- **4E, the chain prefill, the batch engine.** Qwen shapes, Qwen kernels.
- **The prefix-cache byte format** (`snapshot.rs`). The trait carries `save_state`/`load_state`; each model keeps its
  own format and version.
- **Chat templates.** A hook (`ChatFormat`) only; the template bodies (`inkchat.rs`, `chatfmt.rs`) are each model's.
- **`CausalLm`.** Not extended: it becomes the test double for tiny models, or is retired once `Target` covers it.
