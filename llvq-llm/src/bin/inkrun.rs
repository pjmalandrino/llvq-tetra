//! `inkrun`: Inkling 2 Mini generating in this engine, with its experts
//! resident in lattice codes, on CPU, Metal or CUDA. One JSON report.
//!
//! ```text
//! inkrun --config D/textonly/config.json --checkpoint D/textonly/model.safetensors \
//!        --layers D/layers --tokens prompt32.json --device cuda --out report.json \
//!        [--n 32] [--resident verified|none] [--require-layers 24] \
//!        [--logits-out logits.f32] [--prompt-key ids] [--prompt-len 600]
//! ```
//!
//! The dense weights (attention, router, convolutions, norms, head) come from
//! `--checkpoint`, the native file or its text-only copy without experts
//! (`D/textonly/model.safetensors`, 646 tensors, the same names). The experts
//! of every layer of `--layers` whose `Lxx/VERIFIED` exists are made resident
//! on the device from their codes: through `inkling::resident` on Metal,
//! `inkling::resident_cuda` on CUDA. A layer without `VERIFIED` keeps its
//! native experts, decoded on the host at every call, which needs the native
//! checkpoint; `--require-layers` refuses the run before any token when fewer
//! layers would be resident. On the CPU nothing is resident.
//!
//! `--tokens` is a JSON object: `prompt` (token ids) and optionally
//! `reference` (token ids to compare the generation with). The generation is
//! greedy through `CausalLm`: one prefill, then one step a token.
//! `--prompt-key` names another array of the same file as the prompt (the
//! `ids` of a WikiText window, for a longer one), and `--prompt-len` keeps its
//! first tokens.
//!
//! `--phases K` splits the wall time of the first `K` steps by part
//! (`inkling::layers::phases`): the device is drained at every boundary, so
//! those steps run slower; the steps after them run untimed and give the
//! total the split is read against.
//!
//! `--attn-chunk N` reads a prompt's attention scores `N` query rows at a
//! time (default 512, `0` for one score tensor whatever the prompt).
//! `--prefill-chunk N` reads every prompt of the run `N` tokens a call of
//! `Inkling::forward` (`Inkling::forward_pieces`), each piece appended to the
//! cache before the next; a lone last token joins the piece before. Default
//! `0`: one call, the behaviour before. It bounds every transient of a prompt
//! call by `N` rows. Not meant to be bit for bit one call: compare the
//! `--logits-out` bytes of the two arms. Refused with `--routing-out`.
//! `--kv-window bounded` (or `bounded=S`) bounds the sliding slots of every
//! cache of the run: each keeps the last `window + S` positions it has seen
//! (`S` = 256 by default) in buffers of `window + 2 S`, the full slots every
//! position (`Inkling::set_kv_window`). Default `full`, the behaviour before.
//! Not meant to be bit for bit on the candle scores (a shorter softmax row);
//! the one-row score kernel reads the same keys. A rollback deeper than `S`
//! is refused by name, so `--rollback-gate on` fails on a prompt whose half
//! is longer than `S`. The report gives the buffer positions allocated.
//! `--peak-probe` drains the device after every layer visit and keeps the
//! largest allocated size it reads there (Metal only), the peak the report
//! gives beside the four fixed points.
//!
//! `--rollback-gate on` runs, before the generation, the gate of the cache
//! mark: the prompt cut in halves `a` and `b`, `x` the reversed `b`;
//! prefill(a), mark, prefill(x), rollback, prefill(b) and two greedy steps,
//! against prefill(a), prefill(b) and the same steps, bit for bit.
//!
//! `--routing-out <file>` runs the prefill through `Inkling::forward` with
//! the visits recorded (the same operations; the record only keeps handles)
//! and writes, per visit and prompt token, the experts chosen and the margin
//! of the 8th over the 9th, as JSON.
//!
//! `--prefill-rows N` sets the prompt rows one launch of the resident
//! lattice kernel takes (default 8, the f32 rows kernel; 1 for one matvec a
//! row, the path before plan item P1). Metal only; each row is bit for bit
//! the one-row matvec's either way.
//!
//! `--head int4 --head-table <unembed.q4g64.llvqraw>` runs the head through
//! the int4 g64 table on Metal and never puts the BF16 output rows on the
//! device (plan item D4). `--head bf16` is the default.
//!
//! `--glue candle|fused` chooses the small steps of a one-row visit: candle's
//! operations (default) or the fused glue kernels (Metal only, class B). A
//! prompt of several rows runs candle's either way.
//!
//! `--attn candle|fused` chooses, at load, the attention products of a
//! one-row visit: candle's operations on f32 matrices (default), or the
//! kernels of `inkling::attn_dense` on the matrices held once in BF16 (Metal
//! only, class B); a prompt of several rows then widens one layer's matrices
//! for its call. It composes with both values of `--glue`. `fused+scores`
//! also runs the scores of the row over the cache in one launch
//! (`inkling::attn_scores`), reading the keys and values in place.
//!
//! `--routing device|host`: with the fused glue, a one-row visit hands its
//! routing to the experts on the device (default), or reads it back to the
//! host first as before. Same logits, bit for bit; `host` is the reference.
//! A run that dumps its routing reads it back in either case.
//!
//! `--attn-bias host|device`: a prompt's score bias built from host tables
//! (default) or by `inkling::attn_bias` on the device (CUDA and Metal), the
//! same bits.
//!
//! `--attn-window full|narrow`: a sliding layer's scores over every key the
//! slot holds, the keys outside the window masked (`full`, the default and the
//! reference), or each chunk of rows over the keys its rows see
//! (`layers::set_window_scores`, prereg `inkling-fenetre-2026-11-27`). Not
//! meant to be the same bits; the runtime has no such switch.
//!
//! `--moe-rows chunk|batch`: a prompt's rows through the resident experts one
//! expert and one chunk at a time (`chunk`, the default and the reference), or
//! one launch a step for every (token, expert) pair of a layer (`batch`).
//! CUDA and Metal (`resident::forward_rows_batched`); meant to be the same bits.
//!
//! `--moe-down sg|serial` (Metal): the fused one-row MoE call's `down` one
//! simdgroup a slot or one simdgroup a row over the slots. Unset, the
//! runtime's default (`fused_metal::MOE_DOWN_SG_DEFAULT`). The same bits
//! (`tests/inkling_decode_kernels.rs`).
//!
//! `--moe-act fused|candle`: the activation between the launches of a
//! resident layer's one-row experts in one launch (default), or through
//! candle's operations as before. Same bits; `candle` is the reference.
//!
//! `--kernel-times on`: on CUDA, every kernel timed on its own between two
//! drains of the stream, summed by name over the decode steps
//! (`kernel_times` in the report). The step time of such a run is not a
//! step's time.
//! `--events on|off`: on CUDA, `off` turns cudarc's event tracking off before
//! anything is uploaded, as the served door of the Qwen3 path does: two events
//! an allocation and one a use order nothing on one stream. Default `on`, the
//! protocol of every run before 2026-11-23. Refused on another device.
//! `--moe four|one`: on CUDA, the routed experts of a one-row visit in four
//! launches (`kernels/moe_tetra.cu`, default) or one expert at a time, as
//! before. Meant to be the same bits; `one` is the reference.
//!
//! `--routing-steps-out <file>` records the routing of every decode step
//! (each step runs through `Inkling::forward` with its visits recorded):
//! per step and visit, the experts and the margin of the 8th over the 9th.
//!
//! `--score-from N` reads the `--prompt-key` array as a text to score and
//! generates nothing: prefill of its first `N` tokens, then one-row steps fed
//! the true tokens to its end; every position from `N - 1` on scores the next
//! true token. `--score-prompt on` scores every position of one prefill of
//! the whole array instead (all logits of the prompt path). Both write the
//! negative log-likelihood of each scored position (f64, from the f32
//! logits read back, log-sum-exp on the host) to `--nll-out` as JSON.
//!
//! `--save-at N --state-file <file>` cuts the prompt's read at `N`, a
//! multiple of `--prefill-chunk`: the first `N` tokens are read, the cache's
//! state is written to the file (`inkling::snapshot`), loaded into a new cache
//! made by the model, and the rest of the prompt is read on that one (plan
//! item P7, the prefix cache of `llvq serve`). The logits are meant to be
//! those of the read without the cut, bit for bit; the report gives the
//! file's bytes and the seconds of the write and of the load, inside the
//! prefill's time.
//!
//! `--p1 LIST`: on CUDA, the levers of phase 1 of the decode step
//! (`llvq_llm::inkling::p1`, `proofs/preregistration-inkling-phase1-2026-12-11.md`):
//! `none` (the default, the served path), `five` (`p1::FIVE`), or lever names joined by
//! `+`. Each is meant to keep every bit. `--p1-ab R` times arms in one
//! process: `base`, each lever alone, then `five`, or
//! the masks of `--p1-arms A,B,...` (each a `--p1` list; `base` is always
//! first), the order rotated by one arm each round. The report gives each
//! arm's round medians and their range, the per-round ratio of base's
//! median step over the arm's, and whether every arm wrote the logits of
//! round 0 of `base`, byte for byte.
//!
//! `--attn-q8 on`: the attention rows in int8 g64 (lever L1,
//! `inkling::attn_q8`). With `--attn candle`, every matrix through its int8
//! round trip in f32 (the Mac reading of 2026-12-11). With `--attn fused` or
//! `fused+scores` on CUDA, the dense kernels read the int8 codes and pairs
//! (`kernels/ink_attn_q8.cu`) and the BF16 buffers are dropped: the memory
//! of the candidate served form. Both print the SHA-256 of the decoded values
//! in one order, the Mac's `d4cb2bf2...` on the native file.
//! `--q8-ab R` (CUDA, dense attention): both forms held, the BF16 arm (`base`)
//! and the int8 arm (`q8`) alternated round by round as `--p1-ab` does,
//! `--p1 LIST` applied to both. The report gives each arm's round medians,
//! their ranges, the per-round ratio of base's median step over q8's, the
//! greedy tokens of round 0 of each arm and their first difference, whether
//! each arm repeats its own round 0 logits in every round, and the bytes the
//! int8 kernels read a token. `--q8-kl FILE` adds a teacher-forced pass of
//! both arms on the `ids` array of FILE: prefill of `--q8-kl-from` tokens
//! (default 32), then `--q8-kl-n` (default 300) one-row steps fed the true
//! tokens, each arm on its own cache, and per position the KL divergence of
//! q8 from base (f64, on the logits as the step returns them), the largest
//! |logit difference| and the top-1 agreement.
//!
//! `--glue-sums chain|tree` (shared with `llvq serve`, CUDA, fused glue): the
//! glue's float sums in the served chain order or as the fixed trees of
//! `kernels/ink_glue_tree.cu` (`Levers::glue_tree`, class B), for every mode.
//! `--glue-ab R` alternates the two orders round by round as `--q8-ab` does
//! the attention forms, the chain arm (`chain`) then the tree arm (`tree`),
//! each from the same load, and reports the same fields. `--glue-kl FILE`
//! adds the teacher-forced pass of `--q8-kl` on the two orders
//! (`--glue-kl-from`, default 32; `--glue-kl-n`, default 300), each step run
//! with its visits recorded so the report counts, per visit, the routings
//! whose set of experts differs between the orders (`expert_flips`), with the
//! chain order's margin at each flip.
//!
//! Composition (night integration of 2026-12-12). `--attn-q8 on` and `--p1 LIST`
//! compose with each other and with `--spec R` and `--rows-ab R`. The rows step
//! reads the int8 attention through `kernels/ink_attn_rows_q8.cu`, whose rows
//! equal the one-row int8 kernels byte for byte on the host replay. The phase 1
//! levers switch one-row launches only, except `rotreg`, which the rows' down
//! rotation reads under `--rows-levers on` (and the `o` arms of `--rows-ab`). The token
//! gate of `--spec` is always against plain decode under the same switches.
//!
//! `--draft-levers old,prep[,fused]` (with `--spec` and `--spec-auto`) adds one
//! auto arm a path of the block drafter after the first (`auto-prep`,
//! `auto-fused`; `auto` is `old`), rotated with the other arms round by round in
//! the same process, and a lever check in round 0: a plain decode of every
//! prompt that drafts the drafter's longest chain at every position with each
//! path, each on its own context, and compares tokens and probability bits with
//! `old`'s (`draft_identical`), the drafting and the commits under the kernel
//! profile (`draft_census`). The report gives every lever arm's ratio to `auto`
//! round by round. Off (the default), no arm and no check: the run is the one
//! it was.
//!
//! `--draft-path old|prep|fused` (with `--spec` and `--spec-auto`, not with
//! `--draft-levers`) sets the drafter's path of every arm that drafts, `old`
//! by default: no arm is added and no lever check runs, so `plain` and
//! `auto` on `fused` are timed alone, under the same token gate. The report
//! names the path (`draft_path`).
//!
//! `--draft-prealloc on|off` (with `--spec`) writes the drafter's context into preallocated buffers instead of
//! concatenating at every commit (audit S24), for every drafted arm; off by default. The same values; the report
//! names it (`draft_prealloc`).
//!
//! `--device-pick on|off` (with `--spec`) picks every greedy token of the spec arms on the card
//! (`Levers::device_pick`, `kernels/ink_pick.cu`): one u32 a row read back instead of the row of logits. Off by
//! default; the same tokens, which the arms' gate checks. The report names it (`device_pick`).
//!
//! `--spec-draft head,copy,copy+head,copy-follow,copy-follow+head` (with
//! `--spec` and `--spec-auto`) names the draft sources of the auto arms: `head`
//! is the block drafter, the `auto` arm as it was; each other source adds one
//! auto arm (`auto-copy-follow`, ...) whose passes first verify tokens copied
//! from the prompt and the text emitted so far (`decode::copy`, up to
//! `ROWS_MAX - 1` a pass), then fall back to the head (`+head`) or to a plain
//! step (`decode::auto`). Same token gate, same rows pass. The report
//! gives every such arm's ratio to `auto` round by round and its copied passes.
//! Absent, or `head` alone: no arm is added, the run is the one it was. A
//! prompt file may hold prompts of kind `edit` beside reasoning, code and chat.
//! `copy-gate` and `copy-gate+head` are `copy-follow` and `copy-follow+head`
//! behind the copy gate (`decode::copy::CopyGate`): a copy is verified only
//! once the text has followed its source for 64 tokens, until 3 copied passes
//! in a row keep nothing; closed, the pass is the head's. The report counts
//! the gate's openings (`gate_opens`).
//!
//! `--logits-out` writes the f32 logits of the prefill's last position and
//! of every step, as read back by the greedy choice: raw little-endian f32,
//! one row of `vocab` values a position, prefill first, no header. The
//! report gives the row count and the vocabulary. The class A gates compare
//! two such files byte for byte.
//!
//! Every cache of a run reserves, before its prompt, the positions the run
//! appends to it: the prompt plus `--n`. The key and value buffers are then
//! allocated once and never grow by half. The values do not change.
//!
//! The report carries the tokens, the prefill and per-step seconds (each step
//! ends on reading its logits back to the host, which waits for the device),
//! the top-1 minus top-2 logit of every step (to read a divergence against a
//! near-tie), the lattice kernel launches a token (rotations and Tetra
//! matvecs only; candle's own launches are not counted), the device memory
//! (CUDA: the driver's total minus free, before the load, after the dense
//! load, after the experts, at the end; Metal: the device's allocated size),
//! the resident layers and their upload costs, and the comparison with the
//! reference. It exits non-zero only on an error; a token difference is a
//! reading, written in the report.

// The report is one json! literal; its fields outgrew the default macro recursion depth.
#![recursion_limit = "256"]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use serde_json::{json, Value};

use llvq_llm::inkling::layers::phases;
use llvq_llm::inkling::Inkling;
#[cfg(llvq_cuda)]
use llvq_llm::inkling::RowsLevers;
use llvq_llm::lm::CausalLm;

use llvq_llm::decode::{AutoK, AutoRule, Calibrated};
/// The most rows `--rows-ab` reads in one call: the block of the draft head.
use llvq_llm::inkling::ROWS_MAX;

struct Args {
    config: PathBuf,
    checkpoint: PathBuf,
    layers: PathBuf,
    tokens: PathBuf,
    device: String,
    out: PathBuf,
    n: usize,
    resident: bool,
    require_layers: usize,
    logits_out: Option<PathBuf>,
    prompt_key: String,
    prompt_len: Option<usize>,
    phases: usize,
    attn_chunk: Option<usize>,
    prefill_chunk: usize,
    kv_slack: Option<usize>,
    peak_probe: bool,
    rollback_gate: bool,
    routing_out: Option<PathBuf>,
    prefill_rows: usize,
    head_table: Option<PathBuf>,
    embed_tables: Option<PathBuf>,
    alternate: Vec<Vec<String>>,
    alt_block: usize,
    glue: llvq_llm::inkling::GlueKind,
    attn: llvq_llm::inkling::AttnKind,
    routing_on_device: bool,
    moe_act: bool,
    moe_rows_batch: bool,
    moe_down_sg: Option<bool>,
    prefill_phases: bool,
    attn_bias_device: bool,
    attn_window_narrow: bool,
    /// Measurement only: the attention matrices through their int8 g64 round trip ([`Inkling::round_attention_q8`]).
    attn_q8: bool,
    /// The int8 attention four weight rows a warp (`--attn-quad on`, `Levers::attn_quad`): the same bits.
    attn_quad: bool,
    q8_ab: Option<usize>,
    q8_kl: Option<PathBuf>,
    q8_kl_from: usize,
    q8_kl_n: usize,
    /// The order of the glue's sums (`--glue-sums`, `Levers::glue_tree`).
    glue_sums: llvq_llm::inkling::GlueSums,
    glue_ab: Option<usize>,
    glue_kl: Option<PathBuf>,
    glue_kl_from: usize,
    glue_kl_n: usize,
    moe_four: bool,
    routing_steps_out: Option<PathBuf>,
    events_off: bool,
    kernel_times: bool,
    score_from: Option<usize>,
    score_prompt: bool,
    nll_out: Option<PathBuf>,
    save_at: Option<usize>,
    state_file: Option<PathBuf>,
    p1: u32,
    p1_ab: Option<usize>,
    p1_arms: Option<Vec<u32>>,
    rows_ab: Option<usize>,
    spec: Option<usize>,
    spec_prompts: Option<PathBuf>,
    mtp: Option<PathBuf>,
    mtp_config: Option<PathBuf>,
    spec_k: Vec<usize>,
    /// `--spec-k` named `auto`: its rule, `AutoK::TUNED` or `--spec-auto`.
    spec_auto: Option<AutoK>,
    /// `--spec-trace K`: an arm that decodes plainly and records the drafter's chain of K at every position.
    spec_trace: Option<usize>,
    spec_max_new: usize,
    spec_per_kind: usize,
    spec_dtype: String,
    spec_moe: String,
    contexts: Vec<usize>,
    rows: Vec<usize>,
    rows_kinds: Vec<char>,
    /// `--rows-levers on`: the rows passes of `--spec` take the night's rows
    /// levers (`RowsLevers::once`): the int8 attention rows
    /// dequantized once a chunk, and `rotreg` in the down rotation under `--p1`.
    rows_levers: bool,
    /// `--draft-levers old,prep,fused`: the drafter's paths timed and checked under `--spec` (`old` first).
    draft_levers: Vec<llvq_llm::inkling::draft::DraftLever>,
    /// `--draft-path old|prep|fused`: the drafter's path of every drafted arm, with no arm added (default `old`).
    draft_path: llvq_llm::inkling::draft::DraftLever,
    /// `--draft-prealloc on|off`: the drafter's context in preallocated buffers for every drafted arm (audit S24),
    /// off by default (each commit concatenates, as every published figure ran).
    draft_prealloc: bool,
    /// `--device-pick on|off`: the greedy picks of the spec arms on the card (`Levers::device_pick`), off by default
    /// at the bench's door (`inkling::options::defaults`).
    device_pick: bool,
    /// The pass levers shared with `llvq serve` (`--fused-commit`, `--fold-packs`): every rows pass of `--spec` and `--rows-ab`
    /// runs under them, every arm alike. All off by default.
    pass: llvq_llm::inkling::PassLevers,
    /// `--experts-lead on|off`, shared with `llvq serve`: each routed expert decoded once for the slots naming it
    /// (`Levers::experts_lead`), in the one-row step and in the wide rows passes. CUDA under `--moe four` only; off by
    /// default.
    experts_lead: bool,
    /// The options shared with `llvq serve`, resolved, in one line.
    options_line: String,
    /// `--spec-draft head,copy-follow,...`: the draft sources of the auto arms; the sources other than `head`, each
    /// an arm beside `auto` (empty: none).
    spec_draft: Vec<llvq_llm::decode::Sources>,
    /// `--drafter head|dflash2|head,dflash2`: the drafters of the drafted arms of `--spec` (default the head alone).
    /// Both: every drafted arm of the head gets a DFlash2 twin (`df-` before its name), timed in the same rounds.
    drafter_head: bool,
    drafter_dflash2: bool,
    /// `--dflash2 <dir>`: DFlash2's `model.safetensors` and `config.json`.
    dflash2: Option<PathBuf>,
    /// `--spec-tokenizer <tokenizer.json>`: the text of every plain generation of round 0 in the report (`text`, special
    /// tokens skipped), for a job to set beside a server's answer.
    spec_tokenizer: Option<PathBuf>,
    reps: usize,
    /// `--check-args on`: the command line parsed and checked by `parse`, the mode and the resolved options printed,
    /// nothing read or loaded, exit 0. For a card job's dry run on another machine.
    check_args: bool,
}

/// A comma-separated list of counts, or nothing.
fn list(v: Option<String>, k: &str) -> Result<Vec<usize>> {
    match v {
        None => Ok(vec![]),
        Some(v) => v.split(',').map(|x| x.parse::<usize>().with_context(|| format!("--{k} {v}"))).collect(),
    }
}


fn usage() -> ! {
    eprintln!(
        "usage: inkrun --config <config.json> --checkpoint <model.safetensors> --layers <D/layers> \
         --tokens <tokens.json> --device cpu|metal|cuda --out <report.json> [--n 32] \
         [--resident verified|none] [--require-layers N] [--logits-out <file>] [--prompt-key <key>] \
         [--prompt-len N] [--phases K] [--attn-chunk N] [--prefill-chunk N] [--kv-window full|bounded[=S]] [--peak-probe on] \
         [--rollback-gate on] [--prefill-rows 1|2|4|8] [--head bf16|int4 --head-table <file>] \
         [--glue candle|fused] [--attn candle|fused|fused+scores] [--routing device|host] [--moe-act fused|candle] [--moe four|one] [--moe-rows chunk|batch] [--moe-down sg|serial] [--attn-bias host|device] [--attn-window full|narrow] [--attn-q8 off|on] [--q8-ab R [--q8-kl FILE [--q8-kl-from N] [--q8-kl-n N]]] [--glue-sums chain|tree] [--glue-ab R [--glue-kl FILE [--glue-kl-from N] [--glue-kl-n N]]] [--prefill-phases on] [--events on|off] [--kernel-times on|off] [--routing-steps-out <file>] [--score-from N | --score-prompt on] \
         [--nll-out <file>] [--save-at N --state-file <file>] [--p1 LIST] [--p1-ab R [--p1-arms A,B,...]] \
         [--rows-ab R [--contexts 500,4000] [--rows 1,2,3,4,8] [--rows-kinds f,u,w,s,o] [--reps 3]] \
         [--spec R --spec-prompts <file> --mtp <mtp.safetensors> --mtp-config <file> [--spec-k 3,5,7,auto] [--spec-auto 5,0.8,0[,0,8,0[,0[,1]]]] [--spec-trace 7] [--spec-max-new 200] [--spec-per-kind 1] [--spec-dtype bf16|f16|f32] [--spec-moe slot,union,wide,shared|both] [--rows-levers on] [--draft-levers old,prep,fused] [--draft-path old|prep|fused] [--draft-prealloc on] [--device-pick on] [--fused-commit on] [--fold-packs on] [--rows-max 8|16] [--attn-quad on] [--experts-lead on] [--spec-draft head,copy,copy+head,copy-follow,copy-follow+head,copy-gate,copy-gate+head] [--drafter head|dflash2|head,dflash2 --dflash2 <dir>] [--spec-tokenizer <tokenizer.json>]] [--check-args on]"
    );
    std::process::exit(2)
}

fn parse() -> Result<Args> {
    let mut a: std::collections::HashMap<String, String> = Default::default();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let Some(name) = k.strip_prefix("--") else { usage() };
        let v = it.next().unwrap_or_else(|| usage());
        if a.insert(name.to_string(), v).is_some() {
            bail!("--{name} given twice");
        }
    }
    let build = match a.get("device").map(String::as_str) {
        Some("cuda") => llvq_llm::inkling::options::Build::Cuda,
        Some("metal") => llvq_llm::inkling::options::Build::Metal,
        _ => llvq_llm::inkling::options::Build::Cpu,
    };
    let mut take = |k: &str| a.remove(k);
    let need = |v: Option<String>, k: &str| v.ok_or_else(|| anyhow::anyhow!("--{k} is required"));
    // `--spec-k 3,5,auto`: counts, and `auto` for the adaptive arm, its rule `AutoK::TUNED` unless `--spec-auto`.
    let (drafter_head, drafter_dflash2) = match take("drafter").as_deref() {
        None | Some("head") => (true, false),
        Some("dflash2") => (false, true),
        Some("head,dflash2") => (true, true),
        Some(o) => bail!("--drafter {o}: head, dflash2 or head,dflash2"),
    };
    let spec_k_raw = take("spec-k");
    // `--spec-auto kmax,stop_p,plain_run[,kmin,prior,count_draft[,ledger[,steady_plain]]]`: absent fields are the tuned
    // rule's (`AutoK::parse`); `5,0.8,0,0,8,0,0,1` is `AutoK::STEADY`.
    let spec_auto_raw = take("spec-auto");
    // The three flags inkrun shares with `llvq serve`, parsed by the server's parsers and resolved at the bench's door
    // (`inkling::options`): every default stated there, none here.
    use llvq_llm::inkling::options::{Asked, Door, InkOptions};
    let ink = InkOptions::of_bench(&Asked { attn_window: take("attn-window"), attn_q8: take("attn-q8"), device_pick: take("device-pick"), fused_commit: take("fused-commit"), fold_packs: take("fold-packs"), rows_max: take("rows-max"), glue_sums: take("glue-sums"), attn_quad: take("attn-quad"), experts_lead: take("experts-lead"), ..Asked::default() })
        .map_err(anyhow::Error::msg)?;
    let ink = ink.resolve(Door::Bench, build, true).map_err(anyhow::Error::msg)?;
    let (spec_k, spec_auto) = {
        let mut ks = vec![];
        let mut auto = None;
        for w in spec_k_raw.iter().flat_map(|v| v.split(',')) {
            if w.trim() == "auto" {
                auto = Some(AutoK::TUNED);
            } else {
                ks.push(w.trim().parse::<usize>().with_context(|| format!("--spec-k {w}"))?);
            }
        }
        if let Some(v) = &spec_auto_raw {
            if auto.is_none() {
                bail!("--spec-auto {v}: kmax,stop_p,plain_run[,kmin,prior,count_draft[,ledger[,steady_plain]]], with auto in --spec-k");
            }
            auto = Some(AutoK::parse(v).map_err(|e| anyhow::anyhow!("--spec-auto {e}"))?);
        }
        (ks, auto)
    };
    let args = Args {
        config: need(take("config"), "config")?.into(),
        checkpoint: need(take("checkpoint"), "checkpoint")?.into(),
        layers: need(take("layers"), "layers")?.into(),
        tokens: need(take("tokens"), "tokens")?.into(),
        device: need(take("device"), "device")?,
        out: need(take("out"), "out")?.into(),
        n: take("n").map(|v| v.parse()).transpose().context("--n")?.unwrap_or(32),
        resident: match take("resident").as_deref() {
            None | Some("verified") => true,
            Some("none") => false,
            Some(o) => bail!("--resident {o}: verified or none"),
        },
        require_layers: take("require-layers").map(|v| v.parse()).transpose().context("--require-layers")?.unwrap_or(0),
        logits_out: take("logits-out").map(PathBuf::from),
        prompt_key: take("prompt-key").unwrap_or_else(|| "prompt".into()),
        prompt_len: take("prompt-len").map(|v| v.parse()).transpose().context("--prompt-len")?,
        phases: take("phases").map(|v| v.parse()).transpose().context("--phases")?.unwrap_or(0),
        attn_chunk: take("attn-chunk").map(|v| v.parse()).transpose().context("--attn-chunk")?,
        prefill_chunk: take("prefill-chunk").map(|v| v.parse()).transpose().context("--prefill-chunk")?.unwrap_or(0),
        kv_slack: match take("kv-window").as_deref() {
            None | Some("full") => None,
            Some("bounded") => Some(llvq_llm::inkling::layers::DEFAULT_KV_SLACK),
            Some(o) => match o.strip_prefix("bounded=").map(str::parse::<usize>) {
                Some(Ok(n)) => Some(n),
                _ => bail!("--kv-window {o}: full, bounded or bounded=<slack>"),
            },
        },
        peak_probe: match take("peak-probe").as_deref() {
            None | Some("off") => false,
            Some("on") => true,
            Some(o) => bail!("--peak-probe {o}: on or off"),
        },
        routing_out: take("routing-out").map(PathBuf::from),
        rollback_gate: match take("rollback-gate").as_deref() {
            None | Some("off") => false,
            Some("on") => true,
            Some(o) => bail!("--rollback-gate {o}: on or off"),
        },
        prefill_rows: take("prefill-rows")
            .map(|v| v.parse())
            .transpose()
            .context("--prefill-rows")?
            .unwrap_or(llvq_llm::inkling::DEFAULT_PREFILL_ROWS),
        head_table: {
            let table = take("head-table").map(PathBuf::from);
            match (take("head").as_deref(), table) {
                (None | Some("bf16"), None) => None,
                (Some("int4"), Some(t)) => Some(t),
                (Some("int4"), None) => bail!("--head int4 needs --head-table <unembed.q4g64.llvqraw>"),
                (None | Some("bf16"), Some(_)) => bail!("--head-table without --head int4"),
                (Some(o), _) => bail!("--head {o}: bf16 or int4"),
            }
        },
        embed_tables: take("embed-tables").map(PathBuf::from),
        alternate: match take("alternate") {
            None => vec![],
            Some(v) => v
                .split(',')
                .map(|arm| if arm == "none" { vec![] } else { arm.split('+').map(str::to_string).collect() })
                .collect(),
        },
        alt_block: take("alt-block").map(|v| v.parse()).transpose().context("--alt-block")?.unwrap_or(8),
        glue: take("glue").as_deref().unwrap_or("candle").parse()?,
        attn: take("attn").as_deref().unwrap_or("candle").parse()?,
        routing_on_device: match take("routing").as_deref() {
            None | Some("device") => true,
            Some("host") => false,
            Some(o) => bail!("--routing {o}: device or host"),
        },
        moe_act: match take("moe-act").as_deref() {
            None | Some("fused") => true,
            Some("candle") => false,
            Some(o) => bail!("--moe-act {o}: fused or candle"),
        },
        attn_bias_device: match take("attn-bias").as_deref() {
            None | Some("host") => false,
            Some("device") => true,
            Some(o) => bail!("--attn-bias {o}: host or device"),
        },
        attn_window_narrow: ink.window_scores,
        attn_q8: ink.attn_q8,
        attn_quad: ink.attn_quad,
        q8_ab: take("q8-ab").map(|v| v.parse()).transpose().context("--q8-ab")?,
        q8_kl: take("q8-kl").map(PathBuf::from),
        q8_kl_from: take("q8-kl-from").map(|v| v.parse()).transpose().context("--q8-kl-from")?.unwrap_or(32),
        q8_kl_n: take("q8-kl-n").map(|v| v.parse()).transpose().context("--q8-kl-n")?.unwrap_or(300),
        glue_sums: ink.glue_sums,
        glue_ab: take("glue-ab").map(|v| v.parse()).transpose().context("--glue-ab")?,
        glue_kl: take("glue-kl").map(PathBuf::from),
        glue_kl_from: take("glue-kl-from").map(|v| v.parse()).transpose().context("--glue-kl-from")?.unwrap_or(32),
        glue_kl_n: take("glue-kl-n").map(|v| v.parse()).transpose().context("--glue-kl-n")?.unwrap_or(300),
        prefill_phases: match take("prefill-phases").as_deref() {
            None | Some("off") => false,
            Some("on") => true,
            Some(o) => bail!("--prefill-phases {o}: on or off"),
        },
        moe_rows_batch: match take("moe-rows").as_deref() {
            None | Some("chunk") => false,
            Some("batch") => true,
            Some(o) => bail!("--moe-rows {o}: chunk or batch"),
        },
        moe_down_sg: match take("moe-down").as_deref() {
            None => None,
            Some("sg") => Some(true),
            Some("serial") => Some(false),
            Some(o) => bail!("--moe-down {o}: sg or serial"),
        },
        moe_four: match take("moe").as_deref() {
            None | Some("four") => true,
            Some("one") => false,
            Some(o) => bail!("--moe {o}: four or one"),
        },
        routing_steps_out: take("routing-steps-out").map(PathBuf::from),
        kernel_times: match take("kernel-times").as_deref() {
            None | Some("off") => false,
            Some("on") => true,
            Some(o) => bail!("--kernel-times {o}: on or off"),
        },
        events_off: match take("events").as_deref() {
            None | Some("on") => false,
            Some("off") => true,
            Some(o) => bail!("--events {o}: on or off"),
        },
        score_from: take("score-from").map(|v| v.parse()).transpose().context("--score-from")?,
        score_prompt: match take("score-prompt").as_deref() {
            None | Some("off") => false,
            Some("on") => true,
            Some(o) => bail!("--score-prompt {o}: on or off"),
        },
        nll_out: take("nll-out").map(PathBuf::from),
        save_at: take("save-at").map(|v| v.parse()).transpose().context("--save-at")?,
        state_file: take("state-file").map(PathBuf::from),
        p1: llvq_llm::inkling::p1::parse(take("p1").as_deref().unwrap_or("none")).map_err(anyhow::Error::msg)?,
        p1_ab: take("p1-ab").map(|v| v.parse()).transpose().context("--p1-ab")?,
        p1_arms: take("p1-arms")
            .map(|v| v.split(',').map(llvq_llm::inkling::p1::parse).collect::<std::result::Result<Vec<_>, _>>())
            .transpose()
            .map_err(anyhow::Error::msg)?,
        rows_ab: take("rows-ab").map(|v| v.parse()).transpose().context("--rows-ab")?,
        spec: take("spec").map(|v| v.parse()).transpose().context("--spec")?,
        spec_prompts: take("spec-prompts").map(PathBuf::from),
        mtp: take("mtp").map(PathBuf::from),
        mtp_config: take("mtp-config").map(PathBuf::from),
        spec_k,
        spec_auto,
        spec_trace: take("spec-trace").map(|v| v.parse()).transpose().context("--spec-trace")?,
        spec_max_new: take("spec-max-new").map(|v| v.parse()).transpose().context("--spec-max-new")?.unwrap_or(200),
        spec_per_kind: take("spec-per-kind").map(|v| v.parse()).transpose().context("--spec-per-kind")?.unwrap_or(1),
        spec_dtype: take("spec-dtype").unwrap_or_else(|| "bf16".into()),
        // The server's rows form unless named (`SpecRows::SERVED`, `llvq serve --spec-rows`).
        spec_moe: take("spec-moe").unwrap_or_else(|| llvq_llm::inkling::SpecRows::SERVED.name().into()),
        contexts: list(take("contexts"), "contexts")?,
        rows: list(take("rows"), "rows")?,
        rows_kinds: take("rows-kinds").unwrap_or_else(|| "f,u".into()).split(',').map(|k| k.trim().chars().next().unwrap_or(' ')).collect(),
        rows_levers: match take("rows-levers").as_deref() {
            None | Some("off") => false,
            Some("on") => true,
            Some(o) => bail!("--rows-levers {o}: off or on"),
        },
        draft_levers: match take("draft-levers") {
            None => vec![],
            Some(v) => llvq_llm::inkling::draft::DraftLever::parse_list(&v).map_err(|e| anyhow::anyhow!("--draft-levers {e}"))?,
        },
        draft_path: match take("draft-path") {
            None => llvq_llm::inkling::draft::DraftLever::Old,
            Some(v) => llvq_llm::inkling::draft::DraftLever::parse(&v).map_err(|e| anyhow::anyhow!("--draft-path {e}"))?,
        },
        draft_prealloc: match take("draft-prealloc").as_deref() {
            None | Some("off") => false,
            Some("on") => true,
            Some(o) => bail!("--draft-prealloc {o}: off or on"),
        },
        device_pick: ink.spec.device_pick,
        pass: ink.spec.pass,
        experts_lead: ink.experts_lead,
        options_line: ink.bench_line(),
        spec_draft: match take("spec-draft") {
            None => vec![],
            Some(v) => {
                use llvq_llm::decode::Sources;
                let mut out: Vec<Sources> = vec![];
                for w in v.split(',').map(str::trim) {
                    let d = Sources::parse(w)
                        .with_context(|| format!("--spec-draft {w}: head, copy, copy+head, copy-follow, copy-follow+head, copy-gate or copy-gate+head"))?;
                    if out.contains(&d) {
                        bail!("--spec-draft {v}: {w} twice");
                    }
                    out.push(d);
                }
                // `head` is the `auto` arm, there whenever --spec-auto is: the list keeps the other sources.
                out.retain(|d| *d != Sources::HEAD);
                out
            }
        },
        drafter_head,
        drafter_dflash2,
        dflash2: take("dflash2").map(PathBuf::from),
        spec_tokenizer: take("spec-tokenizer").map(PathBuf::from),
        reps: take("reps").map(|v| v.parse()).transpose().context("--reps")?.unwrap_or(0),
        check_args: match take("check-args").as_deref() {
            None | Some("off") => false,
            Some("on") => true,
            Some(o) => bail!("--check-args {o}: on or off"),
        },
    };
    if args.q8_kl.is_some() && args.q8_ab.is_none() {
        bail!("--q8-kl goes with --q8-ab");
    }
    if args.q8_kl_from == 0 || args.q8_kl_n < 2 {
        bail!("--q8-kl-from {} and --q8-kl-n {}: a prompt of one token at least, and two rows", args.q8_kl_from, args.q8_kl_n);
    }
    if let Some(r) = args.q8_ab {
        if r == 0 || args.n < 2 {
            bail!("--q8-ab {r}: at least one round, and --n of at least 2");
        }
        if args.attn_q8 || args.p1_ab.is_some() || args.rows_ab.is_some() || args.spec.is_some() || args.save_at.is_some()
            || args.routing_out.is_some() || args.routing_steps_out.is_some() || args.phases > 0 || args.prefill_phases
            || args.kernel_times || args.rollback_gate || args.score_from.is_some() || args.score_prompt
        {
            bail!("--q8-ab is a mode of its own: no --attn-q8, --p1-ab, --rows-ab, --spec, state, routing dump, phases, kernel times, rollback or score");
        }
    }
    if args.glue_kl.is_some() && args.glue_ab.is_none() {
        bail!("--glue-kl goes with --glue-ab");
    }
    if args.glue_kl_from == 0 || args.glue_kl_n < 2 {
        bail!("--glue-kl-from {} and --glue-kl-n {}: a prompt of one token at least, and two rows", args.glue_kl_from, args.glue_kl_n);
    }
    if let Some(r) = args.glue_ab {
        if r == 0 || args.n < 2 {
            bail!("--glue-ab {r}: at least one round, and --n of at least 2");
        }
        if args.glue_sums.tree() || args.q8_ab.is_some() || args.p1_ab.is_some() || args.rows_ab.is_some() || args.spec.is_some()
            || args.save_at.is_some() || args.routing_out.is_some() || args.routing_steps_out.is_some() || args.phases > 0
            || args.prefill_phases || args.kernel_times || args.rollback_gate || args.score_from.is_some() || args.score_prompt
        {
            bail!("--glue-ab is a mode of its own: no --glue-sums tree, --q8-ab, --p1-ab, --rows-ab, --spec, state, routing dump, phases, kernel times, rollback or score");
        }
    }
    if args.rows_ab.is_none() && (!args.contexts.is_empty() || !args.rows.is_empty() || args.reps != 0) {
        bail!("--contexts, --rows and --reps go with --rows-ab");
    }
    let mut args = args;
    if args.rows_ab.is_some() {
        if args.contexts.is_empty() {
            args.contexts = vec![500, 4000];
        }
        if args.rows.is_empty() {
            args.rows = vec![1, 2, 3, 4, 8];
        }
        if args.reps == 0 {
            args.reps = 3;
        }
    }
    if let Some(r) = args.rows_ab {
        if r == 0 || args.rows.is_empty() || args.contexts.is_empty() {
            bail!("--rows-ab {r}: at least one round, one rep, one row count and one context");
        }
        // The pass's bound: 8, or 16 under `--rows-max 16`; the union and shared kinds hold 8 rows
        // (`fused::moe_rows_fit`).
        let bound = args.pass.rows_max.rows();
        if args.rows.iter().any(|&t| t == 0 || t > bound) {
            bail!("--rows {:?}: each between 1 and {bound} (--rows-max {})", args.rows, args.pass.rows_max.name());
        }
        if args.rows.iter().any(|&t| t > ROWS_MAX) && args.rows_kinds.iter().any(|c| "uso".contains(*c)) {
            bail!("--rows {:?} with --rows-kinds {:?}: the union and shared kinds hold {ROWS_MAX} rows; past it, f and w", args.rows, args.rows_kinds);
        }
        if args.rows_kinds.iter().any(|c| !"fuwso".contains(*c)) {
            bail!("--rows-kinds {:?}: a comma list of f (rows), u (union), w (wide rows), s (wide, experts shared), o (s with the rows levers); the prompt-path arms p and l were removed on 2026-12-12", args.rows_kinds);
        }
        if args.rows_levers {
            bail!("--rows-levers goes with --spec; under --rows-ab the o arms carry it");
        }
        if args.p1_ab.is_some() || args.phases > 0 || args.prefill_phases
            || args.save_at.is_some() || args.routing_out.is_some() || args.routing_steps_out.is_some()
            || args.rollback_gate || args.score_from.is_some() || args.score_prompt
        {
            bail!("--rows-ab is a mode of its own: it sets the several-row switches itself, per arm");
        }
    }
    if let (Some(slack), true) = (args.kv_slack, args.spec.is_some() || args.rows_ab.is_some()) {
        let bound = args.pass.rows_max.rows();
        if slack + 1 < bound {
            bail!("--kv-window bounded={slack}: a rows pass of up to {bound} rows needs a slack of at least {} (--spec, --rows-ab)", bound - 1);
        }
    }
    if args.spec.is_none() && (args.spec_prompts.is_some() || args.mtp.is_some() || args.mtp_config.is_some() || !args.spec_k.is_empty() || args.spec_auto.is_some() || args.spec_trace.is_some() || args.dflash2.is_some() || !args.drafter_head || args.drafter_dflash2 || args.spec_tokenizer.is_some()) {
        bail!("--spec-prompts, --mtp, --mtp-config, --spec-k, --drafter, --dflash2 and --spec-tokenizer go with --spec");
    }
    if args.spec.is_some() {
        if args.spec_k.is_empty() && args.spec_auto.is_none() && args.spec_trace.is_none() {
            args.spec_k = vec![3, 5, 7];
        }
        if args.spec_trace.is_some_and(|k| k == 0 || k >= ROWS_MAX) {
            bail!("--spec-trace: between 1 and {} drafts", ROWS_MAX - 1);
        }
        if let Some(AutoK { kmax, rule: AutoRule::Calibrated(Calibrated { stop_p: p, kmin, prior, .. }) }) = args.spec_auto {
            if kmax == 0 || kmax >= ROWS_MAX || !(0.0..=1.0).contains(&p) || kmin > kmax || prior <= 0.0 {
                bail!("--spec-auto: kmax {kmax} between 1 and {}, stop_p {p} in [0, 1], kmin {kmin} at most kmax, prior {prior} above 0", ROWS_MAX - 1);
            }
        }
        if args.spec_k.iter().any(|&k| k == 0 || k >= ROWS_MAX) {
            bail!("--spec-k {:?}: each between 1 and {}", args.spec_k, ROWS_MAX - 1);
        }
        if args.spec_moe.split(',').any(|m| !matches!(m, "slot" | "union" | "both" | "wide" | "shared")) {
            bail!("--spec-moe {}: a comma list of slot, union, wide, shared (both = slot,union)", args.spec_moe);
        }
        if args.spec_prompts.is_none() {
            bail!("--spec needs --spec-prompts");
        }
        if args.drafter_head && (args.mtp.is_none() || args.mtp_config.is_none()) {
            bail!("--spec with the head drafter needs --mtp and --mtp-config");
        }
        if args.drafter_dflash2 != args.dflash2.is_some() {
            bail!("--dflash2 <dir> goes with --drafter dflash2 (or head,dflash2), and --drafter dflash2 needs it");
        }
        if !args.drafter_head
            && (args.mtp.is_some() || args.mtp_config.is_some() || args.spec_trace.is_some() || !args.draft_levers.is_empty()
                || args.draft_path != llvq_llm::inkling::draft::DraftLever::Old || args.draft_prealloc)
        {
            bail!("--drafter dflash2: --mtp, --mtp-config, --spec-trace, --draft-levers, --draft-path and --draft-prealloc are the head's");
        }
        if args.rows_ab.is_some() || args.p1_ab.is_some() || args.kernel_times
            || args.phases > 0 || args.prefill_phases || args.save_at.is_some() || args.routing_out.is_some()
            || args.routing_steps_out.is_some() || args.rollback_gate || args.score_from.is_some() || args.score_prompt
        {
            bail!("--spec is a mode of its own");
        }
    }
    if !args.draft_levers.is_empty() && (args.spec.is_none() || args.spec_auto.is_none()) {
        bail!("--draft-levers: auto arms of --spec, so --spec and --spec-auto");
    }
    if !args.spec_draft.is_empty() && (args.spec.is_none() || args.spec_auto.is_none()) {
        bail!("--spec-draft: the sources of the auto arms of --spec, so --spec and --spec-auto");
    }
    if args.draft_path != llvq_llm::inkling::draft::DraftLever::Old {
        if args.spec.is_none() || args.spec_auto.is_none() {
            bail!("--draft-path: the drafter of the auto arms of --spec, so --spec and --spec-auto");
        }
        if !args.draft_levers.is_empty() {
            bail!("--draft-path with --draft-levers: the levers time each path against old, the path sets one for every arm");
        }
    }
    if args.device_pick && args.spec.is_none() {
        bail!("--device-pick: the picks of the arms of --spec, so --spec");
    }
    if args.pass != llvq_llm::inkling::PassLevers::OFF && args.spec.is_none() && args.rows_ab.is_none() {
        bail!("--fused-commit, --fold-packs, --rows-max: levers of the rows passes of --spec and --rows-ab, so one of them");
    }
    if args.experts_lead && (args.device != "cuda" || !args.moe_four) {
        bail!("--experts-lead on: the lead kernels serve the four launches on CUDA, so --device cuda and --moe four");
    }
    if args.draft_prealloc && args.spec.is_none() {
        bail!("--draft-prealloc: the drafter's context of the drafted arms of --spec, so --spec");
    }
    if args.draft_levers.len() == 1 {
        bail!("--draft-levers old alone: no arm to compare with the published path");
    }
    if args.rows_levers && args.spec.is_none() {
        bail!("--rows-levers on: the rows passes of --spec, so --spec");
    }
    // Each rows lever reads a switch of its own: without it the lever is a no-op, refused rather than run silently.
    if args.rows_levers {
        if !args.attn_q8 {
            bail!("--rows-levers on without --attn-q8 on: the dequantize-once rows read the int8 attention only");
        }
        if args.p1 & llvq_llm::inkling::p1::ROTREG == 0 {
            bail!("--rows-levers on without rotreg in --p1 ({}): the rows' down rotation in registers follows that lever", llvq_llm::inkling::p1::name(args.p1));
        }
        if let Some(m) = args.spec_moe.split(',').find(|m| !matches!(*m, "wide" | "shared")) {
            bail!("--rows-levers on with --spec-moe {m}: the dequantize-once attention rows run on the wide rows kernels only (wide, shared)");
        }
    }
    if args.p1_arms.is_some() && args.p1_ab.is_none() {
        bail!("--p1-arms goes with --p1-ab");
    }
    if let Some(r) = args.p1_ab {
        if r == 0 || args.n < 2 {
            bail!("--p1-ab {r}: at least one round, and --n of at least 2");
        }
        if args.p1 != 0 {
            bail!("--p1-ab is a mode of its own: no --p1");
        }
    }
    if args.save_at.is_some() != args.state_file.is_some() {
        bail!("--save-at and --state-file go together");
    }
    if let Some(n) = args.save_at {
        if args.prefill_chunk == 0 || n == 0 || !n.is_multiple_of(args.prefill_chunk) {
            bail!("--save-at {n}: a positive multiple of --prefill-chunk ({})", args.prefill_chunk);
        }
        if args.routing_out.is_some() || args.prefill_phases {
            bail!("--save-at with --routing-out or --prefill-phases: one read at a time");
        }
    }
    if args.score_from.is_some() && args.score_prompt {
        bail!("--score-from and --score-prompt are two modes; name one");
    }
    if (args.score_from.is_some() || args.score_prompt) != args.nll_out.is_some() {
        bail!("--nll-out goes with --score-from or --score-prompt");
    }
    if args.prefill_chunk == 1 {
        bail!("--prefill-chunk 1: a one-row call is a decode step; give 0 (one call) or at least 2");
    }
    if args.prefill_chunk > 0 && args.routing_out.is_some() {
        bail!("--prefill-chunk with --routing-out: the routing dump reads the prompt in one recorded call");
    }
    if args.score_from == Some(0) {
        bail!("--score-from 0: the prefill needs at least one token");
    }
    if let Some(k) = a.keys().next() {
        bail!("unknown option --{k}");
    }
    Ok(args)
}

fn device(name: &str) -> Result<Device> {
    Ok(match name {
        "cpu" => Device::Cpu,
        "metal" => llvq_llm::inkling::new_metal_device().context("Metal device (built with --features metal?)")?,
        "cuda" => Device::new_cuda(0).context("CUDA device (built with --features cuda?)")?,
        o => bail!("--device {o}: cpu, metal or cuda"),
    })
}

/// Device memory in use, in bytes, and what the number is.
// One arm when neither backend is compiled in (the Linux CI build without features).
#[allow(clippy::match_single_binding)]
fn memory(dev: &Device) -> Value {
    match dev {
        #[cfg(llvq_cuda)]
        Device::Cuda(d) => {
            let r = d
                .cuda_stream()
                .context()
                .bind_to_thread()
                .map_err(|e| format!("bind: {e}"))
                .and_then(|_| {
                    candle_core::cuda_backend::cudarc::driver::result::mem_get_info()
                        .map_err(|e| format!("cuMemGetInfo: {e}"))
                });
            match r {
                Ok((free, total)) => json!({"kind": "cuda driver, total minus free", "used": total - free,
                                            "free": free, "total": total}),
                Err(e) => json!({"kind": "cuda driver", "error": e}),
            }
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        Device::Metal(m) => json!({"kind": "metal currentAllocatedSize", "used": m.device().current_allocated_size()}),
        _ => json!({"kind": "none: the CPU shares host memory and reports no budget"}),
    }
}

/// Bytes the device has allocated, where the backend says: Metal's own count, and on CUDA the driver's total
/// minus free, which counts what the stream's pool still holds as well as the live buffers.
#[allow(unused_variables)]
fn allocated(dev: &Device) -> Option<u64> {
    match dev {
        #[cfg(llvq_cuda)]
        Device::Cuda(d) => {
            d.cuda_stream().context().bind_to_thread().ok()?;
            let (free, total) = candle_core::cuda_backend::cudarc::driver::result::mem_get_info().ok()?;
            Some((total - free) as u64)
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        Device::Metal(m) => Some(m.device().current_allocated_size() as u64),
        _ => None,
    }
}

/// Greedy argmax (first maximum) and the margin to the runner-up. When
/// `sink` is given, the row read back is appended to it as little-endian f32.
fn top2(logits: &Tensor, sink: Option<&mut Vec<u8>>) -> Result<(u32, f32)> {
    let v = logits.flatten_all()?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?;
    if let Some(buf) = sink {
        buf.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
    let (mut i1, mut b1, mut b2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > b1 {
            b2 = b1;
            b1 = x;
            i1 = i;
        } else if x > b2 {
            b2 = x;
        }
    }
    if !b1.is_finite() {
        bail!("logits without a finite maximum");
    }
    Ok((i1 as u32, b1 - b2))
}

/// What one arm of one round of an A/B (`--p1-ab`, `--q8-ab`) returns.
struct ArmRun {
    logits: Vec<u8>,
    tokens: Vec<u32>,
    steps: Vec<f64>,
    issue: Vec<f64>,
    launches: Vec<u64>,
}

/// One arm of an A/B in one round: a new cache, the prefill, then
/// `n - 1` steps. Returns the logits bytes, the step seconds, the host issue
/// seconds and the kernel launches of each step.
fn visit_arm(model: &Inkling, prompt: &[u32], n: usize, dev: &Device) -> Result<ArmRun> {
    let mut cache = model.new_cache();
    cache.reserve(prompt.len() + n)?;
    dev.synchronize()?;
    let mut rows = Vec::new();
    let logits = CausalLm::prefill(model, prompt, &mut cache)?;
    let (mut next, _) = top2(&logits, Some(&mut rows))?;
    let mut tokens = vec![next];
    llvq_llm::inkling::take_kernel_launches();
    let (mut steps, mut issue, mut launches) = (vec![], vec![], vec![]);
    for i in 0..n - 1 {
        let t = Instant::now();
        let logits = CausalLm::step(model, next, prompt.len() + i, &mut cache)?;
        issue.push(t.elapsed().as_secs_f64());
        (next, _) = top2(&logits, Some(&mut rows))?;
        steps.push(t.elapsed().as_secs_f64());
        launches.push(llvq_llm::inkling::take_kernel_launches());
        tokens.push(next);
    }
    Ok(ArmRun { logits: rows, tokens, steps, issue, launches })
}

/// `--q8-ab`: the BF16 attention rows and their int8 form alternated round
/// by round in one process (the module's doc).
fn q8_ab(model: &mut Inkling, args: &Args, dev: &Device, prompt: &[u32], rounds: usize, provenance: Value) -> Result<()> {
    let med = |v: &[f64]| -> f64 {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let names = ["base", "q8"];
    let mut first: [Option<ArmRun>; 2] = [None, None];
    let mut repeat = [true, true];
    let mut rows: Vec<Value> = vec![];
    let (mut med_step, mut med_issue) = ([vec![], vec![]], [vec![], vec![]]);
    let mut ratios = vec![];
    for r in 0..rounds {
        let order = if r % 2 == 0 { [0usize, 1] } else { [1, 0] };
        let mut round_med = [0.0f64; 2];
        for arm in order {
            model.set_attention_q8_read(arm == 1);
            let run = visit_arm(model, prompt, args.n, dev)?;
            let same = match &first[arm] {
                None => true,
                Some(f) => f.logits == run.logits,
            };
            repeat[arm] &= same;
            let (ms, mi) = (med(&run.steps), med(&run.issue));
            round_med[arm] = ms;
            med_step[arm].push(ms);
            med_issue[arm].push(mi);
            eprintln!("inkrun: q8-ab round {r} {}: step median {:.2} ms, issue median {:.2} ms, logits as its round 0: {same}", names[arm], 1e3 * ms, 1e3 * mi);
            rows.push(json!({"round": r, "arm": names[arm], "step_seconds": run.steps, "issue_seconds": run.issue,
                             "kernel_launches_per_step": run.launches, "step_median": ms, "issue_median": mi,
                             "logits_equal_own_round0": same}));
            if first[arm].is_none() {
                first[arm] = Some(run);
            }
        }
        // tok/s of q8 over tok/s of base
        ratios.push(round_med[0] / round_med[1]);
    }
    model.set_attention_q8_read(true);
    let bytes = model.attention_q8_bytes_per_token();
    model.set_attention_q8_read(false);
    let (b0, q0) = (first[0].as_ref().expect("one round"), first[1].as_ref().expect("one round"));
    let first_diff = b0.tokens.iter().zip(&q0.tokens).position(|(a, b)| a != b);
    let mut files = serde_json::Map::new();
    if let Some(p) = &args.logits_out {
        for (arm, name) in names.iter().enumerate() {
            let path = PathBuf::from(format!("{}.{name}", p.display()));
            let buf = &first[arm].as_ref().expect("one round").logits;
            std::fs::write(&path, buf).with_context(|| format!("write {}", path.display()))?;
            files.insert(name.to_string(), json!({"path": path, "bytes": buf.len()}));
        }
    }
    let kl = match &args.q8_kl {
        None => Value::Null,
        Some(f) => {
            let v: Value = serde_json::from_slice(&std::fs::read(f).with_context(|| format!("read {}", f.display()))?)?;
            let ids = ids(&v, "ids")?.ok_or_else(|| anyhow::anyhow!("{}: no array ids", f.display()))?;
            q8_kl(model, &ids, args.q8_kl_from, args.q8_kl_n, f)?
        }
    };
    let range = |v: &[f64]| json!([v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max)]);
    let arm = |i: usize| {
        let tps: Vec<f64> = med_step[i].iter().map(|s| 1.0 / s).collect();
        json!({"round_step_medians": med_step[i], "round_issue_medians": med_issue[i],
               "step_median_of_rounds": med(&med_step[i]), "issue_median_of_rounds": med(&med_issue[i]),
               "tokens_per_second_median": med(&tps), "tokens_per_second_round_range": range(&tps),
               "logits_repeat_own_round0": repeat[i], "tokens_round0": first[i].as_ref().map(|a| a.tokens.clone())})
    };
    let report = json!({
        "bin": "inkrun", "mode": "q8-ab", "device": args.device,
        "config": args.config, "checkpoint": args.checkpoint, "layers_dir": args.layers, "tokens_file": args.tokens,
        "prompt_tokens": prompt.len(), "steps_per_arm": args.n - 1, "rounds": rounds,
        "kv_window": match model.kv_window() { None => json!("full"), Some(s) => json!({"bounded_slack": s}) },
        "p1": llvq_llm::inkling::p1::name(args.p1),
        "base": arm(0), "q8": arm(1),
        "ratio_q8_over_base_tokens_per_second": {"per_round": ratios, "median": med(&ratios), "range": range(&ratios)},
        "tokens_equal_round0": first_diff.is_none(), "first_token_difference": first_diff,
        "q8_bytes_per_token": bytes.map(|(p, o)| json!({"ad_products_q8": p, "ad_out_q8": o})),
        "kl": kl, "logits_files": files,
        "rows": rows, "provenance": provenance,
    });
    std::fs::write(&args.out, serde_json::to_string_pretty(&report)?).with_context(|| format!("write {}", args.out.display()))?;
    eprintln!("inkrun: q8-ab ratio q8 over base median {:.4} range {}, tokens equal in round 0: {}", med(&ratios), range(&ratios), first_diff.is_none());
    Ok(())
}

/// Log-softmax of one logits row, in f64.
fn log_softmax(v: &[f32]) -> Vec<f64> {
    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = v.iter().map(|&x| (x as f64 - m).exp()).sum();
    let lz = m + z.ln();
    v.iter().map(|&x| x as f64 - lz).collect()
}

/// The teacher-forced pass of `--q8-kl`: both arms on caches of their own,
/// a prefill of `from` tokens then one-row steps fed the true tokens, the two
/// logits rows of each position compared.
fn q8_kl(model: &Inkling, ids: &[u32], from: usize, n: usize, file: &std::path::Path) -> Result<Value> {
    if ids.len() < from + n - 1 {
        bail!("--q8-kl {}: {} tokens, {from} + {} wanted", file.display(), ids.len(), n - 1);
    }
    let row = |t: &Tensor| -> Result<Vec<f32>> { Ok(t.flatten_all()?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?) };
    let mut caches = [model.new_cache(), model.new_cache()];
    for c in caches.iter_mut() {
        c.reserve(from + n)?;
    }
    let (mut kl, mut dmax, mut agree) = (vec![], vec![], 0usize);
    let t = Instant::now();
    for i in 0..n {
        let mut r: [Vec<f32>; 2] = [vec![], vec![]];
        for arm in 0..2 {
            model.set_attention_q8_read(arm == 1);
            let logits = if i == 0 {
                CausalLm::prefill(model, &ids[..from], &mut caches[arm])?
            } else {
                CausalLm::step(model, ids[from + i - 1], from + i - 1, &mut caches[arm])?
            };
            r[arm] = row(&logits)?;
        }
        let (lb, lq) = (log_softmax(&r[0]), log_softmax(&r[1]));
        kl.push(lb.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum::<f64>());
        dmax.push(r[0].iter().zip(&r[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) as f64);
        let am = |v: &[f32]| v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |m, (j, &x)| if x > m.1 { (j, x) } else { m }).0;
        if am(&r[0]) == am(&r[1]) {
            agree += 1;
        }
    }
    model.set_attention_q8_read(false);
    let mean = kl.iter().sum::<f64>() / n as f64;
    let mut sorted = kl.clone();
    sorted.sort_by(f64::total_cmp);
    let dm = dmax.iter().copied().fold(0f64, f64::max);
    eprintln!("inkrun: q8-kl {n} positions: KL mean {mean:.6}, max {:.6}, top-1 agreement {agree}/{n}, max |dlogit| {dm:.4}",
              sorted[n - 1]);
    Ok(json!({"file": file, "from": from, "positions": n, "kl_mean": mean, "kl_median": sorted[n / 2],
              "kl_p95": sorted[(n * 95) / 100], "kl_max": sorted[n - 1], "top1_agree": agree,
              "max_abs_dlogit": dm, "kl_per_position": kl, "max_abs_dlogit_per_position": dmax,
              "seconds": t.elapsed().as_secs_f64()}))
}

/// `--glue-ab`: the chain and tree orders of the glue's sums alternated round
/// by round in one process (the module's doc), on the same load.
fn glue_ab(model: &Inkling, args: &Args, dev: &Device, prompt: &[u32], rounds: usize, provenance: Value) -> Result<()> {
    let med = |v: &[f64]| -> f64 {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let names = ["chain", "tree"];
    let mut first: [Option<ArmRun>; 2] = [None, None];
    let mut repeat = [true, true];
    let mut rows: Vec<Value> = vec![];
    let (mut med_step, mut med_issue) = ([vec![], vec![]], [vec![], vec![]]);
    let mut ratios = vec![];
    for r in 0..rounds {
        let order = if r % 2 == 0 { [0usize, 1] } else { [1, 0] };
        let mut round_med = [0.0f64; 2];
        for arm in order {
            model.set_glue_tree(arm == 1)?;
            let run = visit_arm(model, prompt, args.n, dev)?;
            let same = first[arm].as_ref().is_none_or(|f| f.logits == run.logits);
            repeat[arm] &= same;
            let (ms, mi) = (med(&run.steps), med(&run.issue));
            round_med[arm] = ms;
            med_step[arm].push(ms);
            med_issue[arm].push(mi);
            eprintln!("inkrun: glue-ab round {r} {}: step median {:.2} ms, issue median {:.2} ms, logits as its round 0: {same}", names[arm], 1e3 * ms, 1e3 * mi);
            rows.push(json!({"round": r, "arm": names[arm], "step_seconds": run.steps, "issue_seconds": run.issue,
                             "kernel_launches_per_step": run.launches, "step_median": ms, "issue_median": mi,
                             "logits_equal_own_round0": same}));
            if first[arm].is_none() {
                first[arm] = Some(run);
            }
        }
        // tok/s of tree over tok/s of chain
        ratios.push(round_med[0] / round_med[1]);
    }
    model.set_glue_tree(false)?;
    let (c0, t0) = (first[0].as_ref().expect("one round"), first[1].as_ref().expect("one round"));
    let first_diff = c0.tokens.iter().zip(&t0.tokens).position(|(a, b)| a != b);
    let kl = match &args.glue_kl {
        None => Value::Null,
        Some(f) => {
            let v: Value = serde_json::from_slice(&std::fs::read(f).with_context(|| format!("read {}", f.display()))?)?;
            let ids = ids(&v, "ids")?.ok_or_else(|| anyhow::anyhow!("{}: no array ids", f.display()))?;
            glue_kl(model, &ids, args.glue_kl_from, args.glue_kl_n, f)?
        }
    };
    let range = |v: &[f64]| json!([v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max)]);
    let arm = |i: usize| {
        let tps: Vec<f64> = med_step[i].iter().map(|s| 1.0 / s).collect();
        json!({"round_step_medians": med_step[i], "round_issue_medians": med_issue[i],
               "step_median_of_rounds": med(&med_step[i]), "issue_median_of_rounds": med(&med_issue[i]),
               "tokens_per_second_median": med(&tps), "tokens_per_second_round_range": range(&tps),
               "logits_repeat_own_round0": repeat[i], "tokens_round0": first[i].as_ref().map(|a| a.tokens.clone())})
    };
    let report = json!({
        "bin": "inkrun", "mode": "glue-ab", "device": args.device,
        "config": args.config, "checkpoint": args.checkpoint, "layers_dir": args.layers, "tokens_file": args.tokens,
        "prompt_tokens": prompt.len(), "steps_per_arm": args.n - 1, "rounds": rounds,
        "kv_window": match model.kv_window() { None => json!("full"), Some(s) => json!({"bounded_slack": s}) },
        "p1": llvq_llm::inkling::p1::name(args.p1), "attn_q8": args.attn_q8,
        "chain": arm(0), "tree": arm(1),
        "ratio_tree_over_chain_tokens_per_second": {"per_round": ratios, "median": med(&ratios), "range": range(&ratios)},
        "tokens_equal_round0": first_diff.is_none(), "first_token_difference": first_diff,
        "kl": kl, "rows": rows, "provenance": provenance,
    });
    std::fs::write(&args.out, serde_json::to_string_pretty(&report)?).with_context(|| format!("write {}", args.out.display()))?;
    eprintln!("inkrun: glue-ab ratio tree over chain median {:.4} range {}, tokens equal in round 0: {}", med(&ratios), range(&ratios), first_diff.is_none());
    Ok(())
}

/// One visit's layer, pass, sorted experts and top-k margin, as `--glue-kl` compares them.
type VisitExperts = (usize, usize, Vec<u32>, f32);

/// The teacher-forced pass of `--glue-kl`: the chain order (`p`) and the tree order (`q`) on caches of their own, a
/// prefill of `from` tokens then one-row steps fed the true tokens with their visits recorded; per position the KL
/// of tree from chain, the largest |logit difference|, the top-1 agreement, and per visit whether the two orders
/// chose different sets of experts (a flip), with the chain order's margin there.
fn glue_kl(model: &Inkling, ids: &[u32], from: usize, n: usize, file: &std::path::Path) -> Result<Value> {
    if ids.len() < from + n - 1 {
        bail!("--glue-kl {}: {} tokens, {from} + {} wanted", file.display(), ids.len(), n - 1);
    }
    let row = |t: &Tensor| -> Result<Vec<f32>> { Ok(t.flatten_all()?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?) };
    let mut caches = [model.new_cache(), model.new_cache()];
    for c in caches.iter_mut() {
        c.reserve(from + n)?;
    }
    let (mut kl, mut dmax, mut agree) = (vec![], vec![], 0usize);
    let (mut visits, mut flips, mut flip_positions) = (0usize, vec![], 0usize);
    let t = Instant::now();
    for i in 0..n {
        let mut r: [Vec<f32>; 2] = [vec![], vec![]];
        let mut sets: [Vec<VisitExperts>; 2] = [vec![], vec![]];
        for arm in 0..2 {
            model.set_glue_tree(arm == 1)?;
            let logits = if i == 0 {
                CausalLm::prefill(model, &ids[..from], &mut caches[arm])?
            } else {
                let out = model.forward(&[ids[from + i - 1]], &mut caches[arm], true, false)?;
                for v in &out.visits {
                    let mut e = v.routing.indices[0].clone();
                    e.sort_unstable();
                    sets[arm].push((v.layer, v.pass, e, v.routing.margin[0]));
                }
                out.logits
            };
            r[arm] = row(&logits)?;
        }
        if sets[0].len() != sets[1].len() {
            bail!("--glue-kl position {i}: {} visits recorded under chain, {} under tree", sets[0].len(), sets[1].len());
        }
        let before = flips.len();
        for (a, b) in sets[0].iter().zip(&sets[1]) {
            visits += 1;
            if a.2 != b.2 {
                flips.push(json!({"position": i, "layer": a.0, "pass": a.1, "chain_margin": a.3, "tree_margin": b.3}));
            }
        }
        flip_positions += usize::from(flips.len() > before);
        let (lp, lq) = (log_softmax(&r[0]), log_softmax(&r[1]));
        kl.push(lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum::<f64>());
        dmax.push(r[0].iter().zip(&r[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) as f64);
        let am = |v: &[f32]| v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |m, (j, &x)| if x > m.1 { (j, x) } else { m }).0;
        if am(&r[0]) == am(&r[1]) {
            agree += 1;
        }
    }
    model.set_glue_tree(false)?;
    let mean = kl.iter().sum::<f64>() / n as f64;
    let mut sorted = kl.clone();
    sorted.sort_by(f64::total_cmp);
    let dm = dmax.iter().copied().fold(0f64, f64::max);
    eprintln!(
        "inkrun: glue-kl {n} positions: KL mean {mean:.6}, max {:.6}, top-1 agreement {agree}/{n}, max |dlogit| {dm:.4}, expert flips {} of {visits} visits ({flip_positions} positions)",
        sorted[n - 1],
        flips.len()
    );
    Ok(json!({"file": file, "from": from, "positions": n, "kl_mean": mean, "kl_median": sorted[n / 2],
              "kl_p95": sorted[(n * 95) / 100], "kl_max": sorted[n - 1], "top1_agree": agree,
              "max_abs_dlogit": dm, "kl_per_position": kl, "max_abs_dlogit_per_position": dmax,
              "visits_compared": visits, "expert_flips": flips.len(), "positions_with_a_flip": flip_positions, "flips": flips,
              "seconds": t.elapsed().as_secs_f64()}))
}

/// `--p1-ab`: the served visit and the phase 1 arms alternated round by
/// round in one process (the module's doc).
fn p1_ab(model: &mut Inkling, args: &Args, dev: &Device, prompt: &[u32], rounds: usize, provenance: Value) -> Result<()> {
    use llvq_llm::inkling::p1;
    let med = |v: &[f64]| -> f64 {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let mut masks = vec![0u32];
    match &args.p1_arms {
        Some(a) => masks.extend(a.iter().copied().filter(|&m| m != 0)),
        None => {
            masks.extend(p1::LEVERS.iter().map(|l| l.1));
            masks.push(p1::FIVE);
        }
    }
    let na = masks.len();
    let names: Vec<String> = masks.iter().map(|&m| p1::name(m)).collect();
    let mut reference: Option<Vec<u8>> = None;
    let mut first: Vec<Option<Vec<u8>>> = vec![None; na];
    let mut same_arm = vec![true; na];
    let mut rows: Vec<Value> = vec![];
    let (mut med_step, mut med_issue) = (vec![vec![]; na], vec![vec![]; na]);
    let mut ratios = vec![vec![]; na];
    for r in 0..rounds {
        let mut round_med = vec![0.0f64; na];
        for j in 0..na {
            let arm = (j + r) % na;
            model.set_phase1(masks[arm])?;
            let ArmRun { logits, steps, issue, launches, .. } = visit_arm(model, prompt, args.n, dev)?;
            // Round 0 runs base first: it sets the reference.
            let same = match &reference {
                None => {
                    reference = Some(logits.clone());
                    true
                }
                Some(b) => *b == logits,
            };
            same_arm[arm] &= same;
            if first[arm].is_none() {
                first[arm] = Some(logits);
            }
            let (ms, mi) = (med(&steps), med(&issue));
            round_med[arm] = ms;
            med_step[arm].push(ms);
            med_issue[arm].push(mi);
            eprintln!(
                "inkrun: p1-ab round {r} {}: step median {:.2} ms, issue median {:.2} ms, logits as round 0 base: {same}",
                names[arm],
                1e3 * ms,
                1e3 * mi
            );
            rows.push(json!({"round": r, "arm": names[arm], "mask": masks[arm], "step_seconds": steps, "issue_seconds": issue,
                             "kernel_launches_per_step": launches, "step_median": ms, "issue_median": mi,
                             "logits_equal_reference": same}));
        }
        for a in 0..na {
            // tok/s of the arm over tok/s of base, this round
            ratios[a].push(round_med[0] / round_med[a]);
        }
    }
    model.set_phase1(0)?;
    let mut files = serde_json::Map::new();
    if let Some(p) = &args.logits_out {
        for a in 0..na {
            let path = PathBuf::from(format!("{}.{}", p.display(), names[a]));
            let buf = first[a].as_ref().expect("one round at least");
            std::fs::write(&path, buf).with_context(|| format!("write {}", path.display()))?;
            files.insert(names[a].clone(), json!({"path": path, "bytes": buf.len()}));
        }
    }
    let range = |v: &[f64]| json!([v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max)]);
    let arms: Vec<Value> = (0..na)
        .map(|i| {
            let tps: Vec<f64> = med_step[i].iter().map(|s| 1.0 / s).collect();
            json!({"arm": names[i], "mask": masks[i], "logits_identical": same_arm[i],
                   "round_step_medians": med_step[i], "round_issue_medians": med_issue[i],
                   "step_median_of_rounds": med(&med_step[i]), "issue_median_of_rounds": med(&med_issue[i]),
                   "tokens_per_second_median": med(&tps), "tokens_per_second_round_range": range(&tps),
                   "ratio_over_base_tokens_per_second": {"per_round": ratios[i], "median": med(&ratios[i]), "range": range(&ratios[i])}})
        })
        .collect();
    let identical = same_arm.iter().all(|&s| s);
    let report = json!({
        "bin": "inkrun", "mode": "p1-ab", "device": args.device,
        "config": args.config, "checkpoint": args.checkpoint, "layers_dir": args.layers, "tokens_file": args.tokens,
        "prompt_tokens": prompt.len(), "steps_per_arm": args.n - 1, "rounds": rounds,
        "kv_window": match model.kv_window() { None => json!("full"), Some(s) => json!({"bounded_slack": s}) },
        "arms": arms, "logits_identical": identical, "logits_files": files,
        "rows": rows, "provenance": provenance,
    });
    std::fs::write(&args.out, serde_json::to_string_pretty(&report)?).with_context(|| format!("write {}", args.out.display()))?;
    for (i, n) in names.iter().enumerate() {
        eprintln!("inkrun: p1-ab {n}: logits identical {}, ratio median {:.4} range {}", same_arm[i], med(&ratios[i]), range(&ratios[i]));
    }
    eprintln!("inkrun: p1-ab logits identical across arms and rounds: {identical}");
    Ok(())
}

/// One arm of `--rows-ab`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum RowsArm {
    /// `ROWS_MAX` one-row decode steps in a row from the held context: the
    /// served step, the unit of every ratio.
    Seq,
    /// The rows step of stage fT (`inkling::rows_step`, CUDA): the one-row
    /// kernels over `T` rows, every row's logits, then its commit of the `T`.
    Fused(usize),
    /// `Fused` with each expert of the rows' union read once
    /// (`RowsLevers::union`).
    Union(usize),
    /// `Fused` on the wide rows kernels (`RowsLevers::wide`).
    Wide(usize),
    /// `Wide` with each expert of the rows' union read once (`RowsLevers::shared`).
    Shared(usize),
    /// `Shared` with the rows levers (`RowsLevers::once`): the int8
    /// attention rows dequantized once a chunk, `rotreg` in the down rotation;
    /// the same launches as `Shared` without `--attn-q8 on` and `--p1` rotreg.
    Once(usize),
}

impl RowsArm {
    fn name(self) -> String {
        match self {
            RowsArm::Seq => "dseq".into(),
            RowsArm::Fused(t) => format!("f{t}"),
            RowsArm::Union(t) => format!("u{t}"),
            RowsArm::Wide(t) => format!("w{t}"),
            RowsArm::Shared(t) => format!("s{t}"),
            RowsArm::Once(t) => format!("o{t}"),
        }
    }
}

/// The served prompt path of CUDA (`llvq-runtime/src/inkling.rs`): the
/// experts of all rows in one launch a step and the score bias built on the
/// device. Every several-row arm of `--rows-ab` runs on it.
#[allow(unused_variables)]
fn set_served_rows(model: &mut Inkling, dev: &Device) -> Result<()> {
    model.set_moe_batch_rows(true);
    #[cfg(any(llvq_cuda, all(target_os = "macos", feature = "metal")))]
    {
        llvq_llm::inkling::attn_bias::set_on_device(Some(dev))?;
        Ok(())
    }
    #[cfg(not(any(llvq_cuda, all(target_os = "macos", feature = "metal"))))]
    bail!("--rows-ab: the served prompt path needs CUDA or Metal")
}

/// The logits of a call read to the host as f32 rows.
fn host_rows(logits: &Tensor) -> Result<Vec<Vec<f32>>> {
    let l = logits.to_dtype(candle_core::DType::F32)?.to_device(&Device::Cpu)?;
    let v = l.flatten_all()?.to_vec1::<f32>()?;
    let vocab = *l.dims().last().context("logits without a dimension")?;
    Ok(v.chunks(vocab).map(<[f32]>::to_vec).collect())
}

/// The first maximum of a row and the margin to the runner-up.
fn row_top2(v: &[f32]) -> (u32, f32) {
    let (mut i1, mut b1, mut b2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > b1 {
            b2 = b1;
            b1 = x;
            i1 = i;
        } else if x > b2 {
            b2 = x;
        }
    }
    (i1 as u32, b1 - b2)
}

/// Run `f` with this model's rows levers set to `rows`, then back to the served ones, on success or error.
#[cfg(llvq_cuda)]
fn with_rows<T>(model: &Inkling, rows: RowsLevers, f: impl FnOnce() -> Result<T>) -> Result<T> {
    model.set_rows_levers(rows);
    let r = f();
    model.set_rows_levers(RowsLevers::default());
    r
}

/// One call of `arm` on the held context, ended on the host: the seconds of
/// each timed unit (one for a several-row call, its commit drained, one a step
/// for `dseq`) and the logits rows read. The cache is rolled back to `mark`
/// after it and the device drained, so no rollback runs inside the next
/// timed unit (each arm timed before 2026-12-13 carried the previous call's
/// rollback, about 3.7 ms on the L40S).
fn rows_call(
    model: &Inkling,
    dev: &Device,
    cache: &mut llvq_llm::inkling::InklingCache,
    mark: &llvq_llm::inkling::InklingMark,
    arm: RowsArm,
    g: &[u32],
) -> Result<(Vec<f64>, Vec<Vec<f32>>)> {
    let at = cache.len();
    let mut secs = vec![];
    let mut rows = vec![];
    match arm {
        RowsArm::Seq => {
            for (i, &tk) in g.iter().take(ROWS_MAX).enumerate() {
                let t = Instant::now();
                let l = CausalLm::step(model, tk, at + i, cache)?;
                let r = host_rows(&l)?;
                secs.push(t.elapsed().as_secs_f64());
                rows.extend(r);
            }
        }
        #[cfg(llvq_cuda)]
        RowsArm::Fused(n) | RowsArm::Union(n) | RowsArm::Wide(n) | RowsArm::Shared(n) | RowsArm::Once(n) => {
            let lv = RowsLevers {
                union: matches!(arm, RowsArm::Union(_)),
                wide: matches!(arm, RowsArm::Wide(_) | RowsArm::Shared(_) | RowsArm::Once(_)),
                shared: matches!(arm, RowsArm::Shared(_) | RowsArm::Once(_)),
                once: matches!(arm, RowsArm::Once(_)),
            };
            with_rows(model, lv, || {
                let t = Instant::now();
                let out = model.forward_rows(&g[..n], cache, &[])?;
                rows = host_rows(&out.logits)?;
                model.commit_rows(out, n)?;
                dev.synchronize()?;
                secs.push(t.elapsed().as_secs_f64());
                Ok(())
            })?;
        }
        #[cfg(not(llvq_cuda))]
        RowsArm::Fused(_) | RowsArm::Union(_) | RowsArm::Wide(_) | RowsArm::Shared(_) | RowsArm::Once(_) => bail!("--rows-ab: the fT arm needs CUDA"),
    }
    cache.rollback(mark)?;
    dev.synchronize()?;
    Ok((secs, rows))
}

/// `--rows-ab`: what a pass of `T` rows costs after a held context, in
/// served decode steps (the module's doc and
/// `proofs/preregistration-inkling-spec-s1-2026-12-11.md`). For each
/// context: the prompt read in its pieces, the model's next `ROWS_MAX + 2`
/// greedy tokens decoded by one-row steps (the `ROWS_MAX + 1` logits rows
/// after the first are the reference rows; the last one is what the commit
/// check of all `ROWS_MAX` rows reads), a rollback; then one dropped warm-up round and `rounds` rounds, the
/// arm order rotated by one a round, each arm called `--reps` times and its
/// median kept, every call drained after its rollback (`rows_call`). The
/// ratio of an arm is its median over the `dseq` median of the same round;
/// `w{T}` over `s{T}` is formed round by round at each `T` both ran. After
/// the rounds, one drained pass of the 1-, 2-, 4-, 8-, 12- and 16-row arms that ran under the
/// phase clock, then one under the kernel census (with `--kernel-times on`,
/// the census of `dseq`'s one-row steps too).
fn rows_ab(model: &mut Inkling, args: &Args, dev: &Device, text: &[u32], rounds: usize, provenance: Value) -> Result<()> {
    let med = |v: &[f64]| -> f64 {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
    };
    let range = |v: &[f64]| json!([v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max)]);
    let mut arms = vec![RowsArm::Seq];
    let kind = |c: char| args.rows_kinds.contains(&c);
    // Stage fT, where the served one-row configuration allows it.
    #[cfg(llvq_cuda)]
    let fused_refusal = model.rows_refusal();
    #[cfg(not(llvq_cuda))]
    let fused_refusal = Some("not a CUDA build".to_string());
    match &fused_refusal {
        None => {
            if kind('f') {
                arms.extend(args.rows.iter().map(|&t| RowsArm::Fused(t)));
            }
            if kind('u') {
                arms.extend(args.rows.iter().map(|&t| RowsArm::Union(t)));
            }
            if kind('w') {
                arms.extend(args.rows.iter().map(|&t| RowsArm::Wide(t)));
            }
            if kind('s') {
                arms.extend(args.rows.iter().map(|&t| RowsArm::Shared(t)));
            }
            if kind('o') {
                arms.extend(args.rows.iter().map(|&t| RowsArm::Once(t)));
            }
        }
        Some(why) => eprintln!("inkrun: rows-ab: no fT arm: {why}"),
    }
    let na = arms.len();
    set_served_rows(model, dev)?;
    // The longest pass of the arms: 8, or up to 16 under `--rows-max 16`; the reference rows reach it.
    let rmax = args.rows.iter().copied().max().unwrap_or(ROWS_MAX).max(ROWS_MAX);
    let mut per_context = vec![];
    for &n_ctx in &args.contexts {
        if n_ctx + rmax + 1 > text.len() {
            bail!("--contexts {n_ctx}: the prompt array holds {} ids, {} needed", text.len(), n_ctx + rmax + 1);
        }
        let mut cache = model.new_cache();
        cache.reserve(n_ctx + 2 * rmax + 2)?;
        dev.synchronize()?;
        let t = Instant::now();
        let logits = CausalLm::prefill(model, &text[..n_ctx], &mut cache)?;
        let first = host_rows(&logits)?;
        let seconds_prefill = t.elapsed().as_secs_f64();
        let mark = cache.mark();
        // The model's own greedy continuation g0..g9 and the one-row logits after each: the reference rows.
        // Row rmax is read by the commit check that keeps all rmax rows of a pass.
        let mut g = vec![row_top2(&first[0]).0];
        let mut reference: Vec<Vec<f32>> = vec![];
        for i in 0..=rmax {
            let l = CausalLm::step(model, g[i], n_ctx + i, &mut cache)?;
            let r = host_rows(&l)?.remove(0);
            g.push(row_top2(&r).0);
            reference.push(r);
        }
        cache.rollback(&mark)?;
        eprintln!("inkrun: rows-ab context {n_ctx}: prefill {seconds_prefill:.2} s, greedy continuation {g:?}");
        let mut arm_med: Vec<Vec<f64>> = vec![vec![]; na];
        let mut ratio: Vec<Vec<f64>> = vec![vec![]; na];
        let mut first_rows: Vec<Option<Vec<Vec<f32>>>> = vec![None; na];
        let mut same_as_first = vec![true; na];
        let mut log: Vec<Value> = vec![];
        for r in 0..=rounds {
            let mut round_med = vec![f64::NAN; na];
            for j in 0..na {
                let a = (j + r) % na;
                let arm = arms[a];
                let mut s = vec![];
                for _ in 0..args.reps {
                    let (secs, rows) = rows_call(model, dev, &mut cache, &mark, arm, &g)?;
                    s.push(med(&secs));
                    match &first_rows[a] {
                        None => first_rows[a] = Some(rows),
                        Some(f) => same_as_first[a] &= *f == rows,
                    }
                }
                round_med[a] = med(&s);
                if r > 0 {
                    log.push(json!({"round": r, "arm": arm.name(), "seconds": s, "median": round_med[a]}));
                }
            }
            if r == 0 {
                continue; // the warm-up round
            }
            for a in 0..na {
                arm_med[a].push(round_med[a]);
                ratio[a].push(round_med[a] / round_med[0]);
            }
            eprintln!(
                "inkrun: rows-ab context {n_ctx} round {r}: {}",
                (0..na).map(|a| format!("{} {:.2} ms", arms[a].name(), 1e3 * round_med[a])).collect::<Vec<_>>().join(", ")
            );
        }
        // Each several-row arm against the one-row reference rows.
        let mut rows_vs_reference = vec![];
        for (a, arm) in arms.iter().enumerate() {
            let rows = first_rows[a].as_ref().expect("one round at least");
            let reference_rows: Vec<&Vec<f32>> = match arm {
                RowsArm::Seq => reference.iter().take(ROWS_MAX).collect(),
                _ => reference.iter().take(rows.len()).collect(),
            };
            let per_row: Vec<Value> = rows
                .iter()
                .zip(&reference_rows)
                .enumerate()
                .map(|(i, (x, y))| {
                    let (ax, _) = row_top2(x);
                    let (ay, my) = row_top2(y);
                    let maxdiff = x.iter().zip(y.iter()).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                    json!({"row": i, "argmax": ax, "reference_argmax": ay, "reference_margin": my,
                           "same_argmax": ax == ay, "bit_identical": x == *y, "max_abs_diff": maxdiff})
                })
                .collect();
            rows_vs_reference.push(json!({"arm": arm.name(), "rows": per_row}));
        }
        // fT's commit: keep m of n rows, then one one-row step of g[m]; its
        // logits must be the reference row m, bit for bit (rings and cache
        // as m one-row steps leave them).
        #[cfg(llvq_cuda)]
        let commit_check: Vec<Value> = if fused_refusal.is_none() {
            let mut v = vec![];
            // (wide, shared, once) kernel sets, each checked
            let sets: Vec<(bool, bool, bool)> =
                [(kind('f') || kind('u'), (false, false, false)), (kind('w'), (true, false, false)), (kind('s'), (true, true, false)), (kind('o'), (true, true, true))]
                    .into_iter().filter(|x| x.0).map(|x| x.1).collect();
            for (wide, shared, once) in sets {
                with_rows(model, RowsLevers { wide, shared, union: false, once }, || {
                    for &n in &args.rows {
                        // Every count kept, the whole pass included: n = ROWS_MAX is the best case of a draft.
                        let mut kept = vec![0, n / 2, n];
                        kept.dedup();
                        for m in kept {
                            let out = model.forward_rows(&g[..n], &mut cache, &[])?;
                            model.commit_rows(out, m)?;
                            let l = CausalLm::step(model, g[m], n_ctx + m, &mut cache)?;
                            let r = host_rows(&l)?.remove(0);
                            cache.rollback(&mark)?;
                            let (ax, _) = row_top2(&r);
                            v.push(json!({"wide": wide, "shared": shared, "once": once, "rows": n, "kept": m, "next_argmax": ax, "reference_argmax": row_top2(&reference[m]).0,
                                          "bit_identical": r == reference[m]}));
                        }
                    }
                    Ok(())
                })?;
            }
            eprintln!("inkrun: rows-ab context {n_ctx} fT commit check: {}", Value::Array(v.clone()));
            v
        } else {
            vec![]
        };
        #[cfg(not(llvq_cuda))]
        let commit_check: Vec<Value> = vec![];
        // One drained pass of a few arms under the phase clock, then under the kernel census.
        let mut phase_split = serde_json::Map::new();
        let mut census = serde_json::Map::new();
        // Rows 1, 2, 4, 8, 12 and 16 of each kind run (12 and 16 under `--rows-max 16`), and with `--kernel-times on` the one-row steps of `dseq` too.
        let mut probe: Vec<RowsArm> = [1usize, 2, 4, 8, 12, 16]
            .into_iter()
            .flat_map(|t| [RowsArm::Fused(t), RowsArm::Union(t), RowsArm::Wide(t), RowsArm::Shared(t), RowsArm::Once(t)])
            .filter(|a| arms.contains(a))
            .collect();
        if args.kernel_times {
            probe.insert(0, RowsArm::Seq);
        }
        for &arm in &probe {
            phases::start(dev)?;
            let t = Instant::now();
            rows_call(model, dev, &mut cache, &mark, arm, &g)?;
            phases::mark(dev, phases::Phase::Readback)?;
            let acc = phases::stop();
            let parts: serde_json::Map<String, Value> =
                phases::ALL.iter().zip(acc).map(|(p, s)| (p.name().to_string(), json!(s))).collect();
            phase_split.insert(arm.name(), json!({"total": t.elapsed().as_secs_f64(), "parts": parts}));
            llvq_llm::inkling::take_kernel_times();
            llvq_llm::inkling::take_kernel_launches();
            model.set_kernel_profile(true);
            let r = rows_call(model, dev, &mut cache, &mark, arm, &g);
            model.set_kernel_profile(false);
            r?;
            let kt: Vec<Value> = llvq_llm::inkling::take_kernel_times()
                .into_iter()
                .map(|(k, n, s)| json!({"kernel": k, "launches": n, "seconds": s}))
                .collect();
            census.insert(arm.name(), json!({"counted_launches": llvq_llm::inkling::take_kernel_launches(), "kernels": kt}));
        }
        let arm_reports: Vec<Value> = (0..na)
            .map(|a| {
                json!({"arm": arms[a].name(), "rows": match arms[a] { RowsArm::Fused(t) | RowsArm::Union(t) | RowsArm::Wide(t) | RowsArm::Shared(t) | RowsArm::Once(t) => t, RowsArm::Seq => 1 },
                       "round_medians_seconds": arm_med[a], "median_seconds": med(&arm_med[a]),
                       "ratio_over_dseq": {"per_round": ratio[a], "median": med(&ratio[a]), "range": range(&ratio[a])},
                       "logits_same_every_call": same_as_first[a]})
            })
            .collect();
        for a in 0..na {
            eprintln!("inkrun: rows-ab context {n_ctx} {}: {:.2} ms, {:.3} decode steps {}", arms[a].name(),
                      1e3 * med(&arm_med[a]), med(&ratio[a]), range(&ratio[a]));
        }
        // Wide against shared at each row count both ran: the ratio and the difference of the two medians, formed
        // round by round.
        let mut wide_over_shared = vec![];
        for &t in &args.rows {
            let (Some(w), Some(sh)) = (arms.iter().position(|&a| a == RowsArm::Wide(t)), arms.iter().position(|&a| a == RowsArm::Shared(t))) else {
                continue;
            };
            let q: Vec<f64> = arm_med[w].iter().zip(&arm_med[sh]).map(|(a, b)| a / b).collect();
            let d: Vec<f64> = arm_med[w].iter().zip(&arm_med[sh]).map(|(a, b)| 1e3 * (a - b)).collect();
            eprintln!("inkrun: rows-ab context {n_ctx} w{t} over s{t}: x{:.3} {}, {:+.2} ms {}", med(&q), range(&q), med(&d), range(&d));
            wide_over_shared.push(json!({"rows": t, "ratio": {"per_round": q, "median": med(&q), "range": range(&q)},
                                         "difference_ms": {"per_round": d, "median": med(&d), "range": range(&d)}}));
        }
        for rv in &rows_vs_reference {
            if rv["arm"].as_str().is_some_and(|a| a.starts_with(['f', 'u', 'w', 's', 'o'])) {
                let rows = rv["rows"].as_array().map(Vec::as_slice).unwrap_or_default();
                let bit = rows.iter().all(|r| r["bit_identical"] == json!(true));
                let arg = rows.iter().all(|r| r["same_argmax"] == json!(true));
                eprintln!("inkrun: rows-ab context {n_ctx} {} vs one-row reference: bit identical {bit}, same argmax {arg}", rv["arm"]);
            }
        }
        per_context.push(json!({"context": n_ctx, "seconds_prefill": seconds_prefill, "greedy": g,
                                "arms": arm_reports, "wide_over_shared": wide_over_shared,
                                "rows_vs_one_row_reference": rows_vs_reference, "ft_commit_check": commit_check, "phases": phase_split,
                                "census": census, "rounds_log": log, "memory_end": memory(dev)}));
        drop(cache);
    }
    let report = json!({
        "bin": "inkrun", "mode": "rows-ab", "device": args.device,
        "config": args.config, "checkpoint": args.checkpoint, "layers_dir": args.layers, "tokens_file": args.tokens,
        "prompt_key": args.prompt_key, "rounds": rounds, "reps": args.reps, "rows": args.rows,
        "prefill_chunk": model.prefill_piece(), "attn_chunk": model.attn_chunk(),
        "several_rows": "experts batched, score bias on the device (served); fT arms: the one-row kernels over T rows (inkling::rows_step)",
        "ft_refusal": fused_refusal,
        "kv_window": match model.kv_window() { None => json!("full"), Some(s) => json!({"bounded_slack": s}) },
        "contexts": per_context, "provenance": provenance,
    });
    std::fs::write(&args.out, serde_json::to_string_pretty(&report)?).with_context(|| format!("write {}", args.out.display()))?;
    Ok(())
}

/// The prompt kinds `--spec` reads from its prompt file, in this order.
#[cfg(llvq_cuda)]
const SPEC_KINDS: [&str; 4] = ["reasoning", "code", "chat", "edit"];

/// `--spec R`: greedy decoding with the block drafter verified by the rows step (stage S2, CUDA), against plain greedy
/// decoding. Round 0 runs every arm on every prompt and is the token gate (the drafted tokens equal the plain ones,
/// prompt by prompt); rounds 1..=R are timed, the arm order rotated by one a round and a prompt. Every round is gated.
/// The report: tokens per second a kind and arm, the ratio over the plain arm of the same round, acceptance, the
/// drafter's share, and the memory the drafter adds.
#[cfg(llvq_cuda)]
fn spec(model: &Inkling, args: &Args, dev: &Device, rounds: usize, provenance: Value, mem_resident: Value) -> Result<()> {
    use llvq_llm::inkling::dflash2::{DFlash2, DFlash2Config};
    use llvq_llm::inkling::draft::{DraftConfig, Drafter};
    use llvq_llm::inkling::drafters::InkDrafter;
    if let Some(why) = model.rows_refusal() {
        bail!("--spec: the rows step refuses this model: {why}");
    }
    let med = |v: &[f64]| -> f64 {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n == 0 { f64::NAN } else if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
    };
    let pf: Value = serde_json::from_str(&std::fs::read_to_string(args.spec_prompts.as_ref().expect("checked"))?)?;
    let stop: Vec<u32> = serde_json::from_value(pf["stop"].clone()).context("stop")?;
    let mut ps: Vec<(String, String, Vec<u32>)> = vec![];
    for kind in SPEC_KINDS {
        let mut n = 0;
        for p in pf["prompts"].as_array().context("prompts")? {
            if p["kind"] == kind && n < args.spec_per_kind {
                ps.push((kind.into(), p["id"].as_str().context("id")?.into(), serde_json::from_value(p["ids"].clone())?));
                n += 1;
            }
        }
    }
    let dtype = match args.spec_dtype.as_str() {
        "f32" => candle_core::DType::F32,
        "f16" => candle_core::DType::F16,
        "bf16" => candle_core::DType::BF16,
        v => bail!("--spec-dtype {v}"),
    };
    dev.synchronize()?;
    // `--peak-probe on`: the largest allocated size read after every layer visit (prompt, one-row steps, rows
    // passes) and after every drafting, before and after a drain, over the whole spec run, the drafter loaded.
    let peak = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let read_peak = {
        let (d, p) = (dev.clone(), peak.clone());
        move || {
            for drained in [false, true] {
                if drained {
                    let _ = d.synchronize();
                }
                if let Some(b) = allocated(&d) {
                    p.fetch_max(b, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    };
    if args.peak_probe {
        let r = read_peak.clone();
        model.set_visit_probe(Some(Box::new(r)));
    }
    let mem_before_drafter = memory(dev);
    // The head (`--mtp`), DFlash2 (`--dflash2`), or both (`--drafter head,dflash2`).
    let mut head: Option<Drafter> = None;
    if args.drafter_head {
        let dcfg = DraftConfig::from_config(args.mtp_config.as_ref().expect("checked"))?;
        let mut d = Drafter::load(args.mtp.as_ref().expect("checked"), dcfg, dev, dtype)?;
        d.set_context_prealloc(args.draft_prealloc)?;
        eprintln!("inkrun: spec: head drafter {:.3} GB of weights in {dtype:?}", d.weight_bytes() as f64 / 1e9);
        head = Some(d);
    }
    dev.synchronize()?;
    let mem_after_drafter = memory(dev);
    let mut dflash: Option<DFlash2> = None;
    if let Some(dir) = &args.dflash2 {
        let cfg = DFlash2Config::from_config(&dir.join("config.json"))?;
        let d = DFlash2::load(&dir.join("model.safetensors"), cfg, dev, dtype)?;
        d.check_target(model.cfg.hidden_size, model.cfg.unpadded_vocab_size)?;
        eprintln!("inkrun: spec: DFlash2 drafter {:.3} GB of weights in {dtype:?}", InkDrafter::weight_bytes(&d) as f64 / 1e9);
        dflash = Some(d);
    }
    dev.synchronize()?;
    let mem_after_dflash2 = memory(dev);
    let drafter_bytes = head.as_ref().map_or(0, |d| d.weight_bytes());
    let dflash2_bytes = dflash.as_ref().map_or(0, InkDrafter::weight_bytes);
    eprintln!("inkrun: spec: {} prompts", ps.len());
    let tokenizer = match &args.spec_tokenizer {
        Some(p) => Some(llvq_llm::tokenizers::Tokenizer::from_file(p).map_err(|e| anyhow::anyhow!("--spec-tokenizer {}: {e}", p.display()))?),
        None => None,
    };
    // Arm codes: 0 plain, k drafted with the experts read once a slot, UNION_ARM + k once an expert of the union,
    // WIDE_ARM + k on the wide rows kernels, AUTO_ARM the drafts chosen pass by pass (on the wide kernels when
    // `wide` is among the kinds of --spec-moe).
    const UNION_ARM: usize = 100;
    const WIDE_ARM: usize = 200;
    const AUTO_ARM: usize = 300;
    const TRACE_ARM: usize = 400;
    const SHARED_ARM: usize = 500;
    // LEVER_ARM + i: the auto arm on path i of --draft-levers (i >= 1; path 0 is `old`, the AUTO_ARM)
    const LEVER_ARM: usize = 600;
    // COPY_ARM + i: the auto arm with draft source i of --spec-draft (sources other than `head`)
    const COPY_ARM: usize = 700;
    // DF_ARM + a: arm `a` with DFlash2 as its drafter, beside the head's (`--drafter head,dflash2`); with DFlash2 alone
    // every drafted arm keeps its code and drafts with DFlash2.
    const DF_ARM: usize = 10_000;
    use llvq_llm::decode::Sources;
    use llvq_llm::inkling::draft::DraftLever;
    let kinds: Vec<&str> = args.spec_moe.split(',').flat_map(|m| if m == "both" { vec!["slot", "union"] } else { vec![m] }).collect();
    let mut arms: Vec<usize> = vec![0];
    if kinds.contains(&"slot") {
        arms.extend(args.spec_k.iter().copied());
    }
    if kinds.contains(&"union") {
        arms.extend(args.spec_k.iter().map(|k| UNION_ARM + k));
    }
    if kinds.contains(&"wide") {
        arms.extend(args.spec_k.iter().map(|k| WIDE_ARM + k));
    }
    if kinds.contains(&"shared") {
        arms.extend(args.spec_k.iter().map(|k| SHARED_ARM + k));
    }
    // auto and trace run on the shared kernels when `shared` is a kind, else on the wide ones when `wide` is; with
    // both, on the server's form (`SpecRows::SERVED`), so the auto arm is the served one
    let auto_shared = kinds.contains(&"shared") && !(kinds.contains(&"wide") && llvq_llm::inkling::SpecRows::SERVED == llvq_llm::inkling::SpecRows::Wide);
    // The rows levers for every rows pass of this run (`once`), the other rows kernels set arm by arm below.
    let once = args.rows_levers;
    let auto_wide = auto_shared || kinds.contains(&"wide");
    if args.spec_auto.is_some() {
        arms.push(AUTO_ARM);
    }
    if args.spec_trace.is_some() {
        arms.push(TRACE_ARM);
    }
    for i in 1..args.draft_levers.len() {
        arms.push(LEVER_ARM + i);
    }
    for i in 0..args.spec_draft.len() {
        arms.push(COPY_ARM + i);
    }
    // Both drafters: a DFlash2 twin of every drafted arm but the trace and the lever arms, which time the head.
    if head.is_some() && dflash.is_some() {
        let twins: Vec<usize> =
            arms.iter().filter(|&&a| a != 0 && a != TRACE_ARM && !(LEVER_ARM + 1..COPY_ARM).contains(&a)).map(|a| DF_ARM + a).collect();
        arms.extend(twins);
    }
    // the fused path compiles its unit now, before any timing
    let mut fused_unit = None;
    if args.draft_levers.contains(&DraftLever::Fused) || args.draft_path == DraftLever::Fused {
        let drafter = head.as_mut().expect("the head's levers need the head");
        drafter.set_lever(DraftLever::Fused)?;
        fused_unit = drafter.fused_unit();
        drafter.set_lever(DraftLever::Old)?;
        if model.head_raw().is_none() {
            bail!("--draft-levers or --draft-path fused: the fused pick reads the int4 head (--head-table), and this model has the BF16 rows");
        }
    }
    let auto = args.spec_auto;
    let base_name = |a: usize| match a {
        0 => "plain".to_string(),
        AUTO_ARM => "auto".to_string(),
        a if a >= COPY_ARM => format!("auto-{}", args.spec_draft[a - COPY_ARM].name()),
        a if a > LEVER_ARM => format!("auto-{}", args.draft_levers[a - LEVER_ARM].name()),
        TRACE_ARM => "trace".to_string(),
        a if a >= SHARED_ARM => format!("s{}", a - SHARED_ARM),
        a if a >= WIDE_ARM => format!("w{}", a - WIDE_ARM),
        a if a >= UNION_ARM => format!("u{}", a - UNION_ARM),
        a => format!("k{a}"),
    };
    let arm_name = |a: usize| if a >= DF_ARM { format!("df-{}", base_name(a - DF_ARM)) } else { base_name(a) };
    let mut runs = vec![];
    let mut mismatches = vec![];
    let mut draft_mismatches: Vec<Value> = vec![];
    let mut draft_census: std::collections::BTreeMap<&'static str, std::collections::BTreeMap<&'static str, (u64, f64)>> = Default::default();
    let mut lever_positions = 0usize;
    let mut used_max = 0u64;
    let mut cache_max = 0usize;
    // (kind, arm, round) -> (tokens, decode seconds)
    let mut acc: std::collections::BTreeMap<(String, usize, usize), (usize, f64)> = Default::default();
    for r in 0..=rounds {
        for (pi, (kind, id, ids)) in ps.iter().enumerate() {
            let mut order = arms.clone();
            order.rotate_left((r + pi) % arms.len());
            let mut got: std::collections::BTreeMap<usize, llvq_llm::inkling::spec_cuda::GenOut> = Default::default();
            for &arm in &order {
                let mut cache = model.new_cache();
                cache.reserve(ids.len() + args.spec_max_new + ROWS_MAX + 2)?;
                // The arm's code without its drafter, and whether DFlash2 drafts it.
                let (k, use_df) = if arm >= DF_ARM { (arm - DF_ARM, true) } else { (arm, head.is_none()) };
                let lever = (LEVER_ARM + 1..COPY_ARM).contains(&k);
                let copy_arm = k >= COPY_ARM;
                let adaptive = k == AUTO_ARM || k == TRACE_ARM || lever || copy_arm;
                model.set_rows_levers(RowsLevers {
                    union: (UNION_ARM..WIDE_ARM).contains(&k),
                    wide: (WIDE_ARM..AUTO_ARM).contains(&k) || (k > SHARED_ARM && !lever && !copy_arm) || (adaptive && auto_wide),
                    shared: (k > SHARED_ARM && !lever && !copy_arm) || (adaptive && auto_shared),
                    once,
                });
                if let Some(h) = head.as_mut() {
                    h.set_lever(if lever { args.draft_levers[k - LEVER_ARM] } else { args.draft_path })?;
                }
                let d: &mut dyn InkDrafter = match (use_df, head.as_mut(), dflash.as_mut()) {
                    (true, _, Some(df)) => df,
                    (false, Some(h), _) => h,
                    _ => bail!("arm {}: its drafter is not loaded", arm_name(arm)),
                };
                let g = if k == 0 {
                    model.greedy_plain(&mut cache, ids, args.spec_max_new, &stop)
                } else if k == TRACE_ARM {
                    let h = head.as_mut().expect("the trace arm drafts with the head");
                    model.greedy_trace(&mut cache, h, ids, args.spec_max_new, &stop, args.spec_trace.expect("a trace arm"))
                } else if k == AUTO_ARM || lever || copy_arm {
                    let src = if copy_arm { args.spec_draft[k - COPY_ARM] } else { Sources::HEAD };
                    model.greedy_auto(&mut cache, d, ids, args.spec_max_new, &stop, auto.expect("an auto arm"), src)
                } else {
                    model.greedy_drafted(&mut cache, d, ids, args.spec_max_new, &stop, k % UNION_ARM)
                };
                model.set_rows_levers(RowsLevers { once, ..RowsLevers::default() });
                if let Some(h) = head.as_mut() {
                    h.set_lever(DraftLever::Old)?;
                }
                let g = g?;
                dev.synchronize()?;
                if args.peak_probe {
                    read_peak();
                }
                if let Some(u) = memory(dev)["used"].as_u64() {
                    used_max = used_max.max(u);
                }
                cache_max = cache_max.max(head.as_ref().map_or(0, |d| d.cache_bytes())).max(dflash.as_ref().map_or(0, |d| d.cache_bytes()));
                got.insert(arm, g);
                drop(cache);
            }
            let plain = got[&0].tokens.clone();
            if r == 0 && !args.draft_levers.is_empty() {
                let drafter = head.as_ref().expect("the lever check drafts with the head");
                let mut forks = vec![];
                for &l in &args.draft_levers {
                    let mut f = drafter.fork()?;
                    f.set_lever(l)?;
                    forks.push(f);
                }
                let mut cache = model.new_cache();
                cache.reserve(ids.len() + args.spec_max_new + ROWS_MAX + 2)?;
                model.set_rows_levers(RowsLevers { wide: auto_wide, shared: auto_shared, union: false, once });
                let c = model.lever_check(&mut cache, &mut forks, ids, args.spec_max_new, &stop, drafter.max_drafts(), true);
                model.set_rows_levers(RowsLevers { once, ..RowsLevers::default() });
                let c = c?;
                drop(cache);
                let same_tokens = c.tokens == plain;
                if !same_tokens {
                    let m = json!({"round": r, "kind": kind, "id": id, "arm": "lever-check", "plain_len": plain.len(), "drafted_len": c.tokens.len()});
                    eprintln!("inkrun: spec MISMATCH {m}");
                    mismatches.push(m);
                }
                for (i, &l) in args.draft_levers.iter().enumerate() {
                    eprintln!("inkrun: spec lever check {kind} {id} {}: {} of {} positions differ from old, drafting {:.3} s (drained)",
                              l.name(), c.differ[i], c.positions, c.draft_s[i]);
                    if c.differ[i] > 0 {
                        let (at, a, b) = c.first[i].clone().expect("a first difference");
                        let m = json!({"kind": kind, "id": id, "lever": l.name(), "differ": c.differ[i], "positions": c.positions,
                                       "first_position": at, "old": a, "lever_chain": b});
                        eprintln!("inkrun: spec DRAFT MISMATCH {m}");
                        draft_mismatches.push(m);
                    }
                    let e = draft_census.entry(l.name()).or_default();
                    for &(name, n, s) in &c.census[i] {
                        let x = e.entry(name).or_insert((0u64, 0.0f64));
                        x.0 += n;
                        x.1 += s;
                    }
                }
                lever_positions += c.positions;
            }
            for (&k, g) in &got {
                let n = plain.len().min(g.tokens.len());
                let d = (0..n).find(|&i| plain[i] != g.tokens[i]).or(if plain.len() != g.tokens.len() { Some(n) } else { None });
                if let Some(i) = d {
                    let m = json!({"round": r, "kind": kind, "id": id, "arm": arm_name(k), "first_diff": i, "plain": plain.get(i),
                                   "drafted": g.tokens.get(i), "plain_len": plain.len(), "drafted_len": g.tokens.len()});
                    eprintln!("inkrun: spec MISMATCH {m}");
                    mismatches.push(m);
                }
                if r > 0 {
                    let e = acc.entry((kind.clone(), k, r)).or_default();
                    e.0 += g.tokens.len();
                    e.1 += g.decode_s;
                }
                let tps = g.tokens.len() as f64 / g.decode_s.max(1e-9);
                eprintln!("inkrun: spec round {r} {kind} {id} {}: {} tokens, {tps:.1} tok/s, {} passes, accepted {}/{}, draft {:.2} s, same {}{}{}{}",
                          arm_name(k), g.tokens.len(), g.passes, g.accepted, g.drafted, g.draft_s, d.is_none(),
                          if g.chosen.is_empty() { String::new() } else { format!(", drafts chosen a pass {:?}", g.chosen) },
                          if g.copy_passes == 0 { String::new() } else { format!(", copied passes {}, copies kept {}/{}", g.copy_passes, g.copy_accepted, g.copy_drafted) },
                          if g.gate_opens == 0 { String::new() } else { format!(", copy gate opened {}", g.gate_opens) });
                runs.push(json!({"round": r, "kind": kind, "id": id, "k": if k % DF_ARM >= AUTO_ARM { 0 } else { k % DF_ARM % UNION_ARM }, "arm": arm_name(k), "same_as_plain": d.is_none(),
                                 "drafter": if k == 0 { "none" } else if k >= DF_ARM || head.is_none() { "dflash2" } else { "head" },
                                 "tokens": g.tokens.len(), "first_s": g.first_s, "decode_s": g.decode_s, "passes": g.passes,
                                 "drafted": g.drafted, "accepted": g.accepted, "draft_s": g.draft_s, "hist": g.hist, "chosen": g.chosen,
                                 "copy_passes": g.copy_passes, "copy_drafted": g.copy_drafted, "copy_accepted": g.copy_accepted,
                                 "gate_opens": g.gate_opens,
                                 "tok_per_s": tps, "token_ids": if r == 0 { json!(g.tokens) } else { Value::Null },
                                 "text": match (&tokenizer, r == 0 && k == 0) {
                                     (Some(t), true) => json!(t.decode(&g.tokens, true).map_err(|e| anyhow::anyhow!("decode: {e}"))?),
                                     _ => Value::Null,
                                 },
                                 "pass_log": g.pass_log, "trace": if g.trace.is_empty() { Value::Null } else { json!(g.trace) }}));
            }
        }
    }
    let mut summary = serde_json::Map::new();
    // `edit` only when the prompt file holds one: the report of a file without it is the one it was.
    for kind in SPEC_KINDS.into_iter().filter(|&k| k != "edit" || ps.iter().any(|p| p.0 == k)) {
        let mut per = serde_json::Map::new();
        for &k in &arms {
            let ratios: Vec<f64> = (1..=rounds)
                .filter_map(|r| {
                    let (t, s) = acc.get(&(kind.to_string(), k, r))?;
                    let (t0, s0) = acc.get(&(kind.to_string(), 0, r))?;
                    Some((*t as f64 / s) / (*t0 as f64 / s0))
                })
                .collect();
            let tps: Vec<f64> = (1..=rounds).filter_map(|r| acc.get(&(kind.to_string(), k, r)).map(|(t, s)| *t as f64 / s)).collect();
            if ratios.is_empty() {
                continue;
            }
            let (lo, hi) = ratios.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            let (dr, ac): (usize, usize) = runs
                .iter()
                .filter(|x| x["kind"] == kind && x["arm"] == arm_name(k) && x["round"].as_u64().is_some_and(|r| r > 0))
                .fold((0, 0), |(a, b), x| (a + x["drafted"].as_u64().unwrap_or(0) as usize, b + x["accepted"].as_u64().unwrap_or(0) as usize));
            let passes: usize = runs.iter().filter(|x| x["kind"] == kind && x["arm"] == arm_name(k) && x["round"].as_u64().is_some_and(|r| r > 0))
                .map(|x| x["passes"].as_u64().unwrap_or(0) as usize).sum();
            let tokens: usize = runs.iter().filter(|x| x["kind"] == kind && x["arm"] == arm_name(k) && x["round"].as_u64().is_some_and(|r| r > 0))
                .map(|x| x["tokens"].as_u64().unwrap_or(0) as usize).sum();
            let copied = |f: &str| -> usize {
                runs.iter().filter(|x| x["kind"] == kind && x["arm"] == arm_name(k) && x["round"].as_u64().is_some_and(|r| r > 0))
                    .map(|x| x[f].as_u64().unwrap_or(0) as usize).sum()
            };
            let (cp, cd, ca, go) = (copied("copy_passes"), copied("copy_drafted"), copied("copy_accepted"), copied("gate_opens"));
            eprintln!("inkrun: spec {kind} {}: {:.1} tok/s, x{:.3} [{lo:.3}, {hi:.3}] over plain, accepted {ac}/{dr}, {:.2} tokens a pass",
                      arm_name(k), med(&tps), med(&ratios), tokens as f64 / passes.max(1) as f64);
            per.insert(arm_name(k), json!({"tok_per_s_median": med(&tps), "tok_per_s_rounds": tps, "ratio_median": med(&ratios),
                                               "ratio_range": [lo, hi], "ratio_rounds": ratios, "drafted": dr, "accepted": ac,
                                               "tokens_per_pass": tokens as f64 / passes.max(1) as f64}));
            // The drafter's time a chain: the drafting seconds of the passes that drafted, over their count (*measured*,
            // the chain read back to the host, so its device work is drained).
            let (dsum, dn) = runs
                .iter()
                .filter(|x| x["kind"] == kind && x["arm"] == arm_name(k) && x["round"].as_u64().is_some_and(|r| r > 0))
                .flat_map(|x| x["pass_log"].as_array().cloned().unwrap_or_default())
                .filter_map(|p| p.get(3).and_then(Value::as_f64))
                .filter(|&ds| ds > 0.0)
                .fold((0.0f64, 0usize), |(a, n), ds| (a + ds, n + 1));
            if dn > 0 {
                eprintln!("inkrun: spec {kind} {}: the drafter {:.3} ms a chain over {dn} chains", arm_name(k), 1e3 * dsum / dn as f64);
                if let Some(Value::Object(o)) = per.get_mut(&arm_name(k)) {
                    o.insert("draft_ms_per_chain".into(), json!(1e3 * dsum / dn as f64));
                    o.insert("chains".into(), json!(dn));
                }
            }
            if k % DF_ARM >= COPY_ARM {
                eprintln!("inkrun: spec {kind} {}: {cp} of {passes} passes copied, copies kept {ca}/{cd}, copy gate opened {go}", arm_name(k));
                if let Some(Value::Object(o)) = per.get_mut(&arm_name(k)) {
                    o.insert("copy_passes".into(), json!(cp));
                    o.insert("passes".into(), json!(passes));
                    o.insert("copy_drafted".into(), json!(cd));
                    o.insert("copy_accepted".into(), json!(ca));
                    o.insert("gate_opens".into(), json!(go));
                }
            }
        }
        // Each lever arm and each copy arm against `auto` (path old, the head), round by round: the keep criterion
        // of the draft levers and of the copy sources.
        for k in (1..args.draft_levers.len()).map(|i| LEVER_ARM + i).chain((0..args.spec_draft.len()).map(|i| COPY_ARM + i)) {
            let ratios: Vec<f64> = (1..=rounds)
                .filter_map(|r| {
                    let (t, s) = acc.get(&(kind.to_string(), k, r))?;
                    let (t0, s0) = acc.get(&(kind.to_string(), AUTO_ARM, r))?;
                    Some((*t as f64 / s) / (*t0 as f64 / s0))
                })
                .collect();
            if ratios.is_empty() {
                continue;
            }
            let (lo, hi) = ratios.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            eprintln!("inkrun: spec {kind} {} over auto: x{:.3} [{lo:.3}, {hi:.3}]", arm_name(k), med(&ratios));
            if let Some(Value::Object(o)) = per.get_mut(&arm_name(k)) {
                o.insert("over_auto_median".into(), json!(med(&ratios)));
                o.insert("over_auto_range".into(), json!([lo, hi]));
                o.insert("over_auto_rounds".into(), json!(ratios));
            }
        }
        // Each DFlash2 twin against the head's arm it twins, round by round: the keep criterion of DFlash2.
        for k in arms.iter().copied().filter(|&a| a >= DF_ARM) {
            let ratios: Vec<f64> = (1..=rounds)
                .filter_map(|r| {
                    let (t, s) = acc.get(&(kind.to_string(), k, r))?;
                    let (t0, s0) = acc.get(&(kind.to_string(), k - DF_ARM, r))?;
                    Some((*t as f64 / s) / (*t0 as f64 / s0))
                })
                .collect();
            if ratios.is_empty() {
                continue;
            }
            let (lo, hi) = ratios.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            eprintln!("inkrun: spec {kind} {} over {}: x{:.3} [{lo:.3}, {hi:.3}]", arm_name(k), arm_name(k - DF_ARM), med(&ratios));
            if let Some(Value::Object(o)) = per.get_mut(&arm_name(k)) {
                o.insert("over_head_median".into(), json!(med(&ratios)));
                o.insert("over_head_range".into(), json!([lo, hi]));
                o.insert("over_head_rounds".into(), json!(ratios));
            }
        }
        summary.insert(kind.into(), Value::Object(per));
    }
    let drafters: Vec<&str> = [args.drafter_head.then_some("head"), args.drafter_dflash2.then_some("dflash2")].into_iter().flatten().collect();
    let report = json!({
        "bin": "inkrun", "mode": "spec", "device": args.device, "rounds_timed": rounds, "max_new": args.spec_max_new,
        "ks": args.spec_k, "auto": args.spec_auto.and_then(|a| a.calibration().map(|c| json!({"kmax": a.kmax, "stop_p": c.stop_p, "plain_run": c.plain_run, "kmin": c.kmin, "prior": c.prior, "count_draft": c.count_draft, "ledger": c.ledger, "steady_plain": c.steady_plain}))), "trace_k": args.spec_trace, "moe": args.spec_moe, "rows_levers": args.rows_levers, "arms": arms.iter().map(|&a| arm_name(a)).collect::<Vec<_>>(), "dtype": format!("{dtype:?}"), "stop": stop,
        "prompts": ps.iter().map(|(k, i, ids)| json!({"kind": k, "id": i, "len": ids.len()})).collect::<Vec<_>>(),
        "gate_identical": mismatches.is_empty(), "mismatches": mismatches, "summary": summary,
        "draft_levers": args.draft_levers.iter().map(|l| l.name()).collect::<Vec<_>>(), "draft_path": args.draft_path.name(), "draft_prealloc": args.draft_prealloc, "device_pick": args.device_pick, "fused_commit": args.pass.fused_commit, "fold_packs": args.pass.fold_packs, "rows_max": args.pass.rows_max.rows(), "experts_lead": args.experts_lead, "draft_fused_unit_sha256": fused_unit,
        "spec_draft": args.spec_draft.iter().map(|d| d.name()).collect::<Vec<_>>(),
        "drafters": drafters,
        "draft_identical": if args.draft_levers.is_empty() { Value::Null } else { json!(draft_mismatches.is_empty()) },
        "draft_mismatches": draft_mismatches, "draft_check_positions": lever_positions,
        "draft_census": draft_census.iter().map(|(l, m)| (l.to_string(), json!(m.iter().map(|(n, (c, s))| json!({"name": n, "calls": c, "secs": s})).collect::<Vec<_>>()))).collect::<serde_json::Map<String, Value>>(),
        "memory": {"after_resident": mem_resident, "before_drafter": mem_before_drafter, "after_drafter": mem_after_drafter,
                   "used_max_after_a_generation": used_max,
                   "peak_probe": if args.peak_probe { json!({"kind": "largest used (total minus free) read after every layer visit and every generation, before and after a drain, drafter loaded", "whole_run": peak.load(std::sync::atomic::Ordering::Relaxed)}) } else { Value::Null }, "drafter_weight_bytes": drafter_bytes,
                   "after_dflash2": mem_after_dflash2, "dflash2_weight_bytes": dflash2_bytes,
                   "drafter_cache_bytes_max": cache_max},
        "prefill_chunk": model.prefill_piece(), "attn_chunk": model.attn_chunk(),
        "kv_window": match model.kv_window() { None => json!("full"), Some(s) => json!({"bounded_slack": s}) },
        "provenance": provenance, "runs": runs,
    });
    std::fs::write(&args.out, serde_json::to_string_pretty(&report)?).with_context(|| format!("write {}", args.out.display()))?;
    eprintln!("inkrun: spec: largest memory used after a generation {:.3} GB; drafter weights {:.3} GB, its cache at most {:.1} MB",
              used_max as f64 / 1e9, (drafter_bytes + dflash2_bytes) as f64 / 1e9, cache_max as f64 / 1e6);
    if report["draft_identical"] == json!(false) {
        bail!("inkrun: spec draft gate: {} prompts drafted differently under a lever than under old", report["draft_mismatches"].as_array().map_or(0, Vec::len))
    }
    if report["gate_identical"] == json!(true) {
        eprintln!("inkrun: spec gate: every drafted generation equals the plain one{}",
                  if args.draft_levers.is_empty() { String::new() } else { format!(", and every lever drafted what old drafts at {lever_positions} positions") });
        Ok(())
    } else {
        bail!("inkrun: spec gate: {} drafted generations differ from the plain one", report["mismatches"].as_array().map_or(0, Vec::len))
    }
}

#[cfg(not(llvq_cuda))]
fn spec(_: &Inkling, args: &Args, _: &Device, _: usize, _: Value, _: Value) -> Result<()> {
    bail!("--spec ({} new tokens, {} prompts a kind, drafter in {}, experts {}): the rows step needs CUDA", args.spec_max_new, args.spec_per_kind, args.spec_dtype, args.spec_moe)
}

/// The bits of a logits row.
fn bits(logits: &Tensor) -> Result<Vec<u32>> {
    Ok(logits.flatten_all()?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?.iter().map(|x| x.to_bits()).collect())
}

/// prefill(a), [mark, prefill(x), rollback,] prefill(b), then two greedy
/// steps: the bits of the three logits rows.
fn rollback_arm(model: &Inkling, a: &[u32], x: Option<&[u32]>, b: &[u32]) -> Result<Vec<Vec<u32>>> {
    let mut cache = model.new_cache();
    cache.reserve(a.len() + x.map_or(0, <[u32]>::len) + b.len() + 2)?;
    CausalLm::prefill(model, a, &mut cache)?;
    if let Some(x) = x {
        let m = CausalLm::mark(model, &cache);
        CausalLm::prefill(model, x, &mut cache)?;
        CausalLm::rollback(model, &mut cache, &m)?;
    }
    let mut logits = CausalLm::prefill(model, b, &mut cache)?;
    let mut rows = vec![bits(&logits)?];
    for i in 0..2 {
        let (next, _) = top2(&logits, None)?;
        logits = CausalLm::step(model, next, a.len() + b.len() + i, &mut cache)?;
        rows.push(bits(&logits)?);
    }
    Ok(rows)
}

fn ids(v: &Value, key: &str) -> Result<Option<Vec<u32>>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| x.as_u64().and_then(|u| u32::try_from(u).ok()).ok_or_else(|| anyhow::anyhow!("{key}: not a token id: {x}")))
            .collect::<Result<Vec<_>>>()
            .map(Some),
        Some(o) => bail!("{key}: expected an array of token ids, got {o}"),
    }
}

#[allow(unused_variables, unused_mut, clippy::match_single_binding)]
fn make_resident(model: &mut Inkling, args: &Args, dev: &Device) -> Result<Vec<Value>> {
    if args.moe_down_sg.is_some() && !(args.resident && dev.is_metal()) {
        bail!("--moe-down: a switch of the resident experts' Metal kernel; this run has no resident experts on Metal");
    }
    if !args.resident {
        return Ok(vec![]);
    }
    let mut rows = vec![];
    match dev {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        Device::Metal(_) => {
            let rt = llvq_llm::inkling::resident_runtime(dev, args.prefill_rows)?;
            if let Some(on) = args.moe_down_sg {
                rt.set_moe_down_sg(on);
            }
            eprintln!("inkrun: fused MoE down {}", if rt.moe_down_sg() { "one simdgroup a slot" } else { "serial over the slots" });
            for (l, s) in model.make_resident(&args.layers, rt)? {
                rows.push(json!({"layer": l, "experts": s.experts, "weights": s.weights, "file_bytes": s.file_bytes,
                    "uploaded_bytes": s.uploaded_bytes(), "word_bytes": s.word_bytes, "side_bytes": s.side_bytes,
                    "rotation_bytes": s.rotation_bytes, "seconds_read": s.seconds_read,
                    "seconds_transcode": s.seconds_transcode, "seconds_upload": s.seconds_upload}));
            }
        }
        #[cfg(llvq_cuda)]
        Device::Cuda(_) => {
            let rt = llvq_llm::inkling::resident_cuda::served_runtime(dev, &model.cfg)?;
            for (l, s) in llvq_llm::inkling::resident_cuda::make_resident(model, &args.layers, rt)? {
                rows.push(json!({"layer": l, "experts": s.experts, "weights": s.weights, "file_bytes": s.file_bytes,
                    "uploaded_bytes": s.uploaded_bytes(), "matrix_bytes": s.matrix_bytes,
                    "rotation_bytes": s.rotation_bytes, "seconds_read": s.seconds_read,
                    "seconds_transcode": s.seconds_transcode, "seconds_upload": s.seconds_upload}));
            }
        }
        _ => eprintln!("inkrun: no resident path on this device; every layer keeps its native experts"),
    }
    Ok(rows)
}

/// The mode a parsed command line runs, as `--check-args on` names it.
fn mode(args: &Args) -> &'static str {
    if args.p1_ab.is_some() {
        "p1-ab"
    } else if args.q8_ab.is_some() {
        "q8-ab"
    } else if args.rows_ab.is_some() {
        "rows-ab"
    } else if args.spec.is_some() {
        "spec"
    } else if args.score_from.is_some() || args.score_prompt {
        "score"
    } else {
        "generate"
    }
}

fn main() -> Result<()> {
    let args = parse()?;
    if args.check_args {
        println!(
            "inkrun --check-args: the arguments parse, nothing loaded; mode {}, device {}, --n {}, kernel times {}, prompt {}{}; {}",
            mode(&args),
            args.device,
            args.n,
            if args.kernel_times { "on" } else { "off" },
            args.prompt_key,
            args.prompt_len.map(|n| format!(" (first {n} tokens)")).unwrap_or_default(),
            args.options_line
        );
        return Ok(());
    }
    eprintln!("inkrun: {}", args.options_line);
    let tok_json: Value = serde_json::from_slice(
        &std::fs::read(&args.tokens).with_context(|| format!("read {}", args.tokens.display()))?,
    )
    .with_context(|| format!("parse {}", args.tokens.display()))?;
    let mut prompt = ids(&tok_json, &args.prompt_key)?
        .ok_or_else(|| anyhow::anyhow!("{}: no array {}", args.tokens.display(), args.prompt_key))?;
    if let Some(n) = args.prompt_len {
        if n > prompt.len() {
            bail!("--prompt-len {n}: {} holds {} tokens under {}", args.tokens.display(), prompt.len(), args.prompt_key);
        }
        prompt.truncate(n);
    }
    if prompt.is_empty() {
        bail!("{}: empty prompt", args.tokens.display());
    }
    let reference = ids(&tok_json, "reference")?;

    let dev = device(&args.device)?;
    if args.events_off {
        llvq_llm::inkling::cuda_events_off(&dev)?;
        eprintln!("inkrun: cudarc event tracking off (one stream, ordered by issue), before any upload");
    }
    let mem_before = memory(&dev);
    let t = Instant::now();
    let opts = llvq_llm::inkling::LoadOptions { int4_head: args.head_table.clone(), ..Default::default() };
    let mut model = Inkling::load_with_attn(&args.config, &args.checkpoint, &dev, &opts, args.attn)?;
    dev.synchronize()?;
    let seconds_dense = t.elapsed().as_secs_f64();
    let mem_dense = memory(&dev);
    eprintln!("inkrun: dense weights on {} in {seconds_dense:.1} s", args.device);
    let attn_q8 = if args.q8_ab.is_some() || (args.attn_q8 && args.attn != llvq_llm::inkling::AttnKind::Candle) {
        use llvq_llm::inkling::attn_q8::Q8Mode;
        let mode = if args.q8_ab.is_some() { Q8Mode::Both } else { Q8Mode::On };
        let t = Instant::now();
        let (digest, s) = model.set_attention_q8(mode)?;
        let secs = t.elapsed().as_secs_f64();
        eprintln!(
            "inkrun: attention int8 g64 kernels ({}): {} matrices, {} weights, {} BF16 values inexact in binary16, {} device bytes, sha256 {digest}, {secs:.1} s",
            mode.name(), s.matrices, s.weights, s.inexact, s.bytes
        );
        json!({"kernels": mode.name(), "digest": digest, "matrices": s.matrices, "weights": s.weights,
               "bf16_inexact_in_f16": s.inexact, "device_bytes": s.bytes, "seconds": secs, "memory_after": memory(&dev)})
    } else if args.attn_q8 {
        let (digest, mats, weights, inexact) = model.round_attention_q8()?;
        eprintln!("inkrun: attention int8 g64 round trip: {mats} matrices, {weights} weights, {inexact} BF16 values inexact in binary16, sha256 {digest}");
        json!({"round_trip": "f32", "digest": digest, "matrices": mats, "weights": weights, "bf16_inexact_in_f16": inexact})
    } else {
        Value::Null
    };
    if let Some(d) = &args.embed_tables {
        // The embedding rows of the sealed tables, as `llvq-runtime` loads them for the fused stack.
        let t = llvq_llm::inkling::tables::load_embed(d, &model.cfg, false)?;
        eprintln!("inkrun: embedding rows from {} (sha256 {})", d.display(), &t.embed_sha256[..16]);
        model.embed_table = Some(t.embed);
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let Some((h, n)) = llvq_llm::inkling::attn_dense::Q8_DIGEST
        .lock()
        .expect("no panic holds this lock")
        .take()
    {
        eprintln!("inkrun: attention int8 g64 built for {n} layers (lever attn_q8), decoded values sha256 {}", h.finish());
    }

    let t = Instant::now();
    let upload = make_resident(&mut model, &args, &dev)?;
    dev.synchronize()?;
    let seconds_resident = t.elapsed().as_secs_f64();
    let mem_resident = memory(&dev);
    let resident_layers = model.substituted_layers();
    let n_layers = model.cfg.num_hidden_layers;
    let native_layers: Vec<usize> = (0..n_layers).filter(|l| !resident_layers.contains(l)).collect();
    eprintln!("inkrun: {} layers resident in {seconds_resident:.1} s: {resident_layers:?}", resident_layers.len());
    if resident_layers.len() < args.require_layers {
        bail!(
            "{} layers resident, --require-layers {}: no VERIFIED file for layers {native_layers:?} under {}",
            resident_layers.len(),
            args.require_layers,
            args.layers.display()
        );
    }
    model.take_launches();
    if let Some(n) = args.attn_chunk {
        model.set_attn_chunk(n);
    }
    model.set_prefill_piece(args.prefill_chunk);
    model.set_kv_window(args.kv_slack);
    model.set_glue(args.glue)?;
    model.set_routing_on_device(args.routing_on_device);
    model.set_moe_act(args.moe_act);
    model.set_moe_four_launches(args.moe_four);
    model.set_moe_batch_rows(args.moe_rows_batch);
    // Every forward call of every mode, the one-row steps and the rows passes alike (`Levers::experts_lead`).
    model.set_experts_lead(args.experts_lead);
    model.set_phase1(args.p1)?;
    model.set_glue_tree(args.glue_sums.tree())?;
    llvq_llm::inkling::layers::set_window_scores(args.attn_window_narrow);
    #[cfg(any(llvq_cuda, all(target_os = "macos", feature = "metal")))]
    llvq_llm::inkling::attn_bias::set_on_device(args.attn_bias_device.then_some(&dev))?;
    #[cfg(not(any(llvq_cuda, all(target_os = "macos", feature = "metal"))))]
    if args.attn_bias_device {
        bail!("--attn-bias device: CUDA or Metal only");
    }
    let provenance = json!({"prefill_rows": args.prefill_rows,
        "moe_down": match args.moe_down_sg { None => "default", Some(true) => "sg", Some(false) => "serial" }, "moe_rows": if args.moe_rows_batch { "batch" } else { "chunk" }, "attn_bias": if args.attn_bias_device { "device" } else { "host" }, "attn_window": if args.attn_window_narrow { "narrow" } else { "full" }, "attn_q8": attn_q8, "attn_quad": args.attn_quad, "glue": model.glue().name(),
        "head": if args.head_table.is_some() { "int4" } else { "bf16" }, "head_table": args.head_table,
        "bf16_head_on_device": model.has_bf16_head(), "attn": model.attn().name(),
        "routing_on_device": model.routing_on_device(), "experts_lead": args.experts_lead, "visit": "base", "p1": llvq_llm::inkling::p1::name(args.p1), "glue_sums": args.glue_sums.name(), "moe": if args.moe_four { "four" } else { "one" }, "events": if args.events_off { "off" } else { "on" }, "moe_act": if args.moe_act { "fused" } else { "candle" },
        "attention_matrix_bytes": {"f32": model.attention_matrix_bytes().0, "bf16": model.attention_matrix_bytes().1},
        "attention_q8_bytes_per_token": model.attention_q8_bytes_per_token()});
    // The int8 attention's kernels, every arm alike (`Levers::attn_quad`): the one-row step and the rows passes.
    model.set_attention_quad(args.attn_quad);
    if let Some(rounds) = args.p1_ab {
        return p1_ab(&mut model, &args, &dev, &prompt, rounds, provenance);
    }
    if let Some(rounds) = args.q8_ab {
        return q8_ab(&mut model, &args, &dev, &prompt, rounds, provenance);
    }
    if let Some(rounds) = args.glue_ab {
        return glue_ab(&model, &args, &dev, &prompt, rounds, provenance);
    }
    // The pass levers of every rows pass, every arm alike (`Levers::pass`): one-row steps never read them.
    model.set_pass_levers(args.pass);
    if let Some(rounds) = args.rows_ab {
        return rows_ab(&mut model, &args, &dev, &prompt, rounds, provenance);
    }
    if let Some(rounds) = args.spec {
        model.set_device_pick(args.device_pick);
        return spec(&model, &args, &dev, rounds, provenance, mem_resident);
    }
    if args.score_from.is_some() || args.score_prompt {
        return score(&model, &args, &dev, &prompt, provenance,
            json!({"before_load": mem_before, "after_dense": mem_dense, "after_resident": mem_resident}));
    }
    let peak = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    if args.peak_probe {
        let (d, p) = (dev.clone(), peak.clone());
        model.set_visit_probe(Some(Box::new(move || {
            // Read before the drain too: on CUDA the pool may hand memory back at a drain.
            for drained in [false, true] {
                if drained {
                    let _ = d.synchronize();
                }
                if let Some(b) = allocated(&d) {
                    p.fetch_max(b, std::sync::atomic::Ordering::Relaxed);
                }
            }
        })));
    }

    let rollback_gate = if args.rollback_gate {
        if prompt.len() < 4 {
            bail!("--rollback-gate needs a prompt of at least 4 tokens");
        }
        let (a, b) = prompt.split_at(prompt.len() / 2);
        let x: Vec<u32> = b.iter().rev().copied().collect();
        let t = Instant::now();
        let with = rollback_arm(&model, a, Some(&x), b)?;
        let without = rollback_arm(&model, a, None, b)?;
        let differing: Vec<usize> =
            (0..with.len()).filter(|&r| with[r] != without[r]).collect();
        eprintln!("inkrun: rollback gate, rows differing {differing:?}");
        model.take_launches();
        json!({"a": a.len(), "x": x.len(), "b": b.len(), "rows": with.len(), "differing_rows": differing,
               "bit_for_bit": differing.is_empty(), "seconds": t.elapsed().as_secs_f64()})
    } else {
        Value::Null
    };

    let mut cache = model.new_cache();
    // Every position the run appends, before the prompt is read: the key and value buffers are allocated once at
    // this size and never grow by half. The values do not change.
    cache.reserve(prompt.len() + args.n)?;
    dev.synchronize()?;
    let t = Instant::now();
    let mut logit_rows: Option<Vec<u8>> = args.logits_out.as_ref().map(|_| Vec::new());
    if args.prefill_phases {
        phases::start(&dev)?;
    }
    let mut state_report = Value::Null;
    let logits = match &args.routing_out {
        None if args.save_at.is_some() => {
            let (n, file) = (args.save_at.expect("checked"), args.state_file.as_ref().expect("checked"));
            if prompt.len() < n + 2 {
                bail!("--save-at {n}: the prompt is {} tokens; the rest must hold at least 2", prompt.len());
            }
            model.forward_pieces(&prompt[..n], &mut cache, false)?;
            dev.synchronize()?;
            let t_write = Instant::now();
            {
                let f = std::fs::File::create(file).with_context(|| format!("create {}", file.display()))?;
                let mut w = std::io::BufWriter::with_capacity(1 << 22, f);
                cache.write_state(&mut w)?;
                use std::io::Write;
                w.flush()?;
            }
            let seconds_write = t_write.elapsed().as_secs_f64();
            let bytes = std::fs::metadata(file)?.len();
            drop(cache);
            let t_load = Instant::now();
            let f = std::fs::File::open(file).with_context(|| format!("open {}", file.display()))?;
            cache = model.read_cache(&mut std::io::BufReader::with_capacity(1 << 22, f))?;
            dev.synchronize()?;
            let seconds_load = t_load.elapsed().as_secs_f64();
            eprintln!("inkrun: state at {n} tokens, {bytes} bytes, written in {seconds_write:.2} s, loaded in {seconds_load:.2} s");
            state_report = json!({"save_at": n, "file": file, "bytes": bytes, "seconds_write": seconds_write,
                                  "seconds_load": seconds_load});
            let l = model.forward_pieces(&prompt[n..], &mut cache, false)?;
            l.reshape((1, 1, CausalLm::vocab_size(&model)))?
        }
        None => CausalLm::prefill(&model, &prompt, &mut cache)?,
        Some(p) => {
            let out = model.forward(&prompt, &mut cache, true, false)?;
            let visits: Vec<Value> = out
                .visits
                .iter()
                .map(|v| json!({"layer": v.layer, "pass": v.pass, "experts": v.routing.indices, "margin": v.routing.margin}))
                .collect();
            std::fs::write(p, serde_json::to_string(&visits)?).with_context(|| format!("write {}", p.display()))?;
            out.logits.reshape((1, 1, CausalLm::vocab_size(&model)))?
        }
    };
    let (mut next, mut margin) = top2(&logits, logit_rows.as_mut())?;
    // The prompt's read by part, the device drained at each mark (`--prefill-phases on`).
    let prefill_parts: Option<serde_json::Map<String, Value>> = if args.prefill_phases {
        phases::mark(&dev, phases::Phase::Readback)?;
        let acc = phases::stop();
        Some(phases::ALL.iter().zip(acc).map(|(p, s)| (p.name().to_string(), json!(s))).collect())
    } else {
        None
    };
    let seconds_prefill = t.elapsed().as_secs_f64();
    let launches_prefill = model.take_launches();
    let peak_prefill = peak.load(std::sync::atomic::Ordering::Relaxed);
    let mem_prefill = memory(&dev);
    let kv_positions_prefill = cache.allocated_positions();
    eprintln!("inkrun: prefill of {} tokens in {seconds_prefill:.2} s", prompt.len());

    let mut tokens = vec![];
    let mut margins = vec![];
    let mut step_seconds = vec![];
    // Seconds until the step's last operation is encoded (the forward returned, nothing waited on yet).
    let mut issue_seconds = vec![];
    let mut step_launches = vec![];
    let mut step_kernel_launches: Vec<u64> = vec![];
    llvq_llm::inkling::take_kernel_launches();
    model.set_kernel_profile(args.kernel_times);
    let mut phase_rows: Vec<Value> = vec![];
    let mut step_routing: Vec<Value> = vec![];
    // `--alternate a,b,...`: the step's arm, its switches set before the step (blocks of `--alt-block` steps,
    // the arms in the same order every round).
    let mut step_arm: Vec<usize> = vec![];
    for i in 0..args.n {
        if !args.alternate.is_empty() {
            let arm = (i / args.alt_block) % args.alternate.len();
            llvq_llm::inkling::layers::phases::set_switches(&args.alternate[arm]);
            step_arm.push(arm);
        }
        tokens.push(next);
        margins.push(margin);
        if i + 1 == args.n {
            break;
        }
        let profiled = i < args.phases;
        if profiled {
            phases::start(&dev)?;
        }
        let t = Instant::now();
        let logits = match &args.routing_steps_out {
            None => CausalLm::step(&model, next, prompt.len() + i, &mut cache)?,
            Some(_) => {
                let out = model.forward(&[next], &mut cache, true, false)?;
                step_routing.push(Value::Array(
                    out.visits
                        .iter()
                        .map(|v| json!({"layer": v.layer, "pass": v.pass, "experts": v.routing.indices[0],
                                        "margin": v.routing.margin[0]}))
                        .collect(),
                ));
                out.logits.reshape((1, 1, CausalLm::vocab_size(&model)))?
            }
        };
        issue_seconds.push(t.elapsed().as_secs_f64());
        (next, margin) = top2(&logits, logit_rows.as_mut())?;
        if profiled {
            phases::mark(&dev, phases::Phase::Readback)?;
            let acc = phases::stop();
            let total = t.elapsed().as_secs_f64();
            let parts: serde_json::Map<String, Value> =
                phases::ALL.iter().zip(acc).map(|(p, s)| (p.name().to_string(), json!(s))).collect();
            phase_rows.push(json!({"step": i, "total": total, "sum_of_parts": acc.iter().sum::<f64>(), "parts": parts}));
        }
        step_seconds.push(t.elapsed().as_secs_f64());
        step_launches.push(model.take_launches());
        step_kernel_launches.push(llvq_llm::inkling::take_kernel_launches());
    }
    llvq_llm::inkling::layers::phases::set_switches(&[]);
    // Per round and arm, the median step of the block without its first step.
    let alternation = if args.alternate.is_empty() {
        Value::Null
    } else {
        let per_round = args.alt_block * args.alternate.len();
        let rounds = step_seconds.len() / per_round;
        let mut table = vec![];
        for r in 0..rounds {
            let mut row = vec![];
            for a in 0..args.alternate.len() {
                let start = r * per_round + a * args.alt_block;
                let mut v: Vec<f64> = step_seconds[start + 1..start + args.alt_block].to_vec();
                v.sort_by(f64::total_cmp);
                row.push(v[v.len() / 2]);
            }
            table.push(row);
        }
        json!({"arms": args.alternate, "block": args.alt_block, "rounds": rounds,
               "median_step_seconds": table, "step_arm": step_arm})
    };
    model.set_kernel_profile(false);
    let kernel_times: Vec<Value> = llvq_llm::inkling::take_kernel_times()
        .into_iter()
        .map(|(k, n, s)| json!({"kernel": k, "launches": n, "seconds": s}))
        .collect();
    let mem_end = memory(&dev);
    if let Some(p) = &args.routing_steps_out {
        std::fs::write(p, serde_json::to_string(&step_routing)?).with_context(|| format!("write {}", p.display()))?;
    }
    let vocab = CausalLm::vocab_size(&model);
    let logits_file = match (&args.logits_out, &logit_rows) {
        (Some(p), Some(buf)) => {
            std::fs::write(p, buf).with_context(|| format!("write {}", p.display()))?;
            json!({"path": p, "rows": buf.len() / (4 * vocab), "vocab": vocab, "bytes": buf.len()})
        }
        _ => Value::Null,
    };

    let (equal_prefix, first_mismatch, all_equal) = match &reference {
        None => (None, None, None),
        Some(r) => {
            let k = tokens.iter().zip(r).take_while(|(a, b)| a == b).count();
            let all = k == tokens.len() && r.len() >= tokens.len();
            (Some(k), if all { None } else { Some(k) }, Some(all))
        }
    };
    let med = |mut v: Vec<f64>| -> Option<f64> {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied()
    };
    let phases_report = if phase_rows.is_empty() {
        Value::Null
    } else {
        let col = |k: &str| phase_rows.iter().map(|r| r[k].as_f64().unwrap_or(f64::NAN)).collect::<Vec<_>>();
        let parts: serde_json::Map<String, Value> = phases::ALL
            .iter()
            .map(|p| {
                let v = phase_rows.iter().map(|r| r["parts"][p.name()].as_f64().unwrap_or(f64::NAN)).collect();
                (p.name().to_string(), json!(med(v)))
            })
            .collect();
        let untimed: Vec<f64> = step_seconds.iter().skip(args.phases).copied().collect();
        json!({"profiled_steps": phase_rows.len(), "rows": phase_rows,
               "median_parts": parts, "median_total_profiled": med(col("total")),
               "median_sum_of_parts": med(col("sum_of_parts")),
               "untimed_steps": untimed.len(), "median_total_untimed": med(untimed)})
    };
    let mut sorted = step_seconds.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted.get(sorted.len() / 2).copied();
    let kv_window = match model.kv_window() {
        None => json!("full"),
        Some(s) => json!({"bounded_slack": s}),
    };
    let kv_positions = json!({"kind": "key and value buffer positions, summed over the slots of the run's cache",
                              "after_prefill": kv_positions_prefill, "end": cache.allocated_positions()});
    let report = json!({
        "bin": "inkrun",
        "device": args.device,
        "config": args.config, "checkpoint": args.checkpoint, "layers_dir": args.layers, "tokens_file": args.tokens,
        "prompt_tokens": prompt.len(),
        "new_tokens": tokens.len(),
        "resident_layers": resident_layers,
        "native_layers": native_layers,
        "upload": upload,
        "memory": {"before_load": mem_before, "after_dense": mem_dense, "after_resident": mem_resident, "after_prefill": mem_prefill, "end": mem_end},
        "seconds_dense_load": seconds_dense,
        "seconds_resident_load": seconds_resident,
        "seconds_prefill": seconds_prefill,
        "prefill_parts": prefill_parts,
        "step_seconds": step_seconds,
        "step_seconds_median": median,
        "issue_seconds": issue_seconds,
        "alternation": alternation,
        "tokens_per_second_median_step": median.map(|m| 1.0 / m),
        "lattice_launches_prefill": launches_prefill,
        "lattice_launches_per_step": step_launches,
        "kernel_launches_per_step": step_kernel_launches,
        "kernel_times": kernel_times,
        "tokens": tokens,
        "margins": margins,
        "min_margin": margins.iter().copied().fold(f32::INFINITY, f32::min),
        "reference": reference,
        "equal_prefix": equal_prefix,
        "first_mismatch": first_mismatch,
        "all_equal": all_equal,
        "prompt_key": args.prompt_key,
        "phases": phases_report,
        "attn_chunk": model.attn_chunk(),
        "prefill_chunk": model.prefill_piece(),
        "kv_window": kv_window,
        "kv_positions_allocated": kv_positions,
        "rollback_gate": rollback_gate,
        "state": state_report,
        "peak_probe": if args.peak_probe {
            json!({"kind": "largest allocated size read after a layer visit, before and after a drain",
                   "prefill": peak_prefill, "whole_run": peak.load(std::sync::atomic::Ordering::Relaxed)})
        } else {
            Value::Null
        },
        "logits_file": logits_file,
        "provenance": provenance,
    });
    let text = serde_json::to_string_pretty(&report)?;
    std::fs::write(&args.out, &text).with_context(|| format!("write {}", args.out.display()))?;
    eprintln!(
        "inkrun: {} tokens, median step {:.3} s, equal to the reference: {:?} (first mismatch {:?}), report {}",
        tokens.len(),
        median.unwrap_or(f64::NAN),
        all_equal,
        first_mismatch,
        args.out.display()
    );
    Ok(())
}

/// `-log softmax(row)[target]` in f64, from an f32 row.
fn nll(row: &[f32], target: u32) -> Result<f64> {
    let t = target as usize;
    if t >= row.len() {
        bail!("token {target} outside a vocabulary of {}", row.len());
    }
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum();
    Ok(m + z.ln() - row[t] as f64)
}

/// The scoring modes: per-position negative log-likelihood of the true next
/// token, by one-row steps (`--score-from`) or by one prefill (`--score-prompt`).
fn score(model: &Inkling, args: &Args, dev: &Device, text: &[u32], provenance: Value, memory_load: Value) -> Result<()> {
    if text.len() < 2 {
        bail!("scoring needs at least 2 tokens");
    }
    let vocab = CausalLm::vocab_size(model);
    let mut cache = model.new_cache();
    cache.reserve(text.len())?;
    let mut nlls: Vec<f64> = vec![];
    let mut positions: Vec<usize> = vec![];
    dev.synchronize()?;
    let t = Instant::now();
    let (mode, seconds_prefill, steps) = if args.score_prompt {
        let logits = model.forward_pieces(text, &mut cache, true)?;
        let rows = logits.to_dtype(candle_core::DType::F32)?.to_vec2::<f32>()?;
        if rows.len() != text.len() || rows[0].len() != vocab {
            bail!("{} logits rows of {} for {} tokens", rows.len(), rows[0].len(), text.len());
        }
        for (p, row) in rows.iter().enumerate().take(text.len() - 1) {
            nlls.push(nll(row, text[p + 1])?);
            positions.push(p);
        }
        ("prompt", t.elapsed().as_secs_f64(), 0)
    } else {
        let n0 = args.score_from.expect("checked in parse");
        if n0 >= text.len() {
            bail!("--score-from {n0}: the text holds {} tokens", text.len());
        }
        let logits = CausalLm::prefill(model, &text[..n0], &mut cache)?;
        let mut row = logits.flatten_all()?.to_vec1::<f32>()?;
        let seconds_prefill = t.elapsed().as_secs_f64();
        // `--alternate <arm>`: the first arm's switches for every scored step (the prompt is read with none), and
        // `--logits-out`: every scored row, f32 little-endian, for a KL between two runs.
        if let Some(arm) = args.alternate.first() {
            llvq_llm::inkling::layers::phases::set_switches(arm);
        }
        let mut sink: Option<Vec<u8>> = args.logits_out.as_ref().map(|_| vec![]);
        let mut p = n0 - 1;
        let mut steps = 0;
        loop {
            if let Some(buf) = sink.as_mut() {
                buf.extend(row.iter().flat_map(|x| x.to_le_bytes()));
            }
            nlls.push(nll(&row, text[p + 1])?);
            positions.push(p);
            p += 1;
            if p + 1 >= text.len() {
                break;
            }
            let logits = CausalLm::step(model, text[p], p, &mut cache)?;
            row = logits.flatten_all()?.to_vec1::<f32>()?;
            steps += 1;
        }
        llvq_llm::inkling::layers::phases::set_switches(&[]);
        if let (Some(path), Some(buf)) = (&args.logits_out, sink) {
            std::fs::write(path, buf).with_context(|| format!("write {}", path.display()))?;
        }
        ("steps", seconds_prefill, steps)
    };
    let seconds = t.elapsed().as_secs_f64();
    let mean = nlls.iter().sum::<f64>() / nlls.len() as f64;
    if let Some(p) = &args.nll_out {
        std::fs::write(p, serde_json::to_string(&json!({"positions": positions, "nll": nlls}))?)
            .with_context(|| format!("write {}", p.display()))?;
    }
    let report = json!({
        "bin": "inkrun", "mode": format!("score-{mode}"), "device": args.device, "tokens_file": args.tokens,
        "prompt_key": args.prompt_key, "text_tokens": text.len(), "score_from": args.score_from,
        "scored": nlls.len(), "mean_nll": mean, "ppl": mean.exp(), "seconds": seconds,
        "seconds_prefill": seconds_prefill, "steps": steps, "attn_chunk": model.attn_chunk(),
        "prefill_chunk": model.prefill_piece(),
        "kv_window": match model.kv_window() { None => json!("full"), Some(s) => json!({"bounded_slack": s}) },
        "nll_file": args.nll_out, "provenance": provenance,
        "memory": {"load": memory_load, "end": memory(dev)},
    });
    std::fs::write(&args.out, serde_json::to_string_pretty(&report)?).with_context(|| format!("write {}", args.out.display()))?;
    eprintln!("inkrun: scored {} positions ({mode}), ppl {:.4}, {seconds:.1} s, report {}", nlls.len(), mean.exp(), args.out.display());
    Ok(())
}
