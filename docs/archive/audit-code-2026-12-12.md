# Code audit: branch `debit/inkling-nuit-refacto-2026-12-12` and its two Mac siblings

Date: 2026-12-12. Read-only: no build, no test, no model loaded. Every line number is HEAD of the named branch.

## 0. Scope, and one correction to the brief

`git log main..HEAD` gives 363 commits and 3,349 files because the local `main` is stale: it sits at `4071f5d7`
(2026-11-24), while `origin/main` is at `b22309da` (2026-12-06). The campaign is `origin/main..HEAD`: **92 commits,
573 files, +853,008 lines**, of which 71 code files (+18,906 lines of `.rs`, `.cu`, `.sh`, `.py`). Everything below
uses `b22309da` as the base.

The two Mac branches are not ancestors of HEAD. `debit/inkling-recopie-2026-12-12` (38 commits) contains
`debit/inkling-mac-nuit-2026-12-11` (13 commits); both fork from `b22309da`, like HEAD. So the CUDA work and the Mac
work are two parallel lines from the same base.

`git merge-tree` (writes objects to `.git/objects` only, no working-tree file touched) was used once to count conflicts.

## 1. Findings table

Severity: **B** blocking before a merge, **S** should fix, **C** cosmetic. Area: 1 correctness, 2 architecture,
3 quality and hygiene. Effort in hours.

| id | sev | area | where | finding | fix (one line) | h |
|---|---|---|---|---|---|---|
| B1 | B | 3 | `docs/mesures/inkling-headline-final-2026-12-12-brut/inkrun-edit-base.json` (2,386,004 B), `inkling-copy-gate-2026-12-12-brut/inkrun-edit-base.json` (1,516,823 B), `inkling-copy-gate-2026-12-12-brut/inkrun-edit-q8five.json` (1,415,116 B), `inkling-headline-final-2026-12-12-brut/inkrun-edit-q8five.json` (1,401,606 B) | Four raw files over the 1 MiB limit (`ops/check_big_files.py:21`, `LIMIT = 1 << 20`), none in `ops/big-files.allow`. The CI step `.github/workflows/ci.yml:314` fails. | Gzip them as the other raw dirs do (`.json.gz`), or bucket plus sha256 in the journal. | 0.5 |
| B2 | B | 2 | `llvq-llm/src/inkling/{copy,draft,mod,glue,attn_dense}.rs`, `layers/{decoder,mod,moe}.rs`, `bin/inkrun.rs`, `docs/HISTORIQUE.md` | HEAD and `debit/inkling-recopie-2026-12-12` implement the same features twice from the same base. `git merge-tree HEAD recopie`: 10 files in conflict, two of them add/add (`copy.rs`, `draft.rs`). Two `GenOut`, two `AutoK`, two `first_max`/`host_picks`, two `greedy_drafted`, two different rules both named `auto` (calibrated probability on CUDA, `spec_auto.rs:220`; bucketed rates on Mac, `spec.rs:335-400` of recopie). `attn_q8.rs` is byte-identical in both (a copy). | Decide the merge order, merge one into the other, keep one `spec` core with a CUDA and a Metal `AutoTarget`. | 8-12 |
| S1 | S | 1 | `llvq-llm/src/inkling/rows_step.rs:188-201` | `commit_rows` disarms the undo, then commits slot by slot; an error in slot `i` leaves slots `<i` committed and `cache.len` unmoved. The doc says "drop it", nothing enforces it; a caller that keeps the cache decodes from a torn state. No test. | Poison the cache on a failed commit (flag checked by `forward`, `forward_rows`, `step`). | 1 |
| S2 | S | 1 | `llvq-llm/src/inkling/mod.rs:234-244` | `RowsUndo::drop` panics when the truncation fails. Unreachable after `check_rows`, per the comment, but a panic in `Drop` in a served process kills the thread. | Poison instead of panic (same flag as S1). | 0.5 |
| S3 | S | 1 | `llvq-llm/src/inkling/rows_step.rs:74-201`, `layers/decoder.rs:486-603`, `layers/attn.rs:519-576` | The Rust orchestration of a rows pass (per-slot pending list, schedule, taps, ring commits, wide head) has no off-card test. The kernels have host replays with mutants (`llvq-cuda/tests/ink_rows_matches_served.rs`, `ink_rows_q8_matches_q8.rs`, `ink_visit_matches_served.rs`); the undo has a CPU test (`mod.rs` `uncommitted_rows_pass_is_undone_on_drop`). The composition is checked only by the card gate (`inkrun --spec`, `gate_identical`, `inkrun.rs:1806-1825`). | Accept the card gate as the test and say so in `rows_step.rs`, or add a CPU twin of `forward_rows` on the tiny model. | 1 or 6 |
| S4 | S | 1 | `llvq-llm/src/inkling/spec_cuda.rs:182-241` (`greedy_drafted`), `340-383` (`greedy_trace`) | The fixed-k loop is a third copy of the accept/stop/max_new logic. The auto loop's copy of that logic is covered on the host (`spec_auto.rs` tests `every_source_emits_the_plain_tokens`, `a_rows_pass_commits_the_anchor_and_the_drafts_kept`, with stop tokens inside accepted runs and `max_new` cuts). `greedy_drafted` has no host test. | Run `greedy_drafted` through `auto_loop` with a fixed-k policy on the same `AutoTarget`. | 2 |
| S5 | S | 1 | `spec_cuda.rs:228-236`, `spec_auto.rs:291-316`, `spec_auto.rs:382-414` | When a stop token or `max_new` falls inside an accepted run, the rows were already committed: the cache holds the stop token and the drafts after it, which plain decoding never fed. The emitted tokens are right; the cache is not plain decoding's. Harmless in `inkrun` (a new cache a generation); wrong for a multi-turn or prefix-cached server. | Commit only up to the first stop or the `max_new` cut. | 1 |
| S6 | S | 1 | `spec_cuda.rs:145-179`, `inkrun.rs:1626-1642` | The token gate compares drafted arms with `greedy_plain`, which reads the prompt with visits recorded (`read_prompt`, `forward(.., record=true, ..)`) and picks on the host. That is not the served door of `llvq-runtime`. The claim "the tokens of plain decoding" is proved against this bench's plain loop, under the same process-global switches. | State the scope in the journals and the module doc, or add a `llvq-runtime` arm to the gate. | 1 |
| S7 | S | 1 | recopie `llvq-llm/src/inkling/spec.rs:145-161` (Mac) | `greedy_drafted` resets `set_taps` and `set_keep_rows` after the inner loop, but not `set_defer_rows`, which `drafted_inner` sets at `:196` and clears only in the stacked branch. An error leaves it on for every later call in the process. `greedy_auto` (`:402-416`) does reset it. | Reset `set_defer_rows(false)` in the wrapper. | 0.25 |
| S8 | S | 2 | `fused_cuda/mod.rs:109-157` (`ROWS_WIDE`, `ROWS_SHARED`, `ROWS_LEVERS`), `fused_cuda/moe_rows.rs:26` (`UNION`), `inkling/attn_q8.rs:50` (`ON`), `inkling/p1.rs:38` (`MASK`), `inkling/mod.rs:519` (`KERNEL_PROFILE`); Mac: recopie `layers/phases.rs:107-182` (`SWITCHES`, a `RwLock<Vec<String>>` read at every dispatch, with `skip_*` ablations that zero parts and `dup_*` double dispatches), `set_defer_rows`, `set_keep_rows` | Owed item stands, and is larger than five: seven process-wide switches on CUDA, a string-keyed switch table on Metal. `inkrun` sets and clears four of them around every arm (`inkrun.rs:1622-1642`, `1666-1671`). Two models or two sessions in one process cannot differ; a server cannot use them. | A `RowsConfig` (wide, shared, union, levers) passed to `forward_rows`; the q8 choice and the p1 mask on `Inkling`; the Mac levers on the runtime struct. | 6-8 |
| S9 | S | 2 | `fused_cuda/moe_rows.rs:228-230`, `fused_cuda/head.rs:131-167`, 31 `crate::inkling::probe_*`/`count_launch` sites in `fused_cuda/*.rs` | Layer inversion: the kernel runtime (`fused_cuda`) reads the model module (`inkling::p1::on`, `inkling::ROWS_MAX`, `inkling::probe_*`). | Pass the lever and the bound as arguments; move the probe to a `fused_cuda::profile` module. | 2 |
| S10 | S | 2 | `inkling/mod.rs:1440-1592` (`forward_tapped`) and `inkling/rows_step.rs:96-149` (`forward_rows`); `rows_step.rs:96-102` and `spec_cuda.rs:130-136` | The schedule walk (pre-loop states, previous pass, messages, block states, taps) is written twice; the normed embedding twice. A change to one (the `msghoist` branch, `mod.rs:1477-1489`, exists only in the one-row walk) must be mirrored by hand. | One schedule iterator that both walks use. | 3 |
| S11 | S | 2 | `llvq-llm/src/speculative.rs:90`, `:169`, `:229`; `inkling/copy.rs:42`; `inkling/spec_cuda.rs:182`; `inkling/spec_auto.rs:220`; recopie `inkling/spec.rs:163`, `:419` | Six verification loops for speculative greedy decoding across the Qwen side, CUDA Inkling and Metal Inkling, and prompt lookup twice (`speculative::lookup_draft` and `copy::propose`, same algorithm, different n range). `llvq-runtime` serves none of the Inkling ones on this branch (`grep` finds `greedy_auto`/`forward_rows` only in `inkrun.rs` and `inkling/`). | One host-side loop over a `Target` trait (the `AutoTarget` of `spec_auto.rs` is the right shape); `copy::propose` replaces `lookup_draft`. | 8-16 |
| S12 | S | 2 | `llvq-llm/src/bin/inkrun.rs` (2,363 lines, 68 flags) | Bench, gate harness (`--rollback-gate`, `--spec` token gate, `--draft-levers` identity check), perplexity scorer (`--score-from`, `--score-prompt`), routing dumper, and five A/B modes (`--p1-ab`, `--q8-ab`, `--q8-kl`, `--rows-ab`, `--spec`). `parse` 377 lines (`:361`), `main` 377 (`:1910`), `spec` 348 (`:1481`). Flags kept for one measurement: `--rows-kinds`, `--p1-arms`, `--draft-levers`, `--spec-trace`, `--q8-kl*`, `--spec-moe slot,union`, `--rows-levers`. The parser itself is sound: unknown flags refused (`:732`), modes cross-checked (`:600-731`). | Split as `fusedrun/` and `smoke/` were: `inkrun/{main,args,spec,ab,score}.rs`; retire the arms whose leads are closed. | 4 |
| S13 | S | 2 | `inkrun.rs:1547-1641` | `--spec` arms are magic integers (`UNION_ARM = 100` .. `COPY_ARM = 700`) decoded by range tests such as `k > SHARED_ARM && !lever && !copy_arm`; `--rows-ab` beside it uses an enum (`RowsArm`, `:1191`). | An `enum SpecArm`. | 2 |
| S14 | S | 2 | recopie `llvq-runtime/Cargo.toml` (`inkverify`, `inkspec` bins), `llvq-runtime/src/bin/inkverify.rs` (1,204 lines), `inkspec.rs` (342), `llvq-runtime/src/inkling.rs` `load_for_measurement` | The Mac line puts measurement binaries and a measurement loader in the shipped runtime crate. | Move them to `llvq-llm/src/bin` or a `llvq-bench`-style crate. | 2 |
| S15 | S | 2 | recopie `inkling/spec.rs:93-95` (`LLVQ_SPEC_PHASES`), recopie `inkling/attn_dense.rs:123`, `:1397` (`LLVQ_NIGHT_ATTN_Q8`) | Environment variables read deep in library code. The Mac journal says both were added to `docs/ENV.md`; whether they are refused beside `LLVQ_CONFIG` is not checked here. | Read them in the binary, pass a setting. | 1 |
| S16 | S | 3 | `llvq-llm/kernels/ink_p1.cu:144-279` (`p1_pre`, `p1_msg`, `p1_post_attn`, `p1_prefetch`) and header `:7-16`; `llvq-llm/kernels/moe_tetra_p1.cu:146-344` (`moe_tetra_down_slot`, `moe_tetra_down2`, `moe_tetra_gu2`); `fused_cuda/moe.rs:770-780` (dead prefetch arguments of `moe_rot_p1`) | Owed item stands: about 340 lines of kernel text that nothing launches, kept so that the printed unit SHA-256 does not move; the `ink_p1.cu` header still documents the removed `bar` and `prefetch` levers. | Delete; record the old and new unit hashes in the journal. | 1 |
| S17 | S | 3 | `ink_attn_rows.cu` (`ad_products_rows`, `_rows_w`), `ink_attn_rows_q8.cu` (`_rows_q8`, `_q8w`, `_q8d`, same for `ad_out`), `moe_rows_step.cu` (`moe_tetra_down_rows`, `moe_union_*`, `moe_slots_wide`, `moe_shared_wide`) | Owed item stands: five forms of the rows attention products, five of `ad_out`, three families of rows experts; the arms that lost are still compiled and selectable. | Keep the served form and its reference; drop the rest after the decision. | 4-8 |
| S18 | S | 3 | `ops/jobs/inkling-*.sh` (32 scripts, 120-357 lines) | Each card script re-copies pins, bucket preflight, prereg check and staging. `inkling-copy.sh` and `inkling-copy-gate.sh` share 145 distinct lines of 259; `headline` and `headline-levers` 221. | `ops/jobs/lib/inkling-card.sh` sourced by each. | 3 |
| S19 | S | 3 | `docs/ETAT.md`, `docs/CERVEAU.md` against 12 new journals (`inkling-nuit-cuda`, `-copy-cuda`, `-copy-gate`, `-draft-head`, `-phase1-l4`, `-attn-q8-cuda`, ...) | METHODE §9 asks every closing journal to edit CERVEAU in the same commit. Only K11 (visit study) was added; the speculative, copy, phase 1 and int8 results are in no claim and no ETAT row. | One claim and one ETAT row per closed measurement. | 3 |
| S20 | S | 3 | `docs/plan-inkling-draft-head-pilot.md:28` | Calls `--spec-k auto` "the served rule"; it is an `inkrun` arm, served by no runtime (S11). | Say "the headline rule of `inkrun`". | 0.1 |
| S21 | S | 3 | no page | Owed item stands: `inkrun`'s 68 flags are documented only in its 240-line module doc (`inkrun.rs:1-240`); no `docs/` page, nothing in `CLAUDE.md`. | A `docs/inkrun.md` generated from the module doc, or a CLAUDE.md row. | 1 |
| S22 | S | 3 | recopie `llvq-llm/tests/inkling_wave2_moe.rs:439` | Owed item stands: `d3_fused_is_one_row_at_model_shapes` asserts the down kernel's name (`moe_tetra_down_sg_metal`); the Mac night made `down_r2` a default (recopie `layers/phases.rs` `LEVERS`), so the name changed and the test is red. The test is unchanged on all three branches; the recopie journal acknowledges it. | Assert the name the runtime reports for its current down kernel. | 0.5 |
| S23 | S | 3 | recopie `docs/mesures/inkling-recopie-mac-2026-12-12.txt:94` (15.0 GB, `/usr/bin/time -l` peak footprint) against `docs/mesures/inkling-mac-nuit-2026-12-11.txt:230` (9.815 GB, Metal allocated size after a 2,048 prefill) | Owed item stands: two accountings of the Mac peak, never reconciled; the 16 GB target reads differently under each. | Both readings in one process on one prompt, and name the accounting. | 2 |
| S24 | S | 3 | `inkling/draft.rs:396-420` (`append_inner`), `:159` | The drafter's context grows by `Tensor::cat` at every commit: a full copy a token on every layer, and unbounded memory although the local layers read only `window` positions. The field comment says "with room past `held`", which the code does not do. | Preallocated buffers (as `SlotCache::reserve`), and fix the comment. | 2 |
| S25 | S | 3 | `inkling/draft.rs:358` (`wt` panics), `:234-238` | A drafter file missing any weight other than the three checked names panics at the first draft instead of failing at load. | Check every name `wt` reads at load. | 0.5 |
| C1 | C | 3 | `inkling/spec_auto.rs:767-870` | A frozen 104-line copy of the old auto loop serves as golden reference (`the_head_source_decides_as_before_copies`). It works, but is dead code that must never be edited. | Record its outputs once and compare with them. | 1 |
| C2 | C | 3 | 49 added lines in `.rs`/`.cu` | Comments that tell history ("removed on 2026-12-12", "as it ran before copies", "as first written") instead of the code. | Move history to HISTORIQUE; keep what the code does. | 1 |
| C3 | C | 3 | `inkling/rows_step.rs:7-8` | "a rejected draft costs no rollback": the keys are written and truncated (`RowsUndo`, `truncate_kv`); only the rings wait for the commit. | Reword. | 0.1 |
| C4 | C | 3 | `fused_cuda/moe_rows.rs:21` | `MOE_ROWS_MAX_SLOTS = 64` is `ROWS_MAX * 8` by hand, not by a const assert as the other bounds are (`mod.rs:93-99`). | `const _: () = assert!(..)`. | 0.1 |
| C5 | C | 3 | 27 `SAFETY (open)` sites, 10 new in `fused_cuda/moe_rows.rs` and `moe.rs:~840` | Per the module convention, device addresses with no lifetime tie. Known and labelled. | None now. | 0 |
| C6 | C | 3 | `llvq-cuda/tests/pers_matches_served/fiber_switch.rs:9` | Owed item stands (by reading, not compiled): the file's only test is `#[cfg(target_arch = "x86_64")]`, so `use super::*;` is unused on the Mac. Not touched by this branch. | `#![cfg(target_arch = "x86_64")]` on the module, or cfg the `use`. | 0.1 |
| C7 | C | 3 | `ops/inkling/copy-edit-2026-12-12/ratelimit.rs` | A `.rs` prompt fixture under `ops/`; not in the workspace, but greps and tooling see it as code. | Rename `.rs.txt` or keep and note. | 0.1 |

Count: **2 blocking, 25 should fix, 7 cosmetic.**

## 2. Correctness: where speculation could emit a token plain decoding would not

The rule "a draft is kept only while the target's own pick on its row equals it" is implemented once per loop, with
`take_while(d == p)` (`spec_cuda.rs:221`, `spec_auto.rs:198`, recopie `spec.rs:225`). The anchor is always the
target's pick. So the emitted tokens can differ from plain decoding only if the rows logits differ from the one-row
logits, or if the state after a commit is not the state after the same one-row steps.

| risk | status | covering test or gate |
|---|---|---|
| KV rollback after a rejected draft | Covered. `forward_rows` appends keys; `commit_rows` truncates per slot (`layers/attn.rs:567-576`) and commits the rings for the kept rows (`decoder.rs:596-602`). | Kernel side: `post_rows_match_one_row_steps_and_commits` (`ink_rows_matches_served.rs:250`). Rust side: card gate only (S3). |
| Rows undo guard | Covered on drop; not on a failed commit (S1), panics in `Drop` (S2). | `uncommitted_rows_pass_is_undone_on_drop` (`mod.rs` tests, full and bounded cache). |
| Window bounds of a bounded sliding slot | Covered. `check_rows` refuses slack < t-1 (`cache.rs` `check_rows`); `truncate_kv` refuses a too-deep cut; `inkrun` refuses `bounded=S` with S < 7 under `--spec`/`--rows-ab` (`inkrun.rs:628-631`). | `bounded_rows_commit_keeps_the_window_or_is_refused` (`layers/cache.rs` tests), exhaustive over t = 1..6. |
| Copy gate state across generations | Clean. `GateState` is a local of `auto_loop` (`spec_auto.rs:250`), so every generation starts closed; `Costs` and the copy rate are locals too. | `a_closed_gate_is_the_head_alone`, `the_gate_opens_on_a_rewrite_and_copies_it`, `copy_follow_copies_a_file_in_full_passes`. |
| Stop token inside an accepted run | Emitted tokens right in all loops; the cache keeps the stop and later rows (S5). | Auto loop: `every_source_emits_the_plain_tokens` (fake models emit STOP inside copied runs). Fixed-k loop: none (S4). |
| `max_new` inside an accepted run | Same as stop. | Same. |
| Ties and NaN | Both paths use the same host `first_max` (`spec_cuda.rs:24`), as `llvq-runtime` does at temperature 0 (`llvq-runtime/src/inkling.rs:943`). Equal logits give equal picks. | n/a |
| Sampling other than greedy | Clean by absence: no sampler in any speculative loop. Note: `llvq-runtime` accepts a temperature (`inkling.rs:1042`); wiring speculation into it must refuse temperature > 0 or implement rejection sampling. | n/a |
| Process-global switches during an arm | `inkrun` sets the rows switches before each arm and clears them before propagating the arm's error (`inkrun.rs:1622-1642`): correct. The plain reference arm runs under the same `--p1`/`--attn-q8` globals, so the gate proves equality under those switches, not against the served default (S6). | Card gate. |
| Rows kernels against one-row kernels | Byte-for-byte host replays, with mutants, compiled `-ffp-contract=off`. They state what they cannot prove (NVRTC contraction, the card's `expf`/`tanhf`); the card gate covers that. | `ink_rows_matches_served.rs`, `ink_rows_q8_matches_q8.rs`, `ink_visit_matches_served.rs`, `ink_draft_matches_candle.rs`, `ink_attn_q8_matches_dense.rs`. |
| Mac `Verify::Prompt` | A lossy mode by design (recopie `spec.rs:51-58`: "a near tie can flip a token"), labelled; `greedy_auto` refuses it. | Not a finding, as long as no journal calls a Prompt arm lossless. |

## 3. Architecture

- **Two lines, one feature** (B2). This is the main structural risk: merging either branch first makes the other a
  10-file conflict, two of them whole-file. The CUDA `AutoTarget` trait (`spec_auto.rs:99-112`) is the seam that would
  let one host loop drive both backends; the Mac `spec.rs` does not use it.
- **Global state** (S8, S15). Every lever is a process switch. That was fine for one-process A/B jobs; it blocks
  serving and blocks two configurations in one process. The Metal `SWITCHES` table also puts ablations that write
  zeros (`skip_*`) and double dispatches (`dup_*`) on the served dispatch path behind a string lookup.
- **Layering** (S9). `fused_cuda` now knows `inkling`.
- **Duplication with the Qwen side** (S11). `speculative.rs` already had a closure-based verify/rewind loop and prompt
  lookup; the Inkling work did not reuse either. `dflash_spec.rs`, `session.rs`, `bin/specrun.rs`, `bin/specbench.rs`
  were not changed by these branches.
- **Speculation is not served**. On HEAD it lives in `inkrun` and `inkling::spec_*`; `llvq-runtime` does not call it.
  On the Mac line it lives in `inkling::spec` and in two measurement binaries inside `llvq-runtime` (S14).
- **Binaries** (S12, S13). `inkrun` is the one entry for bench, gates, scorer and five A/B modes.

## 4. Quality and hygiene

- Function length: `auto_loop` 200 lines (`spec_auto.rs:220-419`), `forward_tapped` about 150 (`mod.rs:1440`),
  `moe_rows.rs` `cuda_fwd` about 165 (`:192`), `inkrun::spec` 348, `parse` 377, `main` 377. 15
  `#[allow(clippy::too_many_arguments)]` in `inkling/`, `fused_cuda/moe_rows.rs` and `inkrun.rs`.
- `unsafe`: 24 new `unsafe` lines, 23 new `SAFETY` comments; every launch carries one, 10 marked `(open)` per the
  existing convention (C5). Clean otherwise.
- Error handling: `inkrun` input parsing is careful (duplicate and unknown flags refused, modes cross-checked, ranges
  checked for `--spec-auto`, `--spec-k`, `--spec-trace`, `--rows`). The `expect("checked")` calls in `inkrun.rs`
  (`:1492`, `:1532-1533`, `:2069`, `:2322`) rest on those checks and hold. The drafter's `wt` panic (S25) is the one
  input-driven panic found.
- Tests: the new host tests are strong (fake-model loop tests against a plain reference, exhaustive window test,
  brute-force reference for `propose_from`, kernel replays with mutant lists). Gaps: S3, S4, S22. No test found that
  skips silently; the kernel replays fail on a compile error (`common::compile_ok`).
- Files: B1. 19.5 MB of added files in total; the raw directories otherwise respect the 1 MiB limit (most are
  gzipped).
- Documents: S19, S20, S21, C3, `ink_p1.cu` header (S16), `draft.rs:159` (S24).

## 5. Areas found clean

- The accept rule and the anchor logic in all loops.
- Bounded-window rollback and its refusals, with an exhaustive test.
- Copy matcher (`copy.rs`): bounds, `follow`, gate state; brute-force tested.
- `inkrun` argument parsing.
- Compile-time agreement of `ROWS_MAX` with the kernels' `#define`s (`mod.rs:63-99`).
- The kernel host replays and their mutants.
- `unsafe` justification, apart from the known `(open)` class.

## 6. What could not be checked without running code

- Whether the four owed compile-level items really warn or fail today: the `fiber_switch.rs` unused import (C6) and
  `d3_fused_is_one_row_at_model_shapes` (S22, cause read from the code and the journal) were not compiled.
- Whether `cargo clippy --all-targets` is at zero warnings on HEAD and on the Linux type-check.
- Whether the card gate's `gate_identical: true` in the committed raw files matches the claims: only the code that
  writes it was read, not every report.
- Whether a failed `commit_rows` (S1) is reachable in practice.
- The bit-identity of `forward_tapped(.., record=false)` against `forward(.., record=true)` on the prompt (S6), which
  the code asserts in comments.
- Performance claims of any lever, and the Mac memory figures (S23).
- The Python replays under `ops/inkling/` were listed, not read line by line.
