# Code audit: the day of 2026-12-13 on top of pull request 67

Date: 2026-12-13. Worktree `inkling-consolidation`, branch `debit/inkling-consolidation-2026-12-13`, cut at
`2961f724` (the merged day branch). The change read is `git diff debit/inkling-nuit-refacto-2026-12-12..2961f724`:
60 commits, 7,498 added lines of Rust in 25 files, six new job scripts, the day's journals and living documents.
Every `file:line` is at `2961f724` unless a commit is named. This audit was written before any fix; the closing table
at the end says what became of each finding.

## 0. Two facts about the base, first

1. **`2961f724` does not hold all of the day.** Two branches carry commits it lacks.
   - `debit/inkling-nuit-refacto-2026-12-12` (the base of the diff, pull request 67) has two commits after the point
     the day forked from: `45ecc71a` (the refactor-gate job script gzips its edit prompt and refuses a printed job over
     120,000 bytes) and `9efb6b8f` (the refactor gate's card result, job `6b1de78fcc12545d65661290`, its raw files,
     its journal section and its rows in `docs/data/jobs.csv`). `git merge-tree` finds one conflict, in
     `docs/data/jobs.csv`.
   - `debit/inkling-perf-2026-12-13` has three: `409ae44d` (N10 read from the raw files), `71350a33` (journal
     `inkling-serve-q8`: the int8 attention default "not confirmed as written", edit x0.986) and `8ebfcc86` (the
     erratum `docs/mesures/ERRATUM-inkling-inkrun-embedding-2026-12-13.txt`, `card_inkrun_served` in
     `ops/jobs/lib-card.sh`, `ops/jobs/test_lib_card.py`). `git merge-tree` finds conflicts in seven living
     documents (`CERVEAU.md`, `ETAT.md`, `HISTORIQUE.md`, `ROADMAP.md`, `inkrun.md`, `inkling-stats.csv`,
     `jobs.csv`), and the two sides state opposite facts on the int8 attention default and on N10.
2. **So the erratum the brief asks to correct is not in this branch.** Its wrong sentence is on `8ebfcc86`, lines
   17-18 ("`inkling-refactor-gate.sh` never ran (no row in jobs.csv)") and 37-38 ("named refactor-gate, which never
   ran"). Job `6b1de78fcc12545d65661290` did run (L40S, 34.3 min, $1.03, row in `jobs.csv` on `9efb6b8f`; card result
   in `docs/mesures/inkling-refactor-2026-12-13.txt` on `9efb6b8f`), and it read the BF16 embedding as the others did:
   its `files.sha256` stages `unembed.q4g64.llvqraw` and no `embed.q4g64.llvqraw`, and `run()` of
   `ops/jobs/inkling-refactor-gate.sh:166-169` passes no `--embed-tables`. Finding D1 carries the correction.

## 1. Findings

Severity: **blocker** (wrong output, a wrong claim, or a job that cannot run), **should** (a real defect or gap),
**could** (cosmetic or a cost to weigh). "Small" means a local change with a host test.

### A. Correctness of the decode engine and the drafters

| id | sev | where | finding | fix |
|---|---|---|---|---|
| A1 | blocker | `llvq-llm/src/decode/sample.rs:1-2`, `:9-10`; `llvq-runtime/README.md:231-232` | "The emitted tokens follow the plain sampler's distribution exactly." The speculative path accepts and draws with the exact `p = w / M` in f64 (`Dist::p`, `residual`). The plain sampler draws by an f32 running sum against an f32 uniform (`repl.rs:153-163`, `unit_f32` keeps 24 bits): its distribution is `p` rounded at that resolution, and a token whose weight the f32 sum absorbs can never be drawn plainly, while the speculative path can emit it. The bias is bounded by the f32 rounding of the running sum, about 2^-24 of the kept mass a token, plus the absorbed tail; its size on Inkling rows is not measured. | Say what is exact: the speculative path follows `p` exactly; the plain draw follows `p` up to its f32 running sum. A host test that shows an absorbed token (small). Measuring the absorbed mass on recorded rows is left. |
| A2 | should | `llvq-llm/src/decode/lm.rs:80-95`, `:107-122` | `LmTarget::rows` and `rows_logits` step the cache once a row, then call the gate or the judge; an error from a step, from `check_gate` or from the judge (a NaN row) returns with the cache and `held` advanced by the rows stepped, no rollback. The other targets go back to the pass's start on error. | Roll back to the pass's first mark on every error after the first step (small). |
| A3 | should | `llvq-llm/src/inkling/dflash2.rs:694-710` with `:439-463` | DFlash2's rollback checks the ring against `self.held - self.cap`, the current end. After a rollback, a deeper abandoned branch may have overwritten more slots than the current end shows: cap 14, append to 18, mark m2, append to 20, mark m1, append to 23, roll back to m1 (right), roll back to m2: `lo = 7`, accepted, but positions 7 and 8 were overwritten by 21 and 22. The drafts then read a wrong context; the tokens stay right (every draft is verified), acceptance drops. The trait (`drafters.rs:37-39`) promises a refusal. | Keep a floor, the highest `held - cap` any append reached, and refuse below it (small). |
| A4 | should | `llvq-llm/src/inkling/draft.rs:150-168` (`DrafterMark`), `:445-461`, `dflash2.rs:690-692` | A mark carries no epoch. A mark taken before `reset` is accepted again once the context has regrown past it, for both drafters, while `Drafter::rollback`'s doc says "refused when ... one taken before a reset". | A reset count in each drafter, carried by the mark, refused on mismatch (small). |
| A5 | should | `llvq-llm/src/decode/sample.rs:375-410` | `generate_sampled` feeds the prompt and draws the first token before `decode_sampled` checks `refusal` and `policy_refusal`: a refused request has already filled the cache and read the stream, and temperature 0 fails inside `Dist::of` with "weights at temperature 0" instead of the named refusal. | Run the refusals first (small). |
| A6 | should | `llvq-llm/src/inkling/dflash2.rs:353-379`; `llvq-runtime/src/inkling.rs:1157-1168` | Nothing checks DFlash2 against the target at load: `hidden` against the target's, `vocab_rows` against the vocabulary, `mask_id` inside it. A mismatched file fails at the first request (`append` reshape, `select`, `embed(mask_id)`). | A `check_target(hidden, vocab)` called by `load_drafter` and `inkrun` (small, the call sites are CUDA's). |
| A7 | could | `llvq-llm/src/inkling/dflash2.rs:139-147` | `check` lets through `conv_group == 0` (division by zero in `weight_shape:190` at load), `kv_heads == 0` (`.max(1)` passes, `nh / kv` panics at the first chain), an odd `head_dim`, `conv_taps == 0`. | `ensure!` each (small). |
| A8 | could | `llvq-llm/src/inkling/drafters.rs:116-133`, `draft.rs:194` | The head's `chain` survives `append`, `rollback` and `reset`; DFlash2 clears its `walk` in all three. A `next_draft` without a new `start_chain` continues a stale chain on the head. Latent: the engine always calls `start_chain` first. | Clear it in the three methods. |
| A9 | could | `dflash2.rs:740-748`, `decode/auto.rs` | Nothing clamps the auto rule's `k` to `max_drafts()`; a DFlash2 file with `block < ROWS_MAX` bails in the middle of a generation. | Refuse `block - 1 < ROWS_MAX` at load, or clamp. |
| A10 | could | `llvq-llm/src/inkling/pick_cuda.rs:41-60` | The `OnceLock` binds the pick module to the first stream it sees, and keeps a compile error forever. One device a process today. | Document single-device, or key by ordinal. |
| A11 | could | `spec_cuda.rs:5-6`, `spec.rs:5-6`; `spec_cuda.rs:416`, `:447`, `:491`, `:525` | Module docs say every loop picks "the first maximum of the logits read to the host": false under `device_pick` and for the sampled loops. The trace and lever arms keep `host_picks` although `inkrun --device-pick` says "every greedy token of the spec arms". | Reword. |

Areas read and found clean: the acceptance test and the residual of `verdict` (support, point mass, sparse
duplicates, dense `q` past the vocabulary, the bonus draw from `p_{n+1}`, the all-zero residual); the nucleus applied
to `p` only and the temperature to both; the sampled auto rule deciding each draft before it is drawn; `rows_to_commit`
never committing a stop or what follows it, for greedy and sampled alike, and the drafter handed exactly the committed
taps; the device pick's key against `first_max` (ties, signed zeros, NaN, infinities); every DFlash2 weight name and
shape checked at load; every way a server request ends rolling back to the prompt mark; the prefix-cache key naming
every option that changes the saved state (the drafter's state is not saved; a loaded prefix cuts it).

### B. Options and defaults

The served options of the day, where each default is stated:

| option | `llvq serve`, CUDA fused | `llvq serve`, other | `inkrun` | `inkspec` | stated in |
|---|---|---|---|---|---|
| speculative loop | on when the local file names a drafter | off | off unless `--spec` | always drafts | `SPECULATIVE_SERVED_ON_CUDA` |
| speculative sampling | on | `off` accepted, `on` refused | n/a | `sample`: on, `Fixed(7)` | `speculative_sampling_on` |
| int8 attention | on | BF16 | off (`inkrun.rs:513`) | follows the server | `ATTN_Q8_SERVED_ON_CUDA`; `Levers::SERVED.attn_q8 = false` |
| rows form | wide | refused | `SpecRows::SERVED` | n/a | `SpecRows::SERVED` |
| device pick | on | refused | off (`inkrun.rs:604`) | n/a | `DEVICE_PICK_SERVED`; `Levers::SERVED.device_pick = false` |
| rule | TUNED | refused | TUNED under `--spec-k auto` | Buckets, tau 0.5 | `SpecRule::SERVED`, `AutoK` |
| sources | `copy-gate+head` | n/a | `head` unless `--spec-draft` | `head` | `spec_cuda.rs:278`; tests hard-code a copy |
| drafter, dtype | local file, head default; BF16 | n/a | `--drafter head`, `--spec-dtype bf16` | head, f32 | three places |
| temperature, top_p, seed | 0, 0.9, clock | same | n/a | 1.0, 1.0, 0,1,2 | two places |

| id | sev | where | finding | fix |
|---|---|---|---|---|
| B1 | should | `llvq-runtime/src/inkling.rs:1374-1388` with `main.rs:643-659` | `--spec-rows`, `--device-pick`, `--spec-rule` and `--speculative-sampling on` are refused with `--speculative off`, but silently ignored when the default loop falls back to plain (no drafter named, candle stack, a drafter the load refuses). Only the generic fallback line is logged; `README.md:242` says they are refused. | Refuse by name when the loop is off and any of them was asked (small, a pure function). |
| B2 | should | `llvq-runtime/src/main.rs:594-660` | Twelve option refusals of `serve()` (the CUDA-only checks and "with `--speculative off`") have no test: `serve()` binds a socket. The same two checks are written six times. | One pure function from the options and the build to the settings, unit-tested (small). |
| B3 | should | `llvq-runtime/src/bin/inkspec.rs:93-109` | `Opts` is a map read by `.get`; nothing refuses a key no mode reads. `inkspec sample --top_p 0.9` or `--spec-draft` given to `sample` are dropped without a word, where `inkrun` refuses unknown flags (`inkrun.rs:808`). | Each mode names the keys it reads, the rest refused (small). |
| B4 | should | `llvq-runtime/src/inkling.rs:704-712`; `README.md:238-240`; `docs/ETAT.md:61`; `docs/ROADMAP.md:130-132` | Speculative sampling is on by default, while the README says no card has measured it and the prereg `inkling-sampling` makes on or off the job's outcome. `ETAT.md:61` says "a temperature above 0 decodes one token a step", and `ROADMAP.md:130-132` lists the feature as future work of several days. The default is the operator's; the documents contradict the code. | Documents say what the code does, the pending job named. The default is left to the operator. |
| B5 | should | `llvq-llm/src/inkling/levers.rs:76-78` | `Levers::SERVED` is documented as "the served path: every lever off", while the server turns on int8 attention and the device pick (`ATTN_Q8_SERVED_ON_CUDA`, `DEVICE_PICK_SERVED`). Three `SERVED` names now mean three things. | Say what the constant is (the levers outside the served options). A rename is left (it touches `levers_recorded.rs`). |
| B6 | could | `llvq-runtime/src/main.rs:10`, `:13` | The usage block shows `--p1 five` and `--spec-rule steady`, two dropped leads, as examples. | Remove them. |
| B7 | could | `llvq-runtime/README.md:222` | Gives TUNED as `5,0.8,0,0,8,0`; the load line prints eight fields, `5,0.8,0,0,8,0,0,0`. | Quote the printed form. |
| B8 | could | `main.rs:77-83`, `inkling.rs:684`, `README.md:215-220` | DFlash2 is selectable by the local file (`"drafter": "dflash2"`) but the help, the refusal and the README name only `mtp` and `mtp_config`. | Name both drafters. |
| B9 | could | `llvq-runtime/src/bin/inkspec.rs:1-2` | "the model loaded as `llvq serve` loads it", while `set_level` turns on bf16 products, grouped rows and the device bias, and `sample` uses an f32 drafter at T = 1. | Say what differs. |
| B10 | could | `llvq-llm/src/inkling/p1.rs:57`, `llvq-runtime/src/prefix.rs` `BASE_PHASE1` | The option says `none`, the log and the prefix key say `base`. | Left: changing the word changes every prefix key. |
| B11 | could | `llvq-llm/src/bin/inkrun.rs:582` | `--spec-moe` defaults to `SpecRows::SERVED` (wide) since today, `slot` before: an old command line now runs other arms. The report records `moe`. | A dated line in `HISTORIQUE.md`. |
| B12 | could | `llvq-runtime/src/engine.rs:110` | A Qwen model checks only `--attn-window`; the other Inkling options are process-wide and ignored for it. Legitimate in a server that loads both families. | None; noted. |
| B13 | could | table above | Bench defaults differ from the server's (int8 attention, device pick, sources, drafter dtype). They are the measured arms of each bench, but nothing states the served command line of `inkrun` in one place; that gap is the erratum's root cause (`docs/inkrun.md:13`, "their default is the served form"). | One `ServeForm` read by all three binaries (left, about 1 day). |

### C. Duplication and architecture

| id | sev | where | finding | fix |
|---|---|---|---|---|
| C1 | should | `decode/sample.rs:463-482` against `fixed.rs:12-35`; `sample.rs:487-550` against `fixed.rs:41-114`; `calibrated_sampled` `sample.rs:559-767` against `calibrated_loop` `auto.rs:641-857` | The three sampled loops repeat the greedy ones; the copy block and the after-pass bookkeeping are near verbatim, and the accepted-run emission with its stop and `max_new` break appears five times. | Helpers `emit_run`, `copy_pass_choice`, `after_head_pass` (half a day); one loop over a verifier with a greedy gate and a sampled verdict (1-2 days), gated on the pass-log identity tests. Left. |
| C2 | could | `llvq-runtime/src/inkling.rs:629-886`, `main.rs:599-660` | Seven `OnceLock`s hold the serve options; `ServeForm` travels as a value, `ServedSpec` is read from globals inside `load_drafter`. | One options struct, validated once (B2 is its first half). Rest left, about 1 day. |
| C3 | could | `dflash2.rs:218-227` and `draft.rs:198-207`; `spec.rs:375` and `spec_cuda.rs:236` | `rms` and `lin` byte-identical in both drafters; `block_sampled` the same body in the Metal and CUDA heads. | A shared helper and a default trait method. Left: no defect, and the head's bits are pinned by tests. |
| C4 | could | `decode/auto.rs:375-386`, `sample.rs` `policy_refusal` | `ROWS_PRIOR` is Inkling CUDA's prior inside the generic engine; messages name "the Mac's auto rule", Inkling and DFlash2. | `Target::rows_prior`, generic wording. Left, half a day. |
| C5 | could | `sample.rs:168-193`, `:266`; `repl.rs:91` | The reference paths (`Dist::reference`, `verdict_with`, `Sampler::pick_reference`) are public and compiled into production for tests and benches only. | Left: they are kept by name as references, as `linalg.rs` is. |
| C6 | could | `sample.rs:1352-1600` | 250 lines of benchmarks, with a frozen copy of the old `Dist` (`OldDist`), inside the unit-test module. | Move to a bench binary. Left. |

### D. Documents and job scripts

| id | sev | where | finding | fix |
|---|---|---|---|---|
| D1 | blocker | erratum on `8ebfcc86`, lines 17-18 and 37-38 | Says the refactor-gate job never ran; job `6b1de78fcc12545d65661290` ran and read the BF16 embedding (section 0). The file is not in this branch. | When `8ebfcc86` is merged: add the job to the erratum's table (journal `inkling-refactor-2026-12-13.txt`, section "CARD RESULT"), make the count thirteen, remove "never ran" in both places. Left to the operator with the merge (D3). |
| D2 | blocker | `ops/jobs/inkling-refactor-gate.sh:44`, `:153`, `:301`; `docs/data/jobs.csv`; `docs/mesures/inkling-refactor-2026-12-13.txt:49` | This branch has the refactor-gate script from before `45ecc71a`: its printed job is 134,151 bytes, over the 128 KiB argument limit (job `6b1de692` died of it), and its dry run still says "parses". `jobs.csv` lacks the two refactor-gate jobs; the journal says "L40S, not run". | Merge `9efb6b8f`, the tip of pull request 67's own branch (one conflict, `jobs.csv`). |
| D3 | should | `debit/inkling-perf-2026-12-13` (`8ebfcc86`) | Not merged, and opposite to this branch on two facts: its `ETAT.md` §5 opens reverting the int8 default (edit x0.986 in `inkling-serve-q8`), this branch serves int8 with no caveat; N10 is explained there and open here (`ETAT.md:296-298`, `ROADMAP.md:120-124`, `CERVEAU.md:1181`). `jobs.csv` lacks job `6b1e45d4cc12545d6566512b` ($0.75). | The operator decides the int8 default, then one merge. Left. |
| D4 | should | `CLAUDE.md:71-72` | "`llvq serve --speculative on`, off by default"; the code serves it on by default on CUDA. | Left: `CLAUDE.md` is the operator's file. |
| D5 | should | `docs/CERVEAU.md:886` | Claim D7's scope says "the option is off by default". | Drop the phrase. |
| D6 | should | `docs/ETAT.md:57` | int8 attention "served under the tolerance of §4", but §4 has no Inkling int8 reading. | Left with D3: the other branch rewrites this paragraph. |
| D7 | should | `docs/inkrun.md:13` | "Their default is the served form" is false for `--embed-tables`, `--attn-q8`, `--moe-rows`, `--attn-bias`, `--kv-window`; no row for `--drafter`, `--dflash2`, `--spec-tokenizer`. | Left with D3: `8ebfcc86` edits this file. |
| D8 | should | `ops/jobs/inkling-rows.sh:243` | The guard greps `speculative: on for greedy answers, drafter `; since `fd5ce641` the line reads "on for greedy answers and for sampled answers ...". Against an image of this branch every arm fails the guard. | Left: the script is the record of a finished, stamped job; the guard goes to `lib-card.sh` (D10). |
| D9 | should | `ops/jobs/inkling-perf.sh:242` | `serve plain` passes no flag, and the speculative loop is on by default now; the check at `:246` fails after the run is paid. | Left, same reason as D8. |
| D10 | should | `inkling-rows.sh:239-259`, `inkling-sampling.sh:299-318`, weaker forms in `inkling-dflash2.sh:256-265`, `inkling-perf.sh:244-246`, `inkling-serve-q8.sh:232-249`; `card_inkrun_served` on `8ebfcc86` | "Served-form guard" names two things: a check of the server's load line written inline in each script, and a check of inkrun's arguments in `lib-card.sh` that no script calls. Neither runs before a server's client, so a wrong form is found after the money is spent. | `card_server_form` and `card_inkrun_served` in `lib-card.sh`, shipped in `PRE` by `declare -f`, called inside `serve()` and `run()`. Left, about 1 day with D11. |
| D11 | could | the five new card scripts | 146 distinct lines identical in all five (input check, staging, `serve()`, `client.py`, the dry-run tail, the launch). | Into `lib-card.sh`. Left. |
| D12 | should | `ops/jobs/inkling-sampling.sh:35` | `PREREGS` lists the prereg, not its deviations file, which the header says takes precedence. | Left: the script of a job that is running. |
| D13 | could | `docs/HISTORIQUE.md` | No entry for the sort-free sampler and speculative sampling in the server (journals `inkling-sampler-host`, `inkling-spec-sampling-replay`), nor for B11. | One dated entry. |
| D14 | could | `docs/ETAT.md:52-53` | "served on branch `debit/inkling-rows-2026-12-13`". | Say "not merged into main". |
| D15 | could | `llvq-runtime/src/inkling.rs:1167` | A DFlash2 load logs "sources copy-gate+head" whatever the drafter; `inkling-sampling.sh:300` matches that text. | Left: the running job reads the line. |

### E. Measured and dropped, still wired (for the operator; nothing removed)

| id | what | where | cost to keep | recommendation |
|---|---|---|---|---|
| E1 | STEADY rule | `levers.rs:174-213`, `decode/auto.rs:48`, `:81-84`, `:136-140`, `:673`, `:686`; `sample.rs:596-601`, `:671`; `llvq serve --spec-rule` | about 80 lines, a serve option and its `OnceLock`, a README section, three chi-square runs of 40,000 toy generations (`sample.rs:1145-1169`); nothing on the hot path when off | Remove `--spec-rule` from `llvq serve`, keep `AutoK::STEADY` for `inkrun --spec-auto`. |
| E2 | the head's ledger | `decode/auto.rs:39-43`, `:742-757`, `:860-873`; `sample.rs:595`, `:662-666`, `:726`, `:744`; the served load line | about 40 lines and one greedy test; wired into the lossless sampled loop with no test there; one call a pass that returns at once | Keep in `inkrun`; take it out of the sampled loop or test it there; drop it from the served line. |
| E3 | `--p1 five` in `llvq serve` | `llvq-runtime/src/inkling.rs:793-845`, `main.rs`, `ServeForm`, prefix key | an option, a `OnceLock`, `p1_for`, a key field, two tests; barely acts under the speculative default | Hide it (as `--attn-window`) or remove it from the server; keep `inkrun --p1`. |
| E4 | DFlash2 | `inkling/dflash2.rs` (1,127 lines), `drafters.rs`, `load_drafter`, `inkrun --drafter`, `inkspec` | always compiled; one `dyn` call a draft | Keep behind the local file's `drafter`; document it (B8); a cargo feature if compile time matters. |
| E5 | `SpecRows::Shared` | `levers.rs`, `--spec-rows shared` | selectable and recorded | Keep. |

### F. Tests

| id | sev | where | finding | fix |
|---|---|---|---|---|
| F1 | should | `decode/sample.rs:863` | `Toy::stop_tokens` is empty, so no sampled loop ever meets a stop token in a test (`:539-541`, `:649-652`, `:753-756`). | A toy with a stop token: the plain policy token for token against the plain sampler, fixed and auto nothing after the stop and the cache at the tokens emitted (small). |
| F2 | should | `decode/sample.rs:1110-1169` | The served sources `copy-gate+head` never run under the chi-square test: the gate's `see`/`result`, taps to the head after a copy pass. | Add them to `sampled_drafts_give_the_plain_distribution` (small, costs test time). |
| F3 | should | `decode/sample.rs:662-666`, `:685-707`, `:723-726`, `:744-749` | The sampled auto loop's `kmin > 0`, plain-run, ledger and `count_draft` branches never run in a test. | One chi-square run per rule. Left: 40,000 generations each; E1 and E2 decide whether two of them stay. |
| F4 | should | `decode/sample.rs:1601-1631` | The tiny-Qwen test says the copy source "decodes, its cache back to the tokens fed" and asserts only the token count: `LmTarget::rows_logits` may never run. | Assert drafts were verified and the cache length (small). |
| F5 | could | `decode/sample.rs:995`, `:981`, `:1082` | The chi-square reference comes from the code under test (`Dist::of`), on the last three tokens only, at a 1e-6 tail: biases of a few percent show, 1 % does not. The one-draft enumeration test (`:1208`) is the strong one. | Left. |
| F6 | should | `spec_cuda.rs` (all), `pick_cuda.rs`, `draft.rs:869-873`, `:917-928`, `inkling/mod.rs:1250`, runtime `load_drafter`, `decode_served_spec_sampled` | CUDA-only code, never compiled into a test on the Mac; a mutant dropping `.sampled()` in `decode_served_spec_sampled` survives every host test. The card gates (tokens equal to the plain server's) are its test. | State it where the code is; left. |
| F7 | could | `llvq-runtime/src/inkling.rs:2592-2629`, `:2633-2676`; `:3169`, `:3197` | Two pairs of near-duplicate tests; the `Scripted` model hard-codes `AutoK::TUNED` and `"copy-gate+head"` instead of the served constants, so a change of the served rule is not followed by the host tests. | Left. |

Count: **3 blockers, 25 should, 29 could**, 57 findings (the five E rows counted as could).

## 2. Closing table

Written after the fixes. Every fix carries a host test; where it adds a guarantee, a one-site mutant was applied,
counted, seen red and restored. "Left" gives the reason and the estimated days of work.

One severity changed on fixing. **A1** is a should, not a blocker: the nucleus already leaves out every token the
plain draw's f32 sum absorbs (`an_absorbed_token_is_outside_p_as_outside_the_plain_draw`), so the two paths differ by
the running sum's rounding, about 2^-24 of the kept mass a token, never by a whole token. The claim is scoped to that.

| id | status |
|---|---|
| A1 | fixed in 5a41a9e3 (module doc, test) and eb43bd5b (README) |
| A2 | fixed in 5a41a9e3; mutant: no rollback on error, red |
| A3 | fixed in ab4f5a50; mutant: the floor not raised by `append`, red |
| A4 | fixed in ab4f5a50; mutants: the context check removed in the head, then in DFlash2, each red |
| A5 | fixed in 5a41a9e3; mutant: the check removed from `generate_sampled`, red |
| A6 | fixed in ab4f5a50 (`check_target`, `llvq serve` and `inkrun`) and 1eba34df (`inkspec`'s two loads) |
| A7 | fixed in ab4f5a50; mutant: the group check removed, red |
| A8 | left: latent, the engine starts a chain before every draft; a test needs an `InkFns` fixture (0.25 day) |
| A9 | left: a load refusal or a clamp on the CUDA path, checked only on the card (0.25 day) |
| A10 | fixed in 493f9956 (documented one-device); keying by ordinal left until a second device is served |
| A11 | fixed in 493f9956 |
| B1 | fixed in eb43bd5b; mutant: `spec_options_without_loop` always passing, red. The call in `load_local` has no host test (it needs a model) |
| B2 | fixed in eb43bd5b; mutants: the build check and the `--speculative off` check made to pass, each red |
| B3 | fixed in 1eba34df; mutant: `only` accepting every key, red |
| B4 | documents fixed in e8041126; the default itself is the operator's, and the job `inkling-sampling` decides it |
| B5 | fixed in 493f9956 (the doc); the rename touches `levers_recorded.rs`, left (0.25 day, operator) |
| B6, B7, B8 | fixed in eb43bd5b |
| B9 | fixed in 1eba34df |
| B10 | left: the word is in every prefix key on disk |
| B11 | fixed in e8041126 (`HISTORIQUE.md`) |
| B12 | left: a server that loads both families is legitimate |
| B13 | fixed in 3eb549bb (refactor 2): one options value read by `llvq serve`, `inkspec` and `inkrun`, every default in `options::defaults`, the bench's departures named (`BENCH_DEPARTS`); mutants: a default in one binary only (serve's clap, inkrun, the measurement door, the bench in the library, the README), each red |
| C1 | fixed in c78e38be (pins of the seeded sampled outputs and the fixed-k decisions) and 65b4a024 (refactor 2): one skeleton `decode::engine::drive` for every policy, greedy and sampled; the sampled rule's decision before a draw takes a `PreDraw` only; 10 mutants red |
| C2 | fixed in 3eb549bb (refactor 2): `InkOptions`, built once by `InkOptions::of`, carried by `engine::DeviceLoader`; no `OnceLock` of the serve options left |
| C3, C4, C5, C6 | left: no defect; C4 half a day, the others under a quarter day each |
| D1 | left: the erratum is on `8ebfcc86`, not here; apply section 0's correction with that merge (operator) |
| D2 | fixed in 4266079a (merge of `9efb6b8f`, `jobs.csv` resolved by job id) |
| D3 | left: the operator decides the int8 default against `inkling-serve-q8`, then one merge (half a day) |
| D4 | left: `CLAUDE.md` is the operator's file; the sentence to replace is at lines 71-72 |
| D5 | fixed in e8041126 |
| D6, D7 | left with D3: `8ebfcc86` rewrites both places |
| D8, D9 | left: scripts of finished, stamped jobs; fixed in `lib-card.sh` with D10 before any rerun |
| D10, D11 | fixed in db525c4d (refactor 2): the server's start, wait and stop, the memory poller, the served-form guard derived from the stated flags, the identity gate, the cross-check and the embedded-file helpers in `lib-card.sh`, shipped by `card_job_lib`; 18 mutants red; `TEMPLATE-inkling-serve.sh`. The scripts of finished, stamped jobs are not edited |
| D12 | left: the script of the job running now |
| D13, D14 | fixed in e8041126 |
| D15 | left: the running job's guard reads the line |
| E1-E5 | for the operator, nothing removed |
| F1, F2, F4 | fixed in 5a41a9e3; F1's mutant: the stop not checked inside an accepted run, red |
| F3 | left: 40,000 toy generations a rule; whether E1 and E2 stay decides two of them (0.25 day) |
| F5 | left (0.25 day) |
| F6 | left: CUDA code is tested by the card gates; a host twin of `CudaTarget` is days |
| F7 | left (0.25 day) |

Fixed: 26 of 57, among them two of the three blockers (A1, D2; D1's file is on another branch) and 14 of the 25
should. The
gates' counts are in [inkling-consolidation](../mesures/inkling-consolidation-2026-12-13.txt).
