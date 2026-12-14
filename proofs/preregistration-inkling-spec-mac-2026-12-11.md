# Prereg: greedy decoding of Inkling 2 Mini with its block drafter, in the engine, on the Mac (2026-12-11)

Status: timestamped on 2026-12-11 before any timed run of this lot (OpenTimestamps, `.ots` beside this file).
Cost: 0 $, local Mac only, no HF job. Deviations go in `preregistration-inkling-spec-mac-2026-12-11-ECARTS.md`.

## Question

Does greedy decoding with the checkpoint's block drafter, run in the engine (not the Python replay), emit the same
tokens as plain greedy decoding, and at what end-to-end decode speed against plain decoding, on reasoning, code and
chat prompts, for K = 3, 5, 7 drafts a pass?

## Setup

Target: the served LLVQ_S file, `~/.llvq/models/sha256-1e9314db.../inkling.json`, loaded by
`llvq_runtime::inkling::load_for_measurement`. Drafter: `mtp.safetensors` of thinkingmachines/Inkling-2-Mini at
revision ed40e7da (sha256 7c3b6513...a1d2), in `~/llvq-inkling-mini/mtp-ed40e7da/`, its shape from the checkpoint's
`mtp_config` (`~/llvq-inkling-mini/native/config.json`), weights in f32 on the device.
Code: `llvq-llm/src/inkling/draft.rs` (the drafter in candle, step for step the replay
`ops/inkling/drafter_replay.py`), `llvq-llm/src/inkling/spec.rs` (the two loops), `Inkling::set_taps` (copies of
the four states the drafter reads), `layers::set_keep_rows` and `InklingCache::cut_last` (the cache cut back to the
rows a verify pass keeps). Binary `inkspec` (crate `llvq-runtime`, measurement only).
Several-row path of the verify calls: the lean path of `preregistration-inkling-verif-lignes-2026-12-11.md`, level 1
(bf16 products in place, experts of all rows in one launch, score bias on the device), or level 2 (also the grouped
scores in pieces under 16 rows) if level 2 passes `inkverify ident` first. The journal names the level.

Plain loop: the prompt in the model's pieces, then one token a call, each the first maximum of the logits read to
the host. Drafted loop: the same prompt read; then per pass, the drafter's K drafts from the anchor (the last token
picked), one call on `[anchor, d1..dK]` with every row's logits, the drafts kept while each equals the target's pick
on the row before, then the target's pick after them; the cache cut back to the rows kept, their taps committed to
the drafter. Prompts: `ops/data/spec-prompts-v1.jsonl`, kinds `math` (GSM8K test), `code`, `chat`, by file order,
rendered with the checkpoint's template (one user message, the template's default effort).

Steps, each through `~/.llvq-guard/heavy.sh` after `uptime` and `memory_pressure -Q`:
1. S1, identity: `inkspec ident --kinds math,code,chat --per-kind 3 --max-new 200 --k 3,5,7`: 9 prompts, for each the
   plain list then the drafted list at each K, compared token by token.
2. S2, speed: `inkspec bench --kinds math,code,chat --per-kind 2 --skip 3 --max-new 200 --k 3,5,7 --rounds 5`: 6
   other prompts; per round and prompt the four arms (plain, k3, k5, k7) each from an empty cache, arm order
   rotated a round, one warm-up round dropped. Speed = generated tokens over the seconds from the first token to the
   last, summed over a kind's prompts; ratio = arm over plain of the same round; median of 5 [min, max]. Every run's
   tokens are compared with the plain run of its round.
3. Memory: the drafter's weight bytes and its context cache (*computed* from the tensors), and the process's
   footprint at the end of S1 (`footprint` or `vmmap --summary`, *measured*), against a plain-only load.

Before this prereg, short development runs of `inkspec ident` (one prompt, a few dozen tokens) may run to find
wiring faults; none is timed or reported as a result, and each is listed in the journal.

## Decision rule

S1 holds if all 27 drafted lists equal their plain list (at least 3 prompts x 200 tokens, as the operator asked).
If one differs, the journal gives the first differing position, both tokens, and the margin of the plain pick there
when it can be read, and no speed is reported as a gain of a lossless path.
S2 is read only if S1 holds: the drafted loop is worth serving on this Mac for a kind if its best K reads a median
ratio of at least 1.10 with its minimum above 1.0.

## Signed prediction (this agent, 2026-12-11, before any run)

Inputs: tokens a pass from the replay (reasoning 2.81 at K = 3, 3.62 at K = 7; chat 2.07 and 2.19; code 2.61 and
3.14), a several-row pass of 4 rows at 2.76 decode steps and 8 rows at 3.16 (level 1, `inkling-verif-lignes`), the
drafter at 0.2 to 0.34 of a step in torch.
- S1: the lists are equal on most prompts, but I give 0.4 to at least one difference among the 27: the verified rows
  run through the prompt path, whose logits differ in their low bits from the one-row step's, so a near tie can flip.
- S2, level 1: math best ratio 0.85 to 1.15 (point 0.95), code 0.75 to 1.05 (point 0.85), chat 0.6 to 0.9 (point
  0.7). Best K: 3 or 5 on math and code, 3 on chat.
- Drafter in the engine: 0.15 to 0.5 of a decode step at K = 3.
- Added memory: 1.27 GB of drafter weights in f32, under 0.1 GB of drafter cache at 1,000 positions.
