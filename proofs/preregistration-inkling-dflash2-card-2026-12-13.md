# Prereg: does DFlash2 in the engine decode Inkling 2 Mini faster than the head, on an L40S? (2026-12-13)

Status: timestamped on 2026-12-13 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one L40S job, about 25 minutes, 18 to 35 (*estimated*), $0.75 at 1.80 $/h; timeout 45 minutes (at most
$1.35). Job: `ops/jobs/inkling-dflash2.sh`. It reads DFlash2's weights from the bucket, where the operator uploads
them before the job (the command is in the job's header).
Measured code: `llvq-llm/src/inkling/dflash2.rs` (the drafter, candle tensors, no kernel of its own) and
`llvq-llm/src/bin/inkrun.rs` (`--drafter head,dflash2 --dflash2 <dir>`), at the commit the job's image is built from.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-dflash2-card-2026-12-13-ECARTS.md`.

## Why

The replay of 2026-12-13 (`docs/mesures/inkling-dflash2-replay-2026-12-13.txt`) read DFlash2's acceptance on the
sealed file's taps: 4.779 tokens a pass at K = 7 against the head's 3.616 on reasoning, 4.329 against 3.140 on code,
3.039 against 2.194 on chat (*measured*, Mac, greedy). That is a GO on acceptance. Acceptance is not speed: DFlash2
drafts on the candle path, op by op, while the head drafts on its fused path. This job measures the speed.

## What is compared

Head against DFlash2, both on the **served embedding**: every `inkrun` arm reads the sealed int4 g64 embedding table
(`--embed-tables`), as the server does, with the server's rows (`--moe-rows batch`) and its attention bias on the
device (`--attn-bias device`). Earlier `inkrun` jobs read the BF16 embedding of the text-only checkpoint; their greedy
text differed from the served model's on 4 of 6 held-out prompts (branch `debit/inkling-perf-2026-12-13`, commit
409ae44d, `docs/mesures/inkling-n10-server-vs-inkrun-2026-12-13.txt`). No figure of those jobs is a reference here.

One `inkrun` process loads both drafters and times, round by round in a shuffled order, the arms:

- `plain`, the greedy decode with no drafter;
- `s7` (fixed K under `--spec-moe shared`), `auto`, `auto-copy-gate+head`: the head at a fixed 7 drafts, under the auto rule TUNED (5,0.8,0,0,8,0), and in the
  server's draft sources (the copy gate, then the head);
- `df-s7`, `df-auto`, `df-auto-copy-gate+head`: the same three with DFlash2 in the head's place. The copy gate and the auto
  rule are unchanged; DFlash2 hands the rule the softmax of its 16 capped scores as a draft's probability.

Base configuration as `ops/jobs/inkling-perf.sh` runs it (`--moe four --glue fused --attn fused+scores --head int4
--kv-window bounded=1024 --spec-moe shared --draft-path fused`), plus the three served-form flags above. Drafters in
BF16.

Prompts: the six held-out prompts (`ops/inkling/spec-prompts-heldout-2026-12-12.json`, 200 new tokens), and the
TypeScript edit prompt (`edit-ts-lru` of `ops/inkling/spec-prompts-copy-edit-2026-12-12.json`, 600 new tokens).
Round 0 is the identity gate and is not timed in the figures; rounds 1 to 3 are timed.

## Quantities

- tok/s per kind and arm, median over the 3 timed rounds, with the round range (*measured*).
- **Primary: the ratio of a DFlash2 arm over its head twin, round by round** (`df-auto` over `auto`, `df-s7` over
  `s7`, `df-auto-copy-gate+head` over `auto-copy-gate+head`), median and range of the 3 rounds.
- Accepted tokens a pass per arm (`tokens_per_pass`), to set beside the replay's.
- The drafter's time a chain per arm (`draft_ms_per_chain`: the drafting seconds of the passes that drafted, over
  their count).
- Memory: the card's memory used, polled by `nvidia-smi` every 250 ms over each `inkrun` process. The process holds
  both drafters, so the DFlash2 peak is read as the peak minus the head's weight bytes (*computed*, the report's
  `drafter_weight_bytes`).

## Identity gate

Every drafted generation equals the plain one, token for token, on every prompt and round (`gate_identical`, no
mismatch). A mismatch on a DFlash2 arm is a bug of the port: no speed figure of that arm is read.

## Decision rule (written before any card job)

On the served form (`df-auto-copy-gate+head` over `auto-copy-gate+head`), held-out prompts:

- **KEEP** DFlash2 as a drafter to serve if reasoning and code are each at least x1.10, chat at least x0.97, the edit
  prompt at least x0.97, the identity gate holds, and the DFlash2 peak is under 14.9 GiB.
- **DROP** otherwise. If the auto arms (`df-auto` over `auto`) pass while the served form does not, the copy gate is the
  cause; that is reported, and the default stays the head.
- A KEEP does not change the served default. The operator decides it.
- A drafter time a chain above 10 ms on DFlash2 with a KEEP missed by less than 0.10 means a fused drafter could turn
  it; that is reported as the next lead, not built.

## Predictions (signed before the job)

From the replay's L and the formula of the replay prereg, tok/s = 72 x L / (2.35 + d / 13.9 ms), with the head's
d = 6.19 ms and DFlash2's on candle estimated at 8 ms (about 300 launches at about 15 us, plus 0.73 GB of layer weights
and the int4 head product per chain).

- `df-auto` over `auto`: reasoning x1.25 (x1.05 to x1.40), code x1.28 (x1.05 to x1.45), chat x1.25 (x1.00 to x1.45).
  The auto rule was fitted on the head's probabilities; DFlash2's are flatter, so the rule may draft shorter than it
  should, which costs a few points.
- `df-auto-copy-gate+head` over `auto-copy-gate+head`: the same within 0.05 on the held-out prompts; on the edit prompt x1.05
  (x0.95 to x1.20), where the copy source drafts most passes.
- `df-s7` over `s7`: reasoning x1.25, code x1.30, chat x1.30.
- Accepted tokens a pass on `df-s7`: within 10 % of the replay's 4.78, 4.33, 3.04.
- DFlash2's drafting time: 8 ms a chain (5 to 14 ms); the head's 5 to 7 ms on its fused path.
- DFlash2 peak: the head-only peak plus 0.40 GB (0.99 GB of weights, minus the head's 0.64 GB, plus a 52 MB ring),
  under 14.9 GiB.
- Identity gate holds on every arm.
- Probability of KEEP: 0.55.

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
