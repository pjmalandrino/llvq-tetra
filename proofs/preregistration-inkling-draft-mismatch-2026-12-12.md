# Prereg: are the drafter's rejected first drafts the native model's token? Step 0 of the draft-head pilot (2026-12-12)

Status: timestamped on 2026-12-12 before the first run (OpenTimestamps, `.ots` beside this file).
Cost: 0 $, on the M3 Max (64 GB). About 10 minutes of the GPU (*estimated*: the drafter's replay took 42 s on
2026-12-11, and the native harness 4.5 min for 16,384 positions; here 11,502 padded positions, plus one control
sequence of 258). Hard stops: more than 40 GB of MPS memory (the script exits), or more than 90 minutes.
Measured code: `ops/inkling/draft_mismatch.py` and `ops/inkling/drafter_replay.py` (blob f7f3100f, copied unchanged
from `recherche/inkling-brouillon-2026-12-11`), with `ops/inkling/executor.py` as `evalkl.py` uses it, at the commit
that adds this file.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-draft-mismatch-2026-12-12-ECARTS.md`.

## Why

Step 0 of `docs/plan-inkling-draft-head-pilot.md`. The drafter (`mtp.safetensors`, ed40e7da) was trained against the
native model; it drafts for our served LLVQ_S file. If its rejected drafts are often the native model's token, a head
retrained on our model's outputs can recover them. If they match neither model, the misses are the drafter's own.

## Files read (sha256 checked before the run against `files.sha256` of 2026-12-11)

- `~/llvq-inkling-mini/mtp-ed40e7da/work/gen.json` (4ffd742d...): 18 greedy generations of the served LLVQ_S file
  (`inkverify gen`, Metal, at most 400 new tokens): chat 6 (MT-Bench 081 to 086), code 5 (121 to 125), reasoning 7
  (GSM8K test 0 to 6). No edit prompt is in the files.
- `taps.f32` (95622baf...), `unembed.f32` (a02ce003...), `../mtp.safetensors` (7c3b6513...), the drafter's config
  `~/llvq-inkling-mini/native/config.json` (its `mtp_config` equals `ops/inkling/mtp-config-2026-12-11.json`).
- `docs/mesures/inkling-verify-mac-2026-12-11-brut/accept.json` on `recherche/inkling-brouillon-2026-12-11`: the
  per-generation `first_draft_hits`, which the recomputed first drafts must reproduce exactly.
- `~/llvq-inkling-mini/native/model-00001-of-00001.safetensors` and `textonly/`: the native model, experts
  dequantized to float32 by the library's own path (`nvfp4.native_experts`), on MPS.
- `ops/inkling/spec-prompts-heldout-2026-12-12.json`: the six held-out ids (mtbench-084, 085, 123, 125, gsm8k-test
  0004, 0005).

## Quantity

At every anchor p of a generation (p0 = prompt length, p0 <= p < length - 1), d = the drafter's first draft from the
served model's taps (the replay of 2026-12-11, K = 1, unchanged), s = seq[p + 1] the served model's greedy token,
n = the argmax of the native model's logits at p, teacher-forced over prompt + generation. A draft is rejected when
d != s. **f = (rejected drafts with d == n) / (rejected drafts)**, pooled over generations. Interval: percentile
bootstrap over generations, 2,000 resamples, seed 0.

Reported: f overall; per usage (chat, code, reasoning); held-out six against the other twelve, overall and per usage.
The bound of the plan, per usage: f x (1 - depth-1 acceptance), with the plan's L4 values (reasoning 0.857, code
0.765, chat 0.637), and beside it the same with the Mac replay's own first-draft acceptance on these files.
Secondary, no gate: f restricted to rejected anchors where n != s; the share of anchors where n == s.

Controls, both must pass before the numbers are read: (1) first-draft hits equal `accept.json` for all 18
generations (the script refuses otherwise); (2) one generation (gsm8k-test-0001) run alone, unpadded, against its
padded row: argmax equal at every position, otherwise the difference is reported as a deviation and the count of
differing argmaxes at anchors bounds its effect on f.

## Decision rule (thresholds of the plan, not moved)

The gated number is overall f.
- f < 0.15: stop the pilot.
- f >= 0.25: continue to step 1.
- Otherwise (0.15 <= f < 0.25): the operator decides.
Reasoning's f is read against the same thresholds on a second line. If reasoning and overall fall in different
bands, the operator decides. The point estimate decides the band; the interval is reported beside it.

## Prediction (signed before the run)

f overall about 0.10 (range 0.04 to 0.20): most rejections sit where the drafter is unsure, and the served file
agrees with the native model on 88.7 % of WikiText positions, so at most a minority of rejected anchors has n != s.
Probability that f >= 0.25: 0.15. Probability that f < 0.15: 0.60. The native model agrees with the served token on
85 to 92 % of anchors here, higher than on WikiText because the text is the model's own.
