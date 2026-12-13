# Prereg: how many tokens a verify pass does Inkling 2 Mini accept under speculative sampling, head and DFlash2, on our sealed file? (2026-12-13)

Status: timestamped on 2026-12-13 before the first run on real taps (OpenTimestamps, `.ots` beside this file).
Cost: 0 $, on the M3 Max (64 GB). No model load of the target: the replay reads taps the served model wrote on
2026-12-11. About 30 to 60 minutes of CPU (*estimated*: the head and DFlash2 rows at 7 depths of about 6,400 anchors,
each through the 200,058-row output table, about 90 TFLOP in f32), torch on the CPU, 4 threads, `nice -n 10`, one
process. Hard stops: more than 24 GB resident, or more than 4 hours.
Measured code: `ops/inkling/spec_sampling_replay.py` (written after this prereg, committed before the first run on real
taps; the journal names its commit). It imports `drafter_replay.py` and `dflash2_replay.py` unchanged.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-spec-sampling-replay-2026-12-13-ECARTS.md`.

## Why

The server decodes Inkling 2 Mini speculatively only for greedy requests. A sampled request falls back to one plain
step a token (x1.00). The model's own generation config samples at temperature 1.0 (`generation_config.json`:
`do_sample` true, `temperature` 1.0, no top-p; the DFlash2 card states the official defaults as temperature 1.0,
top-p 1.0, top-k off). Lossless speculative sampling is known (Leviathan et al.): accept draft x with probability
min(1, p(x)/q(x)), and on the first rejection draw from the normalised max(0, p - q). Building it costs 4 to 6 days.
This replay gives the number that decides: tokens a verify pass under sampling, for the head and for DFlash2.

## Objects

- Taps, tokens and output table: `~/llvq-inkling-mini/mtp-ed40e7da/work/gen.json` (4ffd742d...), `taps.f32`
  (95622baf...), `unembed.f32` (a02ce003..., the served int4 g64 output table decoded to f32, 200,058 rows). 18 greedy
  generations of the served LLVQ_S file on Metal, the set of `inkling-dflash2-replay-2026-12-13`: reasoning GSM8K test
  0 to 6, code MT-Bench 121 to 125, chat MT-Bench 081 to 086.
- Head: `mtp.safetensors` at ed40e7da through `drafter_replay.Drafter`. DFlash2: `incoai/Inkling-2-Mini-DFlash2` at
  4f9088ea through `dflash2_replay.DFlash2`, the mask row `mask_emb_200056.f32` of that replay.

## What is on disk, and so which estimator

The taps hold the final normed state of every position (the fourth of five slots). The served logits are that state times the
output table, softcapped at 30 (`Inkling::head_rows`: `30 tanh(z / 30)`), and `unembed.f32` is that table. So the
target's full next-token distribution p is computable at every position of the greedy path, from disk, with no model
load. Option (a) of the request is therefore taken: a teacher-forced overlap along the greedy path. Options (b) and
(c) are not needed. C0 below checks that p is the served one.

## Distributions at temperature T

- Target: p_T = softmax(30 tanh(z / 30) / T) over the 200,058 rows. No top-p (the card asks for none).
- Head, proper q: at depth s, q_T = softmax(30 tanh(z_s / 30) / T) over the full vocabulary, z_s the head's logits at
  depth s (`(hb_s + delta_s) @ table`). This is the served drafter's own softcapped head. Its recurrent state is fed the
  previous token; teacher-forced, that token is the greedy text's.
- DFlash2, proper q (selector q): rows 1..7 give raw logits on the table; the top 16 are kept; the score of candidate c
  at slot s is its raw logit plus the bilinear term of the predecessor, softcapped at 30 after the correction (the
  config's `after_correction`). q_T(c) = softmax(score / T) over those 16 candidates, zero elsewhere. This is a proper q
  for rejection sampling if and only if the draft token is drawn from it with the predecessor set to the token drawn
  before it. The greedy walk's own choice is not a q: it is a point mass.
- Point-mass arms (secondary, both drafters): the draft is the greedy argmax and q is a point mass on it. Rejection
  sampling stays lossless: accept with probability p_T(x), on rejection draw from p_T with x removed and renormalised.
  Their overlap is p_T(x).
- DFlash2 rows-only arm (secondary): q_T = softmax(30 tanh(z / 30) / T) of the raw rows over the full vocabulary, the
  selector unused.

## Quantity

For an anchor P (a generated position) and depth s = 1..7 with P + s inside the generation, the acceptance
probability beta_s(P, T) = sum_x min(p_T(x), q_T(x)), with p_T read at row P + s - 1 and q_T conditioned on the
greedy tokens up to P + s - 1. At T = 0 the limits are used: beta_s = 1 if the drafter's argmax equals the recorded
token seq[P + s], else 0 (p at T = 0 is the recorded token, so the served verifier, not my f32 product, decides).

- **Primary, L(u, T)**: tokens a pass at K = 7 under the chain model. The walk of the greedy replay is replaced by its
  expectation: from anchor P, the pass accepts a drafts with probability prod_{j<=a} beta_j (1 - beta_{a+1}) (a = K or
  the end of the generation: prod_{j<=a} beta_j), emits a + 1, and restarts at P + a + 1. A forward recursion over
  positions gives the expected passes and tokens per generation; L(u, T) = sum tokens / sum passes, pooled per usage.
  At T = 0 this is exactly `drafter_replay.walk`. Interval: percentile bootstrap over generations, 2,000 resamples,
  seed 0. Paired bootstrap intervals for L(u, T) / L(u, 0) and for DFlash2 over head.
- Per depth: first-token acceptance mean beta_1, and acceptance at depth s = sum_P prod_{j<=s} beta_j / sum_P
  prod_{j<s} beta_j over anchors with P + s inside the generation.
- Secondary: L at K = 1..7; the anchor average 1 + sum_s prod_{j<=s} beta_j; the point-mass and rows-only arms.
- T in {0, 0.6, 0.8, 1.0}. Top-p 0.95 is not run: the publisher's card recommends no top-p.

### The estimator's known bias

- Depth 1 is exact for the contexts it reads, but those contexts are the greedy text, not sampled text.
- Depths 2 to 7 condition on the greedy tokens. A real sampled chain conditions on tokens drawn from min(p, q), and
  its text drifts off the greedy path, where both drafters were never scored. Greedy text is the target's most likely
  continuation and is likely easier to draft than a T = 1.0 sample, so the bias is expected upward (optimistic). Its
  size is not measured here.
- The verifier p is my f32 product of the served final state and table, not the served logits bit for bit; C0 bounds
  the difference through the argmax.

## Controls (read before the numbers)

- **C0, p is the served distribution.** argmax p (T = 0) equals the recorded token at >= 99 % of generated positions;
  the mismatches are listed with their top-2 logit gap. Below 99 %, no verdict.
- **C1, T = 0 reduces to the greedy replay.** L(u, 0) at K = 7 equals the journal `inkling-dflash2-replay-2026-12-13`
  for both drafters: head 3.616 / 3.140 / 2.194, DFlash2 4.779 / 4.329 / 3.039 (reasoning / code / chat), within 0.005.
- **C2, q = p gives overlap 1.** On real target rows at T = 0.6, 0.8, 1.0, sum min(p, p) = 1 within 1e-5, and the
  recursion with every beta = 1 gives the perfect-drafter walk.
- **C3, shuffled taps fall.** On one generation per usage at T = 1.0, both drafters fed the context taps in a random
  order of positions (seed 0) give a mean beta_1 at most half of the correct wiring's.
- If C0, C1, C2 or C3 fails, no verdict is given.

## Decision rule (written before any run on real taps)

- **BUILD** if L(reasoning, T = 1.0) >= 2.0 at K = 7 for the better of the two proper-q arms (head, DFlash2 selector
  q), on the point estimate. 2.0 is the level where an 8-row pass costing about 2.35 plain steps starts to pay clearly.
- **NOT NOW** otherwise.
- A BUILD whose bootstrap interval reaches below 2.0 is a fragile BUILD: the first stage of the build reads acceptance
  on sampled continuations of the full model before any kernel work.
- The point-mass and rows-only arms do not enter the rule; they say which q the build should use.

## Estimated speed (*estimated*, not measured)

The DFlash2 journal's formula, unchanged: tok/s = 72 x L / (R(K + 1 rows) + d / 13.9 ms), R = 1.43 / 1.74 / 2.05 /
2.35 plain steps for 2 / 4 / 6 / 8 rows on the L40S base, odd rows interpolated; head d = 2.5 + 0.615 (K - 1) ms,
DFlash2 d = 3.8 ms (and 6.19 ms pessimistic). Its known error on the head's greedy figures: 5 to 24 % under the
measured ones. Sampling and rejection on the device are assumed free.

## Prediction (signed before the run)

For scale: DFlash's paper reports its accepted length falling to about 0.84 of greedy from T = 0 to T = 1 on another
model; a GGUF publisher reports x1.17 greedy against x1.11 at T = 1 with the head on a B200. The DFlash2 publisher's
T = 1.0 figures on the NVFP4 target (GSM8K 4.96 DFlash2, 3.52 head) are above our greedy ones, so sampling may cost
little.

- Ratio L(u, 1.0) / L(u, 0), both drafters: about 0.85 on reasoning (range 0.70 to 0.97), about 0.82 on code (0.65 to
  0.95), about 0.80 on chat (0.60 to 0.95).
- L(reasoning, 1.0): head about 3.1, DFlash2 about 4.0. L(code, 1.0): head 2.6, DFlash2 3.5. L(chat, 1.0): head 1.8,
  DFlash2 2.4.
- T = 0.6 sits within 5 % of T = 0 on reasoning for both drafters.
- DFlash2 over head at T = 1.0 stays above 1.20 on reasoning and code. The top-16 truncation of the selector q costs
  DFlash2 less than 0.05 of beta_1 at T = 1.0 against its rows-only arm.
- The point-mass arms land within 10 % of the proper-q arms on reasoning at T = 1.0, and lower on chat.
- Probability of BUILD: 0.90.
