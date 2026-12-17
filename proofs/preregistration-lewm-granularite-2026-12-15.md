# Prereg LEWM-G: three cuts of a 24-dimensional block on a JEPA world model, at 2 bits (2026-12-15)

Status: **final, timestamped on 2026-12-15** (OpenTimestamps, `.ots` beside this file).
History before the timestamp: v1 (commit 87ed2062) was rewritten after an adversarial review the same day
and the model inventory (`ops/lewm/model-inventory.txt`, commit 30325415). Operator go on every stage, 2026-12-15
("TU peux envoyer sur toute les étapes"), with one restriction: everything local, no Hugging Face job ("et tout en
local pas de run HF"). Downloading the public checkpoint and dataset is not a job.
Cost: **$0.** Mac only, `nice 10`, one heavy job at a time. Hard cap: 24 h of Mac. No card, under any outcome.
Wave budget left: not applicable, no paid compute.
Measured code: commit `64965761` (`matquant`, `ops/lewm/eval_local.py`, `ops/lewm/lewm_quant.py`,
`ops/lewm/latent_error.py`, `ops/lewm/latent_report.py`). Binary `~/lewm-work/bin/matquant-64965761`, built with
`fast-linalg` from that commit, sha256 `956174da6d82c88a…`; `lewm_quant.py` copies it into each run directory and
checks the hash at the end. Every run passes `--binary ~/lewm-work/bin/matquant-64965761`; a manifest naming any
other sha voids that run.

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-lewm-granularite-2026-12-15-ECARTS.md`.

## 1. Question

At the same rate, does the way a 24-dimensional weight block is cut (24 scalars, Tetra's three octads, or the Leech
ball) change the error of a JEPA world model's latent predictions, and its planning success?

It has no answer today. Every Tetra measurement is on a language model. Quantization work on these models is
scalar: WM-Quant (arXiv 2611.21882) at W3A3 and W4A4, arXiv 2611.40265 at W2 by round-to-nearest with groups of 64
on C-JEPA. No vector or lattice code has been read on a world model.

The sharp form of the question: Tetra's cut costs 0.375 dB against the ball on Gaussian blocks (*measured*,
2026-11-11, claim C10), that is 9.0 % more weight distortion (*computed*, 10^0.0375). Does that 9 % reach the
world model's latent error, which compounds over the planning horizon, or is it absorbed?

**Scope, stated before anyone else states it.** One model (LeWM), one task (PushT, the easiest of the four in the
LeWM paper), one training seed, weights only, the action path exact. Upstream's evaluation draws its start states
from the training file; the model saw about 90 % of those episodes in training.

## 2. The object

- **Model.** LeWM (arXiv 2603.19312), code `lucas-maes/le-wm` at `8edfeb33`, model class in `stable-worldmodel`
  0.1.1. Checkpoint `quentinll/lewm-pusht` at revision `22b330c2`, `weights.pt` sha256 `48938400…`. 18,034,478
  parameters, stored f32. Dataset `pusht_expert_train` at revision `655cd446`, `.h5.zst` sha256 `7cfbd6d9…`.
- **Quantized: the two trunks, 81.76 % of the parameters** (*measured*, inventory).
  - Encoder trunk, ViT-Tiny, 72 linears, 29.43 %. Every `d_in` (192, 768) is a multiple of 24.
  - Predictor trunk, 24 linears, 52.33 %. Widths 192, 1024, 2048. `attn.to_out` (d_in 1024) and `mlp.net.4`
    (d_in 2048) end in a partial block: 16 and 8 tail columns.
- **Held exact, in their stored dtype, in every arm: 18.24 %.**
  - Action and conditioning path, 8.22 %: the 6 AdaLN modulations (192 → 1152) and the action encoder. WM-Quant
    measured that quantizing it costs 31.6 success points (one table, W3A3); this run does not re-measure it.
  - `projector` and `pred_proj`, 8.72 %, the two heads the planning cost reads.
  - Patch embedding, biases, norms, position embeddings, 1.30 %.
- **Tails.** The tail columns (`TailPolicy::KeepExact`) are rounded to f16 by `matquant` and charged 16 bits, in
  every arm. The lattice arms have tails on `to_out` and `mlp.net.4` only. The scalar arms need none where the group
  divides `d_in`; a partial last group is its own group and is charged exactly.
- **No recalibration** of BatchNorm or LayerNorm in any arm. The evaluation asserts eval mode (frozen running
  statistics, dropout off).

## 3. The arms

| arm | quantizer | coded columns, b/weight |
|---|---|---|
| f32 | none, the reference | 32 |
| 24x1 g192 | `gptq2g192`: GPTQ as in IST-DASLab `fasterquant`, column-wise feedback, 2-bit asymmetric min/max per group | 2 + 18/192 = 2.094 |
| 24x1 g64 | `gptq2g64`: the same, group 64 | 2 + 18/64 = 2.281 |
| 3x8 | `tetra`, the sealed recipe | 48/24 + 16/d_in of f16 row scale, plus two centroids per matrix: 2.084 at d_in 192 (*measured*, seed 0) |
| 1x24 | `leech1c12`, Leech ball, 47 index bits + 1 gain bit | same as 3x8, equal by test |

- The lattice arms run through `llvq_llm::extq`, the per-matrix chain held bit-equal to the Qwen3 block loop
  (`quantize_layer_parallel_capturing`). The scalar arms are the field's GPTQ, held to a numpy transcription of
  `fasterquant` by a test, because the repository's own scalar arm corrects errors only between groups: on a
  192-wide row it is plain rounding (test `scalar2g192_on_a_192_wide_row_has_no_error_feedback`). Every arm gets the
  same rotation, seeded per matrix (`seed ^ fnv1a64(name)`), and the same damping, 1e-2 of the mean of diag H.
- The g64 arm exists so that "Tetra beats the scalar" cannot be a g192 straw man. It spends 0.19 b/weight more on
  coded columns and is labelled at its own rate. The scalar quantizer is the AutoGPTQ min/max one with no clipping
  search, the standard GPTQ default; that is stated, not hidden.
- **Rates.** `matquant`'s sidecar counts codes, row scales, centroids, zero points and f16 tails as stored, under a
  `rate_convention` it names. Tetra, seed 0, the only arm encoded before this timestamp: 2.0848 b/weight on the
  trunks, 7.5403 b/param for the whole model with every held-out parameter at 32 bits (*measured*). The other arms'
  rates are deterministic functions of the shapes and are published with the run.
- **Three quantization draws** per quantized arm: rotation seeds 0, 1, 2. The calibration sample is fixed.

## 4. Calibration

- **Split by episode.** `ops/lewm/split.json`, a hash rule over the 18,685 episodes: calib 2,000, latent 1,000,
  eval 15,685, checked disjoint by a test.
- **Windows.** 8,192 windows of 4 frames from the calib episodes. The predictor reads 3 frames per window, so each
  predictor linear sees 24,576 input rows: 12 per input dimension at d_in 2048 (*computed*). v1's 512 windows gave
  0.75 and a rank-deficient Hessian.
- **Sequential capture.** Each linear's Hessian is captured with every earlier linear already quantized, in
  forward order: encoder layers 0 to 11, then predictor layers 0 to 5. The predictor's inputs are the quantized
  encoder's embeddings of the true frames (teacher forcing). Rollout inputs are not used: they would make each
  window's input depend on the arm's own errors in a way the capture cannot order.
- **`H = AᵀA/N`**, f64, the row count N printed per matrix.

## 5. Measurements

1. **Noise floor.** f32, planner seed 0, then planner seed 1, on the same N eval episodes. Its discordance sizes
   every success interval below.
2. **Latent excess error, co-primary.** On 2,000 windows from the latent episodes, never seen by calibration or
   evaluation:
   - the arm's encoder embeds 1 context frame, as the planner does (`history_len` 1);
   - the arm's predictor rolls out autoregressively for h = 1 to 5 steps on the recorded actions, through upstream's
     `LeWM.rollout`; h = 5 is exactly the planner's cost (`LeWM.criterion`, squared error summed over 192 dims);
   - target: the f32 model's embedding of the true frame, in the space the CEM cost reads (after `pred_proj` and
     `projector`); a 3-frame context is reported too, as description only;
   - `E_arm(h)` = mean squared error; excess `X_arm(h) = E_arm(h) / E_f32(h) − 1`, where `E_f32` is the f32 model's
     own rollout error on the same windows;
   - intervals by bootstrap over episodes (2,000 resamples), clustered by episode.
3. **Planning success, co-primary for the task.** N = 500 eval episodes per run, the same episodes, start states,
   goals and per-episode planner seeds in every run (common random numbers, `eval_local.py`). Runs: f32 (seed 0
   and seed 1 for the floor) and four quantized arms × three rotation seeds: 14 runs, 7,000 episodes.
   - Per arm, the success of an episode is its mean over the three rotation seeds. Arms are compared by the paired
     difference over episodes, 95 % t interval.

## 6. Controls

If one fails, no number gets published.

1. **f32 reproduces the paper.** f32 success, seed 0, in [86 %, 100 %] (paper: 96.0 ± 2.83, 50 episodes).
2. **Rates.** Each arm's sidecar rate matches its formula (`Rate` tests in `llvq-llm/tests/matquant.rs`); 3x8 and
   1x24 equal to 1e-4 on every matrix.
3. **The encoder ran, in the right order.** On every matrix the Hessian-weighted error
   `tr(ΔW H ΔWᵀ) / tr(W H Wᵀ)` orders 1x24 ≤ 3x8 < 24x1 g192, in median over matrices. Bit equality of
   `matquant` with the block loop for every arm (tests). No quantized matrix equals its source.
4. **Pairing.** Every run's dump holds the same 500 (start hash, goal hash, planner seed) triples in the same order.
   The two f32 runs with planner seed 0 (pilot and main) give bit-identical action hashes.
5. **Split.** The calib, latent and eval episode sets are disjoint (test on `split.json`).
6. **Capture.** On a two-block toy model, sequential capture equals a hand-built reference, and two mutants turn
   it red: a Hessian taken from unquantized earlier layers, and a Hessian taken from the wrong layer.

## 7. What gets published, and what does not get compared

Published: the rate table; `X_arm(h)` for every arm, seed and horizon; the ratio `X_3x8 / X_1x24` per horizon with
its interval; each run's success with its Wilson interval; the paired success differences; the noise floor; every
per-seed value, not only the means.

Not compared: WM-Quant's numbers (other bit widths, activations quantized); any other task or training seed; the
whole-model b/param as a memory claim (a 15 M model is a scientific bench, not a product; the number is printed for
rule 6).

## 8. Decision rule

Two questions, two tables. Rows are read in order; the first that matches applies.

**A. Does the cut reach the latents?** R = `X_3x8(h) / X_1x24(h)`, read at h = 5, the end of one plan, with h = 1
as a check. Prediction under "the weight gap transfers linearly": R = 1.09.

| # | result at h = 5 | decision |
|---|---|---|
| A1 | control 2, 3, 5 or 6 fails | void |
| A2 | 95 % interval of R entirely above 1.00, and R > 1 on each of the three seeds | **the cut's cost reaches the world model's latents.** Report R against the weight-side ratio: 1.09 on Gaussian blocks, and the median Hessian-weighted error ratio 3x8 / 1x24 measured on LeWM's own matrices (control 3) |
| A3 | 90 % interval of R inside [0.95, 1.05] (TOST) | **the cut's cost is absorbed** by the model, within ±5 % of excess error |
| A4 | 95 % interval of R entirely below 1.00 on each seed | Tetra better than the ball in the model: unexpected, write it as an anomaly |
| A5 | otherwise | not settled at this sample |

**B. Does it matter for the task?** D(a, b) = paired difference of seed-averaged success, in points.

| # | result | decision |
|---|---|---|
| B1 | control 1 or 4 fails | void |
| B2 | 3x8 and 1x24 both under 10 % success | 2 bits is too low for this model; stop. A 3-bit run needs a new prereg |
| B3 | 95 % interval of D(3x8, 24x1 g64) entirely above 0 | **the lattice beats the best scalar at a lower rate**, on the task |
| B4 | 90 % interval of D(3x8, 1x24) inside [−5, +5] (TOST) | Tetra and the ball are equivalent on the task, within 5 points |
| B5 | otherwise | not settled for that comparison |

B3 and B4 are read independently; both may hold. D(3x8, 1x24) is the primary task comparison. D(3x8, 24x1 g64) is
the one secondary comparison with a decision; the others are descriptive. The margin of 5 points is fixed by
relevance (one in twenty plans), never by N.

**Minimum detectable effect.** Written after the noise floor and before any quantized run, in the ECARTS file: the
discordance d of the floor gives the paired standard error √(d/N) per seed. At d = 0.10 and three seeds averaged,
the 90 % half-width is about 1.5 points (*computed*), so B4 is reachable. A binary task metric cannot see a cost of
a few percent of latent error: that is what question A is for.

## 9. Signed predictions

| quantity | point | interval |
|---|---|---|
| f32 success | 95 % | [88, 99] |
| noise-floor discordance | 6 % | [2, 15] |
| R at h = 1 | 1.10 | [1.02, 1.22] |
| R at h = 5 | 1.07 | [0.98, 1.18] |
| X_3x8 at h = 5 | 0.8 | [0.2, 3.0] |
| X_24x1 g192 / X_3x8 at h = 5 | 1.4 | [1.1, 2.5] |
| 3x8 success, seed mean | 80 % | [55, 93] |
| 1x24 success, seed mean | 81 % | [56, 94] |
| 24x1 g64 success, seed mean | 77 % | [45, 92] |
| D(3x8, 1x24) | −1 | [−4, +2] |
| D(3x8, 24x1 g64) | +3 | [−3, +10] |
| row of A | A2 | |
| row of B | B4, not B3 | |

**Rationale.** At h = 1 the latent error should track weight distortion, so R sits near the weight-side ratio:
1.09 on Gaussian blocks, 1.18 on the synthetic 96×192 pre-check of `matquant` (seen before this draft, so it is a
prior, not a result). The same pre-check puts the field's GPTQ at 1.2 to 1.4 times Tetra's error, not 15 times:
the scalar arms are close, and B3 is not expected. Over the horizon the
compounding is driven by the predictor's own error, the same function of the weights in both arms, so R drifts
toward 1. The task metric saturates and does not see a few percent.

**Known flaw.** No measurement exists on this model. If 2 bits destroys the 15 M model, every success collapses
(row B2), and question A still answers. If R at h = 1 is far from 1.09, the "linear transfer" reading is wrong
from the first step, and the horizon story with it.
