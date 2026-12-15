# Prereg LEWM-G: three cuts of a 24-dimensional block on a JEPA world model, at 2 bits (2026-12-15)

Status: **draft, not timestamped.** Written on 2026-12-15 at the operator's request ("oui retravaille"). Operator go
on every stage, 2026-12-15 ("TU peux envoyer sur toute les étapes"), with one restriction: everything local, no
Hugging Face job ("et tout en local pas de run HF"). Downloading the public checkpoint and dataset is not a job.
Cost: **$0.** Mac only. The run is *estimated* in §8 at 2 to 5 h of Mac. Hard cap: 24 h of Mac at `nice 10`, one heavy
job at a time, `LLVQ_THREADS` = ncpu − 4. No card, under any outcome.
Measured code: none yet. The commit that carries stage 0 (§3) is named here before the timestamp.

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-lewm-granularite-2026-12-15-ECARTS.md`.

## 1. Question

At the same rate, does planning success on a JEPA world model depend on how a 24-dimensional weight block is cut:
24 scalars (24x1), Tetra's three octads (3x8), or the Leech ball (1x24)?

It has no answer today. Every Tetra measurement is on a language model. The only quantization work on these models
is scalar, at 3 and 4 bits (WM-Quant, arXiv 2611.21882), or at 2 bits by scalar round-to-nearest with groups of 64
(arXiv 2611.40265, C-JEPA). No vector or lattice code has been read on a world model.

It decides whether the cost of the 3x8 cut, 0.375 dB against the ball on Gaussian blocks (*measured*, journal of
2026-11-11, claim C10), shows up as task failures outside language models. It also gives a granularity result a
second family of models.

## 2. The object

- **Model.** LeWM on PushT (arXiv 2603.19312), checkpoint `quentinll/lewm-pusht` on the Hugging Face Hub, at a
  revision pinned by sha before the timestamp. Code `lucas-maes/le-wm`, MIT license, at a pinned commit.
  - About 15 M parameters.
  - Encoder: ViT-Tiny, width 192, 12 layers.
  - Predictor: 6 layers, conditioned on actions through AdaLN.
- **Width.** 192 = 8 blocks of 24. The MLP width, 768, is 32 blocks. A matrix whose input width is not a multiple of
  24 keeps its tail in f16, identically in every arm.
- **What is quantized.** Every `nn.Linear` of the encoder and of the predictor.
- **What stays f16 in every arm.**
  - The patch embedding.
  - The projector and its BatchNorm.
  - Every linear that reads the action: the AdaLN modulation and the action encoder.
  - Their share of the parameters is counted and printed before the run.
  - The control path is held out on purpose: WM-Quant already measured that quantizing it costs 31.6 points of
    success (one table, W3A3). This run does not re-measure their finding.

## 3. Stage 0, the code (no measurement)

1. **`llvq-llm --bin matquant`.**
   - Reads one safetensors file holding, per matrix, the weight W and the Hessian H = AᵀA/N.
   - Runs `llvq_quant::gptq::quantize_layer` with the arm's quantizer.
   - Writes the reconstructed W and prints the rate in b/weight, matrix by matrix.
   - It holds no model logic.
2. **`ops/lewm_quant.py`.**
   - Captures the Hessians on the calibration set, in order, layer after layer: each layer's input is computed
     with the earlier layers already quantized, as `smoke` does.
   - Calls `matquant`, then writes a dense checkpoint that `eval.py` loads unchanged.
3. **Rotation.** One seeded random orthogonal matrix per input width, the same seed in every arm. The quantized
   weight is `quant(W·Q)·Qᵀ`, so the checkpoint stays dense and the evaluation code is untouched.
4. **Gates before any measurement.**
   - The tests of `matquant` pass, and each of three mutants is killed: a wrong arm, a transposed Hessian, a lost
     rotation.
   - `cargo clippy --all-targets` reports zero warnings.

## 4. Setup

```bash
# one arm; ARM in {f16, scalar2g192, tetra, leech1c12}
uv run ops/lewm_quant.py --ckpt quentinll/lewm-pusht@<sha> --arm $ARM \
  --calib pusht-train --calib-windows 512 --rot-seed 0 --out ~/lewm-$ARM/
uv run ops/lewm_eval.py --ckpt ~/lewm-$ARM/ --episodes 500 --episode-seed 0 \
  --dump ~/lewm-$ARM/episodes.jsonl
```

1. **Pilot, not a result.** The f16 arm on 20 episodes, twice. It gives the time per episode, which fixes the
   number of episodes N of §8. It also checks determinism (control 3).
2. **Four arms**, N episodes each, on the same start states and the same planner seeds, episode by episode.

| arm | quantizer | bits a block | rate on a 192-wide matrix |
|---|---|---|---|
| f16 | none | | 16 |
| 24x1 | `ScalarGroupwise`, 2 bits, group 192 | | 2.094 (2 + 18/192) |
| 3x8 | `TetraShapeGain`, codebook `tetra` | 48 | 2.083 (48/24 + 16/192 of row scale) |
| 1x24 | `LeechShapeGain`, codebook `leech1c12` | 48 | 2.083 |

The rates are *computed*. `matquant` prints the measured rate. The two 48-bit arms are equal by construction, and
the test `the_tetra_arm_spends_the_same_forty_eight_bits_as_the_ball` holds that. The scalar arm spends at most
0.073 b/weight more on the 768-wide matrices, which favours it.

**Calibration.** 512 windows from PushT's training split. Never an evaluation start state.

## 5. Controls

If one fails, no number gets published.

1. **f16 reproduces the paper.** f16 success lies in [86 %, 100 %] (paper: 96.0 ± 2.83 on 50 episodes).
2. **Rates.** The measured rate of each arm, over the quantized matrices, lies within 0.01 b/weight of the table.
   The two 48-bit arms are equal to the fourth decimal.
3. **Determinism.** The two f16 runs of the pilot give the same outcome on each of the 20 episodes. If they do not,
   the pairing still holds, but the planner's noise is printed and enters the intervals.
4. **Pairing.** Every arm's dump holds the same N start-state hashes, in the same order.
5. **The quantizer ran.** No quantized matrix is bit-identical to its f16 source. The relative reconstruction error
   of each arm, averaged over the matrices, is printed.

## 6. What gets published, and what does not get compared

Published:

- **Success rate of each arm**, with its 95 % Wilson interval.
- **Three paired differences**, each with a paired 95 % interval over episodes and a McNemar test:
  - 3x8 − 1x24;
  - 3x8 − 24x1;
  - 1x24 − 24x1.
- **Secondary, mechanism only:** the latent prediction error against the horizon, from 1 to 5 planning steps. It is
  the MSE between the predicted embedding and the f16 encoder's embedding of the true future frame, on 2,000
  held-out windows, per arm.

Not compared:

- No comparison with WM-Quant's numbers: their task setup, bit widths and activation quantization differ.
- No b/param for the whole model is claimed as a memory result. The model is 15 M parameters: this is a scientific
  bench, not a product. The whole-model b/param is still printed, rule 6.
- No comparison on another task or another seed of the training run.

## 7. Decision rule

Here D(a, b) is the paired 95 % interval of a − b in success points. The rows are read in order, and the first one
that matches applies.

| # | result | decision |
|---|---|---|
| 1 | control 1, 2, 4 or 5 fails | void; write the deviation, no number |
| 2 | 3x8 and 1x24 both under 10 % success | 2 bits is too low for this model. Stop. A 3-bit rerun needs a new prereg |
| 3 | D(3x8, 1x24) lies entirely below −5 | **the cut costs on a world model.** Before writing it as a finding, set it beside every LLM arm that measured Tetra against a ball at equal rate. Operator decision on what follows |
| 4 | D(3x8, 1x24) inside [−5, +5] and D(3x8, 24x1) entirely above +5 | **Tetra matches the ball and beats the scalar.** The granularity result holds outside LLMs. Candidate section for the paper |
| 5 | all three intervals inside [−5, +5] | the bench separates nothing at this N. Stop, as the operator's rule says |
| 6 | otherwise | not settled; operator decision |

Partition check on three plausible results:

- (3x8 70, 1x24 72, 24x1 30), with every interval about ±5: D(3x8, 1x24) ≈ [−7, +3] is not inside [−5, +5], so
  row 6 applies. It is not settled: at this N the interval is too wide to call a tie.
- (5, 8, 2): row 2.
- (60, 61, 58), with tight intervals: row 5.

## 8. Number of episodes and cost

- **Noise.** Success is binary. With a discordance of 30 % between two arms, the paired standard error is
  √(0.30/N). At N = 500 that gives ±4.8 points at 95 % (*computed*). This is why N = 50, the paper's figure,
  cannot separate anything here.
- **Time.** The PushT config (`config/eval/pusht.yaml`, `solver/cem.yaml`) gives a 50-step budget and 25 environment
  steps per plan (horizon 5, action block 5, whole sequence executed), so at most 2 plans per episode. Each plan is
  30 CEM iterations over 300 candidates. The paper gives under 1 s per plan on an unnamed GPU. That is 4,000 plans
  over the four arms, about 1 h of GPU, and 2 to 5 h on the Mac's MPS with the simulation (*estimated*).
- **Porting.** `eval.py` and the CEM config hard-code `cuda`, and `MUJOCO_GL=egl` does not exist on macOS. The Mac
  path needs both patched. If the simulator refuses on macOS, the run stops and the operator is told; it never moves
  to a card.
- **Pilot rule.** The pilot measures the real time per episode. If 4 × 500 episodes exceed the cap, N drops to 200
  and the interval widens to about ±7.6 points. Rows 3 to 5 then use ±8 instead of ±5. That change is written in
  the ECARTS file before the first arm runs.

## 9. Signed prediction

| quantity | point | interval |
|---|---|---|
| f16 success | 94 % | [86, 99] |
| 3x8 success | 70 % | [35, 90] |
| 1x24 success | 72 % | [35, 92] |
| 24x1 success | 35 % | [0, 70] |
| D(3x8, 1x24), point | −2 | [−6, +2] |
| row of §7 | 4 | 4 or 6 |

**Rationale.** 0.375 dB is small. On the LLMs, codebook changes under 0.4 dB have never kept their sign in the
model (CERVEAU Q4). Scalar 2 bits loses more than a lattice everywhere it has been measured.

**Known flaw.** No measurement exists on this model. A 15 M model at width 192 may tolerate 2 bits far better or far
worse than a 4B, which moves every success point at once. The prediction is on the gaps, not on the levels.
