# Prereg LEWM-C: does scalar quantization error compound faster than lattice error in a JEPA rollout? (2026-12-15)

Status: **draft, not timestamped.** Nothing in §5 has been measured under this prereg.
Origin: LEWM-G (`proofs/preregistration-lewm-granularite-2026-12-15.md`, journal
`docs/mesures/lewm-granularite-2026-12-15.txt`) answered its own two questions with row A5 (not settled) and row B1
(void). Outside both tables it described one effect it had not predicted: at the same rate, the field's scalar GPTQ
leaves 1.8 times Tetra's excess latent error after one predicted step and 3.2 times after five, on each of three
rotation seeds, while on the weights the same pair is only 1.3 to 1.5 apart. LEWM-G predicted 1.4 [1.1, 2.5]. A
described effect that broke its own prediction is a hypothesis, not a result. This prereg tests it on fresh draws.
Operator go to prepare, 2026-12-15 evening ("Oui, prépare-le"). **No go to run yet**: the measurements of §5 wait
for an explicit go after the adversarial review.
Cost: **$0.** Mac only, `nice 10`, one heavy job at a time. Estimated 5 to 6 h of Mac (§10). No HF job, no card.

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-lewm-composition-2026-12-15-ECARTS.md`.

## 1. Question

In a JEPA world model rolled out on its own predictions, does the quantization error of a scalar code grow faster
over the horizon than that of a lattice code, **at equal one-step error**?

LEWM-G's numbers cannot answer that, for a reason stated before anyone else states it: the scalar arms also start
with more error at one step (excess 1.54 and 2.03 against 1.12 for Tetra). If the rollout amplifies any error
super-linearly, a larger start alone grows faster, and the "scalar compounds faster" reading is just "more error
compounds faster". The two readings make different predictions only when a scalar arm and a lattice arm start from
the same one-step error. LEWM-G has no such pair. This prereg adds one: a 3-bit scalar arm, whose one-step error is
expected below Tetra's, so that the scalar family brackets the lattice family.

The one hint in LEWM-G's data, read after the fact and so not evidence: the added error `A(h) = E_arm(h) − E_f32(h)`
grows from h = 1 to h = 5 by 1.90 (ball), 1.98 (Tetra), 3.24 (GPTQ g64) and 3.52 (GPTQ g192) (*computed* from the
LEWM-G journal). Between Tetra and GPTQ g64 the one-step excess moves by 38 % and the growth by 64 %; between the two
scalar arms the one-step excess moves by 32 % and the growth by 9 %. That looks like a family step, not a slope.
Four points cannot carry it.

**Scope.** One model (LeWM, PushT), one training seed, weights only, the action path exact, as in LEWM-G §1-2. The
second task (TwoRoom) and a second model are out of this prereg; they come after it, if row C2 holds.

## 2. The object

Unchanged from LEWM-G §2: LeWM at `quentinll/lewm-pusht@22b330c2`, 18,034,478 parameters f32, the two trunks
quantized (81.76 %), the action and conditioning path, both projector heads and the small parameters held exact,
tails f16. Same split (`ops/lewm/split.json`), same 8,192 calibration windows, same sequential capture.

## 3. The arms

| arm | quantizer | coded columns, b/weight | role |
|---|---|---|---|
| f32 | none | 32 | reference |
| 1x24 | `leech1c12` | 2.084 at d_in 192 | lattice |
| 3x8 | `tetra` | 2.084 at d_in 192 | lattice |
| 24x1 g64 | `gptq2g64` | 2.281 | scalar |
| 24x1 g192 | `gptq2g192` | 2.094 | scalar |
| **24x1 3-bit g64** | **`gptq3g64`**, new | **3.297** | **scalar, dose control** |

- `gptq3g64` is `gptq2g64` with 3-bit codes: the same `quantize_layer_field_scalar`, the same rotation and damping,
  held to the numpy transcription of `fasterquant` at 3 bits by `field_gptq_matches_the_python_transcription_of_fasterquant`
  (64 × 192 and 64 × 1024). Its rate, `3 + 19/64`, is checked by `rates_are_exact_per_arm`.
- It spends 1.2 b/weight more than Tetra. It is not a competitor and no rate claim reads it: it exists only to put
  a scalar point under Tetra's one-step error.
- **Fresh rotation seeds 3, 4 and 5** for every quantized arm. Seeds 0 to 2 belong to LEWM-G and are not pooled
  into any decision of this prereg; they are reported beside it.
- Measured code: the commit that adds `gptq3g64`, binary pinned by sha256 as in LEWM-G, copied into each run
  directory by `lewm_quant.py`.

## 4. Latent windows

- 2,000 windows drawn from the **latent** episodes of the split, as in LEWM-G, with **window seed 1** (LEWM-G used
  seed 0). Windows that LEWM-G also drew are counted and reported; they are not removed. The episodes are shared:
  the latent set holds 1,000 episodes and is the only set no calibration or planning touches.
- Context 1 frame (the planner's `history_len`), horizon **h = 1 to 10**, through upstream's `LeWM.rollout`. The
  decision reads h = 1 and h = 5, the planner's own horizon; h = 6 to 10 are description.
- Target: the f32 model's `projector(CLS)` of the true frame, as in LEWM-G.

## 5. Measurements

1. **Encodes.** 5 quantized arms × seeds 3, 4, 5: 15 encodes. Control 3 of LEWM-G (weight-side order) is read
   again, with `gptq3g64` expected first.
2. **Latent error.** For each run and h: `E_arm(h)`, `E_f32(h)`, the added error `A(h) = E_arm(h) − E_f32(h)`, and
   the growth `Γ = A(5) / A(1)`.
3. **Planning success, secondary.** 500 eval episodes per run, the paired protocol of LEWM-G (`eval_local.py`),
   episode seed 1 (LEWM-G used 0), planner seed 0. Runs: f32 and the 15 quantized runs, 8,000 episodes.

## 6. Controls

If one fails, its table is void.

1. **f32 planning baseline.** TO BE WRITTEN after the protocol diagnosis of §11, before the timestamp.
2. **Rates** as LEWM-G control 2, with `gptq3g64` at `3 + 19/64` on every matrix whose d_in is a multiple of 64.
3. **Encoder order**, median over matrices of the Hessian-weighted error, on each seed:
   `gptq3g64 < leech1c12 ≤ tetra < gptq2g192`.
4. **Pairing** as LEWM-G control 4.
5. **Overlap.** The dose control works only if it brackets: seed-mean `A(1)` of `gptq3g64` below that of `tetra`.
   If not, table C reads row C5 whatever else holds, and the failure is reported as "no matched pair".
6. **Split and capture** tests as LEWM-G controls 5 and 6.

## 7. The statistic

Fifteen points, one per (arm, seed): `x = ln A(1)`, `y = ln Γ`, `s = 1` for the three scalar arms and 0 for the two
lattice arms. Ordinary least squares `y = α + β x + γ s`.

- `γ` is the family effect at equal one-step error: `e^γ` is how many times faster the scalar's added error grows
  from h = 1 to h = 5 than a lattice error of the same size.
- `β` is the magnitude effect: how growth depends on the size of the one-step error, within the fit.
- **Interval:** two-stage bootstrap, 2,000 resamples, boot seed 0. Stage 1 resamples the three rotation seeds of each
  arm with replacement; stage 2 resamples the latent episodes (clustered, all windows of an episode together), the
  same episode draw for every run of the resample. The fit is redone on each resample. Percentile intervals.

A second, model-free reading, for the replication of LEWM-G's descriptive claim: `Q(h) = A_gptq2g192(h) / A_tetra(h)`,
the ratio `Q(5) / Q(1)` per seed.

## 8. Decision rule

**C. Does scalar error compound faster at equal one-step error?** Rows in order; the first that matches applies.

| # | result | decision |
|---|---|---|
| C1 | control 2, 3, 4 or 6 fails | void |
| C2 | control 5 holds, 95 % interval of `γ` entirely above 0, and `Q(5) / Q(1) > 1` on each of seeds 3, 4, 5 | **the scalar code's error compounds faster than a lattice error of the same one-step size** in this world model. Report `e^γ`, `β`, and the per-arm growth |
| C3 | control 5 holds, 90 % interval of `e^γ` inside [0.90, 1.10] (TOST) | **growth is a matter of one-step error size**: the family does not matter once matched. LEWM-G's descriptive gap was the magnitude effect |
| C4 | control 5 holds, 95 % interval of `γ` entirely below 0 | lattice error compounds faster at matched size: an anomaly, written as such |
| C5 | otherwise, or control 5 fails | not settled |

**D. Does it reach the task?** Read only if control 1 holds; else void. D(a, b) as LEWM-G §5.3, paired over the
500 episodes, seed-averaged success.

| # | result | decision |
|---|---|---|
| D1 | control 1 or 4 fails | void |
| D2 | 95 % interval of D(tetra, gptq2g64) entirely above 0 | **the lattice beats the best 2-bit scalar on the task at a lower rate** |
| D3 | 90 % interval of D(tetra, leech1c12) inside [−5, +5] | Tetra and the ball are equivalent on the task |
| D4 | otherwise | not settled for that comparison |

D2 and D3 are read independently. `gptq3g64` enters no row of D: it is described with its rate.

## 9. Signed predictions

| quantity | point | interval |
|---|---|---|
| seed-mean `A(1)` of gptq3g64 / that of tetra | 0.35 | [0.15, 0.80] |
| `Γ` tetra | 2.0 | [1.6, 2.6] |
| `Γ` gptq2g192 | 3.4 | [2.5, 5.0] |
| `Γ` gptq3g64 | 2.6 | [1.6, 3.5] |
| `e^γ` | 1.4 | [1.0, 2.0] |
| `Q(5) / Q(1)`, seed mean | 1.7 | [1.2, 2.5] |
| row of C | C2 | |
| row of D | D2 and D3 | |

**Rationale.** The 3-bit scalar should land near a quarter of the 2-bit scalar's weight distortion, so below
Tetra's. If its growth stays near the 2-bit scalars' (3.2 to 3.5) while it starts below Tetra, the family carries
the effect; if it falls to Tetra's 2.0, the magnitude does. My point estimate sits between, closer to the family
reading, from the one hint of §1. A scalar error is concentrated on the grid's axes after the rotation is undone,
while a lattice error is closer to isotropic in each 24-block; whether the predictor's Jacobian amplifies the first
more is the mechanism this run does not test.

**Known flaw.** Five arms, two families, and one covariate: the fit leans on the 3-bit arm alone to place the
scalar line under the lattice points. A single dose-control arm is one point on the scalar curve; if its growth is
off for a reason of its own (3 bits behaves differently from 2 bits beyond magnitude), `γ` moves with it. The
model-free `Q(5) / Q(1)` reading does not suffer from this and is required for C2.

## 10. Cost

*Estimated* from LEWM-G's journal: encodes about 6 min each, 15 of them, 1.5 h; latent error at h = 10 about
3 min per run, 16 runs, 0.8 h; planning about 12 min per 500 episodes, 16 runs, 3.2 h. Total about 5.5 h of Mac,
$0. Hard cap 12 h; past it, the run stops and the cap is reported.

## 11. Protocol diagnosis behind control 1 (written before the timestamp)

TO BE WRITTEN: LEWM-G's f32 baseline (85.8 % on 500 paired episodes) against upstream `eval.py` replayed on the same
Mac (`ops/lewm/eval_upstream.py`, only the device changed).
