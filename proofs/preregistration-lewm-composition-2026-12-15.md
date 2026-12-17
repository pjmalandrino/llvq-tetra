# Prereg LEWM-C: does scalar quantization error compound faster than lattice error in a JEPA rollout? (2026-12-15)

Status: **final, timestamped on 2026-12-15** (OpenTimestamps, `.ots` beside this file). Nothing in §5 has been
measured under it. History before the timestamp: a first draft (commit f587fdc9) was rewritten after an adversarial
review the same evening (four blocking defects: the Q reading does not control magnitude, the added error mixes
drift with the f32 model's own error, a tiny significant effect read C2, the seed bootstrap broke the pairing).
Origin: LEWM-G (`proofs/preregistration-lewm-granularite-2026-12-15.md`, journal
`docs/mesures/lewm-granularite-2026-12-15.txt`) answered its own two questions with row A5 (not settled) and row B1
(void). Outside both tables it described one effect it had not predicted: at the same rate, the field's scalar GPTQ
leaves 1.8 times Tetra's excess latent error after one predicted step and 3.2 times after five, on each of three
rotation seeds, while on the weights the same pair is only 1.3 to 1.5 apart. LEWM-G predicted 1.4 [1.1, 2.5]. A
described effect that broke its own prediction is a hypothesis, not a result. This prereg tests it on fresh draws.
Operator go, 2026-12-15 evening: "Oui, prépare-le", then the short night ("go" to: diagnosis, prereg, 15 encodes,
latent error; planning success left for another night). The operator asked to keep the Mac usable ("eh molo sur
la machine là"): every job runs `nice 10`, 4 CPU threads, one at a time, load checked before each.
Cost: **$0.** Mac only. Estimated 3.5 h (§10). No HF job, no card.

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-lewm-composition-2026-12-15-ECARTS.md`.

## 1. Question

In a JEPA world model rolled out on its own predictions, does the quantization error of a scalar code grow faster
over the horizon than that of a lattice code, **at equal one-step error**?

LEWM-G's numbers cannot answer that, for a reason stated before anyone else states it: the scalar arms also start
with more error at one step (excess X = 1.54 and 2.03 against 1.12 for Tetra). If the rollout amplifies any error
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
- Measured code: commit `cfbf919d` (`composition_report.py`, `latent_error.py` with `sqdev`); the Rust source of
  `matquant` is that of `f587fdc9`, unchanged since. Binary `~/lewm-work/bin/matquant-cfbf919d`, built with
  `fast-linalg`, sha256 `8d60081b45926491ca9561850562110e7e1644f4c32e5952aeb4186f943093a0`; every encode passes
  `--binary` on it, `lewm_quant.py` copies it into the run directory and checks the hash; a manifest naming any other
  sha voids that run. Encodes run with `--threads 4` and `LLVQ_THREADS=4`.

## 4. Latent windows

- 2,000 windows drawn from the **latent** episodes of the split, with **window seed 1** (LEWM-G used seed 0), as
  11-frame clips so that h = 10 exists: 986 of the 1,000 latent episodes hold one. 38 of these windows have the same
  (episode, start) as a LEWM-G window (*measured* before the timestamp, on the window list only, no model run); they
  are not removed. The episodes are shared: the latent set is the only one no calibration or planning touches.
- Context 1 frame (the planner's `history_len`), horizon **h = 1 to 10**, through upstream's `LeWM.rollout`. The
  decision reads h = 1 and h = 5, the planner's own horizon; h = 6 to 10 are description.
- Target: the f32 model's `projector(CLS)` of the true frame, as in LEWM-G.

## 5. Measurements

1. **Encodes.** 5 quantized arms × seeds 3, 4, 5: 15 encodes. Control 3 of LEWM-G (weight-side order) is read
   again, with `gptq3g64` expected first.
2. **Latent error.** One f32 file and 15 arm files, `latent_error.py --context 1 --horizon 10 --window-seed 1
   --windows 2000`. Per run and h, two metrics, both means over windows:
   - `A(h) = E_arm(h) − E_f32(h)`, the added error against the f32 model's embedding of the true frame: the
     planner's cost geometry;
   - `D(h)`, the mean of `‖pred_arm − pred_f32‖²`: the arm's drift from the f32 rollout itself, with no target.
     It is written per window by `latent_error.py` (`sqdev`) in the same pass.
   
   `A` alone could move for a reason other than drift: `A = ‖δ‖² + 2⟨δ, p_f32 − target⟩` with
   `δ = p_arm − p_f32`, and the cross term grows with the f32 model's own error, which goes from 1.6 to 13.8 over five
   steps in LEWM-G. `D = ‖δ‖²` has no cross term. The decision requires both.
   Growth per metric: `Γ = M(5) / M(1)`.
3. **No planning run** under this prereg (operator's short night). Table D of the first draft is removed; the task
   question waits for its own prereg, after §11.

## 6. Controls

If one fails, its table is void.

1. Removed with planning (§11 says why the baseline needs its own prereg).
2. **Rates** as LEWM-G control 2, with `gptq3g64` at `3 + 19/64` on every matrix whose d_in is a multiple of 64.
3. **Encoder order**, median over matrices of the Hessian-weighted error, on each seed:
   `gptq3g64 < leech1c12 ≤ tetra < gptq2g192`.
4. **Pairing and identity of the latent files.** Every file holds the same window list and the same f32 rollout
   error, window seed 1, context 1, horizon at least 5, and the state dict its label names; seeds are read from the
   state-dict path and paired by value (`composition_report.py` refuses otherwise).
5. **Overlap.** The dose control works only if it sits under the whole lattice family: seed-mean `M(1)` of
   `gptq3g64` below the smallest seed-mean `M(1)` of `tetra` and `leech1c12`, on `A` and on `D`. If not, table C
   reads C5 whatever else holds, reported as "no matched pair".
6. **Split and capture** tests as LEWM-G controls 5 and 6.

## 7. The statistic

Per metric `M` in {`A`, `D`}, fifteen points, one per (arm, seed): `x = ln M(1)`, `y = ln Γ`, `s = 1` for the three
scalar arms and 0 for the two lattice arms. Ordinary least squares `y = α + β x + γ s`.

- `γ` is the family effect at equal one-step error: `e^γ` is how many times faster the scalar's error grows from
  h = 1 to h = 5 than a lattice error of the same size.
- `β` is the magnitude effect. The lattice arms span a narrow `x` range (ln A(1) from 0.40 to 0.60 in LEWM-G), so
  `β` is identified by the scalar arms and imposed on the lattice. The slope fitted on the scalar arms alone is
  reported beside it.
- **Bootstrap**, 2,000 resamples, boot seed 0, two stages: one vector of three seed indices drawn with replacement
  and applied to every arm (seed k is the same rotation in every arm), then the latent episodes with replacement,
  all windows of an episode together, the same draw for every run. The fit is redone on each resample. Percentile
  intervals. With three seeds, the seed stage has only ten distinct draws and the percentile interval is narrower
  than the truth by about a factor √(2/3) on that stage. The decision therefore also requires the classical OLS
  t interval (df = 12).
- **Matched reading, model-free:** per seed, `Γ` of `gptq3g64` against `Γ` of `tetra`, paired by seed value. Under
  "magnitude only, β ≥ 0", an arm that starts smaller cannot grow faster.
- **Replication of LEWM-G, description only:** `Q(h) = M_gptq2g192(h) / M_tetra(h)` and `Q(5) / Q(1)` per seed. It
  does not control magnitude (g192 starts 1.8 times above Tetra), so no row reads it.

## 8. Decision rule

**C. Does scalar error compound faster at equal one-step error?** Rows in order; the first that matches applies.
The relevance margin is 1.25: a family effect under 25 % of growth is not one this run would publish.

| # | result | decision |
|---|---|---|
| C1 | control 2, 3, 4 or 6 fails | void |
| C5 | control 5 fails, or more than 1 % of resamples cannot be fitted (some `M ≤ 0`) | not settled: no matched pair |
| C2 | on **both** `A` and `D`: bootstrap 95 % interval of `e^γ` entirely above 1, OLS t 95 % interval of `γ` entirely above 0, point `e^γ ≥ 1.25`, and `Γ_gptq3g64 > Γ_tetra` on each of seeds 3, 4, 5 | **the scalar code's error compounds faster than a lattice error of the same one-step size** in this world model. Report `e^γ`, `β`, the scalar-only slope, and the per-arm growth |
| C3 | on both metrics: bootstrap 90 % interval of `e^γ` inside [0.80, 1.25] (TOST) | **growth is a matter of one-step error size**; LEWM-G's descriptive gap was the magnitude effect |
| C4 | on both metrics: bootstrap 95 % interval of `e^γ` entirely below 1 | lattice error compounds faster at matched size: an anomaly, written as such |
| C5 | otherwise, including an effect significant but under the margin | not settled |

The statistic is computed by `ops/lewm/composition_report.py`, written and tested before the timestamp (13 tests:
planted effects recovered on both metrics, every row, the margin, the overlap against the lattice minimum, the
unfittable share, seed pairing; nine mutants of the decision logic, each turned the tests red), run with
`--resamples 2000 --boot-seed 0 --window-seed 1`.

## 9. Signed predictions

Γ is `growth_of_seed_means` (seed-mean `M(5)` over seed-mean `M(1)`), on `A` unless stated.

| quantity | point | interval |
|---|---|---|
| seed-mean `A(1)` of gptq3g64 / that of tetra | 0.35 | [0.15, 0.80] |
| `Γ` tetra | 2.0 | [1.4, 2.8] |
| `Γ` gptq2g192 | 3.4 | [2.5, 5.0] |
| `Γ` gptq3g64 | 2.6 | [1.6, 3.5] |
| `Γ_gptq3g64 > Γ_tetra`, seeds out of 3, on `A` | 3 | [2, 3] |
| `e^γ` on `A` | 1.4 | [1.0, 2.0] |
| `e^γ` on `D` | 1.4 | [1.0, 2.0] |
| `Q(5) / Q(1)` on `A`, mean of the per-seed values | 1.7 | [1.2, 2.5] |
| row of C | C5 | |

**Rationale.** The 3-bit scalar should land near a quarter of the 2-bit scalar's weight distortion, so below the
lattice arms. If its growth stays near the 2-bit scalars' (3.2 to 3.5) while it starts below them, the family carries
the effect; if it falls to Tetra's 2.0, the magnitude does. My point estimate sits between, closer to the family
reading, from the one hint of §1. A scalar error is concentrated on the grid's axes after the rotation is undone,
while a lattice error is closer to isotropic in each 24-block; whether the predictor's Jacobian amplifies the first
more is the mechanism this run does not test. **I predict row C5** even so: the effect I expect (1.4) is near the
margin, and the power paragraph below says three seeds rarely clear it.

**Known flaw.** Five arms, two families, and one covariate: the fit leans on the 3-bit arm alone to place the scalar
line under the lattice points. If 3 bits behaves differently from 2 bits for a reason other than magnitude, `γ` moves
with it. The matched reading (one arm against one arm, per seed) is required for C2 because it needs no line.

**Power, stated before the run.** A first version of the script (seeds resampled per arm, metric `A` only) was run
on LEWM-G's latent files, seeds 0 to 2, four arms, the ball standing in as dose arm: `e^γ` = 1.64, 95 % interval
[0.84, 3.21] (*measured*, 500 resamples, data already seen, a smoke run and not a result). The ball sits at Tetra's
`x`, so that run says nothing about where the 3-bit arm will fall; it only shows the seed stage's width: Tetra's
growth was 2.70, 2.12 and 1.13 on its three seeds. With three seeds, C2 needs a large effect, and C3 (equivalence
within [0.80, 1.25]) is out of reach unless the seed spread is far smaller than in LEWM-G. That is accepted for this
night's budget. A C5 here asks for more seeds, not a looser rule.

## 10. Cost

*Estimated* from LEWM-G's journal, slowed for 4 threads: 15 encodes at about 8 min, 2 h; 16 latent runs to h = 10
at about 4 min, 1 h. Total about 3.5 h of Mac, $0. Hard cap 6 h; past it, the run stops and the cap is reported.

## 11. Protocol diagnosis (done before the timestamp, planning only, no quantized model)

LEWM-G's control 1 failed: f32 planned at 85.8 % on 500 paired episodes, against 96.0 % in the paper. On
2026-12-15 evening, on the same Mac (*measured*, MPS):

- upstream `eval.py`, only the device changed (`ops/lewm/eval_upstream.py`), its own 50 start rows: 46 / 50 at
  seed 42 and 46 / 50 at seed 43;
- LEWM-G's wrapper `eval_local.py` on upstream's seed-42 rows (`--upstream-rows 42`): 46 / 50; the two agree on 44
  of 50 episodes, a 12 % disagreement, the size of LEWM-G's planner-seed floor (11.4 %).

So the wrapper and the Mac reproduce upstream on upstream's rows. The gap is in which start rows are drawn: 92 % on
100 upstream rows, 85.8 % on LEWM-G's 500. Whether that is chance (the difference, 6.2 points, is about 2.0 standard
errors of the difference between the two estimates, *computed*) or a property of the rows is open, and it is the first measurement of the task
prereg that will follow this one.
