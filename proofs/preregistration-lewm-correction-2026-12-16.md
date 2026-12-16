# Prereg LEWM-R: does a rollout-aware correction change the compounding gap between scalar and lattice codes? (2026-12-16)

Status: **final, timestamped on 2026-12-16** (OpenTimestamps, `.ots` beside this file). Nothing in §6.2 to §6.4 has
been measured under it. The pilot of §7 ran on 2026-12-16 (10:47 to 11:04) and its result is written in §7; §4 and §13
were revised after it, before the timestamp. Measured code: `0f81d64f` (`rollout_tune.py`, `correction_report.py`),
`composition_report.py` and `latent_error.py` of `cfbf919d`, runner `ops/lewm/run_lewmr.sh`.
History: draft v1 (same day) was rewritten after an adversarial review that found three blocking defects (the
encoder got no gradient through upstream's `rollout`, which detaches the context embedding; the decision did not read
the interaction, which is the question; the trained objective `D` weighted toward h = 5 can lower the growth ratio by
raising `D(1)`) and five important ones (the correction adds no rate, unlike v1's 0.058 b/weight; BatchNorm in train
mode; the paired bootstrap needs its own loop; control 4 read only the trained metric; one correction seed on MPS).
Origin: LEWM-C (`proofs/preregistration-lewm-composition-2026-12-15.md`, journal
`docs/mesures/lewm-composition-2026-12-16.txt`) read row C2 on both metrics: at equal one-step error, the error of
the field's scalar GPTQ grows over a five-step rollout of LeWM faster than a lattice code's, `e^γ` = 1.57 on the
added error `A` and 1.30 on the drift `D` (*measured*). That was on **uncorrected** codes. WM-Quant (arXiv
2611.21882, 2026-11-16) quantizes the same model and reports that a correction trained on the whole rollout recovers
most of the planning success scalar quantization loses (LeWM PushT, DuQuant+GPTQ W4A4, 20.0 to 81.3 %, FP 98.0,
*reported by arXiv 2611.21882*, different protocol from ours). This prereg asks whether such a correction changes the
family gap LEWM-C measured.
Operator go, 2026-12-16: "oui écris le préreg du 2×2", then "Oui, code et pilote", then for the run: "Si tu en a
pour une heure lance", with the Mac kept usable ("préserve là un peu").
Cost: **$0.** Mac only, throttled as LEWM-C (`nice 10`, 4 CPU threads, one job at a time, load ceiling 8).
Estimated 1 h (§14). No HF job, no card.

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-lewm-correction-2026-12-16-ECARTS.md`.

## 1. Question

The 2×2 is {scalar GPTQ, lattice} × {bare, corrected}. The bare half is LEWM-C, already measured. This prereg adds
the corrected half and asks two questions, read by two tables:

- **R, the interaction (primary).** Does the correction shrink the family gap? Read on `e^γ_R / e^γ_C`, the family
  effect after correction over the family effect before, paired.
- **S, the absolute reading (secondary).** After correction, is there still a family gap? Read on `e^γ_R` alone,
  with LEWM-C's rule.

Possible answers worth reporting: the correction shrinks the gap (the lattice's advantage is partly what a training
pass buys); the gap is unchanged (the code's shape matters even after the rollout is corrected); not settled (three
seeds).

**Scope.** One model (LeWM, PushT), one training seed of the model, weights only, latent error only, as LEWM-C. No
planning run.

## 2. What is and is not WM-Quant

This prereg takes the principle of one part of WM-Quant and adapts it; it does not reproduce the method, and no
number here is compared with WM-Quant's. Every report says "a rollout-aware correction in the spirit of WM-Quant",
never "WM-Quant".

| WM-Quant part | here |
|---|---|
| control-path preservation | already in every arm since LEWM-G: the action and conditioning path, both projector heads and the small parameters are held exact |
| early-encoder precision (activations) | **not applied**: weight-only study, no activation quantization |
| rollout-aware scaling (activation ranges learned per step over the rollout, Adam + straight-through estimator, `w_t ∝ t`) | **adapted to weights**: one free scale per output row of every quantized matrix, learned on the rollout with `w_t ∝ t` (§4); codes frozen, no straight-through estimator |

## 3. The object and the arms

LEWM-C's object, unchanged: LeWM at `quentinll/lewm-pusht@22b330c2`, two trunks quantized (96 matrices, 14,745,600
weights, 81.76 % of the parameters), the rest exact.

The 15 bare models are LEWM-C's encodes, reused: `tetra`, `leech1c12`, `gptq2g64`, `gptq2g192`, `gptq3g64` at
rotation seeds 3, 4, 5, `~/lewm-work/quant/lewmc/<arm>-s<seed>-c/state_dict.pt`, binary `matquant-cfbf919d`
(sha256 `8d60081b…`). No new encode. Their latent files (window seed 1) are the bare half.

The corrected half: one corrected model per bare model, `~/lewm-work/quant/lewmr/<arm>-s<seed>-r/`.

## 4. The correction

Every arm receives the same correction: same free parameters, data, steps and seed. Only the frozen codes differ.

- **Parameters.** For each of the 96 quantized matrices `Ŵ` (out × in), a vector `θ` of length `out`;
  `W' = diag(exp θ) · Ŵ`. `θ` starts at 0, so step 0 is the bare model exactly. 53,760 free parameters, the same
  count in every arm (encoder 12 layers × 1,728 rows, predictor 6 × 5,504, *computed* from
  `ops/lewm/model-inventory.txt`).
- **Rate: zero added.** Every arm already stores an f16 scale per row (lattice: the row gain, `rate_convention` of
  `matquant`) or per group and row (GPTQ: the group scale, with its zero point). `exp θ_r` folds into those scales
  (for GPTQ, `W'_r = s_r (q − z) · exp θ_r` multiplies each group scale of row r), so the stored format and its bit
  count do not change. The rates of LEWM-C hold for the corrected models.
- **Not neutral by effect, stated.** The row scale is a gain the lattice code already has and a common multiplier of
  the GPTQ group scales. It is the same number of parameters, not the same leverage: it can repair a norm bias per
  row, which lattice shells may carry more than a scalar grid. §9 describes the bare row-norm ratio `‖Ŵ_r‖ / ‖W_r‖`
  per arm, so the reader sees what the correction had to fix. A family-native correction (GPTQ group scales and zero
  points retuned, lattice row gains retuned) needs the codes, not the dense state dict, and is out of this prereg:
  it is the next test if row R reads R4.
- **Data.** Windows from the **calib** episodes of `split.json` only. Those 2,000 episodes are sorted by
  `sha256('lewm-r-tune-2026-12-16:<episode_idx>')` hex; the first 200 are validation, the other 1,800 train. 8,192
  training windows (window seed 11) and 1,024 validation windows (window seed 12), context 1, horizon 5, frameskip 5,
  drawn by `lewm_data.PushTFile.windows`.
- **Loss.** Distillation on the whole rollout against the f32 model on the same window:
  `L = Σ_{t=1..5} w_t · mean ‖p'_t − p^{f32}_t‖²`, `w_t = t / 15`.
- **Gradient path.** Upstream's `LeWM.rollout` detaches the context embedding ("detach: to avoid backprop in
  encoder", `stable_worldmodel/wm/lewm/lewm.py`). `rollout_tune.py` therefore computes
  `emb = model.encode({"pixels": px})["emb"]` with gradients, shapes it `(B, 1, H, D)` and passes it as
  `info["emb"]`; `rollout` then skips its own encode. `latent_error.rollout_pred` (which runs under `no_grad`) is not
  reused for training.
- **Mode.** The model stays in `eval()` throughout: `projector` and `pred_proj` hold BatchNorm running statistics
  (8,194 buffers), which must neither move nor switch to batch statistics. Only `θ` has `requires_grad`.
- **Optimiser.** Adam, learning rate **1e-3** (fixed by the pilot, §7), betas (0.9, 0.999), batch 32 windows, 600 steps, no
  schedule, no early stopping, torch seed 0, MPS. The model kept is the one at step 600.
- **Correction variance.** A second torch seed (1) on `tetra-s3` and `gptq2g192-s3`, description only.

`D` is the training objective, measured on held-out windows; `A` is not trained on. Both are read.

## 5. Latent windows

LEWM-C's, unchanged: 2,000 windows of the latent episodes, window seed 1, context 1, horizon 10, target the f32
`projector(CLS)` of the true frame. Disjoint from every training and validation window of §4 (control 6). The
decision reads h = 1 and h = 5; h = 6 to 10 are description, and h = 10 lies outside the training horizon.

## 6. Measurements

1. **Pilot** (§7).
2. **Corrections.** 15 runs of `rollout_tune.py`, plus 2 runs at torch seed 1.
3. **Latent error.** 17 runs of `latent_error.py --context 1 --horizon 10 --window-seed 1 --windows 2000`. The f32
   file of LEWM-C is reused.
4. **Reports.** `composition_report.py`, unchanged (commit `cfbf919d`), on the 15 corrected files with LEWM-C's
   arguments, for table S. `ops/lewm/correction_report.py` (new, §10) for table R, the controls and §9.

## 7. Pilot, before the timestamp

On LEWM-G's seed-0 encodes of `tetra` and `gptq2g192` (rotation seed 0, never used by a decision of LEWM-C or of
this prereg), learning rates {3e-4, 1e-3, 3e-3}, 600 steps: six runs. Kept: the rate with the lowest mean
validation loss over the two arms at step 600. Only validation loss is read, no latent window. The pilot also
measures the time per step on MPS and the relative validation gain at the rate kept. Its numbers and the rate are
written into §4 before the timestamp, as a dated addition.

**Pilot result, 2026-12-16** (*measured*, MPS, code `0f81d64f`, cache: 8,192 training windows from 1,745 episodes,
window hash `2ee10bf5`, 1,024 validation windows from 199 episodes, hash `2658a14b`). Validation loss (the §4 loss)
at step 600, bare model 5.410 (tetra s0) and 11.679 (gptq2g192 s0):

| lr | tetra | gptq2g192 | mean |
|---|---|---|---|
| 3e-4 | 1.651 | 5.032 | 3.342 |
| **1e-3** | **1.262** | **3.895** | **2.578** |
| 3e-3 | 1.560 | 4.134 | 2.847 |

Kept: **1e-3** (lowest mean). Validation gain at 1e-3: 76.7 % (tetra), 66.6 % (gptq2g192). Control 2 passed on all
six runs (96 of 96 `θ` moved, every other tensor and buffer bit-identical, fold error at most 4.3e-8). Time per step
0.13 to 0.27 s, 90 to 172 s per run including both validation passes; a Rust build of another session ran at the same
time (load up to 11.8, the runner waited once).

Read before the timestamp, so stated here: on the pilot's own loss, the scalar-over-lattice ratio goes from 2.16
bare to 3.09 corrected at 1e-3 (*computed* from the table). That is a seed-0 validation loss, the training objective,
pooled over five steps; it is not `Γ`, not `A`, not on latent windows, and no row reads it. It moved the predictions
of §13.

## 8. Controls

1. **Identity.** `rollout_tune.py` at 0 steps returns the bare state dict bit for bit, buffers included, on one model
   per arm.
2. **Only the scales move.** Every tensor and buffer of a corrected state dict other than the 96 quantized matrices
   is bit-identical to the bare one; each quantized matrix equals `diag(exp θ) · Ŵ` to f32 rounding; every one of
   the 96 `θ` has moved from 0 (the encoder included).
3. **Pairing and identity of the latent files**, as LEWM-C control 4, against the corrected state dicts.
4. **The correction works**, read on held-out latent windows for `gptq2g192`: seed-mean `D(5)` corrected at most 0.8
   times bare, **and** seed-mean `A(5)` corrected below bare.
5. **Overlap**, as LEWM-C control 5, on the corrected models.
6. **Training data disjoint** from the latent episodes, checked by episode id.

## 9. The statistic

**Table S** is LEWM-C §7 unchanged, run by `composition_report.py` on the 15 corrected files: per metric, OLS
`ln Γ = α + β ln M(1) + γ s`, `Γ = M(5) / M(1)`, the two-stage bootstrap (2,000 resamples, boot seed 0), the OLS t
interval of `γ`, the matched reading `Γ_gptq3g64 > Γ_tetra` per seed. Written `e^γ_R`; LEWM-C's is `e^γ_C`.
Controls 1, 2, 3, 6 here are passed to it as `--failed-control 2`, `3`, `4`, `6` respectively when they fail
(any failure voids the table, as there).

**Table R, the interaction.** `I = e^γ_R / e^γ_C` per metric, from one bootstrap loop in `correction_report.py` that
draws the seed vector and the episode resample once and fits both the bare and the corrected 15 points on it. A
resample unfittable on either half is dropped for both. 2,000 resamples, boot seed 0, percentile intervals.
`correction_report.py` must reproduce LEWM-C's point `e^γ_C` (1.567 on `A`, 1.304 on `D`) from LEWM-C's files.

**Description, no row reads it:**

- per arm, corrected over bare `M(1)` and `M(5)`, separately, on `A` and `D` (a growth ratio can fall because `M(1)`
  rose; this shows it);
- growth to h = 10, outside the training horizon;
- the bare row-norm ratio `‖Ŵ_r‖ / ‖W_r‖` per arm, median and spread over rows;
- at equal rate, corrected `gptq2g192` against bare and corrected `tetra`, on `A(5)` and `D(5)`;
- the two seed-1 corrections against seed 0.

**A gap closed on `D` only is not a closed gap.** `D` is the trained objective; every row below needs both metrics.

## 10. Code written and tested before the timestamp

- `ops/lewm/rollout_tune.py`. Tests: identity at 0 steps, buffers included; only `θ` receives a gradient, and all 96
  receive a nonzero one; the fold `W' = diag(exp θ) · Ŵ` exact; training windows from calib episodes only; two CPU
  runs with the same seed give the same `θ` bit for bit; a planted row-scale error on one matrix of a tiny model is
  recovered.
- `ops/lewm/correction_report.py`. Tests: reproduces `e^γ_C` from LEWM-C's files; a planted interaction recovered;
  each row of table R reached from hand-built inputs; mutants of the row logic turn the tests red.
- `composition_report.py` is not modified.

## 11. Decision rule, table R (primary): does the correction change the gap?

Rows in order; the first that matches applies.

| # | result | decision |
|---|---|---|
| R1 | control 1, 2, 3 or 6 fails | void |
| R2 | control 4 fails | the correction does not work on this setup: nothing is read |
| R3 | control 5 fails, or more than 1 % of paired resamples cannot be fitted | not settled: no matched pair after correction |
| R4 | on **both** `A` and `D`: 95 % interval of `I` entirely below 1, and point `I ≤ 0.80` | **the correction shrinks the family gap** |
| R5 | on both metrics: 90 % interval of `I` inside [0.80, 1.25] | **the gap is unchanged by the correction** |
| R6 | on both metrics: 95 % interval of `I` entirely above 1 | the correction widens the gap: written as such |
| R7 | otherwise | not settled |

## 12. Decision rule, table S (secondary): is there a gap after correction?

LEWM-C's table C applied to `e^γ_R`, rows renamed: S1 (C1, void), S5 (C5, no matched pair), S2 (C2, **a gap
remains after correction**), S3 (C3, no gap after correction), S4 (C4, reversed), S5 otherwise. Read only if table R
is not R1, R2 or R3.

## 13. Signed predictions

Revised after the pilot (§7), before the timestamp. Draft v2's values are kept in git (`0766b7e6`).

| quantity | point | interval |
|---|---|---|
| corrected / bare seed-mean `D(5)`, `gptq2g192` | 0.35 | [0.20, 0.60] |
| corrected / bare seed-mean `D(5)`, `tetra` | 0.25 | [0.12, 0.50] |
| corrected / bare seed-mean `A(5)`, `gptq2g192` | 0.55 | [0.30, 0.85] |
| `e^γ_R` on `A` | 1.60 | [1.10, 2.40] |
| `e^γ_R` on `D` | 1.35 | [1.00, 1.90] |
| `I` on `A` | 1.02 | [0.75, 1.40] |
| `I` on `D` | 1.05 | [0.80, 1.40] |
| corrected `gptq2g192` `A(5)` / bare `tetra` `A(5)` | 1.6 | [0.8, 2.8] |
| row of R | R7 | |
| row of S | S5 | |

The bare `gptq2g192` `A(5)` over bare `tetra` `A(5)` is 2.9 (*computed* from the LEWM-C journal); 0.55 × 2.9 = 1.6.

**Rationale.** Draft v2 expected the correction to help the scalar arm more and to shrink the gap on `D`. The pilot
says the opposite on its own loss: the lattice arm gains more (76.7 % against 66.6 %), so the corrected scalar sits
further above it than the bare one. A row scale fixes a gain per row; the lattice's error inside a row is closer to
isotropic, so once the gain is right little is left, while the scalar grid keeps its shape. I now expect the
interaction near 1 or above, not below. With three seeds and an interaction noisier than either effect, I predict R7,
and S5 for lack of power.

**Known flaws.** One parametrisation (row scales); family-native corrections are out (§4). One model training seed.
Two correction seeds on two models only. Three rotation seeds: LEWM-C's power paragraph applies, and the interaction,
a ratio of two noisy effects, is noisier still. The predictions were revised after reading a pilot on rotation seed
0; the pilot touched no latent window and no seed used here.

## 14. Cost

*Estimated* from the pilot's *measured* 90 to 172 s per run: 17 corrections, about 40 min;
17 latent runs at about 36 s each (*measured* pace in LEWM-C's `run.log`), 10 min; reports a few minutes.
About 1 h of Mac, $0. Hard cap 3 h; past it, the run stops and the cap is reported. Code and tests were done before
the timestamp (`0f81d64f`: 53 tests, 15 mutants killed by `ops/lewm/tests/run_mutants_lewmr.py`).
