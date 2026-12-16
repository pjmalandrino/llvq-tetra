# Preregistration LEWM-P: does the rollout-aware correction change the planning gap between scalar and lattice codes in LeWM?

2026-12-16. Written and timestamped before the first run of this campaign. Local Mac only, $0.

## 1. Question

LEWM-R measured that a per-row scale correction trained on the 5-step rollout (the WM-Quant recipe) erases the
growth difference of the latent error between scalar and lattice codes, and leaves the lattice 2.4 to 2.9 times less
error at h = 5 at equal rate. LEWM-R measured latent error only. This campaign measures what the robot does: PushT
planning success, for the same state dicts, bare and corrected.

Two questions:

1. Primary. At equal rate (tetra 2.0848, gptq2g192 2.0952 trunk b/weight), does the lattice keep a planning success
   advantage over the scalar code after the correction, and does the correction change that advantage?
2. Secondary, description. Across every (arm, seed, bare or corrected) run, how does planning success follow the
   latent error D(5) measured by LEWM-C and LEWM-R?

## 2. Objects

- Checkpoint `quentinll/lewm-pusht@22b330c2`, code and pins of `ops/lewm/README.md`.
- 30 state dicts: arms tetra, leech1c12, gptq2g64, gptq2g192, gptq3g64; seeds 3, 4, 5; bare
  `~/lewm-work/quant/lewmc/<arm>-s<s>-c/state_dict.pt` (LEWM-C) and corrected
  `~/lewm-work/quant/lewmr/<arm>-s<s>-r/state_dict.pt` (LEWM-R, correction seed 0). sha256 prefixes, read
  2026-12-16 before this prereg:

| arm | s3 c | s3 r | s4 c | s4 r | s5 c | s5 r |
|---|---|---|---|---|---|---|
| tetra | 492cea3f45dc | 08fe4997bba0 | ec7ef99ef27a | aa92b24fa9dc | 619406a7c521 | 9b33485aeb8d |
| leech1c12 | c108b920486b | 6df59b03097e | 1551f4cb1b1a | 62c0e0fc7d0a | d112b59b1472 | f71e2388d521 |
| gptq2g64 | 7547dd44c695 | ab1cb44a6db4 | 0d0e9dc1eb51 | 1535a1a97d1d | cb520ec76cc2 | 8f9fa71aacd9 |
| gptq2g192 | 6e320b2af26c | e3972d0e5efe | dd9308768869 | 2e5329469e3e | 37e9b5125d2e | e668c782d1d3 |
| gptq3g64 | 47daf4591ad1 | 0f3f99dc6cdb | 402b1ad88369 | e72bbc6984f9 | b0b9ffbd10d6 | e6e3de688e34 |

- Latent error: `~/lewm-work/latent/lewmc/<arm>-s<s>.json` (bare) and `~/lewm-work/latent/lewmr/<arm>-s<s>.json`
  (corrected). D(5) = mean over the 2,000 windows of `sqdev` at h = 5; A(5) = mean of `sqerr - sqerr_f32` at h = 5.
- f32 reference, already measured: `~/lewm-work/runs/final/f32-p0.jsonl` (85.8 %) and `f32-p1.jsonl` (86.8 %).

## 3. Episodes and planner

`ops/lewm/eval_local.py`, 500 episodes, episode seed 0, planner seed 0, chunk 50, threads 4, MPS: the same 500 start
rows and goals as every LEWM-G run. Success is the simulator's rule (`PushT.eval_state`): agent and block positions
jointly within 20 units of the goal and block angle within 20 degrees, at any step of the 50-step budget.

## 4. Runner and machine care

`ops/lewm/run_lewmp.sh`: 29 runs, at most 2 at once (`PAR=2`), nice 10, 4 threads each, no start while the 1-minute
load is above 8. Order: tetra and gptq2g192 first, then gptq3g64, leech1c12, gptq2g64. If two parallel runs do not
beat serial by 1.3x on the first pair (serial reference: 12.0 min per 500 episodes, measured 2026-12-16 on
gptq3g64-s3-c), the runner is restarted with `PAR=1`; already complete dumps are kept. Parallelism changes timing only.

## 5. Disclosed before the measurement

- gptq3g64-s3-c ran earlier on 2026-12-16 (same command), for an illustration video: 424 of 500 (84.8 %). It is
  reused, not rerun.
- MPS replays are not always bit-identical: on 2026-12-16, 11 of 58 replays of gptq2g192-s0 episodes gave a
  different action hash than the original run, and the same outcome on all 58. One run per (arm, seed, half) is
  taken as it comes.
- LEWM-G's descriptive planning numbers (seeds 0 to 2, other state dicts): tetra 84.2, leech1c12 83.9, gptq2g64 80.3,
  gptq2g192 77.4 (seed means); f32 planner-seed discordance 11.4 % of episodes.

## 6. Quantities

S(run) = successes / 500. Per seed s, the equal-rate contrast in points:

- Δ_bare(s) = S(tetra-s-c) - S(gptq2g192-s-c), Δ_corr(s) = S(tetra-s-r) - S(gptq2g192-s-r);
- Δ_bare, Δ_corr = means over the three seeds; J = Δ_corr - Δ_bare.

Bootstrap, 2,000 resamples, seed 20261216, two stages: one vector of seed indices drawn with replacement, shared by
every arm and both halves; then the 500 episodes drawn with replacement, shared by every run. Percentile intervals.

## 7. Controls

1. Every one of the 29 dumps (plus the reused one) holds the 500 episodes, and each episode's `start_hash` and
   `goal_hash` equal those of `f32-p0.jsonl`.
2. Each dump's `.meta.json` `state_dict_sha256` starts with the prefix of §2 for its run.
3. No run is missing or truncated.

## 8. Table P, read in order

- P1: a control of §7 fails.
- P2, the lattice keeps its planning advantage after correction: Δ_corr 95 % interval above 0 and point Δ_corr ≥ 3.
- P3, the correction closes the planning gap: Δ_corr 90 % interval inside [-3, +3] and J 95 % interval below 0.
- P4, the scalar code plans better after correction: Δ_corr 95 % interval below 0.
- P5: otherwise, not settled.

The margin of 3 points is about twice LEWM-G's 90 % half-width of the f32 planner noise over three seeds (1.43).

## 9. Description, outside the decision

- S per run, seed means per (arm, half), and S_corr - S_bare per arm with its bootstrap 95 % interval.
- The same contrast as Δ for leech1c12 vs gptq2g64 and for gptq3g64 vs tetra.
- Spearman ρ between D(5) and S over the 30 runs, and between A(5) and S; f32 shown beside, not in ρ.

## 10. Predictions (points of success unless said)

| quantity | prediction | 90 % interval |
|---|---|---|
| S tetra bare, seed mean | 84 | [80, 88] |
| S gptq2g192 bare, seed mean | 77 | [72, 82] |
| Δ_bare | +6 | [+2, +11] |
| S gptq2g192 corrected | 81 | [76, 85] |
| S tetra corrected | 85 | [81, 88] |
| Δ_corr | +3.5 | [0, +8] |
| J | -2.5 | [-7, +2] |
| Spearman ρ(D(5), S), 30 runs | -0.6 | [-0.85, -0.3] |
| row of P | P5 (P2 second) | |

## 11. Analysis code

`ops/lewm/planning_report.py` and its tests are committed before the last run ends and before any dump of this
campaign is read for results. Reading a run log line to check that it is running is not reading results.

## 12. Limits known in advance

One model, one task, one correction seed, weights only. Planning success is binary per episode; three seeds per arm.
