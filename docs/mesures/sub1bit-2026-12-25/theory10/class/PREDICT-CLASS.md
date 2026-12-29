# PREDICT-CLASS, level 1 (the sign code's own clean error, six candidates, the STRESS level): the numbers, sealed before any model with a perturbed matrix of level 1 is run

Experiment agent. Written Tue Dec 29 01:06:57 CET 2026. Lines: LINES-CLASS.md (e3ad432d), addendum 1 (9e1bc7d4), addendum 2
(2b953ae7), hashes checked, not edited. Level 1 is the stress level (addendum 2): its six lines are scored as
sealed; the point of the test (L5, L6) is carried by level 2.

## What has been run when this is hashed
The statistics pass, build.py for both levels, predict.py for both levels (level 1: 235 s of GPU, 01:02 to 01:06,
ORIGINAL model only, no coded group on any stream). PREDICT-CLASS_e0.15.md was hashed at 00:58:33 (d596003d).
The assembled models of LEVEL 2 are being measured while I write this (the job took the GPU lock at 01:06); I
have NOT read its log or any of its numbers: no measured joint, single-block KL or probe of either level has
been seen by me. No model with a perturbed matrix of level 1 has been run. I have not opened
unify3/G-general/PREDICTIONS*.md nor unify3/A-weights/PREDICTIONS-KL.md; of the latter I know, through the
coordinator, "1.3 to 6.1 nat" and "top-1 agreement .02 and .15 for rank and sign" (my LW reads 1.38 to 6.01 nat,
top-1 1.0 % for the SVD rank cut and 13.3 % for the sign code: the same computation in kind, so no surprise).
Interpreter: theory10/class/venv for every stage.

## Read this before the numbers
1. For R and RA the law is an IDENTITY (the coded MLP is the original followed by a projector; Q = P exactly,
   held-out r2 1.000, leftover 0): LW is the assembled pass. LW can fail only on N, P, S and M.
   Sharpened lines, declared before any measurement of level 1: L1s, |LW / J - 1| <= .15 on at least 3 of N, P,
   S, M; L2s, LW orders N, P, S, M as the joint does; L6s, L6 restricted to those four (C-best refitted on them).
2. This level is far outside anything the law was scored on: K0 reads 1.7 to 20.9 nat, LW 1.4 to 6.0, and LW says
   the SVD rank cut (top-1 agreement 1.0 %) and the sign code (13.3 %) no longer predict text. A KL of 5 or 6 nat
   is near the ceiling of a model that ignores its input; relative errors there mean little for a choice.

### Candidates as built (medians over the MLPs of blocks 1 to 26; *computed* from the weights and the train moments)
| candidate | target tgt (median, min, max) | reached / target, worst miss | Frobenius error |L|^2/|W|^2 | parameter (median) |
|---|---|---|---|---|
| N | 0.4274, 0.3662, 0.5405 | 0.000 % | 0.371 | sigma / rms(w) 0.609 (0.574 to 0.708) |
| P | 0.4274, 0.3662, 0.5405 | 0.003 % | 0.381 | sparsity 0.840 (0.832 to 0.954) |
| R | 0.4274, 0.3662, 0.5405 | 0.134 % | 0.376 | rank kept of 1024 316.500 (177.000 to 365.000) |
| S | 0.4274, 0.3662, 0.5405 | 0.000 % | 0.388 |  |
| RA | 0.4274, 0.3662, 0.5405 | 0.257 % | 0.821 | rank kept of 1024 101.000 (27.000 to 167.000) |
| M | 0.4274, 0.3662, 0.5405 | 0.102 % | 0.809 | share of neurons removed 0.768 (0.641 to 0.956) |

### (c) Per MLP from the weights, medians over the MLPs of blocks 2 to 26 (*computed*; kappa = lost share of the response, D = |I|^2/|G|^2, Y = 1 - 2 kappa + D)
| candidate | kappa iso | D iso | Y iso | chi = kappa/D iso | kappa of Q in iso | kappa_Q on the law's own gap (validation, draw 0) | kappa clean metric | D iso / clean error | held-out r2 of the clean map | leftover tr S |
|---|---|---|---|---|---|---|---|---|---|---|
| N | 0.000 | 0.431 | 1.432 | 0.00 | 0.000 | 0.000 | 0.000 | 1.03 | 0.673 | 0.130 |
| P | 0.439 | 0.438 | 0.561 | 1.00 | 0.434 | 0.413 | 0.423 | 1.04 | 0.812 | 0.073 |
| R | 0.422 | 0.422 | 0.578 | 1.00 | 0.422 | 0.424 | 0.428 | 0.99 | 1.000 | 0.000 |
| S | 0.335 | 0.412 | 0.746 | 0.81 | 0.334 | 0.347 | 0.357 | 0.95 | 0.775 | 0.085 |
| RA | 0.737 | 0.737 | 0.263 | 1.00 | 0.737 | 0.676 | 0.428 | 1.71 | 1.000 | 0.000 |
| M | 0.539 | 0.538 | 0.461 | 1.00 | 0.500 | 0.450 | 0.421 | 1.28 | 0.818 | 0.069 |

### (a), (b) The joint predicted on the 32 validation windows (*computed*, original model alone; standard error over windows in brackets)
| candidate | LW KL, nat | LW draw 0, draw 1 | LW top-1 agreement, % | LW excess CE, nat | K0 KL, nat | K0 top-1, % | K0 excess CE | LW / K0 | ln(LW / K0) |
|---|---|---|---|---|---|---|---|---|---|
| N | 1.3806 [0.0331] | 1.3742, 1.3871 | 49.22 [0.96] | +1.3596 [0.0344] | 1.6566 [0.0392] | 45.75 | +1.6183 | 0.833 | -0.182 |
| P | 3.1952 [0.0492] | 3.1977, 3.1926 | 26.92 [0.89] | +3.1225 [0.0488] | 8.9448 [0.1001] | 1.66 | +8.8272 | 0.357 | -1.029 |
| R | 6.0142 [0.0444] | 6.0142, 6.0142 | 1.00 [0.22] | +5.9576 [0.0489] | 20.8748 [0.1802] | 0.01 | +20.6967 | 0.288 | -1.244 |
| S | 5.4759 [0.0809] | 5.4897, 5.4622 | 13.33 [0.75] | +5.4420 [0.0800] | 11.0413 [0.1390] | 1.28 | +10.9434 | 0.496 | -0.701 |
| RA | 2.1971 [0.0466] | 2.1971, 2.1971 | 34.14 [0.77] | +2.1047 [0.0489] | 6.4161 [0.1632] | 15.69 | +6.2366 | 0.342 | -1.072 |
| M | 2.5984 [0.0666] | 2.6080, 2.5888 | 36.00 [1.11] | +2.5241 [0.0656] | 8.0519 [0.1590] | 9.63 | +7.9397 | 0.323 | -1.131 |

LS (beside, the three scalars from the weights in place of the map; not scored by a line): N 3.5093 nat, top-1 23.57 %, P 4.8677 nat, top-1 5.62 %, R 9.4203 nat, top-1 0.37 %, S 6.8934 nat, top-1 7.40 %, RA 2.1942 nat, top-1 37.74 %, M 3.6401 nat, top-1 27.06 %

PREDICTED ORDER of the six joints, lowest KL first (LW): N < RA < M < P < S < R
Order by K0: N < RA < M < P < S < R
Original model on these windows: cross-entropy 2.6443 nat.

### Per MLP: kappa iso / kappa_Q on the law's gap / D iso, by block
| block | tgt | N | P | R | S | RA | M |
|---|---|---|---|---|---|---|---|
| 1 | 0.366 | -0.00 / nan / 0.43 | 0.42 / nan / 0.42 | 0.40 / nan / 0.40 | 0.35 / nan / 0.39 | 0.77 / nan / 0.77 | 0.52 / nan / 0.51 |
| 2 | 0.410 | -0.00 / 0.00 / 0.43 | 0.44 / 0.15 / 0.44 | 0.42 / 0.21 / 0.42 | 0.38 / 0.69 / 0.39 | 0.74 / 0.18 / 0.74 | 0.54 / 0.23 / 0.54 |
| 3 | 0.385 | 0.00 / 0.00 / 0.39 | 0.40 / 0.40 / 0.39 | 0.38 / 0.35 / 0.38 | 0.36 / 0.36 / 0.39 | 0.70 / 0.69 / 0.70 | 0.53 / 0.45 / 0.53 |
| 4 | 0.403 | 0.00 / -0.00 / 0.38 | 0.40 / 0.39 / 0.39 | 0.39 / 0.37 / 0.39 | 0.37 / 0.36 / 0.38 | 0.71 / 0.67 / 0.71 | 0.55 / 0.44 / 0.54 |
| 5 | 0.400 | -0.00 / -0.00 / 0.38 | 0.40 / 0.39 / 0.39 | 0.38 / 0.38 / 0.38 | 0.36 / 0.36 / 0.38 | 0.68 / 0.63 / 0.68 | 0.52 / 0.44 / 0.51 |
| 6 | 0.405 | 0.00 / 0.00 / 0.38 | 0.40 / 0.40 / 0.39 | 0.39 / 0.39 / 0.39 | 0.36 / 0.36 / 0.38 | 0.65 / 0.60 / 0.65 | 0.48 / 0.43 / 0.47 |
| 7 | 0.409 | 0.00 / 0.00 / 0.38 | 0.40 / 0.40 / 0.39 | 0.40 / 0.39 / 0.40 | 0.36 / 0.35 / 0.39 | 0.67 / 0.60 / 0.67 | 0.50 / 0.44 / 0.49 |
| 8 | 0.424 | -0.00 / -0.00 / 0.40 | 0.41 / 0.41 / 0.41 | 0.41 / 0.41 / 0.41 | 0.36 / 0.35 / 0.40 | 0.67 / 0.63 / 0.67 | 0.49 / 0.45 / 0.50 |
| 9 | 0.431 | 0.00 / -0.00 / 0.41 | 0.42 / 0.41 / 0.41 | 0.42 / 0.42 / 0.42 | 0.35 / 0.34 / 0.41 | 0.73 / 0.68 / 0.73 | 0.51 / 0.46 / 0.51 |
| 10 | 0.417 | 0.00 / 0.00 / 0.45 | 0.46 / 0.45 / 0.46 | 0.42 / 0.44 / 0.42 | 0.36 / 0.35 / 0.42 | 0.79 / 0.73 / 0.79 | 0.51 / 0.48 / 0.51 |
| 11 | 0.428 | 0.00 / -0.00 / 0.41 | 0.42 / 0.41 / 0.42 | 0.42 / 0.40 / 0.42 | 0.34 / 0.33 / 0.41 | 0.72 / 0.64 / 0.72 | 0.47 / 0.44 / 0.47 |
| 12 | 0.410 | 0.00 / 0.00 / 0.42 | 0.43 / 0.41 / 0.42 | 0.44 / 0.47 / 0.44 | 0.33 / 0.34 / 0.41 | 0.70 / 0.64 / 0.70 | 0.47 / 0.45 / 0.47 |
| 13 | 0.426 | -0.00 / 0.00 / 0.41 | 0.42 / 0.41 / 0.42 | 0.42 / 0.42 / 0.42 | 0.33 / 0.34 / 0.41 | 0.66 / 0.61 / 0.66 | 0.47 / 0.44 / 0.47 |
| 14 | 0.434 | 0.00 / 0.00 / 0.43 | 0.43 / 0.42 / 0.43 | 0.42 / 0.42 / 0.42 | 0.33 / 0.34 / 0.42 | 0.69 / 0.62 / 0.69 | 0.52 / 0.44 / 0.52 |
| 15 | 0.438 | 0.00 / 0.00 / 0.43 | 0.44 / 0.41 / 0.44 | 0.44 / 0.44 / 0.44 | 0.33 / 0.37 / 0.41 | 0.71 / 0.62 / 0.71 | 0.51 / 0.41 / 0.51 |
| 16 | 0.540 | -0.00 / 0.00 / 0.59 | 0.66 / 0.62 / 0.66 | 0.48 / 0.47 / 0.48 | 0.40 / 0.40 / 0.48 | 0.84 / 0.82 / 0.84 | 0.69 / 0.67 / 0.69 |
| 17 | 0.418 | -0.00 / -0.00 / 0.43 | 0.43 / 0.37 / 0.43 | 0.39 / 0.39 / 0.39 | 0.33 / 0.35 / 0.41 | 0.78 / 0.68 / 0.78 | 0.57 / 0.49 / 0.57 |
| 18 | 0.421 | 0.00 / 0.00 / 0.45 | 0.45 / 0.42 / 0.45 | 0.41 / 0.42 / 0.41 | 0.33 / 0.34 / 0.42 | 0.74 / 0.66 / 0.74 | 0.54 / 0.44 / 0.54 |
| 19 | 0.448 | 0.00 / 0.00 / 0.49 | 0.49 / 0.48 / 0.49 | 0.44 / 0.49 / 0.44 | 0.34 / 0.35 / 0.45 | 0.77 / 0.71 / 0.77 | 0.56 / 0.49 / 0.55 |
| 20 | 0.435 | 0.00 / 0.00 / 0.51 | 0.52 / 0.50 / 0.51 | 0.45 / 0.45 / 0.45 | 0.32 / 0.34 / 0.44 | 0.78 / 0.68 / 0.78 | 0.61 / 0.54 / 0.60 |
| 21 | 0.453 | 0.00 / 0.00 / 0.51 | 0.53 / 0.50 / 0.53 | 0.49 / 0.47 / 0.49 | 0.30 / 0.32 / 0.45 | 0.80 / 0.68 / 0.80 | 0.63 / 0.55 / 0.63 |
| 22 | 0.488 | 0.00 / -0.00 / 0.55 | 0.63 / 0.61 / 0.63 | 0.57 / 0.58 / 0.57 | 0.31 / 0.31 / 0.43 | 0.85 / 0.77 / 0.85 | 0.76 / 0.67 / 0.76 |
| 23 | 0.475 | -0.00 / -0.00 / 0.53 | 0.58 / 0.57 / 0.58 | 0.55 / 0.55 / 0.55 | 0.32 / 0.34 / 0.43 | 0.85 / 0.76 / 0.85 | 0.77 / 0.65 / 0.76 |
| 24 | 0.507 | -0.00 / -0.00 / 0.53 | 0.65 / 0.63 / 0.65 | 0.60 / 0.60 / 0.60 | 0.33 / 0.36 / 0.42 | 0.90 / 0.83 / 0.90 | 0.82 / 0.71 / 0.82 |
| 25 | 0.526 | 0.00 / -0.00 / 0.57 | 0.64 / 0.58 / 0.64 | 0.61 / 0.54 / 0.61 | 0.34 / 0.35 / 0.48 | 0.86 / 0.77 / 0.86 | 0.77 / 0.61 / 0.77 |
| 26 | 0.491 | 0.00 / 0.00 / 0.52 | 0.54 / 0.52 / 0.54 | 0.54 / 0.56 / 0.54 | 0.33 / 0.31 / 0.49 | 0.83 / 0.77 / 0.83 | 0.66 / 0.61 / 0.66 |

## What is hashed as the law's prediction (condition (c))
The LW joint of each candidate, its top-1 agreement and excess cross-entropy, and ln(LW / K0): N -.182, P -1.029,
R -1.244, S -.701, RA -1.072, M -1.131. Predicted ORDER of the six joints, lowest first: N < RA < M < P < S < R.
K0's order is N < RA < M < P < S < R as well: at this level the two pre-seal predictors give the same order, so
the order cannot separate them; only the level can (LW is .29 to .83 of K0).
By window (LW): largest window over the median 1.10 to 1.26; no window dominates.
LS, the three scalars: 2.5 times LW on N, 1.5 on P and R, 1.26 on S, 1.40 on M, equal on RA (2.194 for 2.197).

## My odds, level 1
- L1 (within 15 % on 4 of 6; R and RA are identities, so 2 of N, P, S, M): .55. At 3 to 5 nat the law's Gaussian
  leftover and its clean map are used at gaps of the size of the stream itself.
- L1s (3 of the 4): .35.
- L2 (Spearman >= .8 over six): .85; the levels are spread by a factor 4.
- L3 (top-1 within 3 points on 4 of 6): .55.
- L4 (pinned kappa within .03 on 5 of 6): .30; the gaps are large and the iso reference is first order.
- L5 (factor joint / PS differs beyond the window noise): .90. L5c: .35 (the sums are probably spread as widely as
  the joints).
- L6 (LW's MAE under C-best's, interval excluding zero): .55.
