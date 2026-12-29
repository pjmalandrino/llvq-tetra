# PREDICT-CLASS, level 3 (clean error .05, five candidates, the products' range): the numbers, sealed before any model with a perturbed matrix of level 3 is run

Experiment agent. Written Tue Dec 29 04:28:20 CET 2026. Lines: LINES-CLASS.md (e3ad432d), addenda 1 (9e1bc7d4), 2 (2b953ae7) and 3
(38183e9a, hashed 04:01:58), hashes checked, not edited.

## What has been run when this is hashed
1. stats.py again (42 s of GPU, 04:12 to 04:13): the regenerated Grams and moments are BIT FOR BIT those of
   the first pass (shasum -c stats.sha256: 106 files of 106 OK), so levels 1, 2 and 3 share the same statistics.
2. build.py build e0.05 on CPU: the five candidates at clean error .05 and the law's map.
3. predict.py _e0.05 (189 s of GPU, 04:24 to 04:27): the ORIGINAL model on the 32 validation windows; K0, LW
   (2 draws), LS (2 draws). No coded group on any stream.
The rule of addendum 3 does not fire: LW reads .12 to .59 nat, not under .05 for every arm. The level is .05.
NO assembled model, single-block pass or probe of level 3 exists. NOT blind to levels 1 and 2 (all known).
Interpreter: theory10/class/venv for every stage.

## Read this before the numbers
For R and RA the law is an identity (Q = P, held-out r2 1.000): their LW is the joint to rounding, so two of the
five "predictions" below are the measurement under another name: R .588 nat, RA .203 nat. The lines that count
are the sharpened ones on N, P, M (addendum 3).

### Candidates as built (medians over the MLPs of blocks 1 to 26; *computed* from the weights and the train moments)
| candidate | target tgt (median, min, max) | reached / target, worst miss | Frobenius error |L|^2/|W|^2 | parameter (median) |
|---|---|---|---|---|
| N | 0.0500, 0.0500, 0.0500 | 0.000 % | 0.043 | sigma / rms(w) 0.207 (0.196 to 0.228) |
| P | 0.0500, 0.0500, 0.0500 | 0.019 % | 0.038 | sparsity 0.441 (0.405 to 0.469) |
| R | 0.0500, 0.0500, 0.0500 | 0.446 % | 0.037 | rank kept of 1024 824.500 (779.000 to 869.000) |
| RA | 0.0500, 0.0500, 0.0500 | 0.245 % | 0.205 | rank kept of 1024 587.000 (533.000 to 676.000) |
| M | 0.0500, 0.0500, 0.0500 | 0.130 % | 0.218 | share of neurons removed 0.206 (0.121 to 0.448) |

### (c) Per MLP from the weights, medians over the MLPs of blocks 2 to 26 (*computed*; kappa = lost share of the response, D = |I|^2/|G|^2, Y = 1 - 2 kappa + D)
| candidate | kappa iso | D iso | Y iso | chi = kappa/D iso | kappa of Q in iso | kappa_Q on the law's own gap (validation, draw 0) | kappa clean metric | D iso / clean error | held-out r2 of the clean map | leftover tr S |
|---|---|---|---|---|---|---|---|---|---|---|
| N | 0.000 | 0.052 | 1.052 | 0.00 | 0.000 | 0.000 | 0.000 | 1.03 | 0.673 | 0.015 |
| P | 0.050 | 0.050 | 0.950 | 1.00 | 0.048 | 0.048 | 0.050 | 0.99 | 0.700 | 0.013 |
| R | 0.046 | 0.046 | 0.954 | 1.00 | 0.046 | 0.048 | 0.050 | 0.93 | 1.000 | 0.000 |
| RA | 0.139 | 0.139 | 0.861 | 1.00 | 0.139 | 0.128 | 0.050 | 2.78 | 1.000 | 0.000 |
| M | 0.076 | 0.075 | 0.924 | 0.99 | 0.061 | 0.064 | 0.051 | 1.49 | 0.471 | 0.023 |

### (a), (b) The joint predicted on the 32 validation windows (*computed*, original model alone; standard error over windows in brackets)
| candidate | LW KL, nat | LW draw 0, draw 1 | LW top-1 agreement, % | LW excess CE, nat | K0 KL, nat | K0 top-1, % | K0 excess CE | LW / K0 | ln(LW / K0) |
|---|---|---|---|---|---|---|---|---|---|
| N | 0.1226 [0.0042] | 0.1224, 0.1228 | 82.95 [0.54] | +0.1163 [0.0069] | 0.1266 [0.0045] | 82.90 | +0.1191 | 0.968 | -0.032 |
| P | 0.1642 [0.0052] | 0.1642, 0.1643 | 79.64 [0.46] | +0.1547 [0.0081] | 0.1971 [0.0065] | 78.32 | +0.1860 | 0.833 | -0.182 |
| R | 0.5876 [0.0190] | 0.5876, 0.5876 | 65.60 [0.81] | +0.5696 [0.0197] | 0.7251 [0.0265] | 62.38 | +0.7006 | 0.810 | -0.210 |
| RA | 0.2027 [0.0077] | 0.2027, 0.2027 | 79.36 [0.58] | +0.1714 [0.0101] | 0.3597 [0.0164] | 74.71 | +0.3188 | 0.564 | -0.573 |
| M | 0.2779 [0.0119] | 0.2773, 0.2784 | 75.93 [0.56] | +0.2467 [0.0148] | 0.3824 [0.0195] | 73.11 | +0.3496 | 0.727 | -0.319 |

LS (beside, the three scalars from the weights in place of the map; not scored by a line): N 0.1355 nat, top-1 82.28 %, P 0.1760 nat, top-1 79.42 %, R 0.6378 nat, top-1 64.07 %, RA 0.2559 nat, top-1 78.09 %, M 0.3151 nat, top-1 75.15 %

PREDICTED ORDER of the six joints, lowest KL first (LW): N < P < RA < M < R
Order by K0: N < P < RA < M < R
Original model on these windows: cross-entropy 2.6443 nat.

### Per MLP: kappa iso / kappa_Q on the law's gap / D iso, by block
| block | tgt | N | P | R | RA | M |
|---|---|---|---|---|---|---|
| 1 | 0.050 | -0.00 / nan / 0.06 | 0.06 / nan / 0.06 | 0.05 / nan / 0.05 | 0.18 / nan / 0.18 | 0.08 / nan / 0.08 |
| 2 | 0.050 | -0.00 / 0.00 / 0.05 | 0.05 / 0.03 / 0.05 | 0.05 / 0.05 / 0.05 | 0.14 / 0.11 / 0.14 | 0.07 / 0.07 / 0.07 |
| 3 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.04 / 0.04 / 0.04 | 0.13 / 0.14 / 0.13 | 0.08 / 0.06 / 0.07 |
| 4 | 0.050 | 0.00 / -0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.04 / 0.04 / 0.04 | 0.13 / 0.13 / 0.13 | 0.07 / 0.05 / 0.07 |
| 5 | 0.050 | -0.00 / -0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.04 / 0.05 / 0.04 | 0.12 / 0.12 / 0.12 | 0.07 / 0.06 / 0.07 |
| 6 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.04 / 0.05 / 0.04 | 0.11 / 0.10 / 0.11 | 0.06 / 0.06 / 0.06 |
| 7 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.04 / 0.04 / 0.04 | 0.11 / 0.10 / 0.11 | 0.07 / 0.05 / 0.06 |
| 8 | 0.050 | -0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.04 / 0.04 / 0.04 | 0.11 / 0.10 / 0.11 | 0.06 / 0.05 / 0.06 |
| 9 | 0.050 | 0.00 / -0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.04 / 0.05 / 0.04 | 0.12 / 0.11 / 0.12 | 0.07 / 0.06 / 0.07 |
| 10 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.04 / 0.07 / 0.04 | 0.14 / 0.13 / 0.14 | 0.08 / 0.06 / 0.08 |
| 11 | 0.050 | 0.00 / -0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.04 / 0.05 / 0.04 | 0.11 / 0.11 / 0.11 | 0.06 / 0.05 / 0.06 |
| 12 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.05 / 0.05 / 0.05 | 0.11 / 0.11 / 0.11 | 0.06 / 0.06 / 0.07 |
| 13 | 0.050 | -0.00 / -0.00 / 0.05 | 0.05 / 0.04 / 0.05 | 0.05 / 0.05 / 0.05 | 0.10 / 0.10 / 0.10 | 0.06 / 0.05 / 0.06 |
| 14 | 0.050 | 0.00 / -0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.05 / 0.05 / 0.05 | 0.10 / 0.10 / 0.10 | 0.07 / 0.06 / 0.07 |
| 15 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.05 / 0.04 / 0.05 | 0.11 / 0.10 / 0.11 | 0.07 / 0.05 / 0.07 |
| 16 | 0.050 | -0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.05 / 0.05 / 0.05 | 0.15 / 0.13 / 0.15 | 0.09 / 0.08 / 0.09 |
| 17 | 0.050 | -0.00 / -0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.05 / 0.04 / 0.05 | 0.15 / 0.14 / 0.15 | 0.09 / 0.07 / 0.09 |
| 18 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.05 / 0.05 / 0.05 | 0.14 / 0.13 / 0.14 | 0.08 / 0.07 / 0.08 |
| 19 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.05 / 0.06 / 0.05 | 0.14 / 0.13 / 0.14 | 0.08 / 0.07 / 0.08 |
| 20 | 0.050 | 0.00 / 0.00 / 0.06 | 0.06 / 0.05 / 0.06 | 0.05 / 0.05 / 0.05 | 0.16 / 0.14 / 0.16 | 0.10 / 0.08 / 0.10 |
| 21 | 0.050 | 0.00 / -0.00 / 0.06 | 0.06 / 0.05 / 0.05 | 0.05 / 0.05 / 0.05 | 0.16 / 0.15 / 0.16 | 0.11 / 0.09 / 0.12 |
| 22 | 0.050 | 0.00 / -0.00 / 0.06 | 0.05 / 0.05 / 0.05 | 0.05 / 0.05 / 0.05 | 0.17 / 0.16 / 0.17 | 0.13 / 0.10 / 0.13 |
| 23 | 0.050 | -0.00 / 0.00 / 0.06 | 0.05 / 0.05 / 0.05 | 0.05 / 0.05 / 0.05 | 0.16 / 0.16 / 0.16 | 0.13 / 0.08 / 0.13 |
| 24 | 0.050 | -0.00 / -0.00 / 0.05 | 0.04 / 0.04 / 0.04 | 0.04 / 0.04 / 0.04 | 0.17 / 0.17 / 0.17 | 0.12 / 0.08 / 0.12 |
| 25 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.06 / 0.05 | 0.05 / 0.05 / 0.05 | 0.15 / 0.16 / 0.15 | 0.10 / 0.06 / 0.10 |
| 26 | 0.050 | 0.00 / 0.00 / 0.05 | 0.05 / 0.05 / 0.05 | 0.05 / 0.05 / 0.05 | 0.16 / 0.18 / 0.16 | 0.09 / 0.07 / 0.09 |

## What is hashed as the law's prediction
The LW joint of each candidate (mean over windows, and by window median: N .1240, P .1623, R .5727, RA .2069,
M .2843), its top-1 agreement and excess cross-entropy, and ln(LW / K0): N -.032, P -.182, R -.210, RA -.573,
M -.319. Predicted ORDER, lowest first: N < P < RA < M < R; K0 gives the same order. On N, P, M: N < P < M, with
P 34 % above N and M 69 % above P.
By window (LW): largest window over the median 1.41 to 1.59; no window dominates.
LS (the three scalars) is now within 7 to 26 % of LW (N +11 %, P +7 %, R +9 %, RA +26 %, M +13 %), where it was 28
to 125 % above at level 2: at small error the scalars and the map nearly agree.
The plain sum is not predicted before the seal (as at levels 1 and 2).

## My odds, level 3, after seeing LW and K0 (addendum 3's odds were written before)
- L1s .90: I expect N between LW and K0 (.123 to .127), P within 2 % of LW, M 3 to 8 % under LW.
- L2s .90 (the three LW levels are 34 % and 69 % apart). L2 .85.
- L3s .95.
- L4 .95; L4r .50 (deletion: kappa_Q .064 for iso .076; if the probe sides with iso the gap is 16 %).
- L5s .80, L5cs .10, L5c .40: K0 already orders the five as LW does, and at this level K0 is only 3 to 44 % above
  LW, so the plain sum may order them too.
- L6s .70: it needs the factor joint / PS to differ among N, P, M by more than the law's 3 to 8 %.
- L7s .70, L7 .90. If K0 / PS keeps level 2's values (1.2, 4.0, 3.5 on N, P, M) L7s holds widely; if it shrinks
  with the level toward 1, a constant suffices on N, P, M and the first line will say so.
