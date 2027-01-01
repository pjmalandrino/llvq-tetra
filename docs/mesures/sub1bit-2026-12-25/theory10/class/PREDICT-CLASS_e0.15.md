# PREDICT-CLASS, level 2 (clean error .15, five candidates): the numbers, sealed before any model with a perturbed matrix is run

Experiment agent. Written Tue Dec 29 00:58:33 CET 2026. Lines: LINES-CLASS.md (e3ad432d), addendum 1 (9e1bc7d4), addendum 2
(2b953ae7), hashes checked, not edited. Level 2 is the PRIMARY level for L5 and L6 (addendum 2).

## What has been run when this is hashed
1. stats.py: ONE pass of the original Qwen3-0.6B-Base on the 32 train windows (61 s of Mac GPU, 00:02 to 00:03).
2. build.py on CPU: the five candidates of level 2 and the six of level 1, and the law's map, from the checkpoint
   and the moments. Code check before any candidate: the from-moments fit against the literal law.fitQ on tokens,
   random test matrix, blocks 1 and 14: Q within 7e-5, b within 1e-4, the leftover's covariance within 4e-5, same
   ridge (.01), same held-out r2 (.788, .743).
3. predict.py _e0.15: the ORIGINAL model on the 32 validation windows, 206 s of GPU, 00:54 to 00:57: K0, LW (2
   draws), LS (2 draws). No coded group was run on any stream; the clean error field is L a(x) by a matrix product
   on the original's clean activations.
At this moment predict.py for level 1 is running (original model only). NO assembled model, NO single-block
pass, NO displaced probe of a coded MLP exists at either level. I have not opened unify3/G-general/PREDICTIONS*.md
nor unify3/A-weights/PREDICTIONS-KL.md.
Interpreter: the rebuilt one, theory10/class/venv (same pinned versions as the shared one, which was found
emptied at 00:00), for every stage.

## Read this before the numbers: for R and RA the law is an IDENTITY
A rank cut is the original MLP followed by a fixed projector of the stream: coded(x) = (1 - P) W a(x). Its clean
error is -P g, the regression of that on g gives Q = P exactly (held-out r2 1.000, leftover 0, both verified in the
table below), and law V1 then reads d+ = d + (1 - P) G + f, which IS the assembled forward pass. So LW's agreement
with the joint on R and RA checks the code and the claim "Q is computable from the weights" (trivially true here),
and says NOTHING about the law as an approximation. The candidates on which LW can fail are N, P and M.
Sharpened lines, declared here before any measurement (they do not replace the sealed ones):
- L1s. |LW / J - 1| <= .15 on at least 2 of the 3 candidates N, P, M.
- L6s. Over N, P, M only: LW's mean absolute error lower than C-best's (C-best refitted on those three), paired
  interval excluding zero.
- L2s. LW orders N, P, M as the joint does.
The same remark and the same three lines hold at level 1 with S added (3 of 4 for L1s).

### Candidates as built (medians over the MLPs of blocks 1 to 26; *computed* from the weights and the train moments)
| candidate | target tgt (median, min, max) | reached / target, worst miss | Frobenius error |L|^2/|W|^2 | parameter (median) |
|---|---|---|---|---|
| N | 0.1500, 0.1500, 0.1500 | 0.000 % | 0.129 | sigma / rms(w) 0.359 (0.339 to 0.395) |
| P | 0.1500, 0.1500, 0.1500 | 0.011 % | 0.128 | sparsity 0.628 (0.606 to 0.656) |
| R | 0.1500, 0.1500, 0.1500 | 0.218 % | 0.120 | rank kept of 1024 630.000 (574.000 to 666.000) |
| RA | 0.1500, 0.1500, 0.1500 | 0.213 % | 0.458 | rank kept of 1024 341.500 (290.000 to 433.000) |
| M | 0.1500, 0.1500, 0.1500 | 0.086 % | 0.472 | share of neurons removed 0.431 (0.303 to 0.689) |

### (c) Per MLP from the weights, medians over the MLPs of blocks 2 to 26 (*computed*; kappa = lost share of the response, D = |I|^2/|G|^2, Y = 1 - 2 kappa + D)
| candidate | kappa iso | D iso | Y iso | chi = kappa/D iso | kappa of Q in iso | kappa_Q on the law's own gap (validation, draw 0) | kappa clean metric | D iso / clean error | held-out r2 of the clean map | leftover tr S |
|---|---|---|---|---|---|---|---|---|---|---|
| N | 0.000 | 0.155 | 1.155 | 0.00 | 0.000 | 0.000 | 0.000 | 1.03 | 0.673 | 0.045 |
| P | 0.154 | 0.154 | 0.844 | 1.00 | 0.148 | 0.146 | 0.150 | 1.02 | 0.728 | 0.037 |
| R | 0.145 | 0.145 | 0.855 | 1.00 | 0.145 | 0.149 | 0.150 | 0.96 | 1.000 | 0.000 |
| RA | 0.354 | 0.354 | 0.646 | 1.00 | 0.354 | 0.325 | 0.150 | 2.36 | 1.000 | 0.000 |
| M | 0.213 | 0.209 | 0.779 | 1.00 | 0.184 | 0.177 | 0.148 | 1.39 | 0.602 | 0.056 |

### (a), (b) The joint predicted on the 32 validation windows (*computed*, original model alone; standard error over windows in brackets)
| candidate | LW KL, nat | LW draw 0, draw 1 | LW top-1 agreement, % | LW excess CE, nat | K0 KL, nat | K0 top-1, % | K0 excess CE | LW / K0 | ln(LW / K0) |
|---|---|---|---|---|---|---|---|---|---|
| N | 0.3945 [0.0125] | 0.3931, 0.3959 | 71.23 [0.75] | +0.3800 [0.0139] | 0.4213 [0.0130] | 70.40 | +0.4038 | 0.936 | -0.066 |
| P | 0.6614 [0.0226] | 0.6599, 0.6628 | 63.87 [0.78] | +0.6235 [0.0266] | 1.6010 [0.0647] | 47.81 | +1.5353 | 0.413 | -0.884 |
| R | 1.8924 [0.0398] | 1.8924, 1.8924 | 42.08 [0.97] | +1.8513 [0.0381] | 7.6428 [0.1515] | 6.99 | +7.5215 | 0.248 | -1.396 |
| RA | 0.6276 [0.0215] | 0.6276, 0.6276 | 64.87 [0.76] | +0.5679 [0.0226] | 1.7270 [0.0704] | 50.15 | +1.6191 | 0.363 | -1.012 |
| M | 0.9134 [0.0340] | 0.9129, 0.9140 | 58.16 [0.92] | +0.8565 [0.0337] | 2.0571 [0.0901] | 45.12 | +1.9528 | 0.444 | -0.812 |

LS (beside, the three scalars from the weights in place of the map; not scored by a line): N 0.5363 nat, top-1 67.47 %, P 0.9613 nat, top-1 57.92 %, R 4.2549 nat, top-1 19.85 %, RA 0.8051 nat, top-1 63.42 %, M 1.2515 nat, top-1 54.67 %

PREDICTED ORDER of the six joints, lowest KL first (LW): N < RA < P < M < R
Order by K0: N < P < RA < M < R
Original model on these windows: cross-entropy 2.6443 nat.

### Per MLP: kappa iso / kappa_Q on the law's gap / D iso, by block
| block | tgt | N | P | R | RA | M |
|---|---|---|---|---|---|---|
| 1 | 0.150 | -0.00 / nan / 0.18 | 0.17 / nan / 0.17 | 0.16 / nan / 0.16 | 0.44 / nan / 0.44 | 0.23 / nan / 0.23 |
| 2 | 0.150 | -0.00 / 0.00 / 0.16 | 0.16 / 0.04 / 0.16 | 0.15 / 0.15 / 0.15 | 0.36 / 0.19 / 0.36 | 0.21 / 0.13 / 0.21 |
| 3 | 0.150 | 0.00 / 0.00 / 0.15 | 0.15 / 0.15 / 0.15 | 0.14 / 0.14 / 0.14 | 0.34 / 0.35 / 0.34 | 0.23 / 0.19 / 0.22 |
| 4 | 0.150 | 0.00 / -0.00 / 0.14 | 0.14 / 0.14 / 0.14 | 0.13 / 0.13 / 0.13 | 0.35 / 0.33 / 0.35 | 0.21 / 0.16 / 0.20 |
| 5 | 0.150 | -0.00 / -0.00 / 0.14 | 0.15 / 0.15 / 0.14 | 0.13 / 0.15 / 0.13 | 0.32 / 0.30 / 0.32 | 0.21 / 0.17 / 0.20 |
| 6 | 0.150 | 0.00 / 0.00 / 0.14 | 0.15 / 0.14 / 0.14 | 0.14 / 0.14 / 0.14 | 0.30 / 0.27 / 0.30 | 0.18 / 0.16 / 0.18 |
| 7 | 0.150 | 0.00 / 0.00 / 0.14 | 0.14 / 0.14 / 0.14 | 0.14 / 0.14 / 0.14 | 0.30 / 0.27 / 0.30 | 0.19 / 0.16 / 0.18 |
| 8 | 0.150 | -0.00 / 0.00 / 0.14 | 0.14 / 0.14 / 0.14 | 0.14 / 0.14 / 0.14 | 0.30 / 0.28 / 0.30 | 0.18 / 0.16 / 0.19 |
| 9 | 0.150 | 0.00 / -0.00 / 0.14 | 0.14 / 0.14 / 0.14 | 0.14 / 0.15 / 0.14 | 0.33 / 0.30 / 0.33 | 0.19 / 0.16 / 0.19 |
| 10 | 0.150 | 0.00 / 0.00 / 0.16 | 0.16 / 0.16 / 0.16 | 0.14 / 0.15 / 0.14 | 0.38 / 0.34 / 0.38 | 0.21 / 0.18 / 0.21 |
| 11 | 0.150 | 0.00 / -0.00 / 0.14 | 0.14 / 0.15 / 0.14 | 0.14 / 0.15 / 0.14 | 0.31 / 0.28 / 0.31 | 0.18 / 0.16 / 0.18 |
| 12 | 0.150 | 0.00 / 0.00 / 0.15 | 0.15 / 0.15 / 0.15 | 0.16 / 0.16 / 0.16 | 0.31 / 0.28 / 0.31 | 0.18 / 0.17 / 0.19 |
| 13 | 0.150 | -0.00 / -0.00 / 0.14 | 0.14 / 0.14 / 0.14 | 0.14 / 0.15 / 0.14 | 0.28 / 0.26 / 0.28 | 0.18 / 0.16 / 0.18 |
| 14 | 0.150 | 0.00 / -0.00 / 0.15 | 0.14 / 0.14 / 0.15 | 0.15 / 0.15 / 0.15 | 0.29 / 0.26 / 0.29 | 0.20 / 0.17 / 0.20 |
| 15 | 0.150 | 0.00 / 0.00 / 0.15 | 0.14 / 0.14 / 0.15 | 0.14 / 0.14 / 0.14 | 0.30 / 0.27 / 0.30 | 0.19 / 0.16 / 0.19 |
| 16 | 0.150 | -0.00 / 0.00 / 0.16 | 0.17 / 0.16 / 0.17 | 0.14 / 0.14 / 0.14 | 0.39 / 0.34 / 0.39 | 0.24 / 0.23 / 0.25 |
| 17 | 0.150 | -0.00 / -0.00 / 0.15 | 0.15 / 0.14 / 0.15 | 0.13 / 0.13 / 0.13 | 0.38 / 0.35 / 0.38 | 0.24 / 0.20 / 0.25 |
| 18 | 0.150 | 0.00 / 0.00 / 0.16 | 0.16 / 0.15 / 0.16 | 0.15 / 0.15 / 0.15 | 0.35 / 0.32 / 0.35 | 0.22 / 0.18 / 0.22 |
| 19 | 0.150 | 0.00 / 0.00 / 0.16 | 0.16 / 0.16 / 0.16 | 0.15 / 0.16 / 0.15 | 0.36 / 0.33 / 0.36 | 0.22 / 0.20 / 0.22 |
| 20 | 0.150 | 0.00 / 0.00 / 0.18 | 0.18 / 0.17 / 0.18 | 0.15 / 0.15 / 0.15 | 0.39 / 0.35 / 0.39 | 0.26 / 0.21 / 0.26 |
| 21 | 0.150 | 0.00 / -0.00 / 0.17 | 0.17 / 0.16 / 0.17 | 0.15 / 0.15 / 0.15 | 0.39 / 0.35 / 0.39 | 0.29 / 0.23 / 0.29 |
| 22 | 0.150 | 0.00 / -0.00 / 0.17 | 0.18 / 0.17 / 0.18 | 0.16 / 0.17 / 0.16 | 0.41 / 0.37 / 0.41 | 0.33 / 0.25 / 0.33 |
| 23 | 0.150 | -0.00 / 0.00 / 0.17 | 0.17 / 0.16 / 0.17 | 0.17 / 0.16 / 0.17 | 0.40 / 0.36 / 0.40 | 0.32 / 0.25 / 0.32 |
| 24 | 0.150 | -0.00 / -0.00 / 0.16 | 0.16 / 0.15 / 0.16 | 0.16 / 0.16 / 0.16 | 0.41 / 0.38 / 0.41 | 0.32 / 0.25 / 0.32 |
| 25 | 0.150 | 0.00 / 0.00 / 0.16 | 0.16 / 0.18 / 0.16 | 0.16 / 0.15 / 0.16 | 0.38 / 0.35 / 0.38 | 0.26 / 0.21 / 0.26 |
| 26 | 0.150 | 0.00 / 0.00 / 0.16 | 0.16 / 0.14 / 0.16 | 0.16 / 0.16 / 0.16 | 0.37 / 0.38 / 0.37 | 0.24 / 0.22 / 0.23 |

## What is hashed as the law's prediction (condition (c))
The LW joint in nat of each candidate, its top-1 agreement and excess cross-entropy, and ln(LW / K0), the law's
prediction of the factor joint / K0: N -.066, P -.884, R -1.396, RA -1.012, M -.812. The plain sum is not
predicted before the seal (see LINES-CLASS.md); the law's k = ln(LW / PS) is formed after, with the measured sum.
Predicted ORDER of the five joints, lowest first: N < RA < P < M < R. K0's order differs on one pair: it puts P
below RA. P against RA is therefore a pair where the two predictors computed before the seal disagree: LW says
RA is 5 % BELOW P (.628 against .661), K0 says RA is 8 % above.
By window (LW, mean of 2 draws): no window dominates; largest window over the median 1.42 (N), 1.40 (P), 1.16 (R),
1.43 (RA), 1.57 (M).

## My odds, level 2
- L1 (LW within 15 % on 4 of 5): .70; it needs 2 of N, P, M since R and RA are identities. L1s the same event.
- L2 (Spearman >= .8 over five): .75. RA, P and M are within 45 % of each other in LW; one adjacent swap is allowed.
- L3 (top-1 within 3 points on 4 of 5): .65.
- L4 (pinned from-weights kappa within .03 on 5 of 5): .40. N (0 for 0) and RA (kappa_Q on a gap that is the real
  gap, an identity) should hold; P and R rest on the iso reference; M on kappa_Q, which the recipe finds .05 low
  at level 1.
- L5 (the factor joint / PS differs beyond the window noise): .85. L5b: .6. L5c (a pair PS orders wrongly with a
  separated joint difference): .45; it needs near-equal sums, which nothing guarantees.
- L6 (LW's MAE under C-best's, interval excluding zero): .60. L6s: .50.
- My expectation of the joints: within 10 % of LW for P and M (the containers' experience), N between LW and K0.
  If the joint of P or M is nearer K0 than LW, the clean map overstates the lost response at kappa .15 and the law
  fails where it matters.
- LS (three scalars in place of the map) reads 36 to 125 % above LW on N, P, R, M and 28 % above on RA: the two
  cannot both be right. If the joint sides with LS, the matrix Q is not needed and is wrong; if with LW, kappa
  and D do not give the KL (the mask run's finding, here from the weights).
