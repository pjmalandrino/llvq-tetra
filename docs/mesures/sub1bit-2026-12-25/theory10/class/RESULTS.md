# RESULTS: six classes of damage at equal clean error, the joint predicted from the weights (theory10/class)
**L5 HOLDS and L6 HOLDS, at both levels: at equal clean error per MLP the joint over the plain sum of single-block KLs is NOT a constant (it runs from 1.14 to 4.12 across five classes at clean error .15, from 1.27 to 4.24 across six at the sign code's error, window noise .02 to .03 on its log), the plain sum orders the classes wrongly (rank correlation with the joint .50 and .09), and law V1 with its map computed from the weights and one clean Gram of the original gives the joint within 0 to 8 % (mean absolute error 1.6 % and 1.7 %) where the best constant times the plain sum is at 24.6 % and 30.8 % (paired intervals of the difference [-23.8, -21.9] and [-29.9, -28.4] points).** All six sealed lines hold at both levels, and no verdict changes under the window median; no joint has a window above 1.52 times its median.
**But it changes no choice at a lower price than measuring:** the law costs one pass of the original network a candidate, exactly what assembling the candidate costs, and the plain sum costs 12.5 passes a candidate. And two things must be read with the number: (1) for the two rank cuts the law is an IDENTITY (the coded MLP is the original followed by a projector, so V1 is the assembled pass; said in the sealed files before any measurement); (2) for any change of the writer matrix V1 is exact except that one leftover term, M [a(h+d) - a(h)], is replaced by a Gaussian of the same covariance; what this run measures is that this replacement costs 0.0 to 0.5 % (noise), 0.1 to 1.8 % (pruning), 2.1 % (sign code) and 6.0 to 8.0 % (neuron deletion) of the KL.
What no pass-free number gives: the three scalars from the weights (kappa, D, Y) are right to .03 against the probe at both levels (L4 holds) and do NOT give the KL: used in place of the map they read 28 to 125 % too high at level 2 (LS), and the SVD rank cut and magnitude pruning have the same clean error (.149), the same lost response (.149) and the same D (.15) for joints of 1.89 and .66 nat. No scalar computed from the weights and the Grams alone orders the classes (rank correlations with the joint between -.6 and +.6).
Which factor the class moves: K0 / plain sum (how the clean errors add when the original network carries them together) runs from 1.2 (noise) to 16.7 (SVD rank cut) at level 2; joint / K0 (what the coded groups do differently on the stream they read) from .25 to .94. Across the classes the first factor varies by 13.5, the second by 3.8; and the second is not ordered by the lost response (rank cut: kappa .149, factor .25; activation-aware cut: kappa .325, factor .36).
*Measured* 2026-12-29, 00:02 to 01:32 CET, Mac GPU, 30 min of GPU in all, 0 dollar. Qwen3-0.6B-Base, down_proj of the MLPs of blocks 1 to 26, 32 validation windows of 1,024 tokens (256 scored positions each), 2 noise draws. Level 2 (clean error .15, five candidates, PRIMARY by addendum 2): sealed 00:58:33 (d596003d). Level 1 (the sign code's own error, median .43, six candidates, STRESS): sealed 01:06:57 (cc2ae02c). Lines e3ad432d (22:39:33), addenda 9e1bc7d4 (23:08:33) and 2b953ae7 (23:29:24). Test split never read.
Not blind where said: the smoke numbers of journal point 258 and the recipe's kappa by class were read before; the primacy of level 2 was decided after hearing the author's level-1 predictions and before any measurement; level 1's file was hashed while level 2's assembly was running, its log unread.
Order of the joints, lowest first, measured = LW at both levels: N < RA < P < M < R (level 2); N < RA < M < P < S < R (level 1). Plain sum: N < P < R < RA < M and N < S < P < R < RA < M.

## Verdict of each line (judged on the sealed statistic, the mean over the 32 windows)
| line | level 2 (primary), five candidates | level 1 (stress), six candidates | my odds, level 2 / 1 |
|---|---|---|---|
| L1 LW within 15 % of the joint on 4 | **holds**, 5 of 5 (worst +8.0 %, M) | **holds**, 6 of 6 (worst +6.0 %, M) | .70 / .55 |
| L1s the same on the candidates where the law is not an identity | **holds**, 3 of 3 (N +0.0, P -0.1, M +8.0) | **holds**, 4 of 4 (N -0.5, P +1.8, S +2.1, M +6.0) | .70 / .35 |
| L2 Spearman of LW against the joint at least .8 | **holds**, 1.00 (PS .50, K0 .90) | **holds**, 1.00 (PS .09, K0 1.00) | .75 / .85 |
| L3 top-1 agreement of LW within 3 points on 4 | **holds**, 5 of 5 (largest gap 1.2 points) | **holds**, 6 of 6 (largest 1.4) | .65 / .55 |
| L4 from-weights kappa within .03 of the probe (median absolute difference over 25 MLPs), pinned definition | **holds**, 5 of 5 (.000, .002, .004, .000, .028) | **holds**, 6 of 6 (.001, .008, .008, .008, .000, .018) | .40 / .30 |
| L5 the factor joint / PS differs beyond its window noise | **holds**, 9 pairs of 10 separated at 1 - .05/10; largest over smallest 3.61 | **holds**, 12 of 15; 3.33 | .85 / .90 |
| L5b a pair with a factor apart by .12 in log and sums nearer than that | **holds**, 7 pairs | **holds**, 11 pairs | .60 / - |
| L5c a pair the plain sum orders wrongly, joint difference separated | **holds**: R against RA (+201 %), R against M (+124 %) | **holds**, 7 pairs (joints apart by 28 to 174 %) | .45 / .35 |
| L6 LW's mean absolute error under C-best's, interval excluding zero | **holds**, 1.64 against 24.58 %, [-23.76, -21.93] | **holds**, 1.73 against 30.81 %, [-29.86, -28.40] | .60 / .55 |
| L6s the same without the two rank cuts | **holds**, 2.73 against 12.65 %, [-10.97, -8.55] | **holds**, 2.59 against 28.07 %, [-26.49, -24.56] | .50 / - |
| L6d pairs PS orders wrongly and LW rightly / the converse | 3 / 0 (P against RA is the third: +5.5 %, interval [-.008, +.076] nat, NOT separated) | 7 / 0 | |
L4 under the two uniform definitions, reported and not scored: kappa_Q on the law's own gap for every candidate, 5 of 5 and 6 of 6; kappa iso for every candidate, 5 of 5 at level 2 and 4 of 6 at level 1 (RA .067 and M .058 out: the two candidates fitted or selected on the clean Gram, as the recipe's 3.5 says).
Under the window median of the error and of the factor: L1 5 of 5 and 6 of 6, L2 1.00 and 1.00, LW's mean absolute error 1.45 and 1.68 % against C-best's 24.7 and 31.1 %; the range of k by window median is 1.31 and 1.22. No verdict changes. Without each joint's largest window: the same (1.64 against 24.7; 1.79 against 30.7).

## Level 2, clean error .15 (PRIMARY)

| candidate | clean error: target (median), reached on train, read on validation | kappa from the weights: pinned (iso) | kappa probed | joint KL, nat [se %] | LW | K0 | PS | C-best | top-1 agreement %: measured, LW | excess CE, nat: measured, LW |
|---|---|---|---|---|---|---|---|---|---|---|
| N noise | 0.150, 0.1500, 0.1492 | 0.000 (0.000) | 0.000 | 0.3943 [3.0] | 0.3945 (+0.0 %) | 0.4213 (+6.9 %) | 0.3426 (-13.1 %) | 0.3943 (+0.0 %) | 71.03, 71.23 | 0.3777, 0.3800 |
| P pruning | 0.150, 0.1500, 0.1491 | 0.154 (0.154) | 0.149 | 0.6623 [3.3] | 0.6614 (-0.1 %) | 1.6010 (+141.7 %) | 0.3999 (-39.6 %) | 0.4603 (-30.5 %) | 63.72, 63.87 | 0.6238, 0.6235 |
| R SVD rank cut | 0.150, 0.1500, 0.1491 | 0.145 (0.145) | 0.149 | 1.8925 [2.1] | 1.8924 (-0.0 %) | 7.6428 (+303.8 %) | 0.4588 (-75.8 %) | 0.5281 (-72.1 %) | 42.08, 42.08 | 1.8514, 1.8513 |
| RA act.-aware rank cut | 0.150, 0.1500, 0.1705 | 0.325 (0.354) | 0.325 | 0.6276 [3.4] | 0.6276 (+0.0 %) | 1.7270 (+175.2 %) | 0.5489 (-12.5 %) | 0.6318 (+0.7 %) | 64.87, 64.87 | 0.5679, 0.5679 |
| M neuron deletion | 0.150, 0.1500, 0.1527 | 0.177 (0.213) | 0.210 | 0.8456 [3.5] | 0.9134 (+8.0 %) | 2.0571 (+143.3 %) | 0.5904 (-30.2 %) | 0.6795 (-19.6 %) | 59.36, 58.16 | 0.7984, 0.8565 |

Signed KL error, %, three statistics (sealed mean over the 32 windows / window median of the ratio / means without the joint's largest window), standard error of the first over windows in brackets:

| candidate | LW | K0 | PS | C-best | C-ext1.135 | C-ext.623 | SUP | SUPpre | LS |
|---|---|---|---|---|---|---|---|---|---|
| N | +0.0 [0.6] / -0.0 / -0.1 | +6.9 [0.6] / +6.3 / +7.0 | -13.1 [1.1] / -12.9 / -13.5 | +0.0 [1.1] / +0.2 / -0.4 | -1.4 [1.3] / -1.2 / -1.8 | -45.9 [0.7] / -45.7 / -46.1 | +80.9 [4.5] / +76.9 / +79.5 | +51.9 [2.9] / +46.3 / +51.0 | +36.0 [1.2] / +35.0 / +36.2 |
| P | -0.1 [0.4] / -0.0 / -0.2 | +141.7 [3.4] / +140.0 / +141.7 | -39.6 [0.9] / -39.0 / -39.5 | -30.5 [1.0] / -29.7 / -30.4 | -31.5 [1.0] / -30.7 / -31.3 | -62.4 [0.6] / -62.0 / -62.3 | +59.7 [3.2] / +56.6 / +59.6 | +22.0 [2.2] / +20.3 / +22.1 | +45.1 [1.2] / +44.7 / +45.1 |
| R | -0.0 [0.0] / -0.0 / -0.0 | +303.8 [6.1] / +312.4 / +305.3 | -75.8 [0.5] / -76.6 / -76.0 | -72.1 [0.5] / -73.0 / -72.4 | -72.5 [0.6] / -73.4 / -72.8 | -84.9 [0.3] / -85.4 / -85.1 | -46.3 [2.0] / -48.2 / -47.3 | -12.2 [1.9] / -13.4 / -12.7 | +124.8 [2.6] / +126.1 / +125.8 |
| RA | +0.0 [0.0] / +0.0 / +0.0 | +175.2 [5.2] / +166.7 / +174.2 | -12.5 [1.9] / -15.0 / -11.9 | +0.7 [1.6] / -2.2 / +1.4 | -0.7 [2.2] / -3.5 / -0.0 | -45.5 [1.2] / -47.1 / -45.1 | +192.7 [12.5] / +173.8 / +194.1 | +154.5 [6.3] / +145.4 / +154.9 | +28.3 [2.2] / +24.8 / +27.8 |
| M | +8.0 [0.6] / +7.2 / +7.9 | +143.3 [4.8] / +142.5 / +142.9 | -30.2 [1.6] / -29.1 / -29.6 | -19.6 [1.9] / -18.4 / -19.0 | -20.8 [1.8] / -19.6 / -20.1 | -56.5 [1.0] / -55.9 / -56.1 | +111.8 [8.4] / +96.9 / +113.1 | +107.2 [5.8] / +101.8 / +108.4 | +48.0 [3.1] / +44.6 / +47.7 |
| mean absolute (sealed statistic) | **1.64** | **154.17** | **34.24** | **24.58** | **25.36** | **59.03** | **98.26** | **69.55** | **56.46** |
| mean absolute (window median) | 1.45 | 153.59 | 34.52 | 24.73 | 25.68 | 59.21 | 90.47 | 65.45 | 55.04 |

The joint by window, nat: N median 0.391, mean 0.394, max 0.551 (max/median 1.41); P median 0.653, mean 0.662, max 0.900 (max/median 1.38); R median 1.919, mean 1.893, max 2.226 (max/median 1.16); RA median 0.636, mean 0.628, max 0.911 (max/median 1.43); M median 0.831, mean 0.846, max 1.266 (max/median 1.52).

Factors, value [window standard error, joint and sum resampled together]:

| candidate | k = ln(J/PS) | u = ln PS | J / PS | K0 / PS | J / K0 | LW / K0 | SUP / K0 | J / SUP | SUPpre / K0 | J / SUPpre |
|---|---|---|---|---|---|---|---|---|---|---|
| N | +0.141 | -1.071 | 1.151 [0.015] | 1.230 [0.017] | 0.936 [0.005] | 0.936 [0.007] | 1.693 [0.043] | 0.553 [0.014] | 1.422 [0.029] | 0.658 [0.013] |
| P | +0.505 | -0.917 | 1.656 [0.025] | 4.004 [0.084] | 0.414 [0.006] | 0.413 [0.006] | 0.660 [0.014] | 0.626 [0.012] | 0.505 [0.011] | 0.820 [0.015] |
| R | +1.417 | -0.779 | 4.124 [0.091] | 16.657 [0.431] | 0.248 [0.004] | 0.248 [0.004] | 0.133 [0.006] | 1.861 [0.069] | 0.217 [0.006] | 1.139 [0.025] |
| RA | +0.134 | -0.600 | 1.143 [0.025] | 3.146 [0.096] | 0.363 [0.007] | 0.363 [0.007] | 1.064 [0.044] | 0.342 [0.014] | 0.925 [0.019] | 0.393 [0.010] |
| M | +0.359 | -0.527 | 1.432 [0.033] | 3.484 [0.112] | 0.411 [0.008] | 0.444 [0.007] | 0.871 [0.038] | 0.472 [0.019] | 0.852 [0.024] | 0.483 [0.013] |

Spread over the candidates: sd of k 0.530, range 1.283; sd of u 0.224, range 0.544.

Pairs (a - b): dk [interval at 1 - .05/pairs], du, relative joint difference [95 % interval of J_a - J_b, nat], what each predictor does:

| pair | dk | du | dJ | PS | LW |
|---|---|---|---|---|---|
| N - P | -0.364 [-0.404, -0.325] | -0.155 | -40.5 % [-0.295, -0.242] | right | right |
| N - R | -1.276 [-1.329, -1.222] | -0.292 | -79.2 % [-1.557, -1.438] | right | right |
| N - RA | +0.007 [-0.054, +0.071] ns | -0.471 | -37.2 % [-0.268, -0.200] | right | right |
| N - M | -0.219 [-0.292, -0.152] | -0.544 | -53.4 % [-0.500, -0.406] | right | right |
| P - R | -0.912 [-0.965, -0.857] | -0.138 | -65.0 % [-1.278, -1.183] | right | right |
| P - RA | +0.371 [+0.315, +0.427] | -0.317 | +5.5 % [-0.008, +0.076] ns | WRONG | right |
| P - M | +0.145 [+0.074, +0.210] | -0.390 | -21.7 % [-0.238, -0.130] | right | right |
| R - RA | +1.283 [+1.219, +1.346] | -0.179 | +201.5 % [+1.197, +1.333] | WRONG | right |
| R - M | +1.058 [+0.965, +1.141] | -0.252 | +123.8 % [+0.972, +1.120] | WRONG | right |
| RA - M | -0.225 [-0.295, -0.158] | -0.073 | -25.8 % [-0.259, -0.182] | right | right |

kappa, medians over the MLPs of blocks 2 to 26: probed at the assembled gap; from the weights in the metric iso; kappa_Q on the law's own gap; kappa of Q in iso; clean metric; median absolute difference to the probe of iso, of kappa_Q; D probed, D iso; Y probed:

| candidate | probed | iso | Q, law's gap | Q in iso | clean | median abs diff iso | median abs diff Q | D probed | D iso | Y probed | D probed / clean error (validation) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.147 | 0.155 | 1.147 | 0.99 |
| P | 0.149 | 0.154 | 0.146 | 0.148 | 0.150 | 0.002 | 0.002 | 0.150 | 0.154 | 0.845 | 1.01 |
| R | 0.149 | 0.145 | 0.149 | 0.145 | 0.150 | 0.004 | 0.000 | 0.149 | 0.145 | 0.851 | 1.00 |
| RA | 0.325 | 0.354 | 0.325 | 0.354 | 0.150 | 0.029 | 0.000 | 0.325 | 0.354 | 0.675 | 1.91 |
| M | 0.210 | 0.213 | 0.177 | 0.184 | 0.148 | 0.010 | 0.028 | 0.207 | 0.209 | 0.790 | 1.36 |

Rank correlation with the measured joint over the candidates (Spearman), predictors that need NO pass a candidate: Frobenius error -0.30, kappa iso +0.10, kappa clean +0.60, D iso -0.50, Y iso -0.10, leftover tr S -0.30, held-out r2 +0.30; with one pass a candidate: K0 +0.90, LW +1.00; with 12.5 passes a candidate: PS +0.50.

## Level 1, the sign code's clean error (STRESS)

| candidate | clean error: target (median), reached on train, read on validation | kappa from the weights: pinned (iso) | kappa probed | joint KL, nat [se %] | LW | K0 | PS | C-best | top-1 agreement %: measured, LW | excess CE, nat: measured, LW |
|---|---|---|---|---|---|---|---|---|---|---|
| N noise | 0.428, 0.4284, 0.4270 | 0.000 (0.000) | 0.000 | 1.3875 [2.2] | 1.3806 (-0.5 %) | 1.6566 (+19.4 %) | 1.0477 (-24.5 %) | 1.4084 (+1.5 %) | 49.43, 49.22 | 1.3654, 1.3596 |
| P pruning | 0.428, 0.4284, 0.4273 | 0.439 (0.439) | 0.416 | 3.1395 [1.6] | 3.1951 (+1.8 %) | 8.9448 (+184.9 %) | 1.3424 (-57.2 %) | 1.8046 (-42.5 %) | 25.60, 26.92 | 3.0710, 3.1225 |
| R SVD rank cut | 0.428, 0.4281, 0.4283 | 0.422 (0.422) | 0.424 | 6.0144 [0.7] | 6.0142 (-0.0 %) | 20.8748 (+247.1 %) | 1.4853 (-75.3 %) | 1.9967 (-66.8 %) | 1.00, 1.00 | 5.9577, 5.9576 |
| S sign code | 0.428, 0.4284, 0.4303 | 0.335 (0.335) | 0.354 | 5.3642 [1.6] | 5.4760 (+2.1 %) | 11.0413 (+105.8 %) | 1.2667 (-76.4 %) | 1.7028 (-68.3 %) | 14.73, 13.33 | 5.3446, 5.4420 |
| RA act.-aware rank cut | 0.428, 0.4282, 0.4526 | 0.676 (0.737) | 0.676 | 2.1971 [2.1] | 2.1971 (-0.0 %) | 6.4161 (+192.0 %) | 1.7291 (-21.3 %) | 2.3244 (+5.8 %) | 34.13, 34.14 | 2.1047, 2.1047 |
| M neuron deletion | 0.428, 0.4282, 0.4320 | 0.450 (0.539) | 0.498 | 2.4513 [2.6] | 2.5984 (+6.0 %) | 8.0519 (+228.5 %) | 1.8235 (-25.6 %) | 2.4513 (+0.0 %) | 37.00, 36.00 | 2.3762, 2.5241 |

Signed KL error, %, three statistics (sealed mean over the 32 windows / window median of the ratio / means without the joint's largest window), standard error of the first over windows in brackets:

| candidate | LW | K0 | PS | C-best | C-ext1.135 | C-ext.623 | SUP | SUPpre | LS |
|---|---|---|---|---|---|---|---|---|---|
| N | -0.5 [0.4] / -0.6 / -0.5 | +19.4 [0.9] / +19.1 / +19.7 | -24.5 [1.2] / -24.5 / -25.2 | +1.5 [1.4] / +1.5 / +0.5 | -14.3 [1.3] / -14.3 / -15.1 | -53.0 [0.7] / -53.0 / -53.4 | +195.7 [8.3] / +186.7 / +194.2 | +83.7 [3.3] / +82.7 / +83.2 | +152.9 [3.4] / +148.8 / +153.6 |
| P | +1.8 [0.4] / +1.3 / +1.8 | +184.9 [3.0] / +185.4 / +185.6 | -57.2 [1.1] / -57.3 / -57.3 | -42.5 [0.9] / -42.6 / -42.6 | -51.5 [1.2] / -51.5 / -51.5 | -73.4 [0.7] / -73.4 / -73.4 | +130.3 [6.3] / +135.6 / +130.1 | +51.0 [2.9] / +47.5 / +51.2 | +55.0 [1.6] / +55.5 / +55.5 |
| R | -0.0 [0.0] / -0.0 / -0.0 | +247.1 [3.2] / +248.3 / +248.2 | -75.3 [0.7] / -74.9 / -75.2 | -66.8 [0.8] / -66.3 / -66.7 | -72.0 [0.8] / -71.5 / -71.9 | -84.6 [0.5] / -84.4 / -84.6 | +10.6 [4.0] / +10.4 / +10.8 | +24.6 [1.9] / +26.8 / +25.2 | +56.6 [1.2] / +55.3 / +57.0 |
| S | +2.1 [0.7] / +2.2 / +2.2 | +105.8 [3.2] / +108.7 / +107.3 | -76.4 [0.8] / -76.4 / -76.1 | -68.3 [0.9] / -68.3 / -67.8 | -73.2 [0.9] / -73.2 / -72.8 | -85.3 [0.5] / -85.3 / -85.1 | +3.7 [3.5] / +1.5 / +4.7 | +21.9 [2.5] / +22.1 / +23.4 | +28.5 [1.4] / +28.1 / +28.9 |
| RA | -0.0 [0.0] / -0.0 / -0.0 | +192.0 [3.5] / +188.7 / +191.7 | -21.3 [2.1] / -20.2 / -21.2 | +5.8 [1.6] / +7.2 / +5.9 | -10.7 [2.3] / -9.5 / -10.6 | -51.0 [1.3] / -50.3 / -50.9 | +315.8 [11.5] / +317.2 / +314.7 | +183.8 [4.0] / +184.2 / +184.0 | -0.1 [1.0] / -0.9 / -0.4 |
| M | +6.0 [0.4] / +6.0 / +6.2 | +228.5 [3.1] / +228.4 / +229.3 | -25.6 [1.5] / -25.2 / -25.0 | +0.0 [0.5] / +0.5 / +0.8 | -15.6 [1.7] / -15.1 / -14.9 | -53.7 [1.0] / -53.4 / -53.3 | +322.9 [11.1] / +314.2 / +325.9 | +207.4 [6.2] / +204.8 / +208.8 | +48.5 [1.8] / +47.6 / +48.5 |
| mean absolute (sealed statistic) | **1.73** | **162.95** | **46.72** | **30.81** | **39.53** | **66.81** | **163.18** | **95.40** | **56.96** |
| mean absolute (window median) | 1.68 | 163.08 | 46.43 | 31.06 | 39.20 | 66.63 | 160.92 | 94.68 | 56.05 |

The joint by window, nat: N median 1.402, mean 1.387, max 1.728 (max/median 1.23); P median 3.150, mean 3.139, max 3.599 (max/median 1.14); R median 6.022, mean 6.014, max 6.643 (max/median 1.10); S median 5.319, mean 5.364, max 6.587 (max/median 1.24); RA median 2.202, mean 2.197, max 2.772 (max/median 1.26); M median 2.541, mean 2.451, max 2.935 (max/median 1.16).

Factors, value [window standard error, joint and sum resampled together]:

| candidate | k = ln(J/PS) | u = ln PS | J / PS | K0 / PS | J / K0 | LW / K0 | SUP / K0 | J / SUP | SUPpre / K0 | J / SUPpre |
|---|---|---|---|---|---|---|---|---|---|---|
| N | +0.281 | +0.047 | 1.324 [0.021] | 1.581 [0.030] | 0.838 [0.007] | 0.833 [0.007] | 2.477 [0.063] | 0.338 [0.009] | 1.539 [0.024] | 0.544 [0.010] |
| P | +0.850 | +0.294 | 2.339 [0.058] | 6.663 [0.171] | 0.351 [0.004] | 0.357 [0.003] | 0.808 [0.022] | 0.434 [0.012] | 0.530 [0.009] | 0.662 [0.013] |
| R | +1.399 | +0.396 | 4.049 [0.122] | 14.054 [0.416] | 0.288 [0.003] | 0.288 [0.003] | 0.319 [0.012] | 0.904 [0.033] | 0.359 [0.006] | 0.802 [0.013] |
| S | +1.443 | +0.236 | 4.235 [0.141] | 8.717 [0.243] | 0.486 [0.008] | 0.496 [0.007] | 0.504 [0.016] | 0.964 [0.033] | 0.592 [0.010] | 0.820 [0.017] |
| RA | +0.240 | +0.548 | 1.271 [0.033] | 3.711 [0.119] | 0.342 [0.004] | 0.342 [0.004] | 1.424 [0.040] | 0.241 [0.007] | 0.972 [0.014] | 0.352 [0.005] |
| M | +0.296 | +0.601 | 1.344 [0.028] | 4.416 [0.090] | 0.304 [0.003] | 0.323 [0.003] | 1.287 [0.029] | 0.236 [0.006] | 0.936 [0.014] | 0.325 [0.007] |

Spread over the candidates: sd of k 0.565, range 1.204; sd of u 0.206, range 0.554.

Pairs (a - b): dk [interval at 1 - .05/pairs], du, relative joint difference [95 % interval of J_a - J_b, nat], what each predictor does:

| pair | dk | du | dJ | PS | LW |
|---|---|---|---|---|---|
| N - P | -0.569 [-0.614, -0.526] | -0.248 | -55.8 % [-1.813, -1.691] | right | right |
| N - R | -1.118 [-1.186, -1.058] | -0.349 | -76.9 % [-4.711, -4.547] | right | right |
| N - S | -1.162 [-1.234, -1.088] | -0.190 | -74.1 % [-4.137, -3.828] | right | right |
| N - RA | +0.041 [-0.008, +0.087] ns | -0.501 | -36.9 % [-0.890, -0.734] | right | right |
| N - M | -0.015 [-0.058, +0.032] ns | -0.554 | -43.4 % [-1.159, -0.965] | right | right |
| P - R | -0.549 [-0.594, -0.505] | -0.101 | -47.8 % [-2.980, -2.771] | right | right |
| P - S | -0.594 [-0.652, -0.528] | +0.058 | -41.5 % [-2.363, -2.097] | WRONG | right |
| P - RA | +0.610 [+0.578, +0.646] | -0.253 | +42.9 % [+0.875, +1.010] | WRONG | right |
| P - M | +0.554 [+0.507, +0.607] | -0.306 | +28.1 % [+0.615, +0.761] | WRONG | right |
| R - S | -0.045 [-0.097, +0.011] ns | +0.159 | +12.1 % [+0.500, +0.802] | right | right |
| R - RA | +1.159 [+1.110, +1.209] | -0.152 | +173.7 % [+3.723, +3.917] | WRONG | right |
| R - M | +1.103 [+1.037, +1.182] | -0.205 | +145.4 % [+3.434, +3.697] | WRONG | right |
| S - RA | +1.204 [+1.132, +1.269] | -0.311 | +144.1 % [+3.046, +3.291] | WRONG | right |
| S - M | +1.147 [+1.065, +1.232] | -0.364 | +118.8 % [+2.793, +3.045] | WRONG | right |
| RA - M | -0.056 [-0.099, -0.009] | -0.053 | -10.4 % [-0.322, -0.184] | right | right |

kappa, medians over the MLPs of blocks 2 to 26: probed at the assembled gap; from the weights in the metric iso; kappa_Q on the law's own gap; kappa of Q in iso; clean metric; median absolute difference to the probe of iso, of kappa_Q; D probed, D iso; Y probed:

| candidate | probed | iso | Q, law's gap | Q in iso | clean | median abs diff iso | median abs diff Q | D probed | D iso | Y probed | D probed / clean error (validation) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.000 | 0.424 | 0.431 | 1.423 | 0.99 |
| P | 0.416 | 0.439 | 0.413 | 0.434 | 0.423 | 0.008 | 0.006 | 0.420 | 0.438 | 0.583 | 0.98 |
| R | 0.424 | 0.422 | 0.424 | 0.422 | 0.428 | 0.008 | 0.000 | 0.424 | 0.422 | 0.576 | 0.99 |
| S | 0.354 | 0.335 | 0.347 | 0.334 | 0.357 | 0.008 | 0.007 | 0.425 | 0.412 | 0.736 | 0.99 |
| RA | 0.676 | 0.737 | 0.676 | 0.737 | 0.428 | 0.067 | 0.000 | 0.676 | 0.737 | 0.324 | 1.49 |
| M | 0.498 | 0.539 | 0.450 | 0.500 | 0.421 | 0.058 | 0.018 | 0.490 | 0.538 | 0.497 | 1.13 |

Rank correlation with the measured joint over the candidates (Spearman), predictors that need NO pass a candidate: Frobenius error -0.03, kappa iso -0.09, kappa clean +0.26, D iso -0.60, Y iso +0.09, leftover tr S -0.43, held-out r2 +0.43; with one pass a candidate: K0 +1.00, LW +1.00; with 12.5 passes a candidate: PS +0.09.

## The theorists' sealed numbers, scored on these arms
**Recipe, section 4 (A-weights; level 1 is his design).** kappa probed, median over MLPs, against his value and kill interval: noise .000 for .000 [-.02, .02]; sign .354 for .35 [.29, .41]; SVD rank cut .424 for .41 [.34, .48]; pruning .416 for .43 [.36, .50]; deletion .498 for .52 [.44, .62]; activation-aware cut .676 for .71 [.58, .86]: 6 of 6 inside. Order RA > M > R > P > S > N: his kill does not apply (he did not predict pruning against rank; they come out .008 apart, rank above). chi = kappa / D: 0, .83, 1.00, .99, 1.02, 1.00 for his 0, .83, 1.00, 1.01, 1.01, 1.00. Y: 1.42, .72, .58, .59, .49, .32 for his 1.42, .72, .59, .57, .47, .29. Response distortion over clean error (validation): .99, .99, .99, .98, 1.13, 1.49 for his 1.0, .96, .98, 1.04, 1.2 to 1.3, 1.7 to 1.9: the last two are below his ranges. V1's kappa_Q within .04 of the probe on sign, pruning, rank (.007, .006, .000) and within .08 on deletion and RA (.018, .000): holds.
J1 (joint / K0): noise the highest, .838 in [.7, 1.3]; sign .486 in [.3, .8]; pruning .351, rank .288, deletion .304 in [.2, .7]; RA .342 in [.1, .6]. NOT killed; one of its statements is false: RA is not the lowest (rank and deletion are lower). J2 (largest over smallest joint / PS at least 1.5): 3.33, holds. J3 (V1 within 15 % on rank, RA, deletion, pruning, sign): 5 of 5, holds. His fair rival C1 = 1.135 x plain sum: mean absolute error 39.5 % at level 1, 25.4 % at level 2.
**PREDICTIONS-KL.md (A-weights, a8e04ff1, opened after my seals and after both assemblies).** His V1 numbers (8 windows of 512, ridge .01) against my measured joints, level 1: noise 1.30 for 1.388 (-6.3 %), RA 2.03 for 2.197 (-7.6 %), deletion 2.49 for 2.451 (+1.6 %), pruning 3.04 for 3.140 (-3.2 %), rank 5.66 for 6.014 (-5.9 %), sign 6.09 for 5.364 (+13.5 %): 6 of 6 within 15 %. K1 (noise lowest) holds; K2 (rank and sign the two highest) holds; K3 (within 25 % on 4 of 6) holds, 6 of 6; K4 (K0 too high by 1.6 or more on RA, deletion, pruning, rank: 2.92, 3.28, 2.85, 3.47; under 1.5 on noise: 1.19) holds, 5 of 5; K5 (top-1: noise above .40, rank under .15: .494, .010) holds.
**G-general (8ea84bb0 and 95bd51f8, opened after my seals).** His arms are not mine (28 MLPs, 50 % magnitude pruning, rank 512, deletion of 50 % of the neurons by column norm, 4 windows of 512); the coordinator asked for his numbers scored on my table.
- B3, the factor joint / sum: noise .97, kill outside [.80, 1.20]: 1.151 at level 2 (inside), 1.324 at level 1 (outside). Magnitude pruning .93, "sub-additive", kill outside [.75, 1.10]: 1.656 and 2.339, KILLED, and the side is the other one. Rank cut .85, kill outside [.60, 1.10]: 4.124 and 4.049, KILLED. Deletion, "C > 1.3 and R > 1.3": C = K0 / PS 3.48 and 4.42, R = K0 / joint 2.43 and 3.29: holds.
- B1, |SUP / K0 - 1| <= .25 on noise, pruning, rank: SUP / K0 = 1.69, .66, .13 at level 2 and 2.48, .81, .32 at level 1: 0 of 3 and 1 of 3; two of three beyond .50 at both levels: KILLED.
- B2, joint / SUP below 1 on rank and deletion, in [.85, 1.15] on noise: 1.86, .47, .55 at level 2; .90, .24, .34 at level 1: KILLED by noise at both levels (outside [.7, 1.3]), and by rank at level 2.
- SUPpre (the same superposition taken before the last norm; UNSEALED proposal of the same author): SUPpre / K0 = 1.42, .51, .22, .93, .85 (N, P, R, RA, M) at level 2 and 1.54, .53, .36, .59 (S), .97, .94 at level 1; joint / SUPpre = .66, .82, 1.14, .39, .48 and .54, .66, .80, .82 (S), .35, .33. Nearer K0 than SUP on noise (1.42 for 1.69) and on rank (.22 for .13), further on pruning (.51 for .66); neither is within .25 of K0 on noise, pruning or rank. As a predictor of the joint its mean absolute error is 69.6 % at level 2 and 95.4 % at level 1 (SUP: 98.3 and 163.2).

## What does not hold, and what is weaker than it looks
1. **No saving.** One pass of the network on the 32 windows = 56 group passes. Assembling a candidate: 1 pass (*measured* about 12 s with its probes). LW: the shared statistics pass on the train windows (61 s), the map on CPU (about 55 s a candidate at 2 threads for 26 MLPs), then 1 pass of the ORIGINAL on the law's displaced stream a draw (7.6 s; the two draws differ by .1 to .7 %, one is enough). K0: 1 pass. LS: 1 pass. Plain sum, C-best, C-ext, SUP, SUPpre: the 26 single-block passes, 702 group passes = 12.5 passes a candidate (*measured* 101 s a candidate at level 2), and C-best needs every joint besides. kappa, D, Y from the weights: no pass a candidate, and they do not give the KL. So every predictor that orders the classes costs at least a direct measurement; the cheapest rival to assembling is assembling.
2. **Two of the candidates are identities for the law.** R and RA: LW equals the joint to 1e-4 by algebra. They count in L1, L2, L3, L6 as sealed; the sharpened lines without them (L1s, L2s, L6s) hold too.
3. **For a writer change the law is near the assembled pass by construction.** Exactly, I = -Q G + M [a(h+d) - a(h)], M = L + Q W (recipe 3.1). V1 keeps -Q G and replaces the second term by rho eps plus a Gaussian of the leftover's covariance. The 0.0 to 8.0 % read here is the price of that replacement on writers of MLPs. It says nothing on gate, up or attention, where no such identity exists and where V1 was at 3.3 % on ten containers (journal 255).
4. **Equal clean error is equal on the train windows only.** On validation the activation-aware rank cut reads .1705 for .15 at level 2 and .4526 for .4282 at level 1 (+14 % and +6 %): it is fitted on the train Gram. Deletion +1.8 % and +0.9 %. The three others within .6 %. Worst miss of the target on train, any MLP: .22 % (level 2), .26 % (level 1).
5. **The levels are high.** Level 2's joints are .39 to 1.89 nat (top-1 agreement 71 to 42 %); level 1's 1.39 to 6.01 nat, and two of its models no longer predict text (top-1 agreement 1.0 % for the SVD rank cut, 14.7 % for the sign code). No level in the range of the lab's products (a few hundredths of nat a block) was run.
6. **The external constants.** 1.135 x PS: 25.4 and 39.5 % of mean absolute error; .623 x PS: 59.0 and 66.8 %. C-best's constant is 1.151 (level 2) and 1.344 (level 1), fitted on the candidates themselves.
7. **K0 orders almost as well as the law** (Spearman .90 and 1.00) at the same price, and is 7 to 304 % too high on the level. Its one inversion at level 2 is pruning against RA, a pair the joint does not separate (5.5 %, interval [-.008, +.076] nat).
8. **Not explained.** Why the SVD rank cut's clean errors add up to 16.7 times their plain sum when carried together (pruning 4.0, noise 1.2) at the same clean error and the same lost response. One supposition was tested on the weights after the measurements and FAILS: the share of the clean error that is a constant offset over tokens is .09 for the rank cut against .07 for pruning and .06 for noise (level 2, *computed*, posthoc_meanshare.json). I have no measured cause.

## What I could not check
- Phase 2 of the lines (equalised plain sums) was NOT run. It was declared optional. Level 2 already holds pairs with near sums and far joints (R against RA: sums .459 and .549, joints 1.89 and .63), the GPU was shared with jobs pushed back for this run, and the Grams it needs had been deleted to free disk. The plain sums are not equal: u spreads by .22 (sd) for .53 on k.
- One model, one corpus, one seed of the noise candidate, writer matrices of MLPs only. Nothing on a second family.
- The clean Grams (2.8 GB) were hashed (stats.sha256) and deleted at 00:16 when the disk fell to 3.8 GB free; stats.py regenerates them in 61 s of GPU. I did not check that a rerun reproduces them bit for bit.
- C-best is in sample by design (the rival's most favourable form); no out-of-sample constant exists for these classes other than the two external ones.

## Incidents, as they happened
- 00:00: the shared interpreter was found emptied (417 files left); my first statistics pass died at import with 0 GPU second. Rebuilt offline from the local uv cache into theory10/class/venv with the same pinned versions (venv-requirements.txt). EVERY stage of this run used theory10/class/venv; the synthetic check of build.py at 22:35 used the old one.
- 01:07: the sealed measure.py aborted at group 29 of the level-2 assembly on its own restore check (it compared the module with g = H[k+1] - H at 1e-6 |g|; g carries the float32 rounding of the stream, 2.0e-4 absolute), before any readout. measure2.py is measure.py with that one tolerance changed; measure.py is untouched, so both seals still verify. Every measured number comes from measure2.py.
- Deviations written in the lines before any number: blocks 1 to 26 (the recipe leaves block 27 original), 1,024-token windows as mask's code reads them (the order said 512), the law's ridge chosen as law.fitQ does (the recipe fixed .01).
- Code checks: from-moments fit against the literal law.fitQ on tokens (Q within 7e-5, same ridge, same r2); the algebra (W + L) a(x) against the module with its weight replaced, exact (0.0e+00) at groups 3 and 29 for every candidate.

## Files
LINES-CLASS.md and its two addenda, PREDICT-CLASS_e0.15.md, PREDICT-CLASS.md, their .sha256, clock.txt; table.csv (both levels, column `level`), table_e0.15.csv, table_level1.csv; judge_e0.15.txt, judge.txt, judge*.json; windows/*.npz (per-window values of everything); weights_table*.json (per MLP, from the weights); cbench.py, stats.py, build.py, predict.py, measure.py (sealed, aborted), measure2.py (used), judge.py, mkpredict.py; log/.

---

# LEVEL 3 (added 2026-12-29, 04:47; the sections above are not edited): clean error .05, the products' range
**L7s HOLDS and L6s HOLDS: at clean error .05 a MLP (joints .12 to .59 nat, top-1 agreement 83 to 66 %) the factor joint / plain sum still differs across the classes beyond its noise: 1.07 (noise), 1.31 (pruning), 1.46 (deletion) on the three candidates where the law is not an identity, a range of .31 in log against a threshold of .07; 1.07 to 3.10 over the five (1.06 against .07). A constant times the plain sum does NOT suffice where the products live: the best constant fitted on noise, pruning and deletion leaves 10.9 % of mean absolute error, law V1 from the weights .82 % (difference -10.0 points, paired interval [-11.8, -7.5]); over the five, 21.3 % against .49 %.**
**What fails at this level, and it is the part that concerns a choice: L5cs. Among noise, pruning and deletion the plain sum orders the three as the joint does; over the five it orders them rightly on the mean (rank correlation 1.00) and inverts one near-tie on the window median (SVD rank cut against deletion: sums 2 to 4 % apart, joints 2.1 times apart). So at the products' level the law gives the LEVEL of each class 13 to 44 times better than the best constant and changes no CHOICE among the three classes that are not identities; the price is unchanged, one pass of the original a candidate, what assembling costs.**
L4r FAILS (my sharpened line): deletion's from-weights kappa (kappa_Q on the law's gap, the pinned definition) is .064 for a probed .085, 26 % off; the iso kappa (.076) would have been 8 % off by the same statistic. L4 as sealed (within .03) holds, 5 of 5.
The factor moves with the level as well as with the class: joint / PS at clean error .05, .15, .43: noise 1.09, 1.15, 1.32; pruning 1.32, 1.66, 2.34; SVD rank cut 3.06, 4.12, 4.05; activation-aware cut 1.11, 1.14, 1.27; deletion 1.46, 1.43, 1.34 (means). K0 / PS at .05: 1.12, 1.59, 3.77, 1.97, 2.07; joint / K0: .97, .83, .81, .56, .71.
*Measured* 2026-12-29, 04:12 to 04:45 CET, Mac GPU, 13.4 min of GPU (statistics 42 s, predictions 189 s, assembled 62 s, singles 512 s), lock released between stages, 0 dollar. Addendum 3 hashed 04:01:58 (38183e9a) before anything of level 3 existed; PREDICT-CLASS_e0.05.md hashed 04:28:20 (3be68029) before any coded pass. Sealed statistic: the WINDOW MEDIAN; the mean is beside it everywhere and gives the same verdicts except L5c (holds on the median by the near-tie above, fails on the mean). NOT blind to levels 1 and 2. Interpreter: theory10/class/venv for every stage. The rule ".08 if every LW joint is under .05 nat" did not fire (LW .12 to .59).
The regenerated Grams are bit for bit those of the first pass (106 files of 106 match stats.sha256), which also answers the open check of the first report.
No joint has a window above 1.62 times its median.

## Lines of level 3 (window median; the sharpened lines, suffix s, are the ones that count)
| line | verdict | numbers | my odds (addendum 3, then after seeing LW) |
|---|---|---|---|
| L1s LW within 15 % on 2 of N, P, M | **holds** | 3 of 3: -0.4, -0.0, +2.0 % (L1: 5 of 5) | .85, .90 |
| L2s LW orders N, P, M as the joint | **holds** | N < P < M; over five Spearman 1.00 (PS .90 on medians, 1.00 on means; K0 1.00) | .75, .90 |
| L3s top-1 gap within 3 points on 2 of N, P, M | **holds** | 3 of 3: +0.20, -0.29, +0.10 point | .90, .95 |
| L4 from-weights kappa within .03 on 5 of 5 | **holds** | .000, .001, .002, .000, .022 | .90, .95 |
| L4r the same within 15 % of the probed kappa on P, R, RA, M | **FAILS** | 1.2, 3.5, 0.0, 26.0 %: deletion out | .50, .50 |
| L5s a pair among N, P, M with factors separated | **holds** | 3 of 3 at 1 - .05/3 (L5: 8 of 10) | .85, .80 |
| L5cs a pair among N, P, M that PS orders wrongly, joints separated | **FAILS** | none: PS orders N < P < M as the joint | .15, .10 |
| L5c the same over the five | holds on the median (R against M), FAILS on the mean (no pair) | sums of R and M: medians .182 and .185, means .192 and .185; joints .573 and .269 | .70, .40 |
| L6s LW's mean absolute error under C-best's on N, P, M | **holds** | .82 against 10.86 %, [-11.75, -7.52] (mean statistic: 1.36 against 10.36 %, [-10.77, -7.23]) | .75, .70 |
| L6 the same over five | **holds** | .49 against 21.32 %, [-22.06, -19.06] | .85, - |
| L7s THE NEW KILL LINE: range of k over N, P, M above 2.5 sqrt(2) x max(window se of a k, the law's differential error) | **holds** | .311 against .067 (se .019, differential error .013); joint / PS 1.07 to 1.46 | .75, .70 |
| L7 the same over five | **holds** | 1.061 against .073; joint / PS 1.07 to 3.10 | .90, .90 |

## Table of level 3
| candidate | clean error: reached on train, read on validation | kappa from the weights: pinned (iso) | kappa probed | joint KL, nat: window median, mean, max | LW: median error (mean) | K0 | PS | C-best | C-best refitted on N, P, M | top-1 agreement %: measured, LW | excess CE, nat: measured, LW |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N noise | 0.0500, 0.0497 | 0.000 (0.000) | 0.000 | 0.1209, 0.1232, 0.1953 | -0.4 % [0.4] (-0.5) | +2.8 % [0.7] (+2.8) | -6.7 % [1.3] (-7.9) | +4.0 % [3.3] (+2.4) | +22.1 % [2.6] | 82.86, 82.95 | 0.1152, 0.1163 |
| P pruning | 0.0500, 0.0496 | 0.050 (0.050) | 0.049 | 0.1615, 0.1634, 0.2327 | -0.0 % [0.4] (+0.5) | +20.0 % [1.0] (+20.6) | -23.6 % [1.4] (-24.3) | -14.8 % [3.2] (-15.8) | -0.0 % [0.1] | 79.91, 79.64 | 0.1522, 0.1547 |
| R SVD rank cut | 0.0500, 0.0496 | 0.046 (0.046) | 0.048 | 0.5727, 0.5876, 0.9121 | -0.0 % [0.0] (-0.0) | +25.0 % [3.0] (+23.4) | -67.7 % [0.8] (-67.3) | -64.0 % [1.5] (-63.6) | - | 65.60, 65.60 | 0.5696, 0.5696 |
| RA act.-aware rank cut | 0.0500, 0.0600 | 0.128 (0.139) | 0.128 | 0.2069, 0.2027, 0.2923 | +0.0 % [0.0] (+0.0) | +70.0 % [6.0] (+77.4) | -10.3 % [1.9] (-10.1) | -0.0 % [2.2] (+0.0) | - | 79.36, 79.36 | 0.1714, 0.1714 |
| M neuron deletion | 0.0500, 0.0514 | 0.064 (0.076) | 0.085 | 0.2688, 0.2695, 0.3865 | +2.0 % [1.3] (+3.1) | +36.1 % [2.8] (+41.9) | -31.6 % [1.6] (-31.4) | -23.8 % [3.3] (-23.7) | -10.5 % [2.7] | 75.79, 75.93 | 0.2430, 0.2467 |

KL in nat, means over the 32 windows: N joint 0.1232, LW 0.1226, K0 0.1266, PS 0.1135; P joint 0.1634, LW 0.1642, K0 0.1971, PS 0.1237; R joint 0.5876, LW 0.5876, K0 0.7251, PS 0.1922; RA joint 0.2027, LW 0.2027, K0 0.3597, PS 0.1823; M joint 0.2695, LW 0.2779, K0 0.3824, PS 0.1848.

Window-median KL error, %, [standard error over windows] (mean-statistic error in brackets after):

| candidate | LW | K0 | PS | C-best | C-ext1.135 | C-ext.623 | SUP | SUPpre | LS |
|---|---|---|---|---|---|---|---|---|---|
| N | -0.4 [0.4] (-0.5) | +2.8 [0.7] (+2.8) | -6.7 [1.3] (-7.9) | +4.0 [3.3] (+2.4) | +5.9 [1.5] (+4.5) | -41.9 [0.8] (-42.6) | +23.0 [2.5] (+27.9) | +16.8 [1.7] (+20.8) | +9.5 [1.1] (+10.0) |
| P | -0.0 [0.4] (+0.5) | +20.0 [1.0] (+20.6) | -23.6 [1.4] (-24.3) | -14.8 [3.2] (-15.8) | -13.2 [1.6] (-14.1) | -52.4 [0.9] (-52.8) | +22.2 [2.0] (+23.7) | +8.3 [0.8] (+9.9) | +7.5 [0.6] (+7.7) |
| R | -0.0 [0.0] (-0.0) | +25.0 [3.0] (+23.4) | -67.7 [0.8] (-67.3) | -64.0 [1.5] (-63.6) | -63.4 [0.9] (-62.9) | -79.9 [0.5] (-79.6) | -39.9 [1.7] (-40.0) | -13.5 [2.5] (-14.7) | +11.0 [2.8] (+8.5) |
| RA | +0.0 [0.0] (+0.0) | +70.0 [6.0] (+77.4) | -10.3 [1.9] (-10.1) | -0.0 [2.2] (+0.0) | +1.8 [2.2] (+2.0) | -44.1 [1.2] (-44.0) | +77.1 [6.5] (+94.0) | +76.5 [5.1] (+86.3) | +25.6 [4.7] (+26.3) |
| M | +2.0 [1.3] (+3.1) | +36.1 [2.8] (+41.9) | -31.6 [1.6] (-31.4) | -23.8 [3.3] (-23.7) | -22.4 [1.8] (-22.2) | -57.4 [1.0] (-57.3) | +30.1 [4.4] (+36.0) | +39.7 [2.9] (+40.9) | +10.9 [3.2] (+16.9) |
| mean absolute, five | **0.49** (0.82) | **30.79** (33.21) | **27.96** (28.21) | **21.32** (21.11) | **21.34** (21.14) | **55.12** (55.27) | **38.43** (44.31) | **30.96** (34.50) | **12.93** (13.88) |
| mean absolute, N, P, M | **0.82** | **19.62** | **20.61** | **10.86** | **13.84** | - | **25.06** | **21.60** | **9.34** |

Factors by window median [window standard error]:

| candidate | k = median ln(J/PS) | u = median ln PS | J / PS | K0 / PS | J / K0 | LW / K0 | SUP / K0 | J / SUP | SUPpre / K0 | J / SUPpre |
|---|---|---|---|---|---|---|---|---|---|---|
| N | +0.069 [0.014] | -2.192 | 1.072 [0.015] | 1.111 [0.012] | 0.973 [0.007] | 0.967 [0.006] | 1.204 [0.026] | 0.813 [0.016] | 1.137 [0.017] | 0.856 [0.012] |
| P | +0.269 [0.019] | -2.101 | 1.308 [0.025] | 1.561 [0.028] | 0.833 [0.007] | 0.831 [0.006] | 1.015 [0.011] | 0.819 [0.013] | 0.903 [0.007] | 0.923 [0.007] |
| R | +1.131 [0.024] | -1.704 | 3.097 [0.073] | 3.829 [0.091] | 0.800 [0.020] | 0.800 [0.020] | 0.477 [0.012] | 1.663 [0.048] | 0.697 [0.015] | 1.156 [0.034] |
| RA | +0.108 [0.021] | -1.740 | 1.114 [0.024] | 1.985 [0.104] | 0.588 [0.020] | 0.588 [0.020] | 1.072 [0.035] | 0.565 [0.020] | 1.035 [0.022] | 0.567 [0.016] |
| M | +0.380 [0.023] | -1.686 | 1.462 [0.034] | 2.003 [0.050] | 0.735 [0.015] | 0.753 [0.014] | 0.959 [0.041] | 0.769 [0.025] | 0.985 [0.026] | 0.716 [0.015] |

Pairs (a - b), window-median statistic: dk [interval at 1 - .05/10], du, relative difference of the joints [95 % interval of the difference of medians, nat]:

| pair | dk | du | dJ | PS | LW |
|---|---|---|---|---|---|
| N - P | -0.200 [-0.267, -0.136] | -0.091 | -25.1 % [-0.0498, -0.0340] | right | right |
| N - R | -1.061 [-1.126, -0.978] | -0.488 | -78.9 % [-0.5180, -0.4077] | right | right |
| N - RA | -0.039 [-0.091, +0.028] ns | -0.452 | -41.6 % [-0.1033, -0.0649] | right | right |
| N - M | -0.311 [-0.375, -0.213] | -0.505 | -55.0 % [-0.1790, -0.1158] | right | right |
| P - R | -0.862 [-0.924, -0.768] | -0.397 | -71.8 % [-0.4769, -0.3685] | right | right |
| P - RA | +0.160 [+0.099, +0.230] | -0.361 | -21.9 % [-0.0639, -0.0230] | right | right |
| P - M | -0.111 [-0.177, +0.011] ns | -0.415 | -39.9 % [-0.1397, -0.0749] | right | right |
| R - RA | +1.022 [+0.924, +1.086] | +0.036 | +176.8 % [+0.3166, +0.4321] | right | right |
| R - M | +0.751 [+0.653, +0.845] | -0.018 | +113.1 % [+0.2493, +0.3640] | WRONG | right |
| RA - M | -0.271 [-0.346, -0.171] | -0.053 | -23.0 % [-0.0874, -0.0394] | right | right |

## What does not hold at level 3
1. **No choice changes among the classes that count.** L5cs fails: the plain sum orders noise, pruning and deletion rightly, and the five rightly on means. The one inverted pair on medians (R against M) is a near-tie of the sums; the law orders it, and so does K0, at one pass each.
2. **The law's price is still a pass.** LW, K0, LS: one pass of the original a candidate; PS and its constants: 12.5 passes; assembling: one pass. Nothing here is cheaper than measuring.
3. **L4r fails**: for deletion the map's kappa on the law's gap is 26 % away from the probed kappa (.064 for .085; median absolute difference over the MLPs over the probed median); the same statistic reads 13 % at level 2 (.177 for .210) and 4 % at level 1 (.450 for .498). The relative gap grows as the level falls. The KL does not suffer from it (LW +2.0 % on deletion).
4. **Equal clean error on validation**: the activation-aware cut reads .0600 for .05 (+20 %; +14 % at level 2, +6 % at level 1); deletion .0514; the three others .0496 to .0497. Worst miss of the target on train: .45 % (SVD rank cut, one MLP).
5. **The three scalars are no longer far off**: LS reads +7.5 to +25.6 % (9.3 % of mean absolute error on N, P, M, 12.9 % over five) where it was 28 to 125 % too high at level 2. At small error kappa and D nearly give the KL; they are still 11 times worse than the map on N, P, M, and about as good as the best constant times the plain sum (10.9 %) at one pass instead of 12.5.
6. **K0 is a fair predictor here**: +2.8 to +70 % (19.6 % on N, P, M), same order as the joint, one pass.
7. **SUP and SUPpre** as stand-ins for K0: SUP / K0 = 1.20, 1.02, .48, 1.07, .96 (N, P, R, RA, M); SUPpre / K0 = 1.14, .90, .70, 1.04, .99. Within .25 of K0 on four of five for both; the SVD rank cut is the exception (.48 and .70). The general-theorem mathematician's B1 (SUP within .25 of K0 on noise, pruning, rank) reads 2 of 3 at this level and is not killed here (it was killed at levels 1 and 2); his B3 factors: noise .97 for 1.09 (inside), pruning .93 for 1.32 (outside [.75, 1.10], the other side), rank cut .85 for 3.06 (outside), deletion's line (K0 / PS and K0 / joint above 1.3: 2.07 and 1.42) holds.
8. **Not explained, still**: why the SVD rank cut's joint is 3.1 times its plain sum at an error where noise's is 1.07.

## Disk
Deleted after level 3, hashes kept: the Grams (stats.sha256, verified identical on regeneration), the candidate matrices of levels 1, 2 and 3 (weights_manifest*.json hold the sha256 of every matrix), the fits (fits.sha256). Kept: windows/*.npz (per-window values of everything), weights_table*.json, the code, the logs, the venv (.9 GB).
