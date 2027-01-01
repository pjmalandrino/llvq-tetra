# synth2: is the memory of law v3 a fact about LLMs or about our 1-bit containers? (2026-12-26 to 27)
Labels: measured / computed / post hoc. Mac GPU, 0 dollar, WikiText-2 validation for readings (8 windows of 1,024, positions 1::4), 32 train windows for fits, block 0's attention original, one coder seed. T trained Qwen3-0.6B-Base; G its twin at random initialisation (std .02, norms 1); R a twin with the trained variances. Every PREDICT and DEVIATION file verifies against PREDICT.sha256; clock.txt gives the times.

## Verdict in ten lines
1. The forgetting is NOT made by our containers. It is there with plain rounding at 2, 3, 4 bits and with GPTQ on the MLPs (measured).
2. "One curve c(a)" is REFUTED: lam 1.09, 1.55, 1.09 at 2, 3, 4 bits against 2.97 and 3.76 on the 1-bit containers, a ratio of 3.4 for a limit of 2.
3. What is shared is finer: for the SAME incoming error every coder gives the same memory. MLPs, six coders: spread .014 within a group, .25 across groups (post hoc).
4. v3 on the four ordinary arms: -2.2, +9.8, -13.0, -11.2 %. Its 10 % line HOLDS twice and FAILS twice. Mean 9.1 %, against 62.1 for the sum of the singles, 19.6 for v1, 14.0 with neither answer nor memory.
5. No trap of small damage: on T the sum of the singles is 53 to 76 % too low, 4 bits included. The weak arm is 2 bits, at the ceiling, where the law without memory gives +3.2 %.
6. About half of v3's miss on the hybrid is in the energy of the residual, none in its memory. With the energy the probe reads, the errors become -2.5, +15.2, -5.8, -5.8 % (post hoc).
7. On twin G, c = <g(h), g(h+d)>/|g(h)|^2 holds with no fitted number (rms .024 to .045 with rounding, .065 with our 1-bit container). On T it is too high by .1 to .2 under the inherited error.
8. The split matters (post hoc): trained MLPs follow that curve for an isotropic error (rms .02) and leave it only for the error they really inherit. Attention leaves it also in the untrained twin R.
9. Passive or active: "not separated" by the frozen rule. On T the effect has the sign opposite to active: a fresh residual that ignores the real incoming error costs 9 to 16 % LESS.
10. One trained model, one seed. A second family is the missing test (VERDICT.md).

## Frozen lines
| file | line | result |
|---|---|---|
| PREDICT-0 | one curve over rates, trained: lam ratio at most 1.5 and pooled rms at most .08, refuted over 2 or .12 | ratio 1.42, rms .137: REFUTED on the scatter |
| PREDICT-0 | the same curve covers the 1-bit containers (P2) | ratio 3.4: REFUTED |
| PREDICT-0 | the same curve covers the twin (P3) | common displacement, G .86 to 1.07, T 1.52 to 2.09: not held |
| PREDICT-0 | v3 within 10 % on every informative arm, best on average | -13.0 and -11.2: FAILS; best on average over the four arms: HOLDS |
| PREDICT-0 | direction of the displacement matters (P6) | isotropic lam .7 to .9 against 1.5 to 2.1 for the same coders under the common inherited error: HOLDS |
| PREDICT-lam | T rtn2 1.5 to 3.5; rtn3 2 to 4.5; rtn4 2 to 5; neurons and product 2 to 4; R .4 to 1.2 | 1.09, 1.55, 1.09 FAIL; 2.97, 3.76 HOLD; R rtn3 2.13 FAILS |
| PREDICT-N | N1 twin on F within .06 rms | G .079, .058, .025: FAILS at 2 bits; R .117 FAILS |
| PREDICT-N | N2 T rtn4 within .13 of F; N3 containers under F by .10; N4 containers' lam over 1.5 x rtn3's | .114; .19 and .22; 1.9 and 2.4: HOLD |
| T rtn2 | E1 E2 E3 E4 | HOLD |
| T rtn3 | E1 E2 E3 E4 E6 | HOLD, E1 by .2 point |
| T rtn4 | E1 (10 %) E7 (beats F) / E2 E3 E4 E6 | FAIL / HOLD |
| T gptqh8 | E1 E2 E6 E7 / E3 E4 | FAIL / HOLD |
| PREDICT-K | K1 rank, K2 rms, K3 joint within 15 % / K4 beats F, K5 GPTQ forgets faster | HOLD / FAIL |
| PREDICT-N2 | T1 c_N within .10 rms on the twin | G .076, .072 at 2, 3 bits HOLDS; R .122 FAILS |
| PREDICT-N2 | T2 twin's lam in 1.2 to 2.6; T3 c_N ranks no better than F on T | .93 to 1.07 FAILS; it ranks better, FAILS |
| DEVIATION-R | G1 lam under 1.5 on every arm; G2 v3 within 10 %; G3 F within .06 | rounding HOLDS, container 1.55 FAILS; +4.8, +11.4, +3.9 FAILS on two of four; FAILS at 2 bits and on the container |
| PREDICT-PA | rule | NOT SEPARATED on the three arms (section PA) |
| PREDICT-FA | FA1 r under frozen pattern .85 to 1.05, down at least .10; FA3 rho up by .15; FA4 neurons within .10 | HOLD |
| PREDICT-FA | FA2 the drop is largest in the last third | .118, .137, .135: FAILS |

## PA: passive or active
Verdict in one line: **not separated by the frozen rule; no support for active, the sign on the trained network is the reverse.**
The fresh part w of the residual (orthogonal to the old residual) is replaced by one read on a mismatched displacement, with energy and memory unchanged at every position. Changes in percent of the assembled KL, standard error over windows.
| | T, 1-bit neurons (1.169 nat) | T, GPTQ hybrid (2.379) | G, 2 bits (.221) | passive | active |
|---|---|---|---|---|---|
| w from another position | -9.5 (.9) | -12.5 (2.3) | +.6 (1.5) | 0 | + |
| w from another window | -10.3 (1.1) | -15.9 (2.5) | +12.4 (1.4) | 0 | + |
| w Gaussian of the group's shape | -7.1 (.8) | -7.7 (1.3) | +5.0 (1.1) | 0 | + |
| whole residual, by position; by window (energy and memory change too) | +37.9; +41.7 | +16.0; +18.2 | +.3; +14.8 | | |
| slope of the OTHER errors on eps' | +3.7 (3.2) | -8.6 (4.8) | -11.4 (4.8) | floor | - |
| floor, eps' rolled, 8 draws | -.7 (.9) | +.7 (2.7) | -7.0 (1.0) | | |
| slope on w alone | +8.2 (2.0) | -.3 (5.0) | -17.0 (2.7) | | |
| slope on the original residual eps | -9.9 (3.5) | -10.0 (6.1) | +10.5 (3.1) | | |
On T the real fresh part is worse than a blind one by about a tenth of the damage. v3 draws a blind Gaussian one, and it is 8.5 and 11.2 % too low on these two arms (post hoc: the same size).
Prior work: arXiv 2609.11716 claims the active side for the RESPONSE of a trained block to inherited error, absent at random initialisation (point 153). That channel is G and Q'G here; PA leaves it untouched and speaks only of the residual.

## FA: attention pattern frozen
| arm, 27 attention groups | r now | r pattern frozen | rho now | rho frozen | c now | c frozen |
|---|---|---|---|---|---|---|
| GPTQ hybrid (3-bit rounding on attention) | 1.15 | 1.04 | .34 | .66 | .40 | .67 |
| 1-bit neurons arm (products on attention) | .95 | .97 | .50 | .76 | .45 | .71 |
On rounding the extra energy comes from the attention looking elsewhere: r falls on 26 of 27 groups. It does not follow P, the growth of the sum of squared weights (Spearman -.10, the derivation's kill line is .30). On the containers there is no extra energy to explain.

## Swap of the coder's covariance (C, derivation agent)
T, stream of T rtn3, Gaussian weight errors of equal Hessian-metric energy, S = inverse H, identity, H. 54 groups (measured).
| | c, medians | rms spread of c over S | r2 = energy ratio, medians | order inverse H > identity > H |
|---|---|---|---|---|
| all | .161, .172, .176 | .028 | 1.32, .92, .70 | 48 of 54 |
| attention | .166, .184, .143 | .030 | 1.31, 1.03, .84 | 23 of 27 |
| MLP | .140, .167, .176 | .026 | 1.33, .86, .57 | 25 of 27 |
Both of the derivation's confirm lines HOLD (c within .03, order in 80 %). The shape of the coder's error sets the energy, hardly the memory. It agrees with the hybrid's GPTQ MLPs (r 1.19 against .93 for rounded MLPs). It does not explain the hybrid's attention, which is plain rounding: see FA.

## GPTQ gate
Failed twice on attention (details in the checkpoints). The arm is a hybrid, so nothing here is a validation of full GPTQ. No sequential GPTQ was run.

## Limits
- One trained model, one seed, 8 windows. 1-bit joints were known before tonight; only the ordinary and twin arms are frozen tests.
- "Same coder-independent memory", the split MLP/attention, the re-reading and line A are post hoc.
- G predicts almost uniformly (ceiling .342 nat): its joint says little about a language model.
- c is read after removing Q g, b and a refitted Q'G, so it is the memory of what is left, not of the whole coding error.

## Joint KL
| network, arm | joint KL (measured) | S' | K0 | v1 | v3 | F lam-free | 32 train windows | S', v1, v3 spread over 5 % of the joint? | v3 within 10 %? | nearest law |
|---|---|---|---|---|---|---|---|---|---|---|
| T rtn2 | 11.0153 | 4.444 (-59.7 %) | 11.366 (+3.2 %) | 7.756 (-29.6 %) | 10.768 (-2.2 %) | 10.530 (-4.4 %) | 10.800 (-2.0 %) | yes (57 %) | yes | v3 |
| T rtn3 | 5.7627 | 1.410 (-75.5 %) | 4.643 (-19.4 %) | 5.059 (-12.2 %) | 6.327 (+9.8 %) | 6.945 (+20.5 %) | 5.974 (+3.7 %) | yes (85 %) | yes | v3 |
| T rtn4 | 0.9342 | 0.370 (-60.4 %) | 0.624 (-33.2 %) | 0.613 (-34.4 %) | 0.813 (-13.0 %) | 0.842 (-9.9 %) | 0.860 (-7.9 %) | yes (47 %) | no | F |
| T gptqh8 | 2.3787 | 1.120 (-52.9 %) | 2.383 (+0.2 %) | 2.321 (-2.4 %) | 2.111 (-11.2 %) | 2.155 (-9.4 %) | 2.590 (+8.9 %) | yes (50 %) | no | K0 |
| T neurons | 1.1693 | 1.066 (-8.8 %) | 3.658 (+212.8 %) | 1.220 (+4.3 %) | 1.070 (-8.5 %) | 1.113 (-4.8 %) |  | yes (13 %) | yes | v1 |
| T product | 1.9299 | 1.677 (-13.1 %) | 6.289 (+225.9 %) | 1.988 (+3.0 %) | 1.752 (-9.2 %) | 1.701 (-11.8 %) |  | yes (16 %) | yes | v1 |
| T mirror | 3.1188 | 1.066 (-65.8 %) | 1.938 (-37.9 %) | 1.744 (-44.1 %) | 2.915 (-6.5 %) | 2.396 (-23.2 %) |  | yes (59 %) | yes | v3 |
| T gaus | 1.8436 | 1.066 (-42.2 %) | 3.301 (+79.0 %) | 1.731 (-6.1 %) | 1.859 (+0.8 %) | 1.811 (-1.8 %) |  | yes (43 %) | yes | v3 |
| G rtn2 | 0.2206 | 0.335 (+51.8 %) | 0.434 (+96.9 %) | 0.233 (+5.8 %) | 0.231 (+4.8 %) | 0.223 (+1.1 %) | 0.220 (-0.4 %) | yes (47 %) | yes | F |
| G rtn3 | 0.0930 | 0.109 (+17.7 %) | 0.136 (+46.7 %) | 0.099 (+6.8 %) | 0.104 (+11.4 %) | 0.103 (+10.7 %) | 0.097 (+4.1 %) | yes (11 %) | no | v1 |
| G rtn4 | 0.0328 | 0.034 (+5.0 %) | 0.038 (+16.1 %) | 0.034 (+2.7 %) | 0.034 (+3.9 %) | 0.034 (+3.7 %) | 0.033 (-0.6 %) | no (2 %) | yes | v1 |
| G neurons | 0.2496 | 0.767 (+207.4 %) | 0.550 (+120.2 %) | 0.305 (+22.3 %) | 0.281 (+12.7 %) | 0.263 (+5.5 %) | 0.262 (+5.0 %) | yes (195 %) | no | F |

The 1-bit joints on T, and their v3 values, come from point 162 and were re-measured here (same numbers).

## Files
bench2/3/4.py (bench; 4 holds the fix), pred*.py (singles, laws, memory), meas*.py (refuses without the hash), lawF, lawK, lawE, rival, cN, gptq.py and gptq_all.py, surr_h.py, pa.py, fa.py, swap2.py, tab2.py, reread.py; logs in log/, arrays in d/. Fits and streams deleted (regenerable). memory.csv: turn t = |d|^2/|h|^2 is the column turn_t.

## Checkpoints
- Sat Dec 26 21:44:53 CET 2026 2 BITS SCORED (T rtn2, measured). Joint 11.015, J 11.87. S' 4.444 (-59.7 %), v1 7.756 (-29.6 %), v3 10.768 (-2.2 %), but K0 (no answer of the coded groups at all) 11.366 (+3.2 %): the arm is saturated. lam_arm 1.09, rms .18.
- Sat Dec 26 21:50:45 CET 2026 3 BITS SCORED (T rtn3, measured). Joint 5.763. S' 1.410 (-75.5 %), K0 4.643 (-19.4 %), v1 5.059 (-12.2 %), v3 6.327 (+9.8 %). E1 E2 E3 E4 E6 HOLD, E1 by .2 point. lam_arm 1.55, rms .126; true c .225, .197 against probed .226, .178.
- Sat Dec 26 21:57:04 CET 2026 Order received from the main session: GPTQ arms after 4 bits, before the random twin; restriction on writing a GPTQ lifted; adds K0, the lam-free curve and the 32-train-window assembly to the frozen files.
- Sat Dec 26 22:02:07 CET 2026 Order received: experiment PA (passive against active) after GPTQ and the random twin.
- Sat Dec 26 22:16:43 CET 2026 4 BITS SCORED (T rtn4, measured). Joint .9342. S' .370 (-60.4 %), K0 .624 (-33.2 %), v1 .613 (-34.4 %), v3 .813 (-13.0 %), lam-free F .842 (-9.9 %), 32-train-window assembly .860 (-7.9 %). E1 MISSED (over 10, under 20), E2 E3 E4 E6 HOLD, E7 FAILS.
- ONE CURVE, own displacements (measured): lam_arm rtn2 1.09, rtn3 1.55, rtn4 1.09, neurons 2.97, product 3.76, mirror 2.01, weight noise 2.21. max/min 3.4: REFUTED. At one common displacement: 1.55 (rtn3), 1.68 (rtn4), 2.09, 2.05, 2.09, 2.01; group by group c correlates .95 to .98 with that of rtn3.
- (written between 22:22 and 22:25) AT EQUAL DISPLACEMENT, CORRECTED FOR a (post hoc, measured). c on 54 groups under the stream of T rtn3, five coders (rtn3, rtn4, neurons, products, weight noise): sd across coders within a group .027 (MLP .015, attention .036); sd across groups .246, still .133 once the best curve in a is removed. The residuals from that curve correlate .94 to .98 between coders (attention .90 to .96, MLP .99 to 1.00). So the agreement is not built in by the shared a. Neurons, products and noise share one attention coding: for attention they count as one coder.
- Sat Dec 26 22:26:19 CET 2026 GPTQ GATE, FIRST TRY (8 levels): Hessian metric 192 of 192 matrices under rounding (median ratio .305), 21 of 21 under the same coder without feedback. Single-group KL FAILS: A3 .0760 against .0516, M3 .0071/.0154, A14 .0195/.0357, M14 .0032/.0083, A26 .0985/.0350, M26 .0178/.0469; block 3 and block 26 are worse. Queue stopped, no memory reading and no assembled pass on this arm.
- Sat Dec 26 22:31:47 CET 2026 GPTQ GATE, SECOND TRY, position 0 in the Hessians (ordinary GPTQ): Hessian metric 192 of 192 again (ratio .306). Single-group KL: A3 .0595 against .0516, A14 .0110/.0357, A26 .0610/.0350; M3 .0071/.0154, M14 .0032/.0083, M26 .0194/.0469. The cause was partly right (A3 .076 to .059, A26 .098 to .061) but A3 and A26 are still worse than rounding: read group by group the gate FAILS (4 of 6). Attention plus MLP of the block passes 3 of 3 but by 1 to 2 % on blocks 3 and 26; I do not use that softer reading, chosen after the numbers. OPEN FACT: GPTQ beats rounding in the Hessian metric on every attention matrix and loses in KL on two attention groups of three.
- Fallback as ordered: one hybrid arm gptqh8 = GPTQ (8 levels, position 0 included) on the MLPs, plain 3-bit rounding on attention.
- Sat Dec 26 22:43:46 CET 2026 HYBRID GPTQ SCORED (T gptqh8, measured). Joint 2.3787. S' 1.120 (-52.9 %), K0 2.383 (+.2 %), v1 2.321 (-2.4 %), v3 2.111 (-11.2 %), F 2.155 (-9.4 %), K 2.106 (-11.5 %), 32-train-window assembly 2.590 (+8.9 %). E1 MISSED, E2 E6 E7 FAIL, E3 E4 HOLD. K1 K2 K3 HOLD, K4 FAILS, K5 FAILS (MLP lam at the common displacement 1.78, rounding's 1.82, line over 2.1). True energy of the residual on attention 1.47 against 1.02 in v3.
- Sat Dec 26 22:47:06 CET 2026 c_N ON THE SCORED ARMS (post hoc, cN.log). Level: FAILS. Read-out n12, own stream: rms .12 (rtn2), .26 (rtn3), .14 (rtn4), .37 (neurons), .43 (products), always too high (bias +.11 to +.42): the group forgets faster than its inputs turn. Worse than F in rms on every arm. Rank: the pre-norm overlap alone (n1) ranks groups at .77 to .89 where F gives .31 to .67 and the lam curve .19 to .51. Dropped as a law of level, as ordered; the rank is kept as a fact.
- Sat Dec 26 22:51:43 CET 2026 RANDOM TWIN, first reading (measured, singles only): J 12.69, entropy 5.55. With 3-bit rounding S' is 315 nat, one group alone reaches 9.7: the twin amplifies any error to the ceiling. Every law will read the ceiling at 2, 3, 4 bits, so the assembled KL is uninformative there. Decision, before any assembled pass on the twin: keep rtn3 for the memory reading, and find by singles only the finer rate whose S' is between about .5 and 3; the assembled test of the twin is done at that rate.
- Sat Dec 26 22:59:17 CET 2026 Order received: re-reading of the residual as c, r, rho, new energy; then experiment FA after PA. R rtn3 c_N read: n12 rms .122, rank .70 (F .095, .74), own stream.
- Sat Dec 26 23:02:14 CET 2026 TWINS. R (trained variances) is chaotic, uninformative at any ordinary rate (S' 143 to 315 for a ceiling of 12.7): memory reading only. G (random initialisation, std .02, norms 1): ceiling J .342 nat (entropy 11.73, nearly uniform predictions); S' .335 at 2 bits, .0345 at 4 bits, that is .98 and .10 of J. DEVIATION-R2 called 4 bits negligible before J of G was read; relative to J it is not.
- RE-READING of the residual (reread.md, post hoc, from existing files). c and rho = cos are both coder-independent at the common displacement (MLP, six coders: spread within a group .014 and .025, across groups .25 and .23); r = |eps'|/|eps| is not (within .41, across .48; attention .11, .12). The single-group probe predicts all three in the assembly: Spearman over groups .90 to 1.00 for c outside 2 bits, .85 to .99 for r. THE HYBRID'S MISS IS IN v3's FORM, not in the probe: on its attention the probe reads r 1.15, the assembly has 1.21, v3's sqrt(1 + nu a) gives 1.01.
- Sat Dec 26 23:10:21 CET 2026 Order received: A (v3 with the probe's energy), P in FA, C optional. Disk was at 15 GB: fits of T mirror, product, gaus, R rtn3, the files of T_gptqa8 and the K surrogate deleted (regenerable).
- Sat Dec 26 23:24:51 CET 2026 TWIN G SCORED (measured). Joint .2206, .0930, .0328 at 2, 3, 4 bits. S' +51.8, +17.7, +5.0 %; v1 +5.8, +6.8, +2.7; v3 +4.8, +11.4, +3.9. Memory equals F at the common displacement (rms .045, .028, .024) and under isotropic displacement (.028, .021 at 3 and 4 bits); trained network .14 to .19, c under F. lam at the common displacement .93, 1.03, 1.07. N2-T2 FAILS, G1 HOLDS, G2 FAILS at 3 bits, G3 FAILS at 2 bits.
- Sat Dec 26 23:23:52 CET 2026 PA started.
- Sat Dec 26 23:34:50 CET 2026 PA, trained, 1-bit neurons (measured). Fresh part taken on a mismatched displacement, same energy and same memory: damage -9.5 % (se .9) by position, -10.3 % (se 1.1) by window. Gaussian fresh part -7.1 % (.8). Whole residual on the mismatched stream +37.9 and +41.7 % (its energy goes from 1.1 to 2.3 and its memory from .34 to .74, so this is not a matched test). Cross slope: eps' +3.7 % (3.2), floor -.7 (.9); fresh part alone +8.2 % (2.0); original residual -9.9 % (3.5). The sign is OPPOSITE to active: the fresh part is slightly aligned with the damage.
- Sat Dec 26 23:42:54 CET 2026 PA, trained, GPTQ hybrid (measured). match -12.5 % (se 2.3) by position, -15.9 % (2.5) by window; gauss -7.7 % (1.3); raw +16.0 and +18.2 % (3.1, 3.0). Cross slope: eps' -8.6 % (4.8), floor +.7 (2.7), fresh part -.3 (5.0), original residual -10.0 (6.1). Same sign as on the 1-bit arm in the intervention. Post hoc reading: a passive Gaussian fresh part, which is what v3 draws, is 7 to 8 % too cheap on both arms; v3 is 8.5 and 11.2 % too low there.
- Sat Dec 26 23:50:23 CET 2026 PA, twin G at 2 bits (measured). match +.6 % (se 1.5) by position, +12.4 % (1.4) by window: the two mismatches disagree. gauss +5.0 (1.1), raw +.3 and +14.8. Cross slope: eps' -11.4 % (4.8) for a floor of -7.0 (1.0); fresh part -17.0 (2.7); original residual +10.5 (3.1). The signs are the reverse of the trained network's.
- Sat Dec 26 23:53:41 CET 2026 A, v3 with the probe's own energy (post hoc, lawE.log; same draws, so v3 itself moves by a point): rtn2 -2.6 to -2.5 %, rtn3 +9.0 to +15.2, rtn4 -10.7 to -5.8, hybrid -11.4 to -5.8. Mean absolute error over the four 8.4 to 7.3 %.
- Sat Dec 26 23:53:41 CET 2026 PROCESS INCIDENT, my bug. geo.arm() loads only the MLPs of a 1-bit kind; its attention files are loaded once, at start. When a 1-bit kind FOLLOWS a rounding or GPTQ kind in one process, its attention stays rounded. Seen because lawE gave v3 1.47 on neurons for 1.07 before. VOID and rerun with the fix (bench4.py): F on neurons, product, mirror, gaus; c_N on the own stream of neurons, product, gaus; A on neurons; FA on neurons. NOT touched: every prediction, joint, memory row and PA run (those processes held 1-bit kinds only, or none; joints reproduce point 162).
- Sat Dec 26 23:58:09 CET 2026 FA, GPTQ hybrid (3-bit rounding on attention, measured, 27 attention groups). Pattern frozen: r 1.153 to 1.035, rho .34 to .66, c .40 to .67; r falls on 26 of 27 groups, ln r2 loses 76 % of its median. Value frozen, pattern moving: r 1.144. By block third r falls .118, .137, .135. FA1 HOLDS, FA2 FAILS (not the last third), FA3 HOLDS on this arm. P = sum A'^2 / sum A^2 has median .89 and Spearman -.10 with the fall of ln r2: under .3, the derivation's kill line. The moving pattern makes the extra energy, but not through the sum of squared weights.
- Sat Dec 26 23:59:46 CET 2026 FA, 1-bit neurons arm (fixed run): r .950 to .969, rho .50 to .76, c .45 to .71; r falls on 10 of 27 groups. No energy excess there and freezing the pattern does not lower r. FA3 HOLDS, FA4 HOLDS.
- Sun Dec 27 00:09:14 CET 2026 build_g.py died at once (no __main__ guard, the coder's worker processes re-ran the script); nothing was written. Fixed in build_g2.py, run after the swap test. c_N on twin G (n12, own stream): rms .076, .072 at 2, 3 bits, inside .10: T1 HOLDS on G, fails on R (.122). T3 FAILS: on the trained network c_N ranks better than F by .04 to .28.
- Sun Dec 27 00:14:28 CET 2026 CORRECTION to the 23:24 message ("training adds forgetting on top"), post hoc split by kind of group. MLPs follow F on G (rms .015 to .041), on R (.026) and on T under an ISOTROPIC error (.021, .022); on T under the inherited error they are off by .15 to .16, c lower: that excess is learned. Attention is off F on T (.13 to .25) but also on R (.185), which is untrained: that excess is not evidence of learning, it goes with the size of the weights.
- Sun Dec 27 00:36:31 CET 2026 C (swap2.log), 1-bit container on twin G: joint .2496, S' .768 (+207 %), v1 +22.3 %, v3 +12.7 %; saturated (S' is 2.2 times the ceiling). At the common displacement its c differs from rounding's by .032 rms, correlation .99: coder-independent on the twin too. Notes assembled.
