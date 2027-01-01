# RESULTS of the duel (night of 2026-12-27, Mac GPU, 0 dollar; written Sun Dec 27 07:37:16 CET 2026)
25 unseen arms, all scored (no joint over half the ceiling): Qwen3-0.6B-Base 11, SmolLM2-360M 10, Llama-3.2-1B 4. 32 validation windows of 1,024, KL on positions 1::4, 32 train windows for every reading, 2 draws a stochastic law. WikiText-2, test split never opened. Every law frozen and hashed before the arm's first assembled pass. All values measured unless said.

## Verdict
**v4 does not beat the law it replaces, and does not beat running the assembly on 32 train windows.** Mean absolute error over 25 arms: assembly on train 5.0 %, v3 5.2, v4 5.3, F 6.6, v1 7.7, added 13.3, plain sum 17.0, K0 26.6. The best law changes with the model: v4 on the 0.6B, v3 on SmolLM2, F (the curve with no constant) on Llama. What stands is the mechanism: the energy of the interaction term is predicted on 25 arms of 25.

| line | verdict | numbers |
|---|---|---|
| V1 v4 within 15 % on each arm in [.1, 4] nat; refuted over 25 % on two | **not decided** (not refuted) | 19 arms. 18 inside by the point, 16 with their whole interval inside. Outside: Llama GPTQ 3 independent, +18.5 (se 14.1). None over 25 by the point; the two Llama GPTQ intervals reach it |
| V2 v4's mean error at most v3's plus 1 point | **not decided** | 5.3 against 5.2: +.2 [-.9, +1.3]. By model: 0.6B -2.6 [-3.1, -2.3], SmolLM2 **+1.8** [+.8, +2.5], Llama **+3.9** [-2.3, +11.1] |
| V3 v4 nearer than K0 under 2 bits | **held**, 2 arms of 2 | -7.5 against +185 (0.6B, .5 b/w), -1.5 against +168 (SmolLM2). A weak rival: v1, "added", F and v3 are all within 8 % there, the plain sum at -17 and -6 |
| V4 v4 is an explanation unless it beats the train assembly | **it does not beat it** | 5.3 against 5.0, +.3 [-3.3, +2.3], nearer on 12 arms of 25 |
| V5 energy of I within a factor 1.5 on two thirds of the arms | **held** | 25 of 25, .79 to 1.27 |
| V6 sign of (joint - sum) right on every arm | **refuted** | 24 of 25. Wrong on sequential GPTQ 3 bits, 0.6B: joint 3.9 % above the sum (se 1.7), v4 below. The second calibration seed of the same coder is right |
| D1 joint over sum in 1.0 +- .15 at a sum of .1 | **held on 6 of 7, not decided on 1** | rounding 1.06, 1.04, 1.09 (three models). GPTQ 4 bits, nearest arms, sums .11 to .135: 1.03, 1.06, 1.10 and 1.16 (se .013). No GPTQ arm on Llama near .1. No coder departs by .3 |

## Every arm: signed error in % (paired standard error)
Sp: plain sum S'. train: assembly on 32 train windows, its error is not paired. r: rounding, bits x step multiplier. g3i0: GPTQ, 3 bits, independent, seed 0; s: true sequential. n0.5: containers at .5 b/w. q 0.6B, s SmolLM2, l Llama.
| model, arm | sum S' | joint (se) | joint/S' | Sp | K0 | added | v1 | F | v3 | v4 | train |
|---|---|---|---|---|---|---|---|---|---|---|---|
| l_r5x1.5 | 0.0603 | 0.0624 (0.0017) | 1.03 | -3.4 (1.3) | +0.9 (0.3) | +4.5 (0.5) | -0.1 (0.4) | +0.6 (0.4) | +0.9 (0.5) | +1.0 (0.4) | +2.4 (4.4) |
| l_r4x1.5 | 0.2677 | 0.3177 (0.0085) | 1.19 | -15.7 (1.2) | +7.6 (0.9) | +22.0 (1.1) | -0.2 (0.8) | +1.7 (0.9) | +3.0 (0.9) | +4.6 (0.9) | +4.3 (4.3) |
| l_g3s0 | 0.3551 | 0.4313 (0.0946) | 1.21 | -17.7 (6.4) | +15.9 (3.3) | +16.2 (31.6) | -19.0 (22.6) | -5.0 (12.3) | -14.4 (22.2) | -12.4 (23.7) | -16.0 (18.8) |
| l_g3i0 | 0.4574 | 0.7518 (0.1245) | 1.64 | -39.2 (3.6) | -25.2 (3.9) | +29.2 (11.4) | -14.2 (2.3) | -4.1 (2.8) | -2.6 (6.5) | +18.5 (14.1) | -9.7 (18.3) |
| q_r6x1.29 | 0.0204 | 0.0201 (0.0007) | 0.99 | +1.2 (1.2) | +2.0 (0.2) | +1.3 (0.3) | +0.2 (0.2) | +0.6 (0.2) | +0.6 (0.3) | +0.6 (0.2) | -2.7 (4.3) |
| q_r5x1.42 | 0.1026 | 0.1093 (0.0030) | 1.07 | -6.1 (1.2) | -0.3 (0.3) | +2.3 (0.4) | -1.1 (0.3) | -0.8 (0.3) | -0.8 (0.3) | -0.6 (0.3) | -1.0 (3.9) |
| q_g4s0 | 0.1287 | 0.1324 (0.0035) | 1.03 | -2.8 (1.5) | -6.9 (0.5) | +4.6 (0.7) | -2.5 (0.5) | -4.6 (0.6) | -3.9 (0.6) | -2.1 (0.9) | -8.5 (3.9) |
| q_g4i0 | 0.1354 | 0.1434 (0.0041) | 1.06 | -5.6 (1.3) | -14.1 (0.6) | +0.9 (0.8) | -7.4 (0.5) | -7.9 (0.6) | -6.6 (0.6) | -4.2 (0.9) | -6.4 (4.3) |
| q_g3s0 | 0.5241 | 0.5448 (0.0148) | 1.04 | -3.8 (1.6) | -17.9 (0.9) | +16.7 (1.1) | -7.9 (0.9) | -15.6 (0.6) | -12.4 (0.6) | -6.8 (0.7) | -8.3 (4.1) |
| q_g3s1 | 0.5187 | 0.5627 (0.0151) | 1.08 | -7.8 (1.5) | -20.3 (0.9) | +17.1 (0.9) | -8.7 (0.8) | -15.5 (0.8) | -12.1 (0.7) | -7.0 (0.8) | -5.9 (4.1) |
| q_r4x1.53 | 0.4533 | 0.5833 (0.0130) | 1.29 | -22.3 (1.0) | +1.3 (0.8) | +14.6 (0.7) | -5.3 (0.6) | -2.8 (0.5) | -1.9 (0.5) | +0.2 (0.5) | -4.9 (3.2) |
| q_g3i1 | 0.5749 | 0.7314 (0.0193) | 1.27 | -21.4 (1.3) | -34.1 (0.8) | +7.9 (1.0) | -19.3 (0.9) | -25.4 (0.7) | -19.2 (0.7) | -11.5 (0.7) | -6.5 (4.1) |
| q_g3i0 | 0.5932 | 0.7500 (0.0185) | 1.26 | -20.9 (1.5) | -34.5 (0.9) | +6.5 (1.0) | -20.4 (0.8) | -25.9 (0.7) | -19.3 (0.7) | -11.3 (0.8) | -6.1 (3.7) |
| q_n0.5 | 1.9956 | 2.4024 (0.0486) | 1.20 | -16.9 (2.1) | +184.6 (3.4) | +0.2 (0.8) | -2.0 (0.7) | -6.9 (0.6) | -7.5 (0.4) | -7.5 (0.4) | +0.8 (3.2) |
| q_r3x1.5 | 1.8870 | 4.6153 (0.0751) | 2.45 | -59.1 (0.8) | +34.8 (1.2) | +31.3 (1.4) | -14.2 (0.7) | +4.9 (0.7) | +3.2 (0.8) | +6.7 (0.9) | +2.6 (2.4) |
| s_r6x1.5 | 0.0216 | 0.0217 (0.0005) | 1.00 | -0.2 (1.3) | +1.2 (0.1) | +0.9 (0.2) | +0.3 (0.2) | +0.4 (0.2) | +0.3 (0.2) | +0.4 (0.2) | -2.0 (2.8) |
| s_r5x1.58 | 0.0956 | 0.0983 (0.0021) | 1.03 | -2.7 (1.1) | +1.3 (0.4) | +4.0 (0.4) | +0.6 (0.3) | +0.0 (0.3) | +0.1 (0.3) | +0.4 (0.3) | +0.1 (3.0) |
| s_g4s0 | 0.1114 | 0.1220 (0.0038) | 1.10 | -8.7 (1.4) | +4.4 (0.7) | +8.3 (0.9) | +2.6 (0.6) | +1.2 (0.7) | +0.7 (0.6) | +1.2 (0.7) | -4.6 (3.7) |
| s_g4i0 | 0.1234 | 0.1426 (0.0031) | 1.16 | -13.5 (1.0) | -1.5 (0.8) | +5.4 (1.0) | -1.5 (0.8) | -0.9 (0.7) | -0.7 (0.7) | +0.1 (0.8) | +0.6 (3.3) |
| s_r4x1.46 | 0.3171 | 0.4012 (0.0062) | 1.27 | -21.0 (1.1) | +4.8 (0.7) | +12.5 (0.9) | -1.7 (0.7) | -1.4 (0.7) | -1.2 (0.7) | +1.8 (0.7) | -0.6 (2.7) |
| s_g3s1 | 0.4069 | 0.4866 (0.0132) | 1.20 | -16.4 (1.2) | +30.9 (1.4) | +45.6 (1.4) | +12.5 (1.4) | +8.9 (0.9) | +8.6 (0.9) | +13.2 (1.0) | -4.2 (3.7) |
| s_g3s0 | 0.4042 | 0.4987 (0.0150) | 1.23 | -18.9 (1.0) | +29.7 (1.3) | +42.1 (1.8) | +12.1 (1.4) | +7.2 (0.8) | +5.7 (1.0) | +10.2 (1.0) | -7.1 (3.8) |
| s_g3i0 | 0.4133 | 0.6966 (0.0158) | 1.69 | -40.7 (1.0) | -13.7 (1.1) | +24.9 (1.9) | -15.9 (0.7) | -5.7 (0.7) | -1.2 (0.9) | +5.2 (1.1) | -4.5 (3.4) |
| s_n0.5 | 3.0107 | 3.2123 (0.0484) | 1.07 | -6.3 (2.4) | +167.8 (2.5) | +3.2 (1.0) | +4.1 (0.6) | -0.1 (0.5) | -0.2 (0.3) | -1.5 (0.3) | -0.3 (2.5) |
| s_r3x1.14 | 2.0477 | 4.4435 (0.3626) | 2.17 | -53.9 (2.4) | -8.5 (6.6) | +9.6 (5.9) | -18.6 (4.8) | -15.7 (4.5) | -2.1 (5.3) | -4.5 (6.0) | -14.6 (10.3) |
mean absolute error % / worst (signed)
| set | arms | Sp | K0 | added | v1 | F | v3 | v4 | train |
|---|---|---|---|---|---|---|---|---|---|
| unseen scored, q | 11 | 15.3 / -59 | 31.9 / +185 | 9.4 / +31 | 8.1 / -20 | 10.1 / -26 | 8.0 / -19 | 5.3 / -11 | 4.9 / -9 |
| unseen scored, s | 10 | 18.2 / -54 | 26.4 / +168 | 15.6 / +46 | 7.0 / -19 | 4.2 / -16 | 2.1 / +9 | 3.8 / +13 | 3.9 / -15 |
| unseen scored, l | 4 | 19.0 / -39 | 12.4 / -25 | 18.0 / +29 | 8.4 / -19 | 2.9 / -5 | 5.2 / -14 | 9.1 / +19 | 8.1 / -16 |
| unseen scored, all | 25 | 17.0 / -59 | 26.6 / +185 | 13.3 / +46 | 7.7 / -20 | 6.6 / -26 | 5.2 / -19 | 5.3 / +19 | 5.0 / -16 |
    by damage band (joint, nat): mean |error|
      0 to 0.05: 2 arms {'Sp': 0.7, 'K0': 1.6, 'added': 1.1, 'v1': 0.3, 'F': 0.5, 'v3': 0.4, 'v4': 0.5, 'train': 2.4}
      0.05 to 0.2: 7 arms {'Sp': 6.1, 'K0': 4.2, 'added': 4.3, 'v1': 2.2, 'F': 2.3, 'v3': 2.0, 'v4': 1.4, 'train': 3.4}
      0.2 to 1: 12 arms {'Sp': 20.5, 'K0': 19.7, 'added': 21.3, 'v1': 11.4, 'F': 9.9, 'v3': 8.5, 'v4': 8.6, 'train': 6.5}
      1 to 9: 4 arms {'Sp': 34.1, 'K0': 98.9, 'added': 11.1, 'v1': 9.7, 'F': 6.9, 'v3': 3.2, 'v4': 5.1, 'train': 4.6}

## What holds
- Against the plain sum v4 is nearer on 23 arms of 25, against K0 on 23, against "added" on 21, against v1 on 17. Mean gaps -11.7, -21.2, -7.9, -2.4 points; the intervals over arms exclude zero.
- Under .2 nat v4 is within 1.4 % on average and 4.2 at worst (9 arms).
- The memory read on a group alone is the one found in the assembly: on the 0.6B's GPTQ 3 independent, medians .70, .65 read, .69, .64 true (attention, MLP).
- The misses are reproducible: second calibration seed, 0.6B -11.5 for -11.3 and -7.0 for -6.8, SmolLM2 +13.2 for +10.2.

## What falls
- "Reading the energy makes the law better". It did on the 0.6B, whose arms suggested v4. It makes it worse on SmolLM2, nearer than v3 on 1 arm of 10.
- One sign for the miss. On 3-bit GPTQ v4 is too low on the 0.6B (-7 to -12 %) and too high on SmolLM2 (+5 to +13 %). No cause is claimed.
- The plain sum BEATS v4 on sequential GPTQ 3 bits on the 0.6B, seed 0 (-3.8 against -6.8); "added" beats it on the three independent GPTQ arms and the .5 b/w arm of the 0.6B; K0 on r5x1.42 of the 0.6B, r5x1.5 of Llama.
- Llama's GPTQ arms are carried by ONE window of 32 (joint 3.34 and 3.98 nat for medians of .32 and .54). v4 gives it .43 and 2.33. So -12.4 % is a cancellation: without that window v4 is +11.4 % too high, and +30.4 % on the independent arm. A mean over windows hides this kind of failure.
- "Damage level, not format" holds near .1 nat only. At equal sums of .40 and .41 on SmolLM2, sequential and independent GPTQ give 1.23 and 1.69. At a sum of 2 to 3 the .5 b/w containers give 1.20 and 1.07, 3-bit rounding 2.45 and 2.17.

## The reproduction gate
FAILED (GATE-RESULT.md): T1, T5 pass; T2, T3, T4 fail. Their published numbers may not be set beside ours. INCLUSION.md is "our implementation, not reproduced".

## The coder
- GPTQ is under rounding in the Hessian metric on every matrix of every model. Perplexity, block 0's attention original: 0.6B (13.52) GPTQ 3 bits 27.3 independent, 23.3 sequential (seed 1), rounding 66.0; SmolLM2 (11.85) 23.8, 19.3, 144.2; at 4 bits 13.7, 13.4, 14.6.
- Single groups: worse than rounding on 15, 9 (3 bits), 14, 10 (4 bits) of 55 groups on the 0.6B, ALL attention; on 14 and 13 of 63 on SmolLM2 (rounding read on 8 windows there). Kept as built.

## Not done
- Second calibration seeds: only 3 bits, both modes on the 0.6B, sequential on SmolLM2. None on Llama, none at 4 bits.
- Llama: no GPTQ at 4 bits, no arm near .02 or 2 nat, no perplexity. Four arms only, two of them decided by one window.
- Perplexity of the 4-bit GPTQ on the 0.6B (my bug, below).
- v4 on the already read 1.0 b/w kinds: skipped, since unseen pairs under 1 bit existed.
- Their recursion fed one block at a time (Z-pred of DUEL.md) was not asked for and not run. No model over 1.2 B parameters. Hashes are local, with no external timestamp.

## Deviations from the brief
1. gate.py first ran on the CPU by my mistake; stopped before any number. Relaunched on the GPU.
2. gq.py's Cholesky failed once (C4 run). gq2.py computes the same factor by a triangular inverse, checked equal on a test matrix. g4i0 on the 0.6B was coded by gq.py, all other scored arms by gq2.py.
3. ppl.py read 32 windows where 8 were loaded and failed after the weights were queued for deletion; ppl2.py is the fix, run on seed 1.
4. Steps for .02 and .1 nat on the 0.6B were set by the square law from the 3 and 4 bit singles; the 5 and 6 bit singles were stopped. Llama's steps were set with no reading.
5. GPTQ grid: steps and zero points fixed once on the original weights and column order ("same grid" taken literally). Calibration keeps position 0 and uses 64 windows of 2,048 (gate: 128), none of them a window the laws read.
6. The .5 b/w pairs: an older sequential splice at that rate was assembled for perplexity (declared in the PREDICT files before the joint).
7. Late arms were listed after some joints were known; PREDICT-late-arms*.md say which.
8. V5 is read by group, the grain v4 is written at; by whole block the ratios are .77 to 1.30, also 25 of 25.
9. V1, V2, D1: "not decided" follows the interval rule of the brief.

## Files
PREDICT.md, PREDICT-<model>_<arm>.md, TRAIN-<model>_<arm>.md, PREDICT.sha256 (all verify), clock.txt (order prediction, train, joint checked on 27 arms, 2 of them SEEN bench checks in windows/check8); table.csv, figure.csv, windows/, d/inclusion.csv; laws.py, arm2.py, gq2.py, gate.py, analyze.py, extra.py, inclusion.py; CORRECTION.md.
