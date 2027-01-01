# PREDICT-G-rtn2: frozen before any assembled pass of this arm (Sat Dec 26 23:20:32 CET 2026)
Read so far on this arm: weights, singles, and coded groups alone on displaced streams (train windows). No pass with two coded groups.
| law | predicted joint KL (computed) |
|---|---|
| S' plain sum of the singles | 0.3350 |
| K0 sources carried by the original, no answer | 0.4344 |
| v1 (law.py unchanged) | 0.2334 |
| v3 memory law, unchanged | 0.2311 (draws 0.2311, 0.2312) |
| F lam-free law, c = <g(h),g(h+d)>/abs(g)^2, energy abs(g(h+d))^2/abs(g)^2, Q' as v3 | 0.2231 (draws 0.2231, 0.2230) |
J, KL between unrelated contexts, 0.342. Rival (assembly on 32 train windows): frozen apart in RIVAL-G-rtn2.md, run after this file and before the validation pass.
Spread of S', v1, v3 over their mean: 39 %. Median a on the law's own stream: 0.944. INFORMATIVE by the rule of PREDICT-0 (to be recomputed over the measured joint).
Memory on single groups: lam_arm 1.30 (rms 0.107); lam-free curve rms 0.079; on the law's own stream, medians attention, MLP: a [0.857, 1.476], c [0.599, 0.302], lam-free c [0.534, 0.244], energy [1.225, 1.293].
## Lines
 E1 v3 within 10 % of the joint. Refuted over 20 %.
 E2 v3 nearer than v1. E3 v3 nearer than S'. E6 v3 nearer than K0. E7 v3 nearer than F.
 E4 true memory in the assembly (post hoc read): medians within .10 of the c above, attention and MLP.
 E5 "one curve": refuted for a pair of arms of the same network if their lam_arm differ by more than 2 times; held within 1.5.
 Random twin G. G1, G2, G3 of DEVIATION-R.md apply. My own reading: v1, v3 and F within 10 % of each other; v3 within 10 % 60 %.
