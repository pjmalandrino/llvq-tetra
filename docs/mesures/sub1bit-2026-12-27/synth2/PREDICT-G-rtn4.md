# PREDICT-G-rtn4: frozen before any assembled pass of this arm (Sat Dec 26 23:20:32 CET 2026)
Read so far on this arm: weights, singles, and coded groups alone on displaced streams (train windows). No pass with two coded groups.
| law | predicted joint KL (computed) |
|---|---|
| S' plain sum of the singles | 0.0345 |
| K0 sources carried by the original, no answer | 0.0381 |
| v1 (law.py unchanged) | 0.0337 |
| v3 memory law, unchanged | 0.0341 (draws 0.0341, 0.0341) |
| F lam-free law, c = <g(h),g(h+d)>/abs(g)^2, energy abs(g(h+d))^2/abs(g)^2, Q' as v3 | 0.0340 (draws 0.0340, 0.0341) |
J, KL between unrelated contexts, 0.342. Rival (assembly on 32 train windows): frozen apart in RIVAL-G-rtn4.md, run after this file and before the validation pass.
Spread of S', v1, v3 over their mean: 2 %. Median a on the law's own stream: 0.134. UNINFORMATIVE by the rule of PREDICT-0 (to be recomputed over the measured joint).
Memory on single groups: lam_arm 0.97 (rms 0.070); lam-free curve rms 0.025; on the law's own stream, medians attention, MLP: a [0.119, 0.274], c [0.935, 0.851], lam-free c [0.942, 0.857], energy [1.047, 1.047].
## Lines
 E1 v3 within 10 % of the joint. Refuted over 20 %.
 E2 v3 nearer than v1. E3 v3 nearer than S'. E6 v3 nearer than K0. E7 v3 nearer than F.
 E4 true memory in the assembly (post hoc read): medians within .10 of the c above, attention and MLP.
 E5 "one curve": refuted for a pair of arms of the same network if their lam_arm differ by more than 2 times; held within 1.5.
 Random twin G. G1, G2, G3 of DEVIATION-R.md apply. My own reading: v1, v3 and F within 10 % of each other; v3 within 10 % 60 %.
