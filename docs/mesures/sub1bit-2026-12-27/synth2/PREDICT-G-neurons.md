# PREDICT-G-neurons: frozen before any assembled pass of this arm (Sun Dec 27 00:34:23 CET 2026)
Read so far on this arm: weights, singles, and coded groups alone on displaced streams (train windows). No pass with two coded groups.
| law | predicted joint KL (computed) |
|---|---|
| S' plain sum of the singles | 0.7675 |
| K0 sources carried by the original, no answer | 0.5496 |
| v1 (law.py unchanged) | 0.3052 |
| v3 memory law, unchanged | 0.2814 (draws 0.2812, 0.2816) |
| F lam-free law, c = <g(h),g(h+d)>/abs(g)^2, energy abs(g(h+d))^2/abs(g)^2, Q' as v3 | 0.2634 (draws 0.2631, 0.2637) |
J, KL between unrelated contexts, 0.342. Rival (assembly on 32 train windows): frozen apart in RIVAL-G-neurons.md, run after this file and before the validation pass.
Spread of S', v1, v3 over their mean: 108 %. Median a on the law's own stream: 1.219. INFORMATIVE by the rule of PREDICT-0 (to be recomputed over the measured joint).
Memory on single groups: lam_arm 1.55 (rms 0.104); lam-free curve rms 0.098; on the law's own stream, medians attention, MLP: a [1.117, 1.657], c [0.49, 0.207], lam-free c [0.403, 0.174], energy [1.264, 1.266].
## Lines
 E1 v3 within 10 % of the joint. Refuted over 20 %.
 E2 v3 nearer than v1. E3 v3 nearer than S'. E6 v3 nearer than K0. E7 v3 nearer than F.
 E4 true memory in the assembly (post hoc read): medians within .10 of the c above, attention and MLP.
 E5 "one curve": refuted for a pair of arms of the same network if their lam_arm differ by more than 2 times; held within 1.5.
 Random twin G, 1-bit container. S' is 2.2 times the ceiling: the arm is saturated. G1, G2, G3 of DEVIATION-R.md apply. My own reading: v3 within 10 % 50 %.
