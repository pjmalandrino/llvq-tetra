# PREDICT-T-rtn4: frozen before any assembled pass of this arm (Sat Dec 26 22:14:46 CET 2026)
Read so far on this arm: weights, singles, and coded groups alone on displaced streams (train windows). No pass with two coded groups.
| law | predicted joint KL (computed) |
|---|---|
| S' plain sum of the singles | 0.3700 |
| K0 sources carried by the original, no answer | 0.6240 |
| v1 (law.py unchanged) | 0.6131 |
| v3 memory law, unchanged | 0.8130 (draws 0.8224, 0.8036) |
| F lam-free law, c = <g(h),g(h+d)>/abs(g)^2, energy abs(g(h+d))^2/abs(g)^2, Q' as v3 | 0.8416 (draws 0.8264, 0.8568) |
J, KL between unrelated contexts, 11.869. Rival (assembly on 32 train windows): frozen apart in RIVAL-T-rtn4.md, run after this file and before the validation pass.
Spread of S', v1, v3 over their mean: 74 %. Median a on the law's own stream: 0.266. INFORMATIVE by the rule of PREDICT-0 (to be recomputed over the measured joint).
Memory on single groups: lam_arm 1.09 (rms 0.103); lam-free curve rms 0.114; on the law's own stream, medians attention, MLP: a [0.271, 0.262], c [0.769, 0.78], lam-free c [0.841, 0.844], energy [1.157, 1.092].
## Lines
 E1 v3 within 10 % of the joint. Refuted over 20 %.
 E2 v3 nearer than v1. E3 v3 nearer than S'. E6 v3 nearer than K0. E7 v3 nearer than F.
 E4 true memory in the assembly (post hoc read): medians within .10 of the c above, attention and MLP.
 E5 "one curve": refuted for a pair of arms of the same network if their lam_arm differ by more than 2 times; held within 1.5.
 My own reading: 45 % that v3 is within 10 %; I expect the spread to be over 5 % but the arm to sit in the useful window (about 1 nat).
