# PREDICT-T-gptqh8: frozen before any assembled pass of this arm (Sat Dec 26 22:41:59 CET 2026)
Read so far on this arm: weights, singles, and coded groups alone on displaced streams (train windows). No pass with two coded groups.
| law | predicted joint KL (computed) |
|---|---|
| S' plain sum of the singles | 1.1200 |
| K0 sources carried by the original, no answer | 2.3828 |
| v1 (law.py unchanged) | 2.3209 |
| v3 memory law, unchanged | 2.1112 (draws 2.1014, 2.1211) |
| F lam-free law, c = <g(h),g(h+d)>/abs(g)^2, energy abs(g(h+d))^2/abs(g)^2, Q' as v3 | 2.1550 (draws 2.1699, 2.1400) |
J, KL between unrelated contexts, 11.869. Rival (assembly on 32 train windows): frozen apart in RIVAL-T-gptqh8.md, run after this file and before the validation pass.
Spread of S', v1, v3 over their mean: 65 %. Median a on the law's own stream: 0.908. INFORMATIVE by the rule of PREDICT-0 (to be recomputed over the measured joint).
Memory on single groups: lam_arm 1.28 (rms 0.115); lam-free curve rms 0.129; on the law's own stream, medians attention, MLP: a [0.948, 0.879], c [0.396, 0.327], lam-free c [0.605, 0.473], energy [1.329, 1.423].
## Lines
 E1 v3 within 10 % of the joint. Refuted over 20 %.
 E2 v3 nearer than v1. E3 v3 nearer than S'. E6 v3 nearer than K0. E7 v3 nearer than F.
 E4 true memory in the assembly (post hoc read): medians within .10 of the c above, attention and MLP.
 E5 "one curve": refuted for a pair of arms of the same network if their lam_arm differ by more than 2 times; held within 1.5.
 | K kernel law (PREDICT-K.md, DEVIATION-K.md), lam of the MLPs from the inverse-Hessian surrogate | 2.1057 (draws 2.1212, 2.0901) |
 K1 (MLP groups, single-group reading, known before this file): Spearman .927 (F: .756), HELD. K2: rms .048, HELD. K3 joint of K within 15 %, refuted over 20. K4 K nearer than F.
 Note: S' 1.12, v1 2.32, K0 2.38, v3 2.11, F 2.15, K 2.11: the laws other than S' lie within 13 % of each other, so this arm separates them weakly; it separates all of them from S'. v3 and K cannot be told apart here.
 My own reading: v3 within 10 % 45 %.
