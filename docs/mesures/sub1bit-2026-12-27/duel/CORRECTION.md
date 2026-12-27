# CORRECTION: the label of K0 in synth2/VERDICT.md
K0 is the accounting d' = d + G(d) + f, that is Q' = 0, c = 1, r2 = 1. c = 1 means the residual of a coded group is kept whole along the damaged stream.
So K0 is "perfect memory, no forgetting". It is NOT "no memory".
The reversed label sits in synth2/VERDICT.md (file not edited):
10:- On four ordinary arms v3's mean error is 9.1 %, against 62.1 (sum of the singles), 19.6 (v1), 14.0 (no answer, no memory).
15:- v3 misses its 10 % line at 4 bits (-13.0) and on the GPTQ hybrid (-11.2), where v1 (-2.4) and even no memory at all (+.2) do better. On the two 1-bit compressions v1 is better too.
22:- True of four arms only: 2 bits on T (at the ceiling, no memory at all gives +3.2 %), 4 bits on G (the laws differ by 2 %), the 1-bit container on G (saturated), and twin R (trained variances), chaotic at every rate.
and in synth2/NOTES.md:
8:4. v3 on the four ordinary arms: -2.2, +9.8, -13.0, -11.2 %. Its 10 % line HOLDS twice and FAILS twice. Mean 9.1 %, against 62.1 for the sum of the singles, 19.6 for v1, 14.0 with neither answer nor memory.
9:5. No trap of small damage: on T the sum of the singles is 53 to 76 % too low, 4 bits included. The weak arm is 2 bits, at the ceiling, where the law without memory gives +3.2 %.
102:- Sat Dec 26 21:44:53 CET 2026 2 BITS SCORED (T rtn2, measured). Joint 11.015, J 11.87. S' 4.444 (-59.7 %), v1 7.756 (-29.6 %), v3 10.768 (-2.2 %), but K0 (no answer of the coded groups at all) 11.366 (+3.2 %): the arm is saturated. lam_arm 1.09, rms .18.
109:- Sat Dec 26 22:26:19 CET 2026 GPTQ GATE, FIRST TRY (8 levels): Hessian metric 192 of 192 matrices under rounding (median ratio .305), 21 of 21 under the same coder without feedback. Single-group KL FAILS: A3 .0760 against .0516, M3 .0071/.0154, A14 .0195/
Read each as "perfect memory, no forgetting, no lost answer". Found by theory9/referee/TAUTOLOGY.md, item 12.
