# Lead E (attention): second sealed file, written after E1 and E2 were read and before any model pass

Disclosed: E1 was read (holds, rank 360 for my 372) and E2 was read on M1's table `unify2/M1/out/p2_groups.csv`:
E2a FAILS (attention's kappa under rounding is negative in 4 % and 19 % of groups, not 20 to 80 %), E2b fails on the
0.6B (.040 for a line of .03). What was read: under plain rounding the attention loses 4.0 % of its response at 3 bits
(0.6B) and .84 % at 4 bits (1.7B), five times the MLP's, with a ratio near the ratio of squared steps; under GPTQ it
GAINS response in 81 % of groups. My two-mechanism reading gave no sign and is refuted for rounding.

Post hoc reading to be tested below: Qwen3 normalises queries and keys per head. An unbiased error added before a norm
is a rotation: the coded query is cos(theta) times the original direction plus a part at right angles. So an
unbiased coder on q and k SHRINKS the logits by cq x ck < 1, deterministically, at first order in the error's
variance: a temperature rise. SmolLM2 has no such norm.

Lines (needs: one CPU pass a model; 8 train windows of 512; position 0 restored; block 0's attention original):
- A1 (0.6B, rounding 3 bits, step x1). For each head the least-squares slope of the coded logits on the original ones
  is cq x ck within .01 (median gap over 16 heads x 27 blocks), and 1 - slope is at least .02 (median). Kill: median
  gap above .03, or median 1 - slope under .005.
- A2 (0.6B, rounding 3 bits). The pattern part carries at least 60 % of the attention's kappa (median over the 27
  groups of kappa_pat / kappa), the two writer parts (o, v) at most 40 %. Kill: pattern share under 30 %.
- A3 (SmolLM2-360M, rounding 3 bits, no head norm). The slope of the coded logits on the original ones is within .01
  of 1 (median over heads): no shrink. Kill: median 1 - slope above .02.
- A4 (SmolLM2-360M, rounding 3 bits). median kappa of attention over median kappa of MLP is under 3 (it is 5.7 on the
  0.6B and 5.3 on the 1.7B, both with a head norm). Kill: 5 or more. Odds .55.
- A5 (0.6B, the 1.0 b/w container). The pattern is flatter after coding: mean row entropy up in at least 22 blocks of
  27, and the weight on position 0 moves by less than .05 in absolute value (median over blocks; the builder's metric
  protects that key). Kill: entropy down in more than 9 blocks; sink weight moved by more than .10.
