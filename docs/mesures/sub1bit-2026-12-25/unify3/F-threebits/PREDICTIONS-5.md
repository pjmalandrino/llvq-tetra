# F-threebits: fourth addendum, lines that need a run (written after out/w1.txt, out/w2.txt, out/t1.txt were read;
# no run of any model was made by this lead)

Verdicts of PREDICTIONS-4.md first: W1 holds (lambda_rtn at most .0006), W2 holds (omega 1.37 to 2.04, median 1.64),
W3 holds (lambda_gptq .0029 to .0063, median .0038), W4 FAILS by the point (median delta_rtn .0486 for a floor of
.050: the rows are Gaussian, kurtosis 3.1 to 3.4, and M1's estimate .0496 is right to 2 %).

Gain-shift form used below (APPROXIMATION; group grain, token-normalised sums; "path" is M2's mean number of blocks
crossed by the final gap, 7 to 10 on the 0.6B): ln(joint/K0) = path x sum over the two groups of a block of
[(s - 1)|e|^2 + 2 <d + G, I>]/|d|^2. Read on disk after the fact it gives, blocks 8 to 27: rounding 3 bits x1,
-.0115 a block; independent GPTQ 3 bits, +.062 a block.

R1 (3 bits, rounding x1.0 on the 0.6B, the arm of theory10/direction; its K0 was never run; needs one K0 pass and
   the stored joint). K0 is HIGH by 8 to 16 % (path 7 to 10 times .0115, then exp). KILL: K0 low, or high by more
   than 25 %.
R2 (3 bits, where the map's 9 points come from; needs v1 or F with the map set to zero in MLPs only, then in
   attention only, on the 0.6B's two rounding arms x1.25 and x1.5). The gain of the map at 3-bit rounding is the
   ATTENTION's second-order lost response (.040 at x1, so .06 and .09 here), not a shear of the MLPs: removing the
   map in attention alone gives back at least two thirds of the distance from the full law to K0; removing it in
   the MLPs alone, less than one third. KILL: the MLP share is the larger.
R3 (3 bits, the oracle swap that settles C3; needs law v4 on q_g3i0 with the blind draw replaced by the TRUE fresh
   part w, (a) in attention groups only, (b) in MLP groups only; train windows, the depth diagnostic of journal
   215). (a) brings the final energy ratio from .88 to at least .96; (b) lowers it or leaves it within .02 of .88.
   KILL: (a) stays under .92 (then the leak is not in the term the draw drops in attention), or (b) repairs more
   than (a).
R4 (3 bits, a decision; needs four assembled 0.6B models). Independent GPTQ everywhere, against the same with q
   and k alone calibrated on the damaged stream (sequential for two matrices a block), against sequential
   everywhere, against independent with q and k rounded to nearest (no calibration, white error): the joint KL of
   "q and k sequential" recovers at least half of the gap between independent and fully sequential; "q and k
   rounded" is WORSE than independent in single-group KL sum and its joint over its own plain sum is lower than
   independent's by at least 15 %. KILL: under a quarter of the gap recovered.
R5 (2 bits, the class of a lattice code, the 0.6B; needs a probe pass on a Tetra-coded 0.6B, MLPs). The scalar
   lost response of an MLP whose three matrices carry a Leech code at 2 bits/dim with per-matrix gain centroids is
   in [.12, .26] (centroid class: .24; norm kept: .12), its chi (kappa over iota) in [.35, .85]; the same code with
   every row rescaled by 1/(1 - lambda_row) has kappa under .04 and an interaction energy larger by the factor
   1/(1 - lambda)^2. KILL: kappa under .06 before the rescale.
R6 (2 bits, unbiased rounding, attention; needs a probe pass). The attention's lost response is second order in
   the weight error with the coefficient read at 3 and 4 bits (.040 at delta .0486, .0085 at .0108): at 2 bits
   (delta .27) the linear value is .22; sealed window [.12, .30], and it is at least 3 times the MLPs' (.049,
   window [.035, .08], PREDICTIONS.md P4). KILL: attention under .08 or under twice the MLPs'.
