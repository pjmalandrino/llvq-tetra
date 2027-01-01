# F-threebits: third addendum (before code/w1.py is run: weights only, original 0.6B against theory10/chen/w/g3i0)
Seen since PREDICTIONS-3.md: out/p3.txt (B1, B2, B3 hold, B4 holds), out/p4.txt (the 4B's probe rows, exploratory).
No weight tensor has been opened.
delta = |D|^2/|W|^2, lambda = -<D, W>/|W|^2 (the weight-space bias, theorem B iii), omega = delta_gptq/delta_rtn.
W1 rounding to nearest on the min-max grid is unbiased in weight space at 3 bits (Widrow: the correlation of the
   error with the weight is of order exp(-2 pi^2 sigma^2/step^2), negligible while the step is under the standard
   deviation): |lambda_rtn| <= .004 on at least 90 % of the matrices read. KILL: median |lambda_rtn| > .01.
W2 GPTQ ADDS weight-space error (T-F2: omega = |Utilde|_F^2/n >= 1): omega > 1 on at least 90 % of the matrices,
   median over the reader matrices (q, k, v, gate, up) in [1.3, 4.0]. KILL: omega < 1 on more than a quarter.
W3 GPTQ on a grid fixed from the original weights clips its updated weights, so it has a weight-space bias that
   rounding has not: median lambda_gptq > median lambda_rtn, in [+.001, +.03]; more weights sit on the two edge
   levels than under rounding. KILL: median lambda_gptq <= 0.
W4 delta_rtn: the Gaussian estimate is .0496 (M1, R4); trained rows have heavier tails, the min-max range is wider:
   median delta_rtn in [.05, .15]. KILL: outside.
