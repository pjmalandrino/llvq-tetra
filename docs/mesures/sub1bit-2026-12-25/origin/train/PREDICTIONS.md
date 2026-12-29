# Sealed predictions, training arm (before any training step of the four runs)

s(run, c) = the cell value of the lost share at half removal under the CONTRIBUTION rule (mean over the 8 MLPs of
the window median, measurement windows). r_P(run, c) = joint over plain sum for pruning at clean error .15 (window
median). Odds are mine. Not blind to the lab's record (journal 293, 294, 304: on Qwen3-0.6B the lost share is .23
against .47 for Gaussian weights; pruning's joint over sum is 1.66 at .15).

P1. s falls during training: s(0) in [.40, .50] (odds 85 %) and s(100 %) < .35 in each of the four runs (odds 60 %).
    Kill: s(100 %) >= .35 in two runs or more, or s(100 %) >= s(0) - .05 in any run: P1 fails.
    My point guess: s(0) = .45, s(100 %) = .30.
P2. At comparable training loss (interpolation of LINES-TRAIN.md, 100 % checkpoint of A and of C), s is LOWER with
    weight decay than without by at least .01 in BOTH pairs (odds 45 %). Opposite sign by .01 in both pairs: 15 %.
    Otherwise (signs disagree, or under .01 in a pair, or no comparable loss): NOT SEPARATED, 40 %.
    Kill: anything but the first case and P2 is not established.
P3. Early: in each run, half of the total change s(0) - s(100 %) is reached by the 10 % checkpoint (step 400)
    (odds 60 %); by the 25 % checkpoint (odds 85 %). Kill: in two runs or more, half of the change is first reached
    at the 50 % checkpoint or later: "late", P3 fails. If P1's fall is under .05 in a run, P3 is void for it.
P4. r_P RISES with training: r_P(0) in [.90, 1.20] (odds 70 %) and r_P(100 %) >= r_P(0) + .10 in at least three of
    the four runs (odds 55 %). Kill: r_P(100 %) <= r_P(0) - .05 in three runs: wrong direction. In between: flat.
    Point guess: 1.0 at initialisation, 1.25 at the end.
P5. Concentration and absorption are NOT the same thing. Spearman rho between s and r_P over the 32 cells (30
    distinct: checkpoint 0 is shared inside a pair): raw rho <= -.6 (odds 60 %: both move with training).
    After subtracting from each its mean over the four runs at the same checkpoint (the residual, 28 cells with
    checkpoint 0 left out), |rho| < .4 (odds 65 %).
    Thresholds: "the same thing" needs raw |rho| >= .8 AND residual |rho| >= .5. Kill of my statement: both hold.
P6. (secondary, the pair of journal 293) At the 100 % checkpoint the plain SVD cut has a larger joint KL than the
    pruning at the same clean error in each of the four runs (odds 70 %), by a factor of 1.5 or more in three of
    four (odds 45 %). Kill: pruning's joint is the larger in two runs or more.
P7. (secondary) The clean error of the 3-bit rounding of the writers (cell mean) is HIGHER at the 100 % checkpoint
    than at checkpoint 0 in the four runs (odds 65 %: training grows heavy tails, a row's largest weight sets the
    step), and lower with weight decay than without at the same step in both pairs (odds 55 %).
