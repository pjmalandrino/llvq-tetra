# Hypotheses, law against results. Written 2027-01-01 00:51:33, before any computation of mine

Status: post hoc. Already read before writing: the journal (347 to 426), agent 2's report. So I KNOW the arm means on F,
C4, V20 (KL, top-1), the ratios realised/predicted under S2's price (S2 .33, S2vo .31, PAIRvo .35, S3 .48, S3ROB .44,
X 1.05), the shares of S1/S3/REP kept by S2, S3, S3ROB, and that TRUE ranks with GRAD at .83. I have NOT computed or
seen: the gains predicted by S1, L, REP for S2vo, PAIRvo and X; any price built with TRUE, R - S1 or a curvature on the arms;
any per-window regression; any top-1 predictor. Built arms other than HAND: six (S2, S3, S3ROB, X, S2vo, PAIRvo). S1 was
never built. The L4 arms are the S2 and HAND tables again (two points, trained), not new allocations.

Notation. s_i(m) isolated KL of group i at level m; h hand level; r = s_i(m)/s_i(h); w_i in-place slope (R, L, REP).
Price gain of a table in the current formula: G = sum_i w_i (1 - r_i). SOLO_i = s_i(h).

## Q1
H1a. Six arms: |Spearman| must be >= .886 for p < .05 two-sided (exact). I expect S1, REP and R all at .77 or more on F,
     because X (bad) and the v+o arms (small) sit apart by construction; L lowest. Best on F: REP or S1 (60 %), R (25 %).
H1b. No price has a stable ratio: max/min over the five improving arms above 1.4 for each of the four. Refuted by any
     price under 1.25.
H1c. X: S1 will not predict a loss as large as the measured one (.085); ratio far from the others for every price.
H1d. On C4 the ratios are about 2.3 times those of F, with the same order of prices.
H1e. Per window: the gain of an arm is NOT a constant; it grows with HAND's KL on the window (slope > 0, Spearman over
     windows .2 to .5 on F); most of the variance of the gain across windows is idiosyncratic (R2 of the
     proportional law under .3), though gains of two arms correlate across windows (> .3).

## Q2
H2a. PAIRvo against S2vo and S3ROB against S3: R has the sign right on both; TRUE-based price also. S1 and L: L wrong on
     S3ROB against S3 by construction (S3 optimises L); S1 right on S3ROB/S3, wrong on nothing else.
H2b. The kind priced too dear in place is v+o early (block 0) and MLP 0 to 3: R over TRUE by 3 or more there. L over R at
     blocks 0 to 3 (already known). At arm level this cannot be separated with six arms.

## Q3, models stated before fitting
Geometry. If errors are quadratic in the loss and the error of a coarser level contains that of the finer one plus an
orthogonal part (nested levels), the exact in-place gain of one move is (w - SOLO)(1 - r), curvature included. If the levels
scale one direction (t = sqrt r), it is w (1 - t) - SOLO (1 - t)^2. Neither has a fitted number.
M0 G = a sum w(1 - r)                                    1 number
M1 nested own curvature, (R - S1)(1 - r)                 0 or 1 number
M2 colinear own curvature, w(1 - t) - S1 (1 - t)^2       0 or 1 number
M3 G = a sum w(1-r) - b sum |s(m)-s(h)|                  2 numbers (size of the move)
M4 kind shares                                           3 numbers for 6 arms: near worthless
M5 saturation by group, gain_i = TRUE-capped: sum min(R(1 - r), TRUE) for restorations    0
M6 neighbour interaction in depth: M1 plus b sum_i d_i d_(i+1), d_i = sqrt|s(m)-s(h)| signed    2 numbers
M7 ups and downs with separate shares                    2 numbers
H3a. M2 is the best model with no fitted number: leave-one-out rms on F below M0 of R (i.e. it explains the factor near one
     half at first order, 1 - r = about 2(1 - t)). 55 %.
H3b. M2 explains X's 105 %: predicted loss within 30 % of .085. 45 %.
H3c. M1 with TRUE instead of R - S1 ranks the arms no better than R. 60 %.
H3d. No two-number model beats the best one-number model by more than 20 % in leave-one-out rms. 65 %.
H3e. M4 fits in sample under .005 and is worse than M0 or equal out of sample. 60 %.

## Q4
H4a. Across arms the top-1 gain follows the KL gain at Spearman >= .8 on F; the residual of S3ROB against S2 is unexplained by
     KL. Primary hypothesis for the residual: bits placed on v+o in blocks 18 to 27 (Mbit) order the pairs S2 > S3ROB,
     S2 > S3, S2vo > PAIRvo on F. Secondary: total v+o bits. Expected: the primary has 3 of 3 pairs right on F.
H4b. It FAILS on C4 (S3 has the best top-1 there): so it is a property of F's text, not a law. 65 %.
H4c. Per window, KL gain and top-1 gain correlate at .4 to .7 within an arm.

## Q5
H5. No price without a fitted weight separates S3ROB from S2; what the arms allow is excluding L alone and any price that loses
     the late MLPs. The one I would optimise if H3a holds: the colinear second-order formula (M2) with REP or L slopes.
     Refuted if M2 with those slopes orders the arms worse than the current formula.

Every fit on F is flagged "fitted on F" and is a diagnostic, never a selector.
