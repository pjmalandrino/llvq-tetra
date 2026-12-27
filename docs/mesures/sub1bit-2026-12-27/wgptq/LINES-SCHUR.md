# LINES-SCHUR: choosing the codes of gate and up knowing that down is refitted afterwards. Frozen Sun Dec 27 15:54:40 CET 2026, before any
# code exists. Operator's go: 2026-12-27 about 15:55 ("Piste A agent 2 : Ok"), with the condition that prior art be
# searched first. Mac, 0 dollar for the code and the diagnostic. Validation and train only; never the test split.
Origin: the second reader's note (not on disk when this was written) and journal point 190 (the swap in context).
The algebra, checked by the main session. Z = hidden activations of the MLP after gate and up are coded (tokens x
neurons), Y = the output to recover. The refit of down solves min_W |Y - Z W|^2, whose value is exactly
    J*(Z) = |(I - Z Z^+) Y|^2 :   the part of Y outside the span of the columns of Z, which no refit can recover.
For one neuron with candidate activation z, the others being A and M = I - A A^+, the candidate lowers J* by
    G(z) = |z^T M Y|^2 / (z^T M z)          (a Schur complement).
The coder today picks each row's code by its own metric (error on the pre-activations), blind to that refit.

## Stage 1, diagnostic without training (saved weights of the ID arm of the geometry test, before the global stage)
Candidates for each kept neuron: the coder's own code of its gate row and up row (damping .01) and the codes the same
coder gives at damping 1 and 10, taken as pairs (3 candidates a neuron; no change of the coder itself). Selection
A = the coder's (damping .01 everywhere). Selection S = per neuron, the candidate with the largest G(z), the other
neurons at their current choice, one sweep over the neurons in a fixed order. Everything fitted on calibration
windows; everything judged on HELD-OUT windows of the same stream, with down refitted on the calibration windows.
 S1 the two selections differ on at least 10 % of the kept neurons, in median over blocks. My odds: .60.
 S2 on held-out windows the block loss after the refit is lower with S than with A by at least 5 % (relative), in
    median over the 28 blocks. My odds: .45.
 S3 (the second reader's line) on the neurons where they differ, switching that one neuron from A's to S's candidate
    lowers the held-out loss after refit in at least 60 % of the cases. My odds: .50.
 DEAD: S3 under 50 % and no mean gain in S2. Then the selector is dropped.
 Control, reported beside: selection D = damping 1 everywhere and damping 10 everywhere (no per-neuron choice), same
    reading: if D does as well as S, the gain is the damping's, not the criterion's.
 Not in stage 1: the version that anticipates the STORAGE of down (its codes at this rate); it waits for the
    second reader's note.
## Stage 2, only if S2 holds: one real arm with K0's machinery (recoding, the recipe's own refit, dose and neuron
## choice recomputed, then 512 global steps). Line: held-out KL before the global stage lower than U's 1.25807 by at
## least .03 nat. Its own prediction file is hashed before the first step.
