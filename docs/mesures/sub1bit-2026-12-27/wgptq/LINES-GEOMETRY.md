# LINES-GEOMETRY: at equal local distortion, does the SHAPE of the coding error change how it composes?
Frozen Sun Dec 27 11:34:54 CET 2026, before any run and before the code exists. Operator's go: 2026-12-27 about 11:30 ("Go").
Mac, 0 dollar, after the threshold test frees the GPU. Validation only; WikiText-2 test never read.
Origin: the second reader's note on K0 (journal 183) and its single-matrix identity (LINES-THRESHOLD-ADDENDUM-3).
Fact that shapes the design: K0's arm S (f = .857) is W + .857 (W_hat - W), a UNIFORM scaling of the coding error
(ktests/recipe_twin.py). K0 therefore measured amplitude only. This test holds amplitude fixed and changes the shape.

## Arms (K0's machinery and budget: Qwen3-0.6B-Base, 1.0 b/w, zero block steps, then 512 global steps, seed 0,
## validation 20 windows; U is on disk from K0: 35.667167 then 27.717936, held-out KL 1.25807 then .98858)
Every coder call returns W + e', e' built from the true coding error e = W_hat - W of that call and rescaled so that
its distortion in the metric the coder itself minimises on the clean stream equals that of e (if that metric is not
reachable at the call, equal Frobenius norm, and the test is renamed "equal weight-error energy"; to be pinned in
writing before the first step).
 ROT  e with its input directions scrambled by a fixed random orthogonal map (a signed permutation is enough).
 SIG  e restricted to the input directions that carry the data (the top principal directions of the input second
      moment holding half of its trace), "an error that reads the signal", as a deletion does.
 OFF  (third arm, only if time allows) e restricted to the complementary directions, "an error that reads what the
      data rarely visits".
Gate: the option run with the identity transform reproduces U to the printed digit.

## What the single-matrix identity predicts (written now, it corrects what the main session told the operator in
## chat, "a scrambled error should be worse"): an isotropic error has R = lambda_d / lambda_h = 1, hence neither
## contraction nor growth; an error that reads the signal has R under 1 and contracts; a coder that minimises a
## data metric pushes its error off the data, R over 1, and grows.
 G1 before the global stage, held-out KL is ordered SIG < ROT < U (and U < OFF if OFF is run). My odds: .40.
 G2 before the global stage, SIG is under U by at least .03 nat of held-out KL. My odds: .55.
 G3 after the 512 global steps, SIG is still under U by at least .015 nat in E = ln(ppl / 11.817640). My odds: .40.
    (One seed; the seed gap is .016 to .026 nat, so G3 alone decides nothing.)
 G4 local reading on gate and up, same h and d for all arms: median R is ordered SIG < ROT < U, with ROT between
    .8 and 1.25. My odds: .55.
 NULL if SIG, ROT and U are within .02 nat of held-out KL before the global stage: at equal local distortion the
    shape of the coding error does not matter at this rate (the structural error dominates), and "a coder designed
    for composition" is dead for this recipe.
The causal word is "shape at matched distortion": the residual also carries differences in how each arm interacts
with the structural error.
