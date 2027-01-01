# LINES-CONTEXT: two measures without training, to separate local amplitude from orientation. Frozen Sun Dec 27 14:50:14 CET 2026.
Operator's go: 2026-12-27 about 14:50 ("Go"). Mac, 0 dollar. Never the WikiText-2 test split.
Why: journal points 187 to 189. In the assembled student the reshaped arms have the SAME local distortion as U (.99,
unseen windows) and still win .089 nat; control 4 of point 187 read the clean stream and cannot say why.

## (a) Swap in context (K agent, after the damping arms; evaluation only)
State: the ID arm before the global stage (held-out KL 1.25807). For one block at a time, replace the coding error of
gate and up by its ROT form (the transform of ktests/recipe_geom2.py applied to the error and the H of THAT state,
matched distortion), nothing else recomputed: read the change D_k of the held-out KL. Then all 28 blocks at once:
D_all. Down, dose and neuron choice stay U's. If cheap, the same with down refitted, reported beside.
 C1 D_all is at most -.045 nat (half of the arm-level gain of .089). My odds: .55. If it fails, the arm's gain came
    mostly from what each arm recomputes (dose, neurons, refit of down), not from the shape itself.
 C2 the sum of the 28 D_k is between 70 % and 130 % of D_all (the gain adds up block by block in context). My odds:
    .55. If D_all is over 130 % of the sum, the gain is made in the assembly.
 C3 D_k is negative on at least 19 blocks of 28. My odds: .65.

## (b) Rotation of the residual on the output side (shuffle agent, the duel's bench; evaluation only)
Model Qwen3-0.6B-Base; arms: grouped rounding 3 bits, grouped GPTQ 3 bits independent, the 1-bit container. In the
assembled coded model, at each coded group, the error on the stream really seen is split as v4 does (explained part
-Q g + b |h| kept as it is; residual eps); eps is replaced by a transformed eps, group after group, the stream being
recomputed downstream each time. Transforms, each with 2 draws, paired on the same validation windows (8 of 1,024):
 R0 identity (must give back the joint).
 R1 an orthogonal map that keeps the covariance shape of the residual: random sign flips in the eigenbasis of the
    residual's covariance, fixed per group. Keeps the norm token by token, the Gram kernel, c, r2, rho and the
    covariance: everything v4 uses.
 R2 a dense random orthogonal map: keeps norms and the Gram kernel, changes the covariance shape.
 R3 the residual of another token of the same window (permutation): keeps the covariance shape, cuts the link with
    the token. This is the earlier "blind draw", for continuity.
 O1 R1 moves the joint KL by less than 5 % on each of the three arms: v4's description is sufficient for what it
    keeps. My odds: .35.
 O2 R2 moves the joint by more than 5 % on at least two arms. My odds: .65.
 O3 R1 and R3 LOWER the joint on at least two arms each (a residual tied to its token and to the stream costs more
    than an untied one of the same statistics). My odds: .60.
 Dead for v4's sufficiency: R1 moves the joint by more than 10 % on two arms of three. Then the Gram kernel and the
    covariance shape do not carry the orientation that matters, and a term for it is missing.
