# PREDICT-0: prior, written before any number of synth2 is read
Question: is c = 1/(1 + lam a), a = |G|^2/|g|^2, a fact about LLMs or about our 1-bit containers?

## The null I can state in advance
If a coded group's residual is an isotropic random function whose covariance follows the group's own output (the random-weight kernel form of randvs/law.py, "E<eps(h),eps(h')> = kappa <g(h),g(h')>"), then
 c_null = <g(h), g(h+d)> / |g|^2 = 1 + rho, rho = <g,G>/|g|^2, and the energy ratio is |g(h+d)|^2/|g|^2.
With equal norms |g(h+d)| = |g(h)|, c_null = 1 - a/2: lam = 1/2 at small a. (Computed, two lines.) It is written beside every measured c.
A lam near .5 means: the error forgets exactly as fast as the group itself changes. A lam of 2 to 4 (what the 1-bit work found) means: the error forgets 4 to 8 times faster than the group.

## Probabilities (mine, before data)
- P1 one curve across RATES on the trained 0.6B, same quantizer family (2, 3, 4 bits), lam within a factor 1.5: 60 %. Reason: at fine rates the residual is linear in the weight error, so at a fixed displacement c cannot depend on its size.
- P2 the same curve also covers our 1-bit containers (within a factor 1.5): 35 %. The published lam of raw weight noise on the 0.6B (2.3 attention, 3.3 MLP) is the best hint for ordinary quantizers, and it is close to the containers' (3.3, 2.3).
- P3 the same curve covers the random twin (within a factor 1.5): 12 %. Expected in the twin: c near c_null, lam between .4 and 1.
- P4 v3 within 10 % of the joint at 2 and at 3 bits: 45 %. At 4 bits: 75 %, and I expect it to be uninformative there.
- P5 at least one ordinary arm is informative (S', v1, v3 spread over more than 5 % and median a over .1): 85 % (2 bits), 60 % (3 bits), 15 % (4 bits).
- P6 the direction of the displacement matters: a random isotropic displacement of the same size gives another c at the same a (lam off by more than 1.5): 60 %.

## What would refute "one curve" (applies to all arms; per-arm files restate it with numbers)
For each (network, quantizer, rate), lam_arm = least squares of 1/(1 + lam a) on the group-level c over all groups and displacement scales with a in [.02, 2].
- One curve over rates: max/min of lam_arm over the trained arms <= 1.5 and RMS residual of c around the single pooled curve <= .08. Refuted above 2.0 or .12. Between: undecided.
- One curve over networks: same rule, twin against trained.
- v3 as a law of level: error at most 10 % on every informative arm, and smaller than those of S' and of v1 on the average of informative arms. Refuted if v1 or S' is better on that average.
- An arm is informative if the largest gap between S', v1, v3 exceeds 5 % of the measured joint AND the median a on the law's own stream exceeds .1.
