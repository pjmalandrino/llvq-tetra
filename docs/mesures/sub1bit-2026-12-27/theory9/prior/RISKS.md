# RISKS: where a referee is most likely to say "this is known" (2026-12-26)

## 1. "Non-additivity is known, and for weight-only 4-bit quantization you are wrong" (C1, C5)
They will cite: 1911.07190, 2307.05657, and above all 2607.12266 (weight-only at 4 bits, sum over joint about 1.0), 2411.17525 (linearity theorem), 2608.24945 (two pairs, additive within .1 %).
Why it bites: our 4-bit arm uses one step per output row, no zero level, no calibration, on a 0.6B model, and its joint damage is near 1 nat. Theirs are fine-grained formats with small damage.
Experiment that answers: singles and joint for (a) rounding with groups of 128 and (b) GPTQ with groups of 128, at 4 and 3 bits, on the same model. Then a sweep of the grid step so that the joint KL runs from about .02 to 2 nat. Plot joint over sum against the sum.
- If the factor tends to 1 at small damage for all coders: C1 is a statement about damage level. Write it so, and cite the linearity theorem as the small-damage limit.
- If coders differ at equal sum: the format dependence is real, and it is the new part.
Also state that a pair test cannot see it. (mine) If pair terms add up, the excess grows like the number of pairs, so .1 % on one pair can be several per cent on 32 layers, and more with higher orders.

## 2. "Your replaced error is the interaction term of 2608.08188, and it is small" (C2, C7)
They will cite: 2608.08188 eq. 11 and figure 4; 2607.14630 lemma 1; 2609.11716 appendix E.6.
Why it bites: same object, published four months ago, with a recursion that works without it. In their figure the term looks negligible from 4B up.
Experiment that answers: on one 0.6B and one 4B model, at 3 bits with GPTQ and with rounding, report for each block the four numbers |P|^2, |C|^2, |I|^2 and <C, C+I>/|C|^2, by token and without the first position (a few tokens can dominate a global energy). Then compute their recursion and ours on the same runs.
- Expected if we are right (mine): their recursion fits the energy, c is still well under 1, and only the law with c gets the KL of the mirror and of the redrawn assemblies.
- If c is near 1 at 4B: replacement is a small-model or high-damage fact. This would shrink the claim, and it is better learned before submission.
Argument to write: energy cannot tell "kept" from "replaced"; the interventions that remove, rotate, redraw or reverse the residual can.

## 3. "The memory is a trivial identity plus a known kernel, and the local-error remark is folklore" (C3, C4, C6)
They will cite: 1906.01930 for the covariance of outputs under weight noise; mean-field correlation maps; 2609.34866, 2610.11226, 2611.27155 for C6.
Why it bites: for a linear map, c = x'E'E x' / x'E'E x is a definition written out. For noise-like E it depends on the network only, so quantizer independence is what one expects.
Experiment that answers: compute the noise prediction of c for each group (many draws of iid weight noise at the same displacement, with the group's real nonlinearity) and compare it with c of GPTQ, rounding and the containers. Report where structured coders leave the noise prediction.
Second experiment: freeze the normalisation scale at its clean value, then freeze the attention map, and read c again. Without one of these, C4 stays a conjecture.
For C6: claim nothing new. Give it one sentence and three citations.
