# Predictions of the toy for REAL models (theory8toy, frozen before any result of theory7a was read by me; I have read its PREDICT-1 and its statements T1 to T3 only)
Object: theory7a's assemblies on Qwen3-0.6B and Pleias-350m, 1.0 b/w, raw splices, block 0's attention left original.
S+ = sum of single KLs, S- = the same with every error's sign flipped, Se = (S+ + S-)/2. F(eps) = joint KL with signs eps, sat = mean of F over random signs (at least 16 draws, else widen every band on sat by its standard error).
J = E KL(p_x || p_x') over pairs of positions of the ORIGINAL model = mean over x of sum p_x log p_x minus sum_v pbar_v mean_x' log p_x'(v). F0(x) = J (1 - exp(-x/J)).
1. J / E KL(p||u) lies in [2.0, 2.8] (toys 2.19 to 2.46). Qwen3-0.6B: C = 4.85, so J in [9.7, 13.6].
2. sat / Se in [0.80, 1.15] for each container and model; central value F0(Se)/Se, about 0.95 at Se = 1.2 and 0.92 at Se = 1.9. REFUTED outside. (Toys: 16 rows, 0.84 to 1.10.) Known risk: errors moved to other positions compound on real models (1.84 to 2.50, theory6) and never in the toy (0.86 to 1.01). If sat/Se > 1.15 the toy lacks the compounding and its law is dead on real models.
3. The two containers differ in sat/Se by less than 0.10. Hence the pair 0.94 / 0.80 is NOT saturation: a pure saturation gives at most 0.03 between them. This opposes theory7a's H2, which asks products under neurons by 0.14.
4. Coherence is positive for both containers: F(all +)/S+ minus sat/Se is at least 0.15.
5. Forgetting is made by coherence plus an even part that adds: lambda(sat) is below 0.80 of lambda(all +), and lambda(sat) = sum over groups of [lambda_i(+) + lambda_i(-)]/2 within 35 %.
6. Sum over groups of L_i = (V/2) sum lambda_i^2 within 15 %, V = E Var_p(log p/u) (4.79 on the 0.6B): singles forget little because L is quadratic, not because they do not forget.
7. No distance repairs additivity: for the all-plus joint, (joint/sum of singles) in Bhattacharyya distance is within 10 % of the same ratio in KL (toys: within 10 % on 16 of 16). Refuted if Bhattacharyya reads within 5 % of 1 where KL is more than 15 % away from 1.
8. In the unit -ln(1 - KL/J) the sign-randomised ratio is in [0.85, 1.20].
9. Sum of the shifts, Zsum = KL(p || softmax(log p + sum_i [log q_i - log p])), computed from the singles alone, is closer to the raw all-plus joint than S+ is, for both containers; it does NOT reach it within 10 % on both. (Toy, block 0 out: 12 of 12 closer, 0.71 to 0.83 of the joint.)
Not from the toy, a fit on 12 compressed states already in the journal (retro.log): 10. KL / lambda of any compressed model with errors of the true sign is 3.7 within 20 %.
What I do NOT predict: the order of the two containers. The toy gives the wrong one (products more super-additive than neurons).
