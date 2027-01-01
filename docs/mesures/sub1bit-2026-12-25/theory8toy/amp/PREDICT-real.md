# Predictions for real models from theory8toy/amp (frozen before any such measurement is read; the nine readings used to find line 1 are theory6's Q06, SM, Q17)
Protocol: theory6/split.py, "moved" (roll along positions, one random sign a position, rescaled by the damaged stream, first position restored). Per single group read KL_i, Q_i (half the Fisher variance of the logit error, column "quad") and lam_i (its regression on log u - log p, column u/v). V = E Var_p(log p/u).
Q^ = sum_i (Q_i - V lam_i^2/2) + (V/2)(sum_i lam_i)^2.        LAW TO TEST: Z_moved = exp(Q^) - 1, no fitted number.
1. On a model not used here (Pleias-350m, Llama-3.2-1B or SmolLM2-135M), all groups, MLP alone, attention alone: within 15 % for Q^ under 1.2. REFUTED if two of the three miss. The sum of the singles must miss by more than 30 % for all groups together.
2. Final-state error energy of the joint over the sum of the singles': 0.85 to 1.35. There is no per-block gain to look for: transport adds, the price rises.
3. lam_joint / sum lam_i in 1.0 to 1.35; rest: (Q - V lam^2/2) joint over sum in 0.85 to 1.05.
4. Factor all groups between 1.5 and 2.6. On Qwen3-0.6B a random HALF of the groups: factor 1.27 +- .12 (computed from Q06's own singles; the full set reads 1.84).
5. The excess sits on confident positions: on Qwen3-0.6B, split the 1,024 positions by the original's p_max; factor on p_max > .9 at least 1.5 times the factor on positions of entropy above 3 nats.
6. Containers (closed forms in the singles of both): before the repair on the compressed stream the two containers' F(all +)/S' differ by less than 10 % on Pleias-350m; the gap (.79 against 1.00) appears with the repair.
Where the law is known to fail: errors that keep their place (sign flipped in place): right within 7 % for Q^ under .45, 17 to 90 % too high above .7. It is a law for incoherent errors, not yet for the true assembly.
