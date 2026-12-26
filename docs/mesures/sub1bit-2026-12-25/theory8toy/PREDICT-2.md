# Frozen before any damage is put in the trained toy (toyM.py, net0; toy R's laws carried over with no fit)
J = E KL(p_x || p_x') between two contexts of the ORIGINAL net (computed). S = sum of singles. Groups: 6 attentions + 6 MLPs.
N = delete hidden units, refit the output map by least squares; P = data-weighted rank-r truncation of up and down. Attention is rank-r in both.
P1 lambda of the joint is proportional to its KL: KL/lambda constant within +-15 % over all containers, levels, signs; the constant lies in [J/2, J] (calibrated shrink / norm-preserving rotation).
P2 sign-randomised assembly: sat/S = J(1-exp(-S/J))/S within 8 %.
P3 evenness: sum s(-) / sum s(+) in 0.8 to 1.2 for each container.
P4 repaired joint / S at equal S (1.2 to 2 nat): N above P.
P5 sum of the singles' L under 10 % of S, joint L/Z at least 3 times that share, at S above 1.
P6 the errors P concentrate more over positions: participation (E S_x)^2 / E S_x^2 lower for P than for N at equal S.
P7 errors moved to other positions: joint/sum above the raw real joint/sum? No: toy R says at most 1 (independent errors). Refuted if above 1.05.
