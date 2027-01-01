# Frozen before toyR.py runs (exactly solvable toy, "toy R")
Toy: state h in R^d, |h|^2 = sig2; unembedding U (V x d) iid N(0,1), offset b (Zipf log-unigram); p = softmax(b + U h).
Damage of group i = rotation R_i = expm(eps_i A_i), A_i skew Gaussian (independent), after a fixed orthogonal block O_i. G = 24, d = 64, V = 512.
psi(s) = E log sum_v exp(b_v + sqrt(s) g_v); J = 2 sig2 psi'(sig2).
R1 mean KL of every rotated state = J (1 - cos), J from psi alone: ratio 1 within 2 %.
R2 joint of independent groups: 1 - Z/J = prod (1 - s_i/J): Z within 3 %.
R3 joint of the inverse rotations (sign flipped errors): same Z within 3 %; same lambda within 0.02.
R4 lambda (root of theory5's cross term, u = the b path) = 1 - cos within 0.02; L = psi((1-lambda)^2 sig2) - psi(sig2) + lambda J within 5 % (joint).
R5 groups sharing ONE generator (same singles): joint = J (1 - J1(2t)/t), t = sum eps scaled, within 5 %: super-additive.
R6 mean Bhattacharyya distance = psi(sig2) - psi(sig2 (1+cos)/2) within 3 %; it is NOT additive (joint below sum of singles by over 5 % at Z near J/2).
