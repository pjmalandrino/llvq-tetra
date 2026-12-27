# PREDICT-REAL3, frozen Sun Dec 27 02:05:14 CET 2026, before TOY/real3.py
Derivation tested. Under a displacement of size t every clean block answer loses a share of itself, g(h+d) = (1 - q) g(h) + rest, q of order t (attenuation, second order). The lost shares are signal. They pile up in d as d_sig = - sum_(j<k) q_j g_j(h), correlated with the token, and the next block reads less signal: that is the odd term.
Test: regress d_k on the clean increments g_0..g_(k-1), one scalar an increment, pooled over tokens. d = d_sig + d_rest. Probe both alone, at their own size, and at -d_rest.
U1 median over MLPs of the share of the odd energy loss, [r2(-x) - r2(x)] for x = d_sig over that for x = d, scale .5: at least .5. P = .45. Under .2 kills the account in this scalar form.
U2 coefficients: at least 70 % of the q_j weighted by |g_j|^2 are positive (d opposes past increments). P = .8.
