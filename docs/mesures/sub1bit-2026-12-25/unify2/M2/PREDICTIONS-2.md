# PREDICTIONS-2 of the dynamics note: what the block picture says of a third family

Status, stated first: these lines are POST HOC on Qwen3-0.6B-Base and SmolLM2-360M (every number of NOTE.md
sections 2 to 5 was computed on their arrays before this file was written). They are blind only for a family
whose arrays I have not read. The duel left four Llama-3.2-1B arms on disk (duel/windows/truth_l_*.npz and
pred_l_*.npz: g3i0, g3s0, r4x1.5, r5x1.5); I have not opened them. From the journal I know only that K0's mean
absolute error on these four arms is 12.4 % (point 175) and the laws' signed errors on two of them; I do not
know K0's signed error by arm, nor any block quantity. The model itself is not opened; only those arrays.

Definitions as in NOTE.md section 2 and scripts/c1_block_terms.py, c4_balance.py, c7_iota.py, unchanged:
gamma_l = Rprop/R of block l; reference = the arm with the smallest mid-depth R (expected: r5x1.5);
A = median over blocks 5 to n - 3 of (RI + PI + CI)/R; leak = 1 - geometric mean of the reference gamma over the
same blocks; iota = A/leak; rho, chi, eta as in c4_balance.py; kappa = joint KL over the final pooled R.

 N1 (the gain belongs to the original block). For each of the three other arms, the median over blocks 5 to
    n - 3 of gamma(arm)/gamma(reference) lies in [.97, 1.03]. REFUTED if any arm is outside [.95, 1.05].
    Odds .70.
 N2 (near marginal stability, same balance). On the reference arm: geometric mean of gamma over blocks 5 to
    n - 3 in [.90, .99]; median cosine chi/sqrt(rho) in [-.35, -.10]; median rho in [.20, .70]; the last block's
    gamma above 1.15. REFUTED if two of the four fail. Odds .65.
 N3 (the sign of K0's error is the sign of -A). On every arm where K0's KL is off by 5 % or more, sign(K0 -
    joint) = sign(-A). REFUTED if it fails on two arms or on the arm with the largest |K0 error|. Odds .70.
    Beside, not a line: ln(K0/joint) against -.78 iota.
 N4 (one constant from the stream to the KL). joint KL / final R lies in [2.5, 4.5] nat on every arm whose
    final R is under .25. REFUTED if any such arm is outside [2.0, 5.5]. Odds .60.
 N5 (needs a run, for the main session to decide; not testable on disk). On a family never opened, containers
    at .5 b/w: iota in [-4, -2], and K0's final gap energy between 2.5 and 4 times the true one. Amplitude
    kept: alpha sqrt(1 + t) = 1 - abar with abar under .05 for GPTQ at 3 and 4 bits and abar over the mean lost
    response of the MLPs in [.55, .85] for containers. Odds .50 and .45.
