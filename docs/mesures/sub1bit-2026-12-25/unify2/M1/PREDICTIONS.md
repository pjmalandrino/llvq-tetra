# M1 (the operator): predictions frozen before any array that could decide them is read

Mathematician M1 of unify2. Written after reading DOSSIER.md, v4/V4.md, the journal points 149 to 151, 162 to 165,
169 to 170, 177 to 182, 204 to 205, 210 to 220, 226 to 237, the code of duel/laws.py and theory10/direction/{dread,
kder,dres,an}.py, and the text files theory10/direction/RESULTS-ADDENDUM-1.md and tables_k.txt (medians of kappa
and of its mask share: journal point 212).

## What I had seen of the arrays when this was written
- Names and shapes of the arrays of duel/windows, theory10/{direction/d, swap/windows, sat/windows, resp/windows,
  ladder/windows}. No value of them, with ONE exception: my schema script printed the string array `dist` of
  theory10/resp/windows/q_n0.5_R2.npz, and I read on it, for groups 2 to 5 of the .5 b/w container on the 0.6B,
  `left_by_probe` = .173, .237, .174, .225 (the share of the interaction the probe's matrix map leaves). This does
  not decide P1 or P2 (they are about the scalar projection of I on G, never printed anywhere I read), but it bounds
  P2a loosely, and I say so.
- No value of the columns ffr, frfr (k_*.npz) other than the medians of ffr/ff printed in tables_k.txt (K1: .266,
  .502, .279). No value of |f_r|^2. No value of the Gram g of d/<arm>.npz.

## Formalism the predictions come from (stated in full in NOTE.md)
For a group, I_s = E(h + s d) - E(h) and G_s = F(h + s d) - F(h). Scalar shadows of the lost-response operator, as
ratios of sums over positions but 0 of products over |h|^2 (token-normalised), 32 windows, massive positions kept:
    kappa(s) = -<I_s, G_s> / |G_s|^2      (lost response)
    iota(s)  =  |I_s|^2 / |G_s|^2         (interaction energy per unit of response)
    chi(s)   =  kappa(s) / iota(s) = -<I_s, G_s> / |I_s|^2   (projection index)
First order in s: f, j in place of G_s, I_s (kappa_1, iota_1, chi_1).
Theorem A (NOTE.md): for a mask of hidden neurons, -I_s is exactly the part of the ORIGINAL response carried by the
removed neurons. If that part is orthogonal to the kept part, the interaction is an orthogonal projection of the
response: chi = 1, iota = kappa, and the part of I that no scalar multiple of G explains is kappa (1 - kappa) |G|^2.
Theorem B (NOTE.md): for an additive weight error with no bias (the error uncorrelated with the weights), the
lost response vanishes at first order in the weight error, at every s; it starts at second order.

## P1. The mask is an orthogonal projection of the response (decided by theory10/direction/d/k_*.npz)
For each container X in {k_q_c1.0, k_q_c0.5, k_b_one1} and each MLP l of blocks 1 to L-1:
    chi_Pi(l) = sum(ffr / h2) / sum(frfr / h2),   sums over the 32 windows and positions 1 to 1023.
(ffr = <f, f_removed>, frfr = |f_removed|^2, f the first-order response of the ORIGINAL MLP to the real inherited
error, f_removed its part through the neurons the container removed.)
- P1a: the median over MLPs of chi_Pi lies in [0.85, 1.15] for each of the three containers.
- P1b: at least 18 MLPs of 27 have chi_Pi in [0.75, 1.25], for each of the three containers.
- Corollary scored beside (same numbers): nu_Pi = frfr/ff - (ffr/ff)^2 over kappa_Pi (1 - kappa_Pi), kappa_Pi =
  ffr/ff: median in [0.80, 1.25].
Refuted if any of the three medians is outside [0.85, 1.15]. My odds: .45. If it fails I expect chi_Pi ABOVE 1.15
(removed and kept neurons push the same way), odds .65 against .35 conditional on failure.
Meaning: inside the window, the lost response and the unexplained energy of the interaction of a mask are the first
and second moment of ONE compression operator T (mean T, covariance T - T^2). Outside, T is an oblique compression:
the lost response keeps its formula, the energy needs one more product of the original model (|f_r|^2).

## P2. One invariant separates the two classes at the real displacement (decided by theory10/direction/d/<arm>.npz,
## key g, weight index 0, mask index 0, windows joined with <arm>_w8.npz where it exists, groups 2.., MLPs)
- P2a (real containers q_c1.0, q_c0.5, b_one1): the median over MLPs of chi(1) and of chi_1 (first order: -<f,j>/|j|^2)
  both lie in [0.70, 1.10], for each container. Odds .50. (Theorem A gives 1 for an orthogonal mask; the coding of
  the kept neurons adds interaction energy that carries no lost response, in proportion to its share of the error
  energy, .20 and .09 by journal point 212.)
- P2b (unbiased additive coders q_r3, q_g3i0, b_r4, b_g3i0): the median over MLPs of |kappa(1)| is at most .05 and the
  median of |chi(1)| at most .25, for each arm. Odds .75. (Theorem B. Only kappa_1 of about .01 is in the journal,
  point 210; nothing at s = 1.)
- P2c (flatness, containers only): for each container and each s in {1, -1, .25, -.25}, the median over MLPs of
  |kappa(s) / kappa_1 - 1| is at most .20. Odds .45. (Theorem A makes -I_s the removed part of the original's FINITE
  response at every s and both signs; flatness is the extra statement that the removed neurons carry the same
  share of the finite response as of the infinitesimal one. It is what lets one map Q' read at one scale serve
  at all scales, as law v4 assumes.)
Refuted: P2a if any container's median of chi(1) is outside the window; P2b if any arm's median |kappa(1)| exceeds
.05; P2c if more than 2 of the 12 cells exceed .20.

## P3. The lost response of an additive coder is its bias, computable from the weights (new coder; any model,
## Llama-3.2-1B and Pleias-350m included; not decidable on disk)
For an MLP coded by an additive error Delta_m on down, up, gate, let lambda_m = -<Delta_m, W_m> / |W_m|^2 (Frobenius,
weights only). Then kappa_1 = lambda_down + lambda_up + theta_g lambda_gate + O(relative weight error), theta_g the
Euler factor of the gate computed on the original model (between .5 and 1.5 for SiLU).
- P3a: the bench's min-max rounding (rtng, no clipping, lambda about 0) and the bench's least-squares step
  rounding (rtn1, one step a row chosen to minimise the row's error, so that <Delta, coded W> = 0 and lambda = the
  relative weight error) at the SAME number of levels (8): kappa_1(rtn1) is at least 4 times kappa_1(rtng), median
  over MLPs, and lies in [.05, .20]; kappa_1(rtng) stays under .02.
- P3b: kappa_1(rtn1) is within 35 % of lambda_down + lambda_up + theta_g lambda_gate, per MLP in median, the lambdas
  read on the weights before any forward pass.
Refuted if kappa_1(rtn1) < 2 kappa_1(rtng) or if the median gap of P3b exceeds 35 %. Odds .60 (P3a), .45 (P3b).
Meaning: the "amplitude loss whose cause is unknown" of the literature is, for an additive coder, the Bussgang gain
of the coder; a coder tuned for the smallest weight error (centroid condition) buys it with a lost response equal to
that error, and an unbiased coder has none.

## P4. The gap between the mask share and the read lost response is the kept coder's own gain defect (unopened family)
On containers built by the same builder on Llama-3.2-1B or Pleias-350m at 1.0 and .5 b/w:
    lambda_kept = (kappa with the coded gate and up of the kept neurons - kappa_Pi) / (1 - kappa_Pi)
has its median over MLPs in [.045, .075] at both rates. (From journal point 212's medians I compute .063 (0.6B, 1.0),
.054 (0.6B, .5), .062 (1.7B, 1.0): known, same family. The prediction is that it is a constant of the coder and
carries to another family.) Odds .55.

Written by M1 before reading any value of k_*.npz (ffr, frfr) or of the Gram g. Date below from `date`.
Mon Dec 28 19:22:17 CET 2026
