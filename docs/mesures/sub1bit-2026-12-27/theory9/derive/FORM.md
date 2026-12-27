# FORM: the natural form of the law
**Principle.** The coded block's error is a random field over stream states. Keep its mean and its two-point function, drop the rest.
 d_(k+1) = d_k + (1 - Q') G_k(d_k) + f_k + (c - 1) eps_k + sqrt(r2 - c^2) |eps_k| z_k
 c = K(h, h+d)/K(h, h)   (memory, off-diagonal)     r2 = K(h+d, h+d)/K(h, h)   (energy, diagonal)
 K = the kernel of the unexplained error; to first order in the weight error, the block's tangent kernel weighted by the coder's covariance.
Two laws, one object:
- **Memory: geometry.** c = (1+t)^-p, t = |d|^2/|h|^2. One normalised map p = 1/2, a gated product p = 1, attention more, set by its logit variance. The coder cancels when d is uncorrelated with h along the coder's directions.
- **Energy: price.** What the coder pays for the displacement against what it pays for the unexplained signal: r2 = (1 + k t)/(1 + t) for one map. The coder does not cancel. In attention it is multiplied by the growth of sum_s A_ts^2, which c does not see.
**Absorbed from v3.** lam (off-diagonal, wrong abscissa: a in place of the turn); nu (diagonal, wrong form: pinned at 1 for a = 0 and linear); the clamp under the square root (r2 >= c^2 always, Cauchy-Schwarz); Q, b, Q' are the mean. No term added; nu goes, replaced by a number already read by the probe.
**Not reduced.** Q' stays apart from Q. The energy has no one-constant form: my own candidate (kappa) was refuted over scales. The kernel of the error alone does not give Q and Q': the cross moment with g is needed.
**Empirical still.** on MLPs p = 2.2 to 3.3 under the errors of ordinary quantizers (4 to 6 under weight noise and 1-bit containers) against 1.1 under isotropic ones: the direction of inherited error, not derived. The 1-bit containers' own streams, where the turn law fails. r2 at large displacement. That z ignores d.
**Cheap consequence, to run first (no new reading).** v3 with r2 read in place of 1 + nu a. Expected sign (CONJECTURE): up on the hybrid (-11 %) and 4 bits (-13 %), so nearer; up also on 3 bits (+10 %), so WORSE there. If it does not improve the mean error over the four ordinary arms, the diagonal was not the main miss in level.

## Two measurements that confirm or kill
1. **Pattern frozen, with sum A^2 read.** Every attention group alone, rounding at 3 bits, on the hybrid's own stream; pattern free, then frozen at its clean value in both blocks. Record c, r2, and P = sum over s>0 of A'^2 over the same of A^2.
 Confirms: ln r2 loses at least half when frozen, c rises, and ln r2(free) - ln r2(frozen) follows ln P across groups (Spearman at least .6).
 **Kills box 3 as the cause: r2 frozen not under r2 free in 60 % of the groups, or Spearman under .3.** The excess would then come from box 1b (the explained part), which survives freezing.
2. **Swap the coder's covariance at one displacement, attention included.** Gaussian weight errors with S = (H+damping)^-1, identity, H, at equal weight-error energy in each matrix's Hessian metric; all groups, one stream.
 Confirms: c within .03 rms across S; r2 ordered inverse-H > identity > H in 80 % of the groups.
 **Kills "memory is geometry, energy is price": c spread over .06 rms, or no order in r2 (under 60 % of the groups).** On attention this is untested today.
