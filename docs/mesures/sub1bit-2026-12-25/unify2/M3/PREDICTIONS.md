# M3 predictions, frozen before any array that could decide them is read

Author: third mathematician of unify2 (angle: top-down). Written from the theory alone (NOTE.md sections 2 to 4, not
yet written out when this file was hashed; the derivations are summarised under each prediction). English, no em dash.

## What I had seen when this was written (declared exposure)
- Read in full: DOSSIER.md, v4/V4.md, v4/GRAM.md, encoder-law/NOTE.md, encoder-law/B/NOTE.md, priorart/A and C, the head
  of priorart/B, journal points 162 to 164, 170, 175 to 181, 194 to 237.
- Numbers seen through those notes: the eight-arm ladder table of encoder-law/B/NOTE.md section 9 (alpha, noise, KL,
  top-1 changed, pooled, one number an arm); from it I computed by hand noise^2 / (1 - alpha^2) for the eight true arms
  (3.4, 6.8, 6.5, 7.6, 7.6, 12.1, 6.2, 7.5). On MMLU: the amplitudes kept quoted in the journal (.58, .65, .77 for the
  sealed 4B, 8B, 14B; .44 to .62 for Tetra arms; .98 and .96 for AWQ), the four-letter KL and agreement of seven 4B arms
  (point 223), flips and losses of section 5 of B/NOTE.md.
- NOT seen: any per-token or per-question array; any residual covariance; any energy ratio of coded over original
  logits; the columns "model S" and "model G" of encoder-law/B/d/ladread.txt; any file of unify2/M1, M2, CRIT.
- Only the names, keys and shapes of the arrays were listed (no value printed): encoder-law/B/d/lad_true_<arm>.npz
  (true_z and true_q of shape 32 x 256 x 4: the original's logits on its four best tokens and the coded model's logits
  on the same four, from ladder.py line 45), and the MMLU dumps (file names, line counts, two header lines).

## Notation
z: original logits on a candidate set S (four letters on MMLU; the original's four best tokens on running text).
zhat: the coded model's logits on the same set. C: centring over the set. Pooled least squares over tokens or
questions: C zhat = alpha C z + b + eps, alpha a scalar, b a fixed centred 4-vector (by letter on MMLU, by rank on
running text), eps the residual. e_t = |eps_t|^2. Sigma = Cov(eps). n^2 = E|eps|^2 / E|C z|^2. Energy ratio
rho_E = E|C zhat - b|^2 / E|C z|^2 = alpha^2 + n^2 (exact, the residual is orthogonal to C z).
Rotation identity (exact, any perturbation, final RMS norm then a linear readout P_S = C U_S Gamma sqrt(n)):
zhat_t = cos(theta_t) z_t + sin(theta_t) P_S u_t, theta_t the angle between the clean and the damaged final stream
at token t, u_t the unit orthogonal direction of the gap.

## P1. On a fixed readout the SHAPE of the noise covariance belongs to the original, not to the coder
Derivation: by the rotation identity eps_t = sin(theta_t) (P_S u_t minus its part along z_t). On MMLU the set S is the
same four tokens at every question, so P_S is one fixed 3-dimensional map. If the orthogonal gap direction has no
coder-specific structure inside the row space of P_S, then Sigma_arm = sigma_arm^2 Sigma_M: one scalar an arm, the shape
from the original's readout. This is what lets level 3 carry one number for the noise. Not in the journal: every
decision model there used an isotropic noise and none compared shapes.
Data: every FULL dump of docs/data/mmlu-dumps/ with its original (4B, 8B, 14B), read by the header's model line.
Statistic: S_a = Sigma_a / trace(Sigma_a); D_a = S_a - C/3 (C/3 is the shape of isotropic centred noise).
- L1a (gate, not a claim): if the median Frobenius norm of D_a over arms is under .03 the shape is the trivial one
  and P1 is declared UNINFORMATIVE. My odds that it is informative: .60.
- L1b: for each original with two full arms or more, the mean over pairs of arms of cos(D_a, D_a') (Frobenius) is at
  least .80. KILL under .50. Odds .60 (given L1a).
- L1c (across coder families, the strong line): on the 8B and on the 14B, cos(D_awq, D_x) is at least .70 for every
  Tetra-type arm x (file names tetra, dclm, dclm-ft, vod). KILL under .30 on either model. Odds .50 (given L1a).
- Zero-parameter sequel, NOT checkable by me (needs one tensor read, no forward pass): the common shape is the centred
  Gram matrix of the four letters' unembedding rows through the final gain, C U_S Gamma^2 U_S' C. Odds .40.
If P1 fails: the gap has coder-specific structure in the readout subspace, Sigma must be carried in full for each arm,
and the reduction of level 3 to (alpha, b, one noise size) is not available on a task readout.

## P2. Separation of variables on running text: the token's noise scale is common to all coders
Derivation: e_t = sin^2(theta_t) |P_{S_t} u_t|^2. The readout gain |P_{S_t} u|^2 depends on the candidate tokens' rows
only (the original); the conjecture added is that the angle factorises, sin(theta_t^arm) ~ s_arm f_t, f_t a fragility
of the token in the original network. Then e_t^arm ~ s_arm^2 g_t^2 chi, g_t^2 = f_t^2 x readout gain, the same for
every coder. Consequence for level 5: a decision predictor would need two scalars an arm (alpha, s) plus one map g_t
read once on the original.
Data: encoder-law/B/d/lad_true_<arm>.npz, eight arms on the same 8,192 positions (r4x1.0, r4x1.5, r3x1.0, r3x1.25:
rounding; g4i0, g3i0: GPTQ; c1.0, n0.5: containers). Positions whose original row differs between files are dropped.
- L2a: Spearman over tokens of e_t between two arms of different families: median over the cross-family pairs at
  least .25, every pair at least .15. KILL: median under .10. Odds .70. (Null of a homoscedastic noise: 0.)
- L2b (decision, held-out family). g_t^2 = mean over the arms of the OTHER families of e_t / mean_t(e_t). Model S:
  zhat = alpha z + b + s xi, xi standard normal on the four then centred, one size. Model H: the same with size
  s g_t (g_t^2 normalised to mean 1). alpha, b, s read on the arm. Predicted share of positions where the best of
  the four changes, against the measured one. Line: mean over the eight arms of |error of H| at most 2.0 points AND
  at most half of the mean |error of S|. KILL: mean |error of H| larger than mean |error of S| minus .5 point.
  Odds .50.
- L2c (sign): Spearman over tokens between g_t^2 (all arms) and |C z_t|^2 is positive, at least +.15: a candidate set
  whose rows are far apart has both larger clean gaps and larger noise. KILL: under 0. Odds .60.
If L2a holds and L2b fails, the scale is common but a Gaussian draw of that scale is still the wrong decision model.
If L2a fails, the token's noise is coder-specific and no original-only map exists.

## P3. One number on a generic readout, two on a task readout
Derivation: by the rotation identity, if the readout gain of the gap direction equals that of the signal direction
(a generic readout), rho_E = cos^2 + sin^2 = 1: the amplitude lost is the shadow of the noise and (alpha, n) is ONE
number. On a task readout the clean state is aligned with a few rows far more than a gap direction is, and the kept
amplitude is the retention of that small component (NOTE.md section 3: alpha_S = rho-weighted sum over groups of the
direct logit share times the kept answer); then rho_E falls well under 1 and two numbers are needed. This would
explain why the pair (alpha, noise) adds nothing to the KL on running text (point 230) and is needed on MMLU (point
224). Not in the journal: rho_E on either readout for the eight arms or for the dumps (the first mathematician gives a
"sum of squares" for three arms on the vocabulary-centred readout).
- L3a: on the eight true ladder arms (running text, four best tokens) rho_E lies in [.85, 1.15] on at least 6 of 8.
  KILL: 4 or fewer. Odds .55.
- L3b: on MMLU, rho_E is at most .75 for every 2-bit-class arm of the 4B with a FULL dump (tetra, dclm, dclm-v4,
  dclm-down1223, dclm-ft, tetranu-ft) and at least .88 for the AWQ arms of the 8B and the 14B. KILL: two 4B arms or
  more above .85, or an AWQ arm under .80. Odds .70.

## P4. For the main session, on a family never opened (not checkable by me): the regime is set by the TYPE of the
## perturbation through a quantity computed from the weights alone
Statement (NOTE.md section 4). For a writer matrix W (o_proj, down_proj) replaced by What, with H the second moment of
its input, define D_H = tr(dW H dW') / tr(W H W'), E_H = tr(What H What') / tr(W H W'). Then the lost response of
that matrix in the metric H is kappa_H = (D_H + 1 - E_H) / 2 (an identity: half the distortion plus half the energy
lost). Classes: unbiased additive noise, E_H = 1 + D_H, kappa = 0 at ANY noise level; norm-preserving codes, kappa =
D/2; least-squares (centroid) codes and deletions with no overlap, kappa = D.
Test: on Llama-3.2-1B or Pleias-350m, perturb the writers only, three classes at the SAME clean single-group error
energy per group (so that the plain sum is the same): (i) Gaussian noise, (ii) magnitude pruning, (iii) rank
truncation. Hash, then probe and assemble.
- L4a: the probed scalar lost response of each group is within .03 of kappa_H (median over groups), rank at least
  .90 over groups, for classes (ii) and (iii); |kappa| under .03 for class (i). Odds .45.
- L4b: the transport K0 is within 25 % of the joint KL for class (i) and more than 60 % too high for (ii) and (iii)
  when their median kappa_H is above .25. Odds .55.
- L4c: the walk with kappa_H in place of the probed Q' (no coded group run on a displaced stream) is within 15 % of
  the joint on the three classes. Odds .35. KILL of the class statement: L4a fails on rank for (ii) and (iii).

## P5. For the main session, weights only: Tetra writers
From the sealed weights and the original's, kappa_iso = (D + 1 - E)/2 per row. Prediction: for Tetra-coded rows whose
scale is the row's own norm (before any row-scale training) kappa_iso is between D/2 and D, that is .04 to .09 at
2.15 b/w, against under .01 for a 3-bit uniform grid of equal D; trained row scales move E_H toward 1 on the
calibration metric and bring kappa_H under D_H / 2. Odds .60 and .50.
