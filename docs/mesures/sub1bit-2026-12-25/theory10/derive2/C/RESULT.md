# When does the direct part dominate the fixed part? (agent C, Proposition 3)

**Verdict.**
1. No order argument and no general condition separates them. Both parts have the same order in eps, in both regimes. The ratio can be set to any value with every first-order quantity unchanged (P2).
2. What was called dominance is mostly coherence, not size. On the real panels the two parts are close per position (rms 67.9 against 46.0). They part when averaged: the direct part keeps 8.5 % of its size, the fixed part 3.3 %. The factor 3.83 is 1.48 of size times 2.58 of coherence (*computed*, post hoc).
3. A criterion survives for the SIZE only. X (below) needs first-order passes and no mixed derivative. In the trained toy it ranks the size ratio at .82 to .95, and the ratio of the means at -.02 to .36. **No computable criterion was found for the means, which are what the law uses.**
4. The toys reproduce the direction and not the amount. Trained toy, structured errors, coded context: 1.29 to 1.52. The real 3.83 is not explained.
5. The dimension-factor mechanism in the brief is refuted.

Notation: G_k = F_k + g_k E_k. R mean = rms over panels of |direct| over the same of |fixed|, each panel being a mean over positions. R size = the same with the per-position rms. Coherence = mean / per-position rms.

## PROVEN
**P1. Orders.** All errors scaled by eps: q - p = O(eps), GN = O(eps^2), z_uv has both parts at eps^2, so NL_fixed and NL_direct are both O(eps^3). Coded context held, only the gated errors scaled: q - p = O(1), and GN, NL_fixed and NL_direct are all O(eps^2). The real panels are in the second regime. In both, the leading ratio does not depend on eps.
Check (*toy*, slopes from .01 to .3 or 1): all scaled, sign code, GN 2.01, fixed 2.98, direct 2.99. Context held: 1.99, 2.04, 2.03.

**P2. No criterion from first-order data.** Take a pair, a upstream and b downstream, at a node with gate g_b. Let phi be smooth with phi(h*) = 0, first derivative M (any matrix) and second derivative 0 at h*, and phi = 0 near the clean state (a bump). Replace E_b by E_b + phi and F_b by F_b - g_b phi. The node state, p, q, KL, GN, x^u, x^v, every transport and FIXED are unchanged. DIRECT gains J_norm T M x^u_b, which is arbitrary. In the same way a quadratic term in F_b moves FIXED alone. So any valid criterion must contain J_E_b applied to the inherited error. Two extremes: a linear network without normalisation has FIXED = 0, a constant jump has DIRECT = 0.

**P3. Radial identity.** Every group reads a normalised stream, so F_k and E_k are unchanged when each position is rescaled (up to the norm's epsilon). Write x = alpha h + t, alpha_i = <x_i, h_i>/|h_i|^2 at each position. Then
  J_E x = J_E t, and D2G[x, y] = - J_G(alpha_x t_y) - J_G(alpha_y t_x) + D2G[t_x, t_y].
The direct part does not see the radial part of an inherited error. The fixed part turns it into a first-order loss of response. Same for the final norm. (Toy check: 3e-16.)

**P4. Parity.** If the gated errors are independent with sign-symmetric laws and the context is clean, the eps^3 terms of BOTH parts have zero mean over draws, being odd in one error. Their means start at eps^4.
Check (*toy*, average over the four sign flips): slopes 3.99 fixed, 3.94 direct. There the fixed part is 11 to 21 times the direct part.

## Structure of the ratio (derivation under scale assumptions, not a bound)
Both parts are a change of a group's Jacobian applied to an error: DIRECT_k = J_E_k x, the change made by the code; FIXED_k = (DJ_G_k[x^u]) x^v, the change made by moving the state. With s = |J_E x| / |J_G x|, delta = |x|/|h| and c of order 1 for the curvature:
  ratio of sizes ~ s sqrt(number of ordered pairs) / (c delta sqrt(number of groups downstream)).
- delta is the error against the STREAM, not against the group's output. The residual stream suppresses FIXED when the upstream group is a small part of the stream.
- FIXED merges two transported errors at every later group. DIRECT acts at the gated downstream groups only. So an early downstream group favours FIXED.
- Width: under random features a second derivative along two independent directions is a sum over neurons with the same count as a first derivative. No dimension factor remains in size. Only the normalisation's own curvature is suppressed, through the overlaps with h.
- Block 0: its output is most of the stream, so delta and alpha are of order 1 and FIXED is large.

**X** = sqrt( sum_k |J_E_k (gu_k x^v + gv_k x^u)|^2 / [ sum_m (|J_G_m x^u| |x^v|/|h_m|)^2 + (|J_G_m x^v| |x^u|/|h_m|)^2 + 2 (|x^u_N| |x^v_N|/|h_N|)^2 ] ).

## OBSERVED ON TOYS
Random net: pre-RMSnorm, gated MLP groups, D 64, 16 groups, 12 seeds x 8 quadruplets (pairs: 40 seeds). Exact derivatives; GN + fixed + direct equals autodiff D_uv to 15 digits. Error size .60 of the output matrix for every type. Slopes are of log R in log x; seed sd in brackets.

| varied | predicted | R size: noise / sign | R mean: noise / sign | holds? |
|---|---|---|---|---|
| eps, .01 to 1, clean context | 0 | -.01 / -.01 | -.23 (.09) / +.06 (.16) | yes at small eps; noise falls at large eps (P4) |
| width, 16 to 256, clean context | +.5 (brief), 0 (mine) | +.44 / +.58 | -.01 (.22) / +.46 (.20) | neither: rises, then flattens at .80 to .84, below 1 |
| h0 / F, .5 to 16 | +1 | +.62 / +.67 | +1.01 (.19) / +.70 (.21) | sign yes; size slope under 1 |
| groups N, 8 to 64 | about 0 for random depths | -.55 / -.52 | -.30 (.46) / -.49 (.46) | no: deeper nets favour FIXED |
| depth gap, 1 to 12, upstream fixed | + | +.70 / +.73 | +.96 (.45) / +.70 (.51) | yes |
| earliest group, 1 to 16, gap 3 | + | +.87 / +.91 | +.59 (.54) / +.43 (.31) | yes |

**Error type changes the coherence, not the size** (pair 4, 8, clean context, eps 1, 24 nets):

| type | R size | coherence fixed / direct | R mean | direct larger |
|---|---|---|---|---|
| noise | .61 | .32 / .04 | .08 | 0 of 24 |
| sign code | .86 | .05 / .41 | 7.19 | 24 of 24 |
| neuron mask | .90 | .05 / .36 | 6.35 | 24 of 24 |
| low-rank cut | .79 | .07 / .42 | 4.91 | 24 of 24 |
| pure shrink | 1.06 | .23 / .54 | 2.49 | 24 of 24 |

- At eps .1 the structured types give 1.06 to 1.19. The gap at eps 1 comes from FIXED changing sign, hence near zero.
- With a coded context this contrast disappears (sign .51, noise .72). It is a property of one setting.

**Trained toy** (attention + gated MLP, 8 groups, D 48, second-order chain, 10 nets x 8 quadruplets, eps 1). Brackets leave one net out.

| type | R mean, clean context | R mean, coded context | R size, coded | coherence fixed / direct, coded |
|---|---|---|---|---|
| noise | .81 [.76, .86] | .89 [.83, 1.01] | .81 | .06 / .06 |
| sign | .95 [.92, .98] | 1.52 [1.44, 1.71] | 1.07 | .11 / .16 |
| mask | .98 [.93, 1.06] | 1.29 [1.25, 1.34] | .88 | .08 / .12 |
| low rank | .96 [.91, 1.01] | 1.38 [1.29, 1.42] | 1.02 | .12 / .17 |

- The ratio leaves 1 when the errors are structured AND the context is coded. Structured error alone is not enough here. At eps .1 the picture is weaker: noise 1.54, sign 1.16.
- Selecting the 30 panels of 80 with the largest |C| does not raise R in general (up in 3 of 12 settings). Selection on |C| is not an evident cause of the real ratio.
- MLP of block 0: its output is about 2.2 times the stream it meets. Quadruplets holding it have the larger fixed part per position in 12 of 12 settings, and a lower R mean for sign (1.16 against 1.93) and mask (1.03 against 1.63), not for low rank (1.41 against 1.27).

**Where the toys contradict the real numbers.** Random nets find FIXED dominant or equal in most settings. No toy with a coded context reaches 3.83. The toys' coherence gap is 1.4 to 1.5, the real one 2.6.

## POST HOC on the 12 panels (*computed* from s1.npz and s2.npz)
| | per-position rms, fixed / direct | mean, fixed / direct | coherence, fixed / direct |
|---|---|---|---|
| real | 46.0 / 67.9 | 1.51 / 5.78 | .033 / .085 |
| map | 45.9 / 43.9 | 1.35 / 3.22 | .029 / .073 |
- 4,096 independent zero-mean positions would give .016. The fixed part is near that floor: beyond 2 SE on 5 of 12 panels. Removing the window noise in quadrature gives 1.24.
- The map has the fixed part's size right and the direct part's size 35 % low. It has both coherences nearly right. That is consistent with the missing amplitude being in J_E.
- Without q07: fixed .96, direct 6.12. q07 has the two largest fixed means and, on q07h, the largest fixed size (125.7 at the nodes).

Spearman over 12 panels, [min, max] leaving one quadruplet out:

| predictor | log ratio of means | log ratio of sizes |
|---|---|---|
| depth of the earliest gated group | +.44 [+.03, +.65] | **+.80 [+.74, +.83]** |
| KL at the node | +.08 [-.14, +.32] | +.73 [+.66, +.85] |
| restored context groups | -.22 [-.35, +.01] | -.52 [-.61, -.40] |
| abs GN | -.60 [-.74, -.32] | -.29 [-.48, -.02] |
| number of MLPs | -.59 [-.79, -.46] | -.08 [-.28, +.13] |
| split-half agreement of the target itself | .34 | .83 |

- The ratio of means does not even rank itself across half the windows (.34). No predictor can be judged on it with these data.
- The size ratio follows the depth of the earliest group, as derived. Weak evidence: 10 quadruplets, 8 predictors tried on 3 targets, no correction. On the map the same row gives +.59.
- |GN| ranks the ratio of means but q07 weighs on it, and P2 forbids it as a general criterion.

## CONJECTURED
- C1 (falsifiable, size). Over new panels X ranks R size with Spearman above .6. In the toy sweeps every row with X above .8 has R size above 2.4; for X between .3 and .5 both parts are of comparable size. No threshold was fitted and none is claimed for the real model.
- C2 (coherence). The direct part stays coherent because the coded group's error is a loss of response, aligned with what the original group does. Replacing it by noise of equal size should keep R size within a factor 1.5 and at least halve the direct part's coherence.
- C3 (q07). The large fixed part comes from the block 0 MLP being most of the stream. |F_1|/|h_1| of the real model was not read here.

## Next measurement (specified, NOT run)
24 new quadruplets, one coded-context panel each, 16 windows never used here, outside the confirmation lot, same 4 nodes. Strata by earliest group: 4 with group 1, 6 with groups 2 to 8, 7 with 9 to 24, 7 later. Draw them without looking at |C|.
- Passes: 5 states for FULL and 4 for T at each node, so 36 forwards a window and panel, 13,824 in all. No F pass. About 2,300 s of Mac GPU (*estimated* from stage 1: 2,202 s for 12 panels at about 68 passes).
- Extra logs: |x^u|, |x^v|, |h|, alpha and the responses |J_G x| at every group, from states already computed. |J_E_k x| at each gated group needs two extra group evaluations. X follows.
- Noise arm on 8 of the quadruplets: gated errors replaced by Gaussian weight noise of equal output error, 4,608 more forwards (about 780 s). It is the only test of C2.
- Lines: C1; C2; and pooled rms by stratum, noise removed in quadrature. Do not score the per-panel ratio of means.

## Where the lab's map should fail
1. Upstream group that is much of the stream (block 0): FIXED large, x beyond the local regime.
2. Noise-like errors (3 to 4 bits): A near 0, DIRECT loses its coherent part, GN and noise rule.
3. J_E not of the form A J_F along inherited errors: DIRECT wrong in amplitude (seen: size 35 % low).
4. Clean context or many groups between the downstream group and the output: FIXED accumulates and nothing damps it.
5. DIRECT and FIXED of opposite signs and equal size (q07): the direct part alone says nothing on NL.

## Files
toy.py (exact split, checks in toy_check.txt), sweep.py / .txt / .json, coherence.py / .txt, trained.py / .txt / .npy, toy_checks.py / .txt, extra.py / .txt, posthoc.py / .txt.
Limits: the X formula was written before the sweeps and not tuned. The coherence split was found after reading the arrays. Toys have no massive first token, and the random one no attention.
