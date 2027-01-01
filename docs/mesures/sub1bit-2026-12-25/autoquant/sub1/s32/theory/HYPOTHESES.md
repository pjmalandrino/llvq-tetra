# Hypotheses, written before any array below is opened or any pass is run (2027-01-01)

What I had read when writing: the journal (points 387 to 426), the brief, `M2/IDENTITY.md`, `M2/RESULT.md`, `X/read_inplace.txt`,
the prior-art note, agent 2's report, the builders' code, and the NAMES AND SHAPES of the npz arrays (not their values).
So aggregates printed in the journal are not predictions. Where a prediction leans on one, I say "leans on".

## The derivation being tested, in five lines
Group k. F original, Q coded, C kept structure (original weights), M = F - C removed part. h* clean input, h = h* + d real input.
e = Q(h*) - F(h*) the clean error. Star = value at h*.
(S1, exact) FS minus REAL, update of group k at the same h: DF - DQ = DM - Drho, with DM = M(h) - M*, rho = Q - C, D = change from h* to h.
(S2) In FS a removed part contributes the error -M* + (M(h) - M*) = M(h) - 2 M*. In REAL it contributes -M*: it is silent.
     By Cauchy-Schwarz, if rms |M(h)| <= rms |M*|, then <e_cut, DM> = |M*|^2 - <M*, M(h)> >= 0 and |M(h) - 2 M*| >= |M*|, for EVERY damage.
(S3) So the sign is forced for removal: a dead part cannot be corrupted. It is not forced for an error that removes nothing.
(S4) Interaction of structure and reconstruction, at one group: |DF|^2, |DC|^2, |DC+Drho|^2, |DF+Drho|^2 combine to J_local = 2 <Drho, DM>.
     The re-fit makes kept units imitate removed ones: <rho, M*> = |rho|^2 by the normal equations, so J > 0 is expected.
(S5) Energy of the damage: D_{k+1} = D_k + 2<d, r> + |r|^2 + |e|^2 + cross terms. A response helps only if its gain s is under 2 s*, s* = -<d, r>/|r|^2.

## Predictions on stored arrays
P1. `theory10/derive2/S/struct.npz`, array `road` (kinds F, Q, CUT, REFIT; set `full`). <Drho, DM> > 0 in at least 22 of the 27 MLPs of
    blocks 1 to 27, and the cosine pooled over MLPs is larger than over attentions. Refuted if under 18 of 27, or if the MLP pool is <= 0.
    Leans on the journal's pooled cosine -.17 between structure and reconstruction losses (all groups together); per group and by kind is new.
P2. `S/fit.npz`, array `S`, probe CLEAN. With r = REFIT - CUT and M* = F - CUT: <r, M*> / |r|^2 pooled over the 28 MLPs lies in [.95, 1.25]
    (normal equations give 1, the ridge pushes above 1). Refuted outside.
P3. `U/shape.npz`, array `coherence`, source COD: median over windows ABOVE 1. The clean errors of successive groups add up; they do not
    cancel. Refuted if under 1. If refuted, the candidate mechanism "errors are anti-correlated through shared kept directions" is alive.
P4. Energy recursion with no fitted number. From `U/shape.npz` `resp` (cos(d, r), |d + r|/|d|, dose .03, a = 0) and the clean energies |e_k|^2
    of `S/fit.npz` (CLEAN), D_{k+1} = D_k (1 + 2 s c x + s^2 x^2) + |e_k|^2. (a) amplification of the final hidden error for ISO at dose .03
    (measured 1.74) predicted within 15 %. (b) for COD at dose .03, the ratios herr(a) / herr(-1) of `T/dose.npz`, a = -.75, -.5, -.25, 0,
    each within 20 %. (a) refuted outside 25 %. (b) refuted if two or more miss 20 %.
P5. Euler: if D is quadratic in the errors, sum_i R_i = 2 D. `prices/R.npz` (R, KH), `prices/L.npz` (L, KP): mean of sum R / (2 KH) in
    [.85, 1.05], every window in [.65, 1.25]; the same for L over KP. Leans on the means (R about 1.81, KH about .95).
P6. The price of a level move. If D is quadratic and the error of level m is c times that of the hand level (c = sqrt(s(m)/s(h))), then
    V(h -> m) = R (1 - c) - s(h) (1 - c)^2 [PAR]. If the pieces removed by successive levels are orthogonal and exchangeable,
    V = (R - s(h)) (1 - s(m)/s(h)) [NEST]. Arrays `prices/s1.npz` (kl, hand), `prices/R.npz`, tables of the six arms built (S2, S3, S3ROB, X,
    S2vo, PAIRvo), against their realised change of KL on F (already read: -.0901, -.0664, -.0967, +.0847, -.0259, -.0213; used here for
    analysis only). PAR: realised over predicted in [.5, 1.5] for the six arms, and max/min under 2 (S2's own price: .31 to 1.05, 3.4).
    Refuted if two arms leave the interval. My confidence: 45 %. NEST is reported, I expect it too small.

## Predictions needing one short CPU run (.5 b/w container, 2 windows of N/lot.json, 256 scored positions; about 5 minutes, 2 threads)
P7. (a) premise: pooled |M(h)|^2 / |M*|^2 <= 1.10 along REAL, for MLPs and for attentions. (b) <-M*, DM> > 0 in at least 50 of 54 groups.
    (c) rho_k = <M*, M(h)>/|M*|^2, median over MLPs, in [.45, .85].
P8. The kept part carries the correction, the removed part carries the noise: pooled cos(d, DC) is BELOW pooled cos(d, DM) by at least .05
    along REAL. Refuted if the difference is above 0. This would reconcile arXiv:2609.11716 (the response counteracts when nothing is removed)
    with our sign. Confidence 55 %.
P9. DECISIVE. A coder that removes nothing has no lost response. NOISE: every matrix of a group gets white Gaussian noise, one level a group,
    set so that the clean error energy |e_k|^2 equals the real coder's. PRUNE: the coder is CUT itself.
    FS / REAL of the loss: PRUNE above 2.0; NOISE under 1.2 (measured on the same windows, the coder is at 2.84 on 16).
    A rival ("any error of that size makes a block answer less, or a damaged stream saturates") predicts NOISE above 1.5.
    Refuted if NOISE is above 1.5 or PRUNE under 1.5. Confidence 65 % on NOISE, 85 % on PRUNE.
