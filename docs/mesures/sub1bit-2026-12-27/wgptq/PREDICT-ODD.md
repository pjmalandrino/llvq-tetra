# PREDICT-ODD: the odd / even reading of the token shuffle on the second family. Frozen Sun Dec 27 08:17:49 CET 2026.
Written by the main session after computing, from shuffle/groups_q.csv (Qwen3-0.6B-Base, DEVELOPMENT, 27 groups a
cell, medians), the split c = r * rho (r = sqrt(r2), rho the cosine between the residual on the clean and on the
displaced stream). The main session has NOT read any number of the second family (h2o-danube3-500m-base); the
shuffle agent may have. This is a secondary reading, added after the lines M1 and M2 were frozen; it changes none.
What the 0.6B shows (computed, post hoc): MLPs, scale .25, 1 - rho under d / -d / other / iso: r3 .036 / .027 /
.037 / .042; g3i0 .030 / .025 / .029 / .041; one1 .029 / .020 / .031 / .039. r2 - 1 under d / -d: r3 -.085 / +.136;
g3i0 -.067 / +.135; r4 -.013 / +.024; one1 -.203 / +.252. Odd part of c, (c(-d) - c(d))/2, against even part,
1 - (c(d) + c(-d))/2: r3 .057 / .019; g3i0 .051 / .009; one1 .115 / .015.
Reading: at small displacement the DIRECTION of the residual turns as much under the true inherited error as under
another token's or an isotropic one; the excess "forgetting" under the true d is an odd effect on the residual's
ENERGY (it shrinks along d, grows along -d).
Lines for Danube, MLPs, scale .25, coders r3 and g3i0 (medians over its 15 MLPs):
 O1 1 - rho under d lies within a factor 1.5 of 1 - rho under iso, for both coders (no anisotropy of the rotation).
 O2 r2(d) < 1 < r2(-d) in median, for both coders.
 O3 the odd part of c is at least twice the even part, for both coders.
 O4 the same three hold for the 1-bit container one1, with a larger odd part than r3's.
If O1 fails (ratio over 1.5 with d the larger): a direction-dependent metric for rho is alive, and my reading is the
0.6B's only. If O2 or O3 fail: the odd energy effect is the 0.6B's only.
