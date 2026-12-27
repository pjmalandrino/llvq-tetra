# PREDICT-GEOM: pinned choices and forecast for wgptq/LINES-GEOMETRY.md, written before any arm is run

Warning first: as frozen, distortion is equal AT EACH CODER CALL, but not for the whole matrix on q, k, v, o. There, U
keeps more distortion than ROT and SIG (section 3). This favours G1, G2 and G3 before geometry plays any part.

## 1. Frozen lines, verbatim (LINES-GEOMETRY.md, sha256 d2f839b7...)
 G1 before the global stage, held-out KL is ordered SIG < ROT < U (and U < OFF if OFF is run). My odds: .40.
 G2 before the global stage, SIG is under U by at least .03 nat of held-out KL. My odds: .55.
 G3 after the 512 global steps, SIG is still under U by at least .015 nat in E = ln(ppl / 11.817640). My odds: .40.
    (One seed; the seed gap is .016 to .026 nat, so G3 alone decides nothing.)
 G4 local reading on gate and up, same h and d for all arms: median R is ordered SIG < ROT < U, with ROT between
    .8 and 1.25. My odds: .55.
 NULL if SIG, ROT and U are within .02 nat of held-out KL before the global stage: at equal local distortion the
    shape of the coding error does not matter at this rate (the structural error dominates), and "a coder designed
    for composition" is dead for this recipe.

## 2. Pinned choices
1. Metric. The matrix H the coder was handed IS reachable at the call. Equal distortion = equal tr(e' H e'^T), one scale
   a call, on H undamped. Checked: the coder's own report (proxy_rel) is this undamped ratio. The coder solves with H
   plus a small damping; read with 1 % damping, ROT is at .91 to .996 and SIG at .87 to .99 of the original distortion.
2. What H is. gate, up: second moment of the input. q, k, v: second moment weighted by the recipe's derived metric.
   down: second moment weighted by the block loss (plain at dose 0). Second factor of a product: B H B^T. All are read
   on the arm's own student stream, not on the clean stream: that is what the coder gets.
3. ROT. Dense random orthogonal matrix (QR of a Gaussian, numpy, factor_duel.rng_for("geometry","rot",0,m)), one per
   input size m, the same in every block. Dense and not a signed permutation, to break coordinate outliers as well.
4. SIG. Eigenvectors of that same H (uncentred), the fewest whose eigenvalues reach half of its trace. OFF: the rest.
   Seen on the CPU: 1 to 9 directions of 1,024 on the matrices that read the stream (1 on block 3 gate), 29 to 90 of
   264 or 336 on second factors, 20 to 28 of 2,048 on o, 3 to 64 of 1,482 on down. So SIG on gate and up is close to an error that is constant
   over tokens. It is an extreme shape, and the later refit of down can correct a constant error.
5. Matrices that do not read the stream (o, down, second factors): same rule, in their own input space.
6. Padding columns are not inputs: outside T, H and the scale.
7. Later steps. The transform acts after each coder call. The solve of the second factor, row refit, refit of down,
   dose and neuron choice are then recomputed by the recipe on the arm's own weights and stream. S is found with the
   true coder. The bit account does not move.
8. Held-out KL = the "held-out KL a -> b" of the global log (16 train windows held out by the global stage).
9. G4. R = lambda_d / lambda_h with E = (coded - original) times the norm's gains, kept rows only, h the clean input of
   the MLP norm in the original model, d = the U arm's student input minus h, both raw; lambda_x = |E x|^2 / |x|^2. Token
   by token without position 0, median over tokens, then over blocks 1 to 27 and gate, up. Four validation windows of
   2,048, the first ones. Same formula as threshold/probe3.py.
10. NULL compares the three held-out KL before the global stage: largest minus smallest at most .02.

## 3. CPU checks (*measured*, original model, 4 train windows)
check_geom.out: 9 coder calls from 6 matrices (L3 q, gate; L20 q, gate, down; L0 k). ID returns e and the coder's
float32 output exactly. The other arms keep the distortion to 2e-8 (asked 1e-4).
check_geom2.out: q, k, v, o of blocks 3, 14, 26, whole product after the recipe's own solve and refit. Coding part
(error minus the rank cut), relative to U:
    L3.q   0.0223 | ID ROT SIG OFF  1.000 0.795 0.767 1.009
    L3.k   0.0327 | ID ROT SIG OFF  1.000 0.816 0.757 1.006
    L3.v   0.1131 | ID ROT SIG OFF  1.000 0.814 0.798 0.997
    L3.o   0.0522 | ID ROT SIG OFF  1.000 0.865 0.859 0.995
    L14.q  0.0163 | ID ROT SIG OFF  1.000 0.797 0.771 1.028
    L14.k  0.0133 | ID ROT SIG OFF  1.000 0.790 0.749 1.024
    L14.v  0.0588 | ID ROT SIG OFF  1.000 0.806 0.804 0.997
    L14.o  0.0534 | ID ROT SIG OFF  1.000 0.861 0.859 0.997
    L26.q  0.0237 | ID ROT SIG OFF  1.000 0.771 0.763 1.009
    L26.k  0.0155 | ID ROT SIG OFF  1.000 0.825 0.805 1.012
    L26.v  0.0447 | ID ROT SIG OFF  1.000 0.836 0.830 1.004
    L26.o  0.0155 | ID ROT SIG OFF  1.000 0.904 0.922 0.996
CPU smoke of the whole wrapper, arm SIG, 2 blocks, 18 calibration windows: ends without error, 26 calls logged, distortion
kept. Its block logs were seen before this file was hashed; no U run at that setting exists, so they compare to nothing.
ROT and SIG leave 8 to 25 % less coding error than U on the products. Cause not established; the later solve of the
second factor is the candidate. For scale, K0's arm S cut all coding power by 26.5 % and won .105 of held-out KL and
.075 nat after the global stage. gate, up and down are coded in one call and are matched exactly.
Option ready, NOT in the frozen design: `k_geom.sh ROT mlp` and `SIG mlp` transform gate, up, down only, where the match
is exact. Adding or substituting them is the main session's decision. As frozen, a win of ROT or SIG over U smaller than
about .05 of held-out KL cannot be given to geometry.

## 4. Forecast (*estimated*), scope all
U is 1.25807 of held-out KL before and .98858 after; E final .8525.
ROT - U, held-out KL before: -.05 (80 %: -.12 to +.04). SIG - U: -.10 (80 %: -.30 to +.15).
ROT - U, final E: -.035 (-.09 to +.03). SIG - U, final E: -.06 (-.18 to +.10).
Odds: G1 .50, G2 .65, G3 .55, G4 .70, NULL .08. Part of the odds above the main session's comes from section 3.

## 5. GPU time (*estimated* from K0: 35 min block stage, 4 min global stage)
ID 40 min, ROT 40 min, SIG 40 min: 2 h. OFF 40 min more. The ID gate runs first; if it does not give 35.667167 then
27.717936, the test stops. ID also rebuilds U's recon, which K0's launcher deleted and G4 needs.
