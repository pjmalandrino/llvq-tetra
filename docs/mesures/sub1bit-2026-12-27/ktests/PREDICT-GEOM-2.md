# PREDICT-GEOM-2: wgptq/DEVIATION-GEOMETRY-1 applied, pinned choices for SIGc, forecast. Written before any arm is run.

Forecast first: G4 holds (.80, mostly by construction, see section 4), G2 likely (.55), G1 and G3 near even (.40,
.45), NULL unlikely (.20). PREDICT-GEOM.md is kept as it was; this file replaces its sections 2.4, 4 and 5 only for
the arms below. All numbers are *estimated* unless said *measured*.

## 1. The deviation, verbatim (wgptq/DEVIATION-GEOMETRY-1.md, hash checked in wgptq/LINES.sha256 at 12:22)
# Deviation 1 from LINES-GEOMETRY.md, written Sun Dec 27 12:22:04 CET 2026, BEFORE any arm is run. The frozen file is not edited.
Decided by the main session on the K agent's phase-1 report (ktests/PREDICT-GEOM.md, hashed 12:21:16; CPU checks on
blocks 3, 14, 26).
1. Which matrices are transformed. As frozen, the distortion is matched at each coder call. For q, k, v and o, coded
   as products (B coded, A solved against it, then coded), the recipe's own solve and row refit then leave ROT and
   SIG with 8 to 25 % less coding error than U (measured by the agent on the CPU). That would hand G1 to G3 a gain
   that is amplitude, not shape (K0's arm S won .105 nat of held-out KL with 26.5 % less coding power). So the arms
   are run in their "mlp" form: the transform acts on gate, up and down only, where each matrix is one coder call
   and the match is exact (2e-8). q, k, v, o keep the true coder. G1 to G4 and NULL are judged on these arms. The
   "all" form is NOT run.
2. SIG. As pinned by the agent, "the top eigenvectors of H holding half its trace" is 1 to 9 directions of 1,024, 1
   on some gates: an error almost constant over tokens, which the refit of down can undo. That would let SIG win
   for a reason that is not composition. SIG is therefore built on the CENTRED second moment (the covariance of the
   inputs, token mean removed): the fewest top eigenvectors of the covariance reaching half of ITS trace, the mean
   direction excluded from e'. Named SIGc. The match of distortion stays on the coder's own H.
3. Arms run: ID (the gate, must give 35.667167 then 27.717936), ROT mlp, SIGc mlp. OFF only if the operator asks.
4. NULL and G2, G3 thresholds unchanged. Since only the MLP coding error is reshaped, an effect is expected smaller
   than if every matrix were: my odds are lowered to G1 .35, G2 .40, G3 .30, G4 .55, NULL .25.

## 2. Arms and code
ID, ROT, SIGc, each in the mlp form: ktests/recipe_geom2.py (new file; imports recipe_geom.py, does not edit it),
launcher ktests/k_geom2.sh <arm> (run names GEO2<arm>_Q06_b1.0[_g512]; it refuses to start before threshold/GPU-FREE
exists; the block-stage recon is kept for G4). q, k, v, o keep the true coder in every arm. ID must give 35.667167
then 27.717936; otherwise everything stops.

## 3. Pinned choices
1. Calls transformed: the coder calls of gate, up and down (one call a matrix; down has one call a dose tried, 0, .5, 1,
   each transformed). Distortion: tr(e' H e'^T) = tr(e H e^T) on the undamped H the coder was handed, one scale a call.
2. ROT: as PREDICT-GEOM.md (dense random orthogonal, one per input size, factor_duel.rng_for("geometry","rot",0,m)).
3. SIGc, covariance: read inside the recipe's own pass over the call's inputs (sandbox _hessian, wrapped to also
   return the token mean; the result is bit for bit the same, checked), so the same tokens as the coder's H, on the
   arm's own student stream, position 0 out wherever the recipe takes it out. C = M - mu mu^T, M the plain second
   moment. gate and up: the normed input of the MLP, all 1,024 inputs. down: the hidden activations act(gate) * up,
   restricted to the kept neurons. For down, C comes from the plain moment even when the coder is handed the refit's
   loss Hessian (dose .5 and 1).
4. SIGc, directions: the fewest top eigenvectors of C whose eigenvalues reach half of tr C; then the mean direction
   u = mu / |mu| is projected out of their span and the result is made orthonormal (V); e' = s e V V^T. So e' has no
   component on u (checked to 1e-15) and lies in the top covariance directions.
5. Padding columns stay out of the transform and of the scale. S is found with the true coder; the bit account is
   unchanged. Neuron choice, refit of down and dose are recomputed by the recipe on each arm's own stream and weights.
6. G4: ktests/g4.py, as pinned in PREDICT-GEOM.md section 2.9, on each arm's BLOCK-STAGE weights (before the global
   stage): h the input of post_attention_layernorm in the original model, d the ID arm's minus h, the first 4
   validation windows, position 0 out; E = (W_arm - W_original) times the arm's norm gains, kept rows only. Per cell
   (block 1 to 27, gate or up) the median over tokens of R; per arm the median over the 54 cells. Run on the CPU after
   the arms, about 1 min (*measured* 36 s on a smoke).

## 4. CPU results before the forecast (*measured*)
check_geom3.out (original model, 4 train windows, blocks 3, 14, 20, 26, real coder, 1,482 neurons drawn at random):
ID returns e and the coder's float32 output exactly; ROT and SIGc keep the distortion to 1e-8; SIGc e' has a
component on the mean direction under 1e-15 of its norm (ID about 3e-3 to 6e-3, ROT about 3e-2).
Directions SIGc keeps, of 1,024 for gate and up and of 1,482 for down: blocks 3, 14, 20, 26: gate and up 38, 36, 21,
11; down 110, 92, 71, 32. Frobenius norm squared of e' over that of e: SIGc .006 to .05, ROT .09 to .25.
g4_preview.out: G4's formula on a state that is NOT an arm (K1's U after its global stage, CR_b1.0_s0_g512), its own
gate and up errors given the ROT and SIGc shapes (R does not depend on the scale). Median R over 54 cells: U 3.90,
ROT 1.19, SIGc .50. SIGc < ROT < U in 54 cells of 54; ROT within [.8, 1.25] in 25 of 54 cells, its median 1.19
inside. SIGc keeps 6 to 37 directions on that stream.
Reading: G4 tests that the transform does what it is built to do, on the arms' own d. It does not test composition.
ROT's median sits close to the 1.25 edge; that, and an ID d that differs from this trained one, are the ways it fails.

## 5. Forecast (*estimated*; U = ID is 1.25807 of held-out KL before the global stage, .98858 after, final E .8525)
Held-out KL before the global stage, arm minus U: ROT -.03 (80 %: -.10 to +.04); SIGc -.08 (80 %: -.25 to +.10).
Final E, arm minus U: ROT -.015 (80 %: -.06 to +.03); SIGc -.04 (80 %: -.15 to +.07).
Odds: G1 .40, G2 .55, G3 .45, G4 .80, NULL .20.
Why SIGc may win for a reason that is not composition: its gate and up error is a rank-38-or-less map of the input,
and the closed-form refit of down, which follows, can absorb part of a structured hidden error. The centring removes
the constant part only. A SIGc win is not, by itself, a composition effect.

## 6. GPU time (*estimated* from K0)
ID 40 min, ROT 40 min, SIGc 40 min: 2 h of Mac GPU, run in that order, one at a time. G4 then about 1 min on the CPU.
