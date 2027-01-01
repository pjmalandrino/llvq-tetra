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
