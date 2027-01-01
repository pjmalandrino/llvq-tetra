# F-threebits: addendum to the sealed predictions (written after P1 was read on theory10/direction/d, before any
# array under duel/windows or theory10/swap/windows is opened; only the key names of two files were listed)

Seen since PREDICTIONS.md (sha256 13a6ad35...): out/p1_w0_m0.txt. What it showed and that these lines extend:
under rounding the ATTENTION groups lose response, kappa .040 on the 0.6B at 3 bits (26 of 27) and .0085 on the 1.7B
at 4 bits: a ratio .21 for a squared-step ratio .218, so a SECOND-order lost response, four to five times the MLPs'
(.007 and .0015); under independent GPTQ the attention's cross term is positive and odd in the scale of the gap.
Known from M2's note (not blind): A = (RI + PI + CI)/R a block, +.015 (0.6B ind. GPTQ), +.010 and +.014 (0.6B seq.),
+.011 (SmolLM2 ind.), -.018 and -.019 (SmolLM2 seq.), -.028 (0.6B rounding 3 bits), -.005 to +.009 at 4 bits and more;
e_block 1.17 to 1.20 (ind.), 1.05 (0.6B seq.). PI ALONE (2 <d + G, I>, block grain, key BL of truth_*.npz) I have
not seen for any arm.

Quantity: x = median over blocks 5 to n - 3 of PI/R (the coherent cross term a block, per unit of gap energy), and
delta = 2.43 m^2/(2^b - 1)^2 (m the step multiplier), the relative weight error of a min-max grid on Gaussian rows.

A1 (second-order lost response under rounding, the 0.6B, arms r4x1.53, r5x1.42, r6x1.29, r3x1.5; delta = .0253,
   .0051, .00102, .112). x is negative on the four arms and proportional to delta from 6 to 4 bits:
   x(r4)/x(r5) in [3.3, 7.4] (delta ratio 4.96) and x(r5)/x(r6) in [3.3, 7.5] (delta ratio 5.0); size x = -.31 delta
   within a factor 1.6: x(r4) in [-.0125, -.0049]. At 3 bits x1.5 saturation is allowed: x in [-.045, -.018].
   KILL: a positive x on r4 or r3; or either ratio outside its window.
   SmolLM2 (r4x1.46, r5x1.58, r6x1.5; delta .0230, .0063, .00138): x negative on r4 and r5, x(r4)/x(r5) in [2.4, 5.5]
   (delta ratio 3.65). KILL: outside, or x(r4) > 0.
A2 (the coherent term of independent GPTQ ranks the models as the laws' deficit does). Journal 213, 239: on
   independent GPTQ at 3 bits every law is LOW on the 0.6B (v4 -11 %), near zero on SmolLM2 (+5), HIGH on Llama (+18).
   If the leak is the coherent term that a map on G does not carry, x(q_g3i0) is positive and is the largest of the
   three: x(q_g3i0) > 0, x(q_g3i0) > x(s_g3i0) and x(q_g3i0) > x(l_g3i0), and x(q_g3i0) in [+.006, +.04].
   KILL: x(q_g3i0) <= 0, or not the largest. (Second seed: x(q_g3i1) within a factor 1.5 of x(q_g3i0); KILL outside:
   then the term is a property of one rounding draw, not of the coder.)
A3 (sequential calibration moves the energy, not the coherent term). For an error field that vanishes near its
   calibration point and is locally linear around it, I = E(h + d) - E(h) does not depend on where that point is; the
   energies do. So on the 0.6B x(g3s0) is positive and within a factor 2.5 of x(g3i0), while RI + CI (the change
   of the block's own error energy) falls by more than half from independent to sequential.
   KILL: x(q_g3s0) <= 0; or (RI + CI)/R of g3s0 above half of g3i0's. (Deducible in part from M2's A and e_block,
   said above.)
A4 (the depth profile of the leak, key diag of q_g3i0_Qcf.npz against out/p1's beta by block; replaces nothing in
   P2). Per block loss of v4, l_k = ln(ratio_k) - ln(ratio_(k+1)), against the attention's scalar coherent shift
   2 beta_k (1 + a_k) of the same block (validation windows against train windows, same arm): Spearman at least +.30
   over blocks 2 to 26. KILL: under 0.
