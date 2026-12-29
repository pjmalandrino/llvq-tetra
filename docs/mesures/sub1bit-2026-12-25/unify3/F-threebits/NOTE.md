# F, the regime nobody explains: 2 to 3 bits with additive coders (unify3, 2026-12-28). Lines 2 to 16 are the summary; part L, just under them, is the corrected law and its score
1. THEOREM F1 (OURS as a statement; the kernel is KNOWN, tangent kernel of a weight perturbation, 2008.08400). For a group whose weight error is zero-mean and independent of the inherited gap, at first order in that error and for ANY gap: E[2 <d + G, I>] = 0, hence E|d+|^2 = |d + G|^2 + s E|e|^2 with s = K(h+d, h+d)/K(h, h). The interaction enters the mean energy step through ONE number, the diagonal of the tangent kernel at the displaced stream. The map P and the memory c cancel: |I|^2 = (1 + s - 2C)|e|^2 is large (.5 to .85 of |e|^2 at 3 bits, *computed*) and nets to (s - 1)|e|^2.
2. THEOREM F2 (second moment; the smoothing of a nonlinearity by noise is KNOWN, the reading on the response is OURS). What F1 leaves is of second order in the weight error and is a MEAN FIELD of the original group, Ebar(x) = (1/2) v(x) m(x): v the variance of the gate or logit noise the coder makes at input x, m the gate-curvature write of the MLP or the flattening write of the softmax. It gives a lost response and a share along the gap, both proportional to the relative weight error delta. A first MOMENT of the coder (a weight-space bias lambda: clipping, a least-squares scale, a centroid gain) gives kappa = lambda_down + lambda_up + theta lambda_gate at first order (M1's bias corollary).
3. THEOREM F3 (GPTQ's error field; the triangular algebra is KNOWN, GPTQ as nearest-plane rounding, quoted from memory; the field off calibration and its two numbers are OURS). Delta_row = -(r/diag U) U with inverse(H) = U'U and r the rounding errors of the updated weights. Its energy at an input x is sigma^2 |Utilde x|^2, the innovations of x under the calibration's own regression. For a white displacement the anisotropy is R_S = omega gamma_G, omega = |Utilde|_F^2/n the weight-space amplification, gamma_G the output gain on the calibration set: two functions of the Hessian the encoder already holds. Toy: identity to 1e-14, omega 1.303 for 1.310 predicted. A sequential calibration does not move a minimum, it widens the calibration set: s_seq = cos^2 + sin^2 R' >= cos^2(theta), of either side of 1.
4. OBSERVATION Oa (*computed*, theory10/direction/d, 2 models of ONE family, 4 arms): under rounding the ATTENTION loses response, kappa .040 on 26 groups of 27 (0.6B, 3 bits) and .0085 (1.7B, 4 bits), a ratio .21 for a squared-step ratio .218: second order, five to six times the MLPs' (.007, .0015). The "zero-mean shear" of the record was a reading of the MLPs alone. With M2's path of 7 to 10 blocks it gives K0 +9 to +13 % at step x1 (not run; sealed window 8 to 16), +14 to +20 at x1.25 (+21 measured), +20 to +30 at x1.5 (+35 measured).
5. OBSERVATION Ob (*computed*, same arrays): under independent GPTQ the attention has what rounding has not: a GAINED response that grows with the gap (kappa -.028, odd in the scale of the gap on 27 groups of 27; 25 of 27 on the 1.7B), a share ALONG the gap (beta +.0064, positive on 25 of 27; 20 of 27 on the 1.7B), a cross term that is odd in the scale (.028 odd for .004 even). MLPs: beta .0001, kappa +.010. A block: fresh energy +.035, cross +.028 (0.6B); +.009 and +.003 (1.7B). Path 7 gives K0 -36 % for -34.5 measured.
6. DECISION between the two conjectures (expectation hashed first; arrays on disk; then the oracle of part G: on the 0.6B the law with the ATTENTION's interaction exact is at +1.1 and +1.3, with the MLPs' exact at -12.4 and -13.1, two seeds, one of them blind). The referee's C3 LIVES IN ATTENTION: at the matrix grain (res_g3i0.npz: what the law's own D x D map leaves along the carried gap) +.004 a group in median over blocks 8 to 27, sum +.133 over blocks 2 to 26 (jackknife se .014), 21 groups of 27 positive; MLPs -.074 (the sign journal 210 read); net +.059 for a leak of .109 in log energy; rank correlation of the attention's term with v4's loss by block +.43 (matrix grain) and +.57 (scalar grain). On disk the account did not close (with the part against the clean error the net was -.052); the GPU closed it for this model and showed it is not a fact of SmolLM2 or Llama. M1's shadow of an upstream lost response is NOT the cause: the odd slope of the error's energy is twice as steep under GPTQ (-.39) as under rounding (-.18) on MLPs although GPTQ's upstream has no net lost response.
7. OBSERVATION Oc (*computed*, weights only, 56 matrices of 8 blocks of the 0.6B): delta_rtn .0486 (M1's Gaussian estimate .0496), lambda_rtn under .0006; the lab's GPTQ has delta .080 (omega 1.37 to 2.04) and a weight-space bias lambda .0038 a matrix from clipping on the fixed grid; the sum of the three lambdas of an MLP is .011 for a kappa of .011 read (level only; rank over blocks -.22). A least-squares scale on the same codes would shrink each matrix by .046 (rounding) and .071 (GPTQ).
8. THE CORRECTED LAW (part L), what is NO-PROBE AND CARRIES first: for a WHITE coder (rounding) the transport's error is the attention's second-order lost response, and one closed form with one constant repairs it on three families: S0, KL = K0 x exp(path x a x delta/delta_3), a = -.0118 a block read on inner products of ONE 0.6B arm (never on a KL), delta from the grid. Nine non-saturated rounding arms of the 0.6B, SmolLM2 and Llama, 3 to 6 bits: 2.3 % of mean absolute error against K0's 6.0 and v4's 1.8 (*computed*, out/s0.txt, out/s0l.txt; +34.8 becomes +8.4 at 3 bits). NOT blind (I had seen every K0 error). FOR CALIBRATED CODERS the same form with a = +.0631 (independent) and +.0405 (sequential) is at v4's level on the model it was read on (0.6B, 10 arms: 4.5 against v4 5.1, K0 16.6, all within 15 %) and FAILS in transfer (SmolLM2 GPTQ +66 to +96 % at 3 bits, Llama +21 and +46): by F3 the term is a property of the coder AND of the model. What supplies it per model with no constant and no probe is K0s: the fresh energy s read by applying the stored weight error to the ORIGINAL's activations on the two streams. K0s, K0k and the probe laws v4c and v4b were then scored on the GPU (line 14).
9. CONJECTURE F7 (the lattice; nothing measured). A Leech code at 2 bits/dim has delta .078 to .084 (the paper's table): the variance of a 3-bit GPTQ. Its class is set by its gain: centroid gains give lambda = delta a matrix, so kappa about .24 for an MLP with three such matrices; a gain that keeps the norm gives half. The 4B's K0 at +44 to +54 % is what a lost response near .10 a group gives on the two small models' lever (*estimated*); v4's own +9 to +14 % has the sign of the term a blind draw drops for every coder read here except an independently calibrated attention (sums -.06 to -.18 moved, -.31 to -.34 total), which the 4B has not.
10. DOES NOT HOLD, sealed and failed: ON THE GPU: my candidate v4c is farther than v4 on 4 blind arms of 6 (G6 killed) and the variant I had sealed as the one that would fail, v4b, is the best probe law (G2 fails); K0k misses q_r4x1.9 (+11.2 for 7; K0 +21.3 for a window of 3 to 14); K0s takes back 28 % of K0's error on the 0.6B's GPTQ for a line of a third, and is worse than K0 on Llama once one outlier window is out; the attention's share along the gap exists on the 0.6B only. ON DISK: the BLOCK grain of duel/truth has the other sign (PI/R -.0046 on both seeds of q_g3i0: A2 killed; A1 killed; first clause of A3 killed): the block's I contains the original MLP's answer to the attention's error, it is another object; rounding has no share along the gap (L7 fails: -.0001); P2 fails (+.18 for +.30); W4 fails by .0014; my line "sequential gives s below 1" is withdrawn by F3's own bound (group grain r2 1.02 and 1.07 on the 0.6B). The "loss of counteraction" reading of beta is refuted on disk (rank -.34 with -a).
11. FOR THE COMPASS. In this regime the interaction is a gain shift of order delta a group whose SIGN is set by two things known at encode time with no pass: the first moment of the coder (bias: the joint falls BELOW transport) and the anisotropy of an independently calibrated coder, omega gamma_G (the joint rises ABOVE transport, through attention). The products sit there: Tetra is "3 bits of variance plus a bias". FOR THE CRITERION: nothing here lowers a regret today. What changes is what a cheap predictor must carry besides single-block damages: (lambda, omega gamma_G) by matrix, free. The rival "plain sum times a constant" is blind to both: on the nine GPTQ arms at 3 bits the stored plain sum (column S') errs by -4 to -41 %, and by 13 to 22 points more under independent than under sequential calibration of the same coder (*computed*). Cost of the kernel route (s exactly): one pass of the ORIGINAL at the assembled stream, so not below a direct measurement.
12. SEALED, 3 bits: on disk, P1 L1 to L6 hold, L7 fails; B1 to B4 hold; A4 holds; W1 to W3 hold. On the GPU: R1 holds (K0 +11.2 on rounding x1), R3 holds (oracle). Still needing a run: R1 K0 on rounding x1 is 8 to 16 % high; R2 two thirds of the map's gain at 3-bit rounding is attention's; R3 the oracle swap in attention brings v4 from .88 to .96 or more; R4 calibrating q and k alone on the damaged stream recovers half of the gap between independent and sequential.
13. SEALED, 2 bits (all need a run): unbiased min-max rounding has kappa .049 [.035, .08] on MLPs and .22 [.12, .30] on attention (P4, R6): at 2 bits an unbiased coder enters the lost-response class through its ATTENTION; a Leech code with centroid gains has kappa in [.12, .26] on an MLP, under .04 once every row is unshrunk, at the price 1/(1 - lambda)^2 on the interaction energy (R5); Tetra-coded MLP groups of the 4B in [.08, .20] (P5).
14. THE GPU JOB, RUN (part G; gpu/table.csv, gpu/judge.out, gpu/robust.out): FOURTEEN arms on three families, six of them BLIND (each law hashed before the joint), eight known that rerun the duel to four digits. Two arms are ruled by massive positions and set aside, said so. On the other twelve, mean absolute of the window-median error: K0 19.9, K0s 11.8 (NO probe), v4 8.4, v4c 7.1, v4b 3.7; on the five blind ones 16.8, 10.2, 6.4, 5.6, 2.4. THE LAW IMPROVED TWICE. With no probe, K0s (the group's clean error scaled by the fresh energy that the stored weight error has on the ORIGINAL's activations) is nearer than K0 on 10 arms of 12 and at 1.4 % on SmolLM2's three GPTQ arms, independent and sequential (K0 20.1, v4 6.2). With v4's own three probes and two more coefficients a group, v4b is nearer than v4 on 11 arms of 12, on every family (0.6B 8.2 to 2.9, SmolLM2 6.2 to 2.1, Llama 11.1 to 6.9), within 15 % on all twelve. v4b was NOT my sealed candidate (I sealed v4c, which is nearer than v4 on 4 of 12 only). C3 is settled on the 0.6B by the oracle (attention exact: +1.1 and +1.3; MLPs exact: -12.4 and -13.1) and is not a fact of the other families. Sealed lines: G3 holds; G1 fails narrowly; G2 fails; G4, G5 hold in part; G6 is killed (line 10). A level BEFORE the encoder, from the Hessians alone (K0h, G.4), is KILLED on its own line: theorem F3 gives every matrix energy to 3 % on real data and the MLP's error, not the attention's, which a random coder of the right second moments overstates 1.15 to 1.9 times. THEN CONFIRMED on a pre-designated test (G.3: v4b and K0s named in advance, window medians, two kill lines, nine more arms of which four blind): neither kill line fires; blind arms v4b 4.0 for v4's 7.9 (nearer on 4 of 4), K0s 11.8 for K0's 18.5 (nearer on 3 of 4, farther on the 0.6B's sequential arm, as written beforehand); 4 bits 1.0 for 2.3 and 3.0 for 5.8.
15. FILES: PREDICTIONS.md 13a6ad35 (22:07), -2 9854629c (22:10), -3 b2433e36 (22:12), -4 9b7cc0ee (22:17), -5 933ebc2a (22:21), gpu/LINES-F3.md (hash in gpu/LINES-F3.sha256); code/p1 to p4, w1, t1, s0; out/. Models were run on the GPU only, by gpu/f3.py (part G). Scope: two models of one family at the group grain, three families at the block grain, one calibration draw a coder (two seeds agree to 1 % at the block grain).

## L. The corrected law for additive coders (asked by the main session at the checkpoint; before the prose)

One recursion at the group grain, x the law's stream, H the clean stream, G = F(H + x) - F(H) from the ORIGINAL group, e the
group's clean error:
    x+ = x + (1 - kappa_k) G + beta_k u + sqrt(s_k) e_k [+ what a probe adds: -Q'G, (c - 1) eps, the fresh draw]
Each coefficient, its source, its status:

| term | attention | MLP | read on | status |
|---|---|---|---|---|
| kappa, first moment | lambda_v + lambda_o | lambda_gate + lambda_up + lambda_down | the WEIGHTS, lambda = -<Delta, W>/\|W\|^2 | THEOREM (M1 B iii); 0 for rounding, .008 and .011 for the lab's GPTQ (clipping), delta/(1 + delta) a matrix for a least-squares scale |
| kappa, second moment, WHITE coder | .8 delta | .15 delta | the grid (delta = 2.43 m^2/(2^b - 1)^2, or the weights) | OBSERVATION, 2 bit widths, 2 models of one family; sign argued (F2 a) |
| kappa, second moment, CALIBRATED coder | +.009 - .21 t (0.6B), -.011 - .10 t (1.7B): a GAINED response growing with the gap | none (flat) | a probe today; in principle (delta_q + delta_k off calibration) x the second-order share of the original's response | OBSERVATION; not a constant; the law v4 carries it in its map Q' |
| beta, along the carried gap | 0 for rounding; +.006 (0.6B), +.001 (1.7B) for independent GPTQ | 0 | a probe: beta_c = <u, w>/<u, u> on v4's own three passes | OBSERVATION; this is the term v4 drops (C3) |
| s, fresh energy | \|Delta in(H + x)\|^2/\|Delta in(H)\|^2 summed over q, k, v, o | same over gate, up, down | the WEIGHTS applied to the ORIGINAL's activations on the two streams | THEOREM F3 for one matrix; the sum over matrices is a proxy (unweighted) |

Read this section in that order: (1) what needs no probe AND carries across families is the WHITE coder's row (the
second): its closed form S0 is at 2.3 % on nine rounding arms of three families, for K0's 6.0; (2) the calibrated
coder's rows are properties of coder and model together, a constant read on one model fails on the next, and the
form designed to supply them per model without a probe is K0s (last row); (3) the share along the gap is added to
v4 from its own probes (v4c).

Three runnable forms.
- S0, closed form, no pass at all: KL = K0 x exp(path x a_type x delta/delta_3), a_type = the block's net gain shift at 3
  bits (-.0118 rounding, +.0631 independent GPTQ, +.0405 sequential GPTQ), delta_3 = .0496, path = M2's mean number of
  blocks crossed (7.0 to 8.2 on the 0.6B, 9.0 to 10.6 on SmolLM2). Scored below.
- K0k and K0s, no probe: the first, second and fifth rows (gpu/f3.py). Scored in part G.
- v4c: v4 with the fourth row added from its own probes; v4b: the same with the explained clean error as a second
  regressor. Scored in part G, where v4b, not v4c, is the one that improves v4 on the blind set.

Score of S0 on arrays on disk (code/s0.py, out/s0.txt; *computed*; errors in per cent of the joint KL):

| arm | joint | K0 | S0 | v4 | F | plain sum |
|---|---|---|---|---|---|---|
| q_g3i0 | .750 | -34.5 | +2.4 | -11.3 | -25.9 | -20.9 |
| q_g3i1 | .731 | -34.1 | +4.4 | -11.5 | -25.4 | -21.4 |
| q_g3s0 | .545 | -17.9 | +9.5 | -6.8 | -15.6 | -3.8 |
| q_g3s1 | .563 | -20.3 | +7.2 | -7.0 | -15.5 | -7.8 |
| q_g4i0 | .143 | -14.1 | -5.4 | -4.2 | -7.9 | -5.6 |
| q_g4s0 | .132 | -6.9 | -0.9 | -2.1 | -4.6 | -2.8 |
| q_r3x1.5 | 4.615 | +34.8 | +8.4 | +6.7 | +4.9 | -59.1 |
| q_r4x1.53 | .583 | +1.3 | -3.5 | +0.2 | -2.8 | -22.3 |
| q_r5x1.42 | .109 | -0.3 | -1.2 | -0.6 | -0.8 | -6.1 |
| q_r6x1.29 | .020 | +2.0 | +1.8 | +0.6 | +0.6 | +1.2 |
| 0.6B, mean absolute, 10 arms | | 16.6 | 4.5 | 5.1 | 10.4 | 15.1 |
| 0.6B, 3 bits, 5 arms | | 28.3 | 6.4 | 8.7 | 17.5 | 22.6 |
| s_g3i0 | .697 | -13.7 | +66.4 | +5.2 | -5.7 | -40.7 |
| s_g3s0, s_g3s1 | .499, .487 | +29.7, +30.9 | +95.3, +96.4 | +10.2, +13.2 | +7.2, +8.9 | -18.9, -16.4 |
| s_g4i0, s_g4s0 | .143, .122 | -1.5, +4.4 | +13.9, +14.4 | +0.1, +1.2 | -0.9, +1.2 | -13.5, -8.7 |
| s_r4x1.46, r5x1.58, r6x1.5 | .401, .098, .022 | +4.8, +1.3, +1.2 | -0.2, -0.1, +0.9 | +1.8, +0.4, +0.4 | -1.4, 0.0, +0.4 | -21.0, -2.7, -0.2 |
| s_r3x1.14 (saturated, 4.4 nat) | 4.444 | -8.5 | -21.0 | -4.5 | -15.7 | -53.9 |
| SmolLM2, mean absolute, 9 arms | | 10.7 | 34.3 | 4.1 | 4.6 | 19.6 |

What the score says, and what it does not.
- On the model whose group grain was read, a law with NO probe and three numbers is at v4's level (4.5 for 5.1) and is
  within 15 % on every arm, the 3-bit GPTQ arms included, where F is at -15 to -26. The coefficients were read on
  inner products of two arms (one of them with other weights than the duel's), never on a KL; the path is M2's.
- It is not a blind score: I had seen every K0 error before writing the form, and the form has one coefficient a
  coder type. Llama is not scored (no path of M2's on disk for it).
- The rounding coefficient carries to SmolLM2 at 4 to 6 bits (three arms within 1 %). The calibrated coefficients do
  not: on SmolLM2 they are of the wrong size and, for the sequential arms, of the wrong sign. By F3 this is
  expected: they are (omega gamma_G rho - 1) and the attention's off-calibration response, properties of the pair
  coder and model. S0 cannot be the law for calibrated coders; K0s (their fresh energy from the weights and the
  original's activations, per model, no constant) is the form that could be, and it is not scored yet.
- Roundings, three families (code/s0l.py, out/s0l.txt; Llama's path is not in M2's file, so there the path is
  recomputed from the arm's own block terms, which are read on the assembled run: for Llama the score uses one
  number of the truth, 5.0 to 5.4 blocks). The nine rounding arms that are not saturated (0.6B at 3, 4, 5, 6 bits,
  SmolLM2 at 4, 5, 6, Llama at 4, 5): K0 6.0 % of mean absolute error, S0 2.3 (1.7 with each arm's own path), v4 1.8.
  Llama: +7.6 to +4.3 and +.9 to +.3. One constant, read on one arm of one model, no probe: for a WHITE coder the
  correction is the attention's second-order lost response and it carries. Llama's GPTQ arms: +21 (independent)
  and +46 (sequential): the calibrated coefficients do not carry there either.
- For the compass: this is the first form on this bench that scores a candidate from a table (K0's recursion, a
  path, a type, a rate) at v4's accuracy on one model. It still needs K0, which is one pass of the original a
  candidate; a version on M2's scalar closure would need none (not done).

## G. The GPU job: the laws of part L on the duel's bench (gpu/; *measured*, Mac GPU, 0 dollar, 2026-12-28 23:38 to 2026-12-29 00:54)

Lines sealed in gpu/LINES-F3.md (sha256 32870741, 22:44:49) before any arm; three addenda (order of the queue; the
environment rebuilt offline after the shared one was emptied at midnight; the yield of the GPU after the blind arms),
each hashed, none changing f3.py, judge.py or a line. 32 validation windows, positions 1::4. Each law's prediction is
hashed by the script before the arm's assembly. Two KNOWN arms reran the duel exactly (joint, K0, v4 to four digits,
weights hash equal): the harness and the rebuilt environment are the duel's.
Errors in per cent of the joint KL, means over windows (gpu/table.csv):

| arm | status | joint | K0 | K0k | K0s | v4 | v4c | v4a | v4b | oracle attention | oracle MLP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q_r3x1.0 | BLIND | 1.617 | +11.2 | +0.3 | +4.0 | +4.6 | +5.5 | +5.0 | -2.1 | +5.6 | -1.9 |
| q_r4x1.9 | BLIND | 1.045 | +21.3 | +11.2 | +14.0 | +5.5 | +5.7 | +4.8 | -0.6 | +4.3 | +0.4 |
| q_g3i5 | BLIND | .744 | -34.3 | -37.1 | -24.6 | -11.1 | -2.8 | -3.4 | -3.9 | +1.3 | -13.1 |
| s_g3i5 | BLIND | .687 | -14.9 | -19.1 | +1.7 | +2.8 | +4.8 | +2.9 | +1.9 | +3.8 | -1.9 |
| l_g3i1 | BLIND, one window at 4.9 nat | .525 | -21.6 | -26.2 | -14.0 | -17.1 | -16.0 | -18.1 | -17.9 | -19.3 | -6.1 |
| same, that window out | | .384 | -2.4 | -7.9 | +7.5 | +8.5 | +9.9 | +6.6 | +6.3 | +4.9 | +1.6 |
| s_r4x1.9 | BLIND, massive positions (t = 11) | 2.096 | -16.7 | -29.9 | +4.7 | +55.5 | +56.7 | +49.2 | +47.1 | +50.4 | +32.3 |
| q_r3x1.5 | known | 4.615 | +34.8 | +11.4 | +14.8 | +6.7 | +5.7 | +6.0 | -5.4 | +8.4 | -0.7 |
| q_g3i0 | known | .750 | -34.5 | -37.2 | -24.8 | -11.3 | -2.4 | -2.7 | -3.2 | +1.1 | -12.4 |

Standard errors over windows: .4 to 1.3 on the 0.6B and on s_g3i5; 7 to 23 on l_g3i1; 7 to 11 on s_r4x1.9. Two blind
arms are ruled by one window each: Llama's (joint by window: median .367, mean .525, largest 4.91) and SmolLM2's
rounding (median 1.73, largest 8.34; the pooled gap energy of its probes is 11 times the stream's: massive
positions). I sent the main session their means before seeing this and corrected it within the hour. Robust
readings (gpu/robust.out), mean absolute error over arms:

| set | statistic | K0 | K0k | K0s | v4 | v4c | v4a | v4b |
|---|---|---|---|---|---|---|---|---|
| five blind arms (s_r4x1.9 aside) | window median | 16.8 | 14.9 | 10.2 | 6.4 | 5.6 | 4.5 | 2.4 |
| five blind arms | mean without the largest window | 16.8 | 15.1 | 10.3 | 6.6 | 5.8 | 4.7 | 3.0 |
| six blind arms | window median | 14.7 | 15.2 | 13.0 | 15.4 | 14.9 | 13.7 | 11.3 |
| six blind arms | plain mean (the table above) | 20.0 | 20.6 | 10.5 | 16.1 | 15.2 | 13.9 | 12.3 |
| all eight | window median | 19.7 | 17.4 | 14.7 | 14.1 | 12.5 | 11.5 | 9.5 |

What the job establishes, at its size (six blind arms, three families, ONE calibration draw an arm, one bench).
1. NO PROBE, calibrated coders. K0s = K0 with the group's clean error scaled by sqrt(s_k), s_k read by applying the
   stored weight error to the inputs the ORIGINAL group gives its matrices on the two streams. On independent GPTQ s
   is 1.18 to 1.20 in median over groups on the three families, and it equals the probe's own energy ratio in
   attention: 1.24 for 1.20 (0.6B), 1.21 for 1.19 (SmolLM2), 1.18 for 1.21 (Llama); on MLPs 1.17 for 1.08, 1.17 for
   1.21, 1.19 for 1.11. Theorem F3 as a reading holds on real arms. In KL: nearer than K0 on 4 blind arms of 5
   (0.6B: +11.2 to +4.0, +21.3 to +14.0, -34.3 to -24.6; SmolLM2: -14.9 to +1.7), farther on Llama (-2.4 to +7.5
   with the outlier window out). So the transport's error under an independent calibration is its fresh energy on
   SmolLM2 (all of it), a third of it on the 0.6B, and none of it on Llama, where K0 needs nothing.
2. NO PROBE, roundings. K0k (kappa = .8 delta in attention, .15 delta in MLPs, constants read on the direction
   arrays): +0.3 for K0's +11.2 on the blind 3-bit arm, +11.4 for +34.8 on the known one, +11.2 for +21.3 on
   q_r4x1.9. It takes back half to all of K0's error on the 0.6B. It makes the three GPTQ arms worse by 3 to 5
   points (their first-moment kappa is .009 to .012, a lost response where the missing term is a gain), and it is
   wrong on SmolLM2's massive-position arm. The constants were read on the 0.6B and are verified blind on the
   0.6B only.
3. WITH v4's PROBES. v4b = v4 + b_u u + b_x xi (the blind draw's regression on the carried part and on the explained
   clean error, two numbers a group from the same three probe passes, the draw's energy reduced accordingly) is at
   2.4 % on the five blind arms for v4's 6.4: -1.1 for +4.8, -0.6 for +5.6, -4.9 for -11.4, +2.9 for +2.7, +2.6 for
   +7.5 (window medians). Nearer than v4 on 4 of 5 and on both known arms (-5.4 for +6.7; -3.2 for -11.3). v4c (the
   carried part alone) repairs the 0.6B's GPTQ cell (-2.8 and -2.4 for -11.1 and -11.3) and nothing else.
   The honest status of v4b: its predictions were hashed before each joint, but I had sealed v4c as the candidate and
   had written that v4b would FAIL on q_g3i0 (line G2). The choice of v4b is after the fact, on eight arms.
4. C3 DECIDED, on the 0.6B: with the attention's interaction exact and the MLPs' drawn, the error is +1.1 (known
   seed) and +1.3 (blind seed), final stream energy 1.015 of the true one; with the MLPs' exact and the attention's
   drawn, -12.4 and -13.1. The leak of journal 215 is the attention's, and beta_c is positive on 24 and 23 attention
   groups of 27. It is NOT general: beta_c is positive on 13 attention groups of 31 on SmolLM2 and on 2 of 15 on
   Llama (15 MLPs of 15 there), and Llama's oracle points to the MLPs (+1.6 with the MLPs exact, +4.9 with the
   attention exact, outlier window out).
5. What no law does: SmolLM2's rounding at 2.1 nat with massive positions. Both oracles are off by 16 to 64 %
   there: the draws of the residual, not the interaction's mean, break. Not understood.

Verdicts of the sealed lines on what ran (gpu/judge.out; six known arms did not run, see below):
- G1 (v4c on the known 3-bit arms): HOLDS on the two that ran (mean absolute 4.1 for v4's 9.0; q_g3i0 at -2.4 in
  [-7, +4]). Nine known arms of eleven not run.
- G2 (which coherent part counts): FAILS on both clauses (v4a -2.7 is not above v4c -2.4; v4b is at -3.2, not at -9
  or lower). The reading "the part against the clean error does not travel" has no support; the other reading of
  section 1.5 (that part was a transfer artefact of maps read on 16 validation windows) is the one left.
- G3 (oracles, R3): HOLDS (oA +1.1, energy 1.015; oM -12.4).
- G4 (K0k): known clause HOLDS; q_r3x1.0 HOLDS (K0 +11.2 in [8, 16], K0k within 8: R1 of PREDICTIONS-5 holds);
  q_r4x1.9 FAILS (K0 +21.3 for [3, 14]; K0k +11.2 for 7).
- G5 (K0s): (a) HOLDS (s above 1 on the four independent arms); (b) the 0.6B clause FAILS by 1.8 point (-24.8 for
  -23); SmolLM2's and Llama's known arms did not run; (c) no sequential arm ran.
- G6 (v4c on the new arms): KILLED by its kill line (farther than v4 on 4 of 6), its mean clause holding (15.2 for
  16.1).
The six known arms left (s_g3i0, q_g3s0, s_g3s0, l_g3i0, l_g3s0, s_r3x1.14) ran from 02:37 to 03:33, after the class
test and the decision pilot, at the main session's request: section G.2 has them and the totals. The verdicts above
are those of the first eight arms; G.2 gives the final ones.
Cost: 1,345 s, 2,730 s and 3,355 s of GPU under the lock, nine GPTQ builds included: 7,430 s of the 9,000 allowed.

### G.2 The six known arms of the last launch, and the fourteen together
All six reproduce duel/windows (joint, K0, v4 to four digits, weights hash equal). Means over windows, per cent:

| arm | joint | K0 | K0k | K0s | v4 | v4c | v4a | v4b | oracle attention | oracle MLP |
|---|---|---|---|---|---|---|---|---|---|---|
| s_g3i0 (SmolLM2, independent) | .697 | -13.7 | -17.8 | +3.3 | +5.2 | +7.4 | +5.5 | +4.2 | +4.6 | -0.6 |
| s_g3s0 (SmolLM2, sequential) | .499 | +29.7 | +23.8 | -1.1 | +10.2 | +11.4 | +9.0 | +1.0 | +5.5 | +1.5 |
| q_g3s0 (0.6B, sequential) | .545 | -17.9 | -21.2 | -29.5 | -6.8 | -0.4 | -0.2 | -3.2 | +2.6 | -9.4 |
| l_g3i0 (Llama, independent; one window at 4.0 nat) | .752 | -25.2 | -31.0 | -16.0 | +18.5 | +18.5 | +29.1 | +30.2 | +25.5 | +9.9 |
| same, window medians | | -8.1 | -14.2 | +7.7 | +14.8 | +15.1 | +11.5 | +9.9 | +9.0 | +4.6 |
| l_g3s0 (Llama, sequential; one window at 3.3 nat) | .431 | +15.9 | +9.5 | +10.7 | -12.4 | -11.5 | -12.4 | -14.9 | -13.7 | +0.8 |
| same, window medians | | +14.2 | +8.4 | +10.1 | +11.0 | +12.2 | +11.0 | +8.4 | +8.0 | +2.6 |
| s_r3x1.14 (SmolLM2 rounding, 4.4 nat, massive positions) | 4.444 | -8.5 | -27.5 | +3.6 | -4.5 | -3.3 | -3.8 | -5.5 | +1.7 | -2.9 |

Totals, mean absolute error over arms (gpu/robust.out). "Twelve" = the fourteen less the two SmolLM2 rounding arms
ruled by massive positions (s_r4x1.9: pooled gap 11 times the stream; s_r3x1.14: a window at 10 nat):

| set | statistic | K0 | K0k | K0s | v4 | v4c | v4a | v4b | within 15 %: K0, K0s, v4, v4b |
|---|---|---|---|---|---|---|---|---|---|
| twelve arms | window median | 19.9 | 17.5 | 11.8 | 8.4 | 7.1 | 5.7 | 3.7 | 5, 9, 12, 12 |
| twelve arms | mean less the largest window | 20.9 | 18.6 | 12.1 | 9.6 | 8.3 | 8.4 | 7.0 | |
| fourteen arms | window median | 18.1 | 18.1 | 13.3 | 11.8 | 10.9 | 9.5 | 7.2 | 7, 9, 13, 13 |
| fourteen arms | plain mean | 21.4 | 21.6 | 11.9 | 12.3 | 10.9 | 10.9 | 10.1 | 4, 10, 11, - |
| five blind (of the twelve) | window median | 16.8 | 14.9 | 10.2 | 6.4 | 5.6 | 4.5 | 2.4 | 2, 4, 5, 5 |
| seven known (of the twelve) | window median | 22.2 | 19.4 | 13.0 | 9.9 | 8.2 | 6.5 | 4.6 | 3, 5, 7, 7 |
| 0.6B, six arms | window median | 25.8 | 19.7 | 18.8 | 8.2 | 4.2 | 4.2 | 2.9 | |
| SmolLM2, three GPTQ arms | window median | 20.1 | 20.8 | 1.4 | 6.2 | 8.0 | 5.5 | 2.1 | |
| Llama, three GPTQ arms | window median | 8.0 | 9.9 | 8.4 | 11.1 | 12.0 | 8.7 | 6.9 | |

Counts on the twelve (window medians): v4b nearer than v4 on 11; K0s nearer than K0 on 10; v4c nearer than v4 on 4.
What the six known arms add.
1. v4b's gain is not the 0.6B's: SmolLM2 6.2 to 2.1 (its sequential arm +10.8 to +0.9), Llama 11.1 to 6.9. In PLAIN
   means it is worse than v4 on Llama's two known arms (+30.2 for +18.5, se 15; -14.9 for -12.4, se 21): one window
   each. So: "nearer on 11 arms of 12 in window medians, 3.7 % for 8.4" is the claim; in plain means over the
   fourteen it is 10.1 for 12.3, not separated.
2. K0s under SEQUENTIAL calibration: the weights' fresh energy is BELOW 1 there (.96 and .94 on the 0.6B, .85 on
   SmolLM2, 1.05 and 1.01 on Llama, medians over attention and MLP groups) where the independent arms read 1.17 to
   1.28. This is my withdrawn line P6 coming back on two models of three: on the reader matrices' own energy the
   sequential field IS lower on the damaged stream, although the probe's residual ratio stays at 1.01 to 1.09.
   In KL: SmolLM2 +29.7 to -1.1 (the whole of K0's error), Llama +15.9 to +10.7, the 0.6B -17.9 to -29.5 (worse:
   there the transport is LOW for another reason, the attention's share along the gap, which K0s has not).
3. The attention's share along the gap again: beta_c is positive on 22 attention groups of 27 on the 0.6B's
   sequential arm, on 11 of 31 on SmolLM2's two known arms, on 3 and 2 of 15 on Llama's. Sequential calibration does
   not remove it on the 0.6B (as section 1.4 argued) and no calibration makes it appear elsewhere.
4. The oracles on the known arms: attention exact +2.6 and MLPs exact -9.4 on the 0.6B's sequential arm (as on the
   independent ones); on SmolLM2 and Llama the MLP oracle is the one near zero (-0.6, +1.5; +4.6, +2.6 in window
   medians). So what v4's draw misses is the attention's on the 0.6B and the MLPs' elsewhere: v4b, which reads
   both group types, is the form that carries; v4c and v4a were built for the 0.6B.
FINAL verdicts of the sealed lines (gpu/judge.out, fourteen arms):
- G1: FAILS narrowly. (a) v4c is within 15 % on 7 known 3-bit arms of 8 (Llama's independent arm at +18.5, v4's own
  value); (b) 7.6 for v4's 9.5, 1.9 point under for a line of 2; (c) holds. Kill line not reached.
- G2: FAILS (both clauses). G3: HOLDS.
- G4: holds on the known roundings by its letter (19.4 for 21.7 on the two) and on q_r3x1.0; fails on q_r4x1.9; and
  the lost-response correction is WRONG on both SmolLM2 roundings (-27.5 for -8.5; -29.9 for -16.7).
- G5: (a) HOLDS (s above 1 on the six independent arms; under sequential s - 1 is negative or under a tenth of the
  independent value on the three models); (b) holds on SmolLM2 (+3.3) and Llama (-16.0 for a line of -16.8), fails
  on the 0.6B by 1.8 point; (c) HOLDS (no sequential arm with K0 too high is raised).
- G6: KILLED by its kill line.

For the compass, in one sentence each. A cheap predictor of the transport's error for a calibrated coder exists and
needs no coded pass on a displaced stream: the weight error on the original's activations; it is right on one family
of three and half right on another. The probe law is improved by reading two more numbers on passes it already
makes. Neither changes the cost order of the criterion: K0s costs one pass of the original a candidate, v4b costs
v4's probes.

### G.3 The pre-designated test of v4b and K0s (gpu/LINES-F3-CONFIRM.md, sha256 5928364c, hashed 03:38:06; run 03:38 to 06:06)
Asked by the main session after G.2: v4b and K0s named THE candidates in advance, v4 and K0 the references, the
window median of the window's error as the primary statistic, a set-aside rule written before (median probe t above
1: it set no arm aside here), two kill lines. f3.py unchanged. Nine arms, all run, 4,117 s under the lock, the lock
released between arms. NEITHER KILL LINE FIRES, on the blind arms, on the 4-bit arms, on the nine.

| arm | status | joint | K0 | K0s | v4 | v4c | v4b | plain means: K0, K0s, v4, v4b |
|---|---|---|---|---|---|---|---|---|
| s_g3i6 (SmolLM2, independent GPTQ, new seed) | BLIND | .651 | -11.9 | +7.7 | +2.5 | +4.4 | +2.1 | -11.6, +7.7, +3.3, +2.2 |
| q_g3s5 (0.6B, sequential GPTQ, new seed) | BLIND | .565 | -20.0 | -30.9 | -8.7 | -1.4 | -3.5 | -20.7, -31.7, -8.5, -3.6 |
| l_g3i2 (Llama, independent, new seed; one window at 6.0 nat) | BLIND | .836 | -9.8 | +7.0 | +8.2 | +9.0 | +6.6 | -29.3, -21.3, +1.0, +8.0 (se 10 to 16) |
| s_g3s5 (SmolLM2, sequential, new seed) | BLIND | .517 | +32.2 | -1.6 | +12.3 | +13.5 | +3.8 | +31.6, -1.7, +12.9, +4.0 |
| q_r4x1.53 | known, 4 bits | .583 | +0.2 | -3.3 | -0.2 | +1.5 | -1.1 | +1.3, -2.3, +0.2, -1.1 |
| s_r4x1.46 | known, 4 bits | .401 | +4.9 | +0.5 | +2.1 | +2.9 | -0.3 | +4.8, +0.4, +1.8, +0.2 |
| s_g4i0 | known, 4 bits | .143 | -3.2 | +0.0 | -0.7 | -0.2 | -0.1 | -1.5, +1.5, +0.1, +0.3 |
| q_g4i0 | known, 4 bits | .143 | -13.9 | -10.6 | -4.9 | -1.6 | -1.4 | -14.1, -10.7, -4.2, -0.5 |
| l_r4x1.5 | known, 4 bits | .318 | +6.6 | +0.7 | +3.8 | +5.1 | +2.1 | +7.6, +1.5, +4.6, +2.7 |

(Columns K0 to v4b: window medians, per cent. The five known arms rerun duel/windows to four digits.)

| set | K0 | K0s | v4 | v4b | v4b farther than v4 | K0s farther than K0 |
|---|---|---|---|---|---|---|
| four blind arms, window medians (the verdict) | 18.5 | 11.8 | 7.9 | 4.0 | 0 of 4 | 1 of 4 |
| four blind arms, plain means | 23.3 | 15.6 | 6.4 | 4.5 | 1 of 4 (Llama) | 1 of 4 |
| five 4-bit arms, window medians | 5.8 | 3.0 | 2.3 | 1.0 | 1 of 5 | 1 of 5 |
| all nine, window medians | 11.4 | 6.9 | 4.8 | 2.3 | 1 of 9 | 2 of 9 |

KILL 1 (v4b farther than v4 on more than a third, or a larger mean absolute error): not killed (0 of 4; 4.0 for 7.9).
KILL 2 (K0s farther than K0 on more than half): not killed (1 of 4; 11.8 for 18.5).
My expectations written beforehand: 14 of 17 held; missed: K0s on s_g3i6 (+7.7 for "within 6"), v4b at 4 bits (I
expected it farther than v4 on two or three arms of five: one; and within 3 points of v4 everywhere: 3.5 on q_g4i0,
in the good direction).
What does not hold, on this test.
- K0s on the 0.6B: farther than K0 on the sequential blind arm (-20.0 to -30.9), as I had written before the run, and
  on q_r4x1.53 (+0.2 to -3.3). On that model the transport is low for a reason K0s does not carry (the attention's
  share along the gap), and its bias term pushes the wrong way. K0s also overshoots on SmolLM2's independent arm
  (-11.9 to +7.7).
- In PLAIN means v4b is farther than v4 on Llama's blind arm (+8.0 for +1.0, se 11 and 16): a single window at
  6 nat. The claim is in window medians, the statistic fixed in advance.
- v4c is nearer than v4 on one blind arm of four: it stays a correction for one model.
- Counted with the first fourteen arms: v4b nearer than v4 on 19 judged arms of 21 (window medians; the two
  massive-position arms aside), K0s nearer than K0 on 17 of 21. Nine of those arms are blind. Three families, all
  opened before; one calibration draw an arm; no fourth family (no download).
- The cost order is unchanged: v4b needs v4's three probe passes a group on train windows, K0s one pass of the
  original a candidate.

### G.4 A level BEFORE the encoder (K0h): killed, and why (gpu/LINES-F3-BEFORE.md, sha256 3a161c15, hashed 06:27:24)
Asked by the main session (synthesis 2, rank 3). K0h = K0s run on a SYNTHETIC coder drawn from theorem F3: for
independent GPTQ, Delta = -U'(r/diag U) from the calibration Hessian of one pass of the original and the grid of the
original weights, r uniform on a step; for rounding, uniform noise of the grid's step. No coded weight is read.
Left out as written beforehand: GPTQ's clipping bias, and sequential GPTQ. Each blind K0h was hashed before its coder
was built. Five arms judged of eighteen planned: the queue waited for the GPU lock from 07:15 to its hard end.

| arm | status | joint | K0 | K0s (real weights) | K0h (Hessians only) | K0 on the synthetic coder |
|---|---|---|---|---|---|---|
| s_g3i7 (SmolLM2, independent GPTQ, new seed) | BLIND | .680 | -15.7 | -0.9 | +441 | +113 |
| l_g3i3 (Llama, independent GPTQ, new seed) | BLIND | .495 | -1.8 | +10.3 | +18.2 | +0.3 |
| q_g3i0 | known | .750 | -34.2 | -25.0 | -3.0 | -24.6 |
| s_g3i0 | known | .697 | -14.3 | +2.6 | +334 | +91 |
| q_r4x1.53 | known | .583 | +0.2 | -3.3 | +9.7 | +16.7 |

(Window medians, per cent of the joint.) Lines: (a) K0h nearer than K0 on more than half: KILLED (farther on 2 blind
arms of 2, on 4 of 5). (b) within 5 points of K0s on two thirds: FAILS (0 of 5). (c) the order of the coder options:
not killed, on ONE pair (0.6B: K0h puts independent GPTQ 3 bits above rounding 4 bits, as measured; K0 and K0s
invert it); no pair on the other models. (d) cost, seconds, whole process: K0h 92, 142, 318 (SmolLM2, 0.6B, Llama;
Hessian passes 55, 87, 157 of it) against gq2.py's 98 to 133, 133 to 211, 283 to 288 measured tonight: not cheaper,
as I had written (the Hessian passes are most of this encoder).
WHY (two diagnostics, not lines; code/c1.py and out/c1.txt on CPU under the lock; gpu/diag_e.py, gpu/log/diag_*.log):
- THEOREM F3 HOLDS MATRIX BY MATRIX ON REAL DATA (this is also the sealed P3, in an equivalent form). A synthetic draw
  against a REAL GPTQ with the same Hessian, on q, gate and down of block 10 of the 0.6B and of SmolLM2: energy on
  the calibration set .110 for .107, .351 for .348, .224 for .216 (SmolLM2) and .113 for .111, .134 for .132, .118
  for .112 (0.6B) of rounding's; on held-out clean inputs .404 for .404, 1.06 for 1.04, 2.13 for 2.16 and .384 for
  .382, .505 for .507, 1.68 for 1.70; on a white input and in weight error within 2 %. On the whole bench, the
  first-order energy of every matrix type on the clean stream is .99 to 1.01 of the real coder's.
- The MLP's clean error follows from it: synthetic over real 1.01 in median (three arms).
- THE ATTENTION'S DOES NOT. A random coder with the right second moments makes an attention error 1.15 times the
  real coder's on the 0.6B's GPTQ, 1.28 on its rounding, 1.90 on SmolLM2's GPTQ (medians over groups; up to 4.2).
  The single-group KL of an attention is 1.5 to 2.2 times the real one on the mid groups read. So the errors that a
  real coder leaves in q, k, v and o combine into LESS attention error than independent errors of the same energies:
  the realised coder is not a draw of its own second moments as far as the softmax is concerned. Why is not derived
  (a rounding error is a function of the weight; a logit error tied to the weights may keep the order of the
  logits where a free one scrambles it: CONJECTURE).
- A floor: three synthetic draws of one rounding arm give a transport of .675, .762, .721 (the real coder: .591):
  about 6 % from draw to draw, on top of the systematic excess. A predictor that does not see the realised coder
  cannot be nearer than that.
- The 0.6B's -3.0 is a compensation between that excess (+15 % of attention error) and what K0s lacks there (-25).
What this changes in the note: theorem F3 is a statement on ENERGIES and holds to 1 to 3 %; the step from the
energies to the level needs the realised coder in attention. Line 11's "known at encode time with no pass" stands
for the fresh energy s and the bias, read on the coder's weights; it does not extend to "before the encoder".
By-product: the two blind arms add to G.3's count. s_g3i7: K0 -15.7, K0s -0.9, v4 +2.3, v4b +1.0. l_g3i3: K0 -1.8,
K0s +10.3, v4 +7.1, v4b +5.0. v4b nearer than v4 on both (21 of 23 judged arms in all); K0s nearer than K0 on
SmolLM2, farther on Llama (18 of 23).

Labels: IDENTITY, THEOREM (proof and hypotheses given), APPROXIMATION (what is dropped, its size), OBSERVATION (file, number
of arms and models), CONJECTURE; OURS, PUBLISHED (identifier), KNOWN UNDER ANOTHER NAME. Numbers: *measured* (a run of the
lab, journal point), *computed* (by me from arrays on disk, script named), *estimated*. Notation: unify2/SYNTHESIS.md A.1.

## 0. What was read, what was run, deviations

Read: unify3/COMMON.md; unify2/SYNTHESIS.md in full; DOSSIER.md; M1/NOTE.md in full; M2/NOTE.md sections 2 to 5;
CRIT/NOTE.md section 3; journal points 210 to 215, 222, 223, 226, 227, 239, 240, 252; theory10/direction/RESULTS.md,
LINES.md, PREDICT-D.md, dread.py, dres.py, an.py; theory10/swap/gq2.py; duel/arm.py lines 20 to 41, duel/laws.py fit4;
the paper notes' tables 3 and 8; docs/fiche-4b.md (row scale line); llvq-llm/src/bin/smoke.rs lines 1095 to 1125.
Not read: the other leads' directories; reader2-cpu beyond journal 252; priorart files (cited through the synthesis).
Run, CPU, nice 10, 2 threads, seconds each (load 4 to 5, memory free 75 to 78 %): code/p1.py (direction/d/*.npz, key g,
three weightings), p2.py (duel/windows/truth_*.npz and swap/windows/q_g3i0_{Qcf,none}.npz), p3.py (direction/d/res_*.npz),
p4.py (tetra4b/full, exploratory, not used), w1.py (weights), t1.py (toy, numpy only), s0.py and s0l.py (the closed-form
law of part L on duel/windows and unify2/M2/c7_iota.txt), a dry run of gpu/f3.py and gpu/judge.py against a mock network
(gpu/mock/laws_mock.py, no model of the lab).
DEVIATION 1. w1.py reads weight tensors of the original 0.6B and of theory10/chen/w/g3i0 one at a time with safetensors;
no model is built and no forward pass is made. The lock unify3/CPU-MODEL was held by another lead the whole time, so
no pass was possible; I judged a lazy read of tensors (peak well under 1 GB) outside what the lock protects. If the main
session reads the rule otherwise, w1's numbers are to be discarded with it (lines 7 and Oc).
DEVIATION 2. theory10/direction/RESULTS.md was read before the first hash: the sign of gap(1) by group type on q_g3i0
was known to me (PREDICTIONS.md says so). What was blind in P1: the direction (d or G), the parity, the size, the
second model at the scalar grain.
DEVIATION 3. PREDICTIONS-2.md assumed that the block grain of duel/truth is the sum of the group grain. It is not
(section 2.4). Its three failures are failures of that assumption and are reported as failures.
DEVIATION 4, found while preparing the GPU job: the direction study's arm q_g3i0 (theory10/chen/w/g3i0, weights hash
2b467bd5) is NOT the duel's q_g3i0 (shuffle/w/q_g3i0, hash c7907397, equal to duel/PREDICT-q_g3i0.md). Same coder
kind, bits and model, two builds. Every group-grain number of this note on "0.6B GPTQ 3" is on the first, every KL,
K0 and block-grain number on the second. The joint of the first on its own windows is in its arrays (not used here).
A fifth file of predictions, gpu/LINES-F3.md, seals the lines of the GPU job (part L); gpu/ holds a copy of
theory10/ladder's harness with one path changed, f3.py, main.sh, and a CPU smoke under the lock unify3/CPU-MODEL
(2 validation and 2 train windows of 1,024, the original 0.6B and its 4-bit rounding: the size the rules allow).
Nothing was written outside unify3/F-threebits/. No process was stopped. The test split was not read.

## 1. Derivations

### 1.1 The energy step under an additive coder: THEOREM F1
Setting. A group with weights W_m (down, up, gate; q, k, v, o), coded as W_m + Delta_m. E(x) = Phi_x[Delta] + R_2(x; Delta),
Phi_x = dF/dW at x, linear in Delta, R_2 of second order (M1, theorem B i). h the clean stream, d the inherited gap, a
function of the tokens and of the UPSTREAM coders. G = F(h + d) - F(h), e = E(h), I = E(h + d) - E(h).
Hypothesis U. Delta is random with mean zero and independent of (tokens, d). This is exact for a dithered rounding. For
rounding to nearest on an unclipped grid it is the usual model: the one first-moment functional I could read, the
weight-space bias lambda = -<Delta, W>/|W|^2, is at most .0006 on 56 matrices (*computed*, section 2.5), and Widrow's
theorem (KNOWN, quoted from memory) puts the correlation of the error with a Gaussian weight at
2 exp(-2 pi^2 sigma^2/step^2), 1e-14 at 3 bits and .005 at 2 bits. For independent GPTQ the rounding errors of the
UPDATED weights play the role of Delta (section 1.4); clipping on a grid fixed beforehand breaks U at the level
lambda = .004 (*computed*).
THEOREM F1. Under U, for every field u that does not depend on this group's Delta (d, G, h, d + G are such):
    E_Delta <u, I> = <u, Ibar>,   Ibar = Ebar(h + d) - Ebar(h),   Ebar(x) = E_Delta R_2(x) = O(|Delta|^2),
and
    E_Delta |d+|^2 = |d + G|^2 + sum_t tr K(h_t + d_t, h_t + d_t) + 2 <d + G, Ebar(h + d)> + O(|Delta|^4 terms),
K(x, y) = E_Delta <<Phi_x[Delta], Phi_y[Delta]>> the tangent kernel of the ORIGINAL group weighted by the coder's covariance.
The same step with the interaction dropped (the journal's K0) has K(h, h) and Ebar(h). So
    truth - K0 = (s - 1) E|e|^2 + 2 <d + G, Ibar>,       s = sum_t tr K(h+d, h+d) / sum_t tr K(h, h).        (F1)
Proof. I is the sum of a term linear in Delta, (Phi_(h+d) - Phi_h)[Delta], and of the difference of R_2. The linear term
has mean zero against any u independent of Delta. |d+|^2 = |d + G|^2 + |E(h + d)|^2 + 2 <d + G, E(h + d)>; take the mean;
the mean of |Phi[Delta]|^2 is the kernel's trace. QED.
Consequences.
(a) The map P of the Bussgang decomposition and the memory do not appear. With C = <e, e'>/|e|^2 (raw memory, e' = E(h+d))
    the polarisation |I|^2 = (1 + s - 2C)|e|^2 says where the large interaction goes: its energy is cancelled by
    2 <e, I> = 2 (C - 1)|e|^2 up to (s - 1)|e|^2. *Computed* (out/summary.txt, medians over 27 groups): |I|^2/|e|^2 = .71
    and .79 (rounding 3, MLP and attention), .84 and .53 (GPTQ 3), with s = .96, 1.05, 1.11, 1.19. This is the answer
    to "theorem B says no lost response, yet the interaction is .7 of the clean error": the error field is REPLACED
    between the two streams (C = .65 to .86), at nearly constant energy.
(b) Orders. With eps the relative size of the weight error (delta = eps^2), e and I are of order eps, |d|^2 of order
    eps^2 times the path. Per unit of gap energy the two terms of (F1) are BOTH of order delta: (s - 1)|e|^2/|d|^2 =
    Lambda q (s - 1 = Lambda t, q the relative clean error energy) and 2 <d + G, Ibar>/|d|^2. So in this regime the
    whole effect of the interaction on the recursion is a gain shift of order delta a group (M2's A). It is .2 to
    .5 % a block at 4 bits (delta .011), 1 to 6 % at 3 bits (delta .05 to .08), of order one at 2 bits (delta .27).
    The regime "2 to 3 bits" is where delta times the path crosses 1; nothing else defines it.
(c) The realised value of <d + G, I> for ONE rounding draw fluctuates around its mean by about
    sqrt(iota b)/sqrt(n_eff) |d|^2, n_eff the participation number of sum_t d_t Da_t'. Two calibration seeds of the same
    coder agree to 1 % on the block-grain cross term (q_g3i0 and q_g3i1: -.00459 and -.00458, *computed*), so the
    fluctuation is not what the tables show.

### 1.2 The kernels behind a pre-norm (task 1: what theorem B leaves, in closed form)
MLP, F(x) = W_d a(x), a = phi(z) * u, z = W_g n(x), u = W_u n(x), n the RMS norm, |n(x)|^2 = D. White errors of variance
sigma_m^2 (per row variances go inside the sums). With w_i = |column i of W_d|^2 and primes for the displaced stream:
    down:  s_d = |a'|^2/|a|^2,                         C_d = <a, a'>/|a|^2
    up:    s_u = sum_i w_i phi(z'_i)^2 / sum_i w_i phi(z_i)^2,          C_u = cos(theta) sum_i w_i phi(z_i) phi(z'_i) / sum_i w_i phi(z_i)^2
    gate:  s_g = sum_i w_i (phi'(z'_i) u'_i)^2 / sum_i w_i (phi'(z_i) u_i)^2,   C_g = cos(theta) sum_i w_i phi'(z_i) u_i phi'(z'_i) u'_i / (same)
(sums over tokens understood; theta the angle between n(h) and n(h + d)). The group's s is the mean of the three with the
weights sigma_d^2 |a|^2 : sigma_u^2 sum w phi^2 : sigma_g^2 sum w (phi' u)^2. THEOREM (M1 B v, written out). Two remarks
that are new here. (i) The reader matrices see |n| = sqrt(D) on both streams, so their energy moves ONLY through the
masks phi(z), phi'(z) u: a white error on up and gate has no "off-calibration" growth; down's moves with |a|^2.
(ii) The memory of the readers carries cos(theta) as a factor: the rotation of the pre-norm (T4 of the synthesis) is
the memory's first cause.
Attention, out_i = W_o c_i, c_i = sum_j A_ij W_v n(x_j): s_o = |c'|^2/|c|^2; s_v = sum_i |sum_j A'_ij n'_j|^2 / sum_i |sum_j
A_ij n_j|^2 (per head, weighted by |W_o^head|^2): the PARTICIPATION of the attention pattern; q and k through the
derivative of the softmax. All are functionals of the original group at the two streams.
Cost. One forward pass of the ORIGINAL model at the displaced stream gives s and C with no coded weight and no
expansion in d. The displaced stream is the assembled trajectory, so this is not cheaper than assembling (O10 stands).
I could not evaluate them: no model pass tonight.

### 1.3 The second moment: THEOREM F2 (what a "lost response" of an unbiased coder is)
THEOREM F2. Under U with independent matrices, to second order,
    MLP:        Ebar(x) = (1/2) v_g(x) W_d [phi''(z(x)) * u(x)],      v_g(x) = Var_Delta (Delta_g n(x))_i
    attention:  Ebar(x)_i = W_o sum_j (Abar_ij - A_ij) W_v n(x_j),   Abar = E softmax(l + xi),  Var xi_ij = v_q(x_i)|W_k n_j|^2 + v_k(x_j)|W_q n_i|^2
(the cross terms Delta_d Delta_u, Delta_u Delta_g, Delta_o Delta_v, Delta_q Delta_k have mean zero). Proof: the mean of R_2 of M1's
theorem B (i); for the softmax, the second-order term of its expansion in the logit noise. QED.
KNOWN UNDER ANOTHER NAME: noise on a pre-activation replaces the activation by its Gaussian smoothing. OURS: its use
on the response to an inherited gap, and the two consequences below.
Reading. The coded group is, in the mean, the original group with a smoothed gate and a flatter attention. Its response
to the gap is the response of THAT network: Ibar = (1/2) [v(h+d) m(h+d) - v(h) m(h)], m the bracket.
(a) White coder (rounding): v is the same at every input, v = sigma_g^2 D, about delta_g times the variance of z. Ibar = (1/2) v [m(h + d) - m(h)], a field of the
    original model times delta. Its regression on G is a lost (or gained) response kappa_2 = c_2 delta, its part along d
    a share beta_2. APPROXIMATION for the sign in attention: a flatter pattern averages the inherited gap over more
    positions; for a gap weakly correlated across positions the value path's answer falls as the participation
    sum_j A_ij^2 falls, so kappa_2 > 0. OBSERVATION Oa: kappa = +.040 on 26 attention groups of 27 at delta .0486 (0.6B) and
    +.0085 on 22 of 27 at delta .0108 (1.7B): c_2 = .8 and .8 (attention), .15 and .14 (MLP). Even in the scale of the gap
    (kappa at s = 1, -1, .25, -.25: .040, .056, .044, .052), as a derivative of a fixed field must be.
(b) Calibrated coder (independent GPTQ): v(x) is SMALL on the calibration set and grows off it (section 1.4). Then Ibar
    has a second part, (1/2) [v(h + d) - v(h)] m(h + d), EVEN in the scale s of the gap (v grows as sin^2 theta), hence ODD
    in gap(s) = 2 <s d + G_s, I_s>. In the pattern path this reads as a response that GROWS: the coded attention reads the
    gap through W_q + Delta_q and W_k + Delta_k, whose action on directions the calibration did not see has the energy
    |W nu|^2 (1 + delta_off), delta_off the relative weight error in those directions (.08 a matrix in the white metric,
    *computed*): the logit perturbation made by the gap is larger in the coded group, and so is the part of the
    response that goes as its variance. OBSERVATION Ob: kappa(s) = +.009 - .030 s on the 0.6B (odd part negative on 27
    attention groups of 27, -.030 at s = 1 and -.010 at s = .25: linear), rank correlation of the odd part with t over
    blocks -.87; on the 1.7B -.008 on 25 of 27. Rounding: odd part -.007 and -.0004.
(c) When it becomes a lost response. Three routes, in the order they open as the rate falls:
    1. second order in attention: kappa_att = .8 delta: .04 at 3 bits, .22 at 2 bits (linear value; R6 seals [.12, .30]).
       It crosses M2's threshold (.13: the lost response beats the leak) between 3 and 2 bits.
    2. a first moment of the coder: clipping (GPTQ on a fixed grid: lambda .004 a matrix at 3 bits; toy: +.002 at 3 bits
       and +.011 at 2 bits from the clamp alone), the tail of Widrow's term (toy: +.005 to +.010 at 2 bits);
    3. a fitted scale. If the code is What_0 = W + Delta_0 with Delta_0 unbiased in the metric H of the fit and the scale
       is the least-squares one, g = 1/(1 + delta_0), then 1 - g = delta_0/(1 + delta_0) EXACTLY and, because a row scale
       is a scalar on the row, this shrink is the row's lost response in EVERY metric (Frobenius, clean activations,
       increments): the metric question of the synthesis (D11) does not arise for the scale's part. It arises only
       for the correlation of Delta_0 with W, which U sets to zero. *Computed* on the weights: 1 - g = .046 (rounding 3
       bits) and .071 (GPTQ 3 bits) a matrix, so an MLP with three least-squares-scaled matrices loses .13 to .20 at
       3 bits where the unbiased code loses .007 to .010 (M1's P3 asked "at least 4 times": this says nearly twenty), and
       about .5 at 2 bits (delta .27).
    The second order in the weight error that M1 estimated ("a few per cent at 3 bits, a quarter at 2") has therefore a
    sign and a place: positive, in attention, .04 at 3 bits.

### 1.4 GPTQ's error field: THEOREM F3
Setting (theory10/swap/gq2.py). A row w, calibration Hessian H (damped, columns in a fixed order), inverse(H) = U'U with U
upper triangular. Column i: the UPDATED weight is rounded, r_i its rounding error, err_i = r_i/U_ii, and err_i U[i, i+1:]
is subtracted from the columns not yet coded.
THEOREM F3. (i) IDENTITY: delta = what - w = -(r/diag U) U. (ii) With Utilde = diag(U)^-1 U (unit upper triangular) and
h_i = 1/U_ii^2: Utilde x is the vector of the INNOVATIONS of x, x_i minus its regression on the later coordinates under
the calibration law, and h_i its variance there. (iii) If the r_i are centred, independent, of variance sigma_i^2:
    E|delta x|^2 = sum_i sigma_i^2 (Utilde x)_i^2 ;   on the calibration set: sum_i sigma_i^2 h_i ;   for a white x: (|x|^2/n) sum_i sigma_i^2 |row i of Utilde|^2
(with equal sigma: sigma^2 |Utilde x|^2, sigma^2 sum h_i and sigma^2 omega |x|^2). (iv) omega = |Utilde|_F^2/n >= 1 is the
ratio of GPTQ's weight-space error to rounding's; gamma_G = tr H / sum h_i >= 1 the ratio of rounding's output error to
GPTQ's on the calibration set; the anisotropy of the field for a white displacement is R_S = omega gamma_G.
Proof. (i) By induction, what_j - w_j = -r_j - sum_(i<j) err_i U_ij = -sum_(i<=j) (r_i/U_ii) U_ij. (ii) H = Utilde^-1 diag(h)
Utilde^-T is the UDU' factorisation of H; U x is white under the calibration law. (iii) and (iv): expectation over r.
QED. KNOWN: the triangular form (GPTQ as Babai's nearest-plane rounding in the lattice of the Hessian's factor;
quoted from memory, arXiv 2507.18553, to be checked by a reader); that calibrated coders amplify off calibration
(arXiv 2610.11226 per BORDER.md). OURS: the field read at an arbitrary input as an innovation energy, R_S = omega gamma_G
as two numbers of the Hessian, and the consequences below.
Toy (code/t1.py, out/t1.txt; random rows, three input spectra, 3 and 2 bits; *computed*): the identity holds to 1e-14
with the realised r, clipping included; the held-out energy over the prediction is 1.000 to 1.018; omega 1.303 for
1.310, 1.515 for 1.519, 1.051 for 1.051; R_S for a white input 2.84 for omega gamma_G = 2.92; the clamp to the fixed
grid makes a weight-space bias lambda of +.002 (3 bits) and +.011 (2 bits) that the unclamped coder has not.
The lab's coder (*computed* on its weights, section 2.5): omega = 1.37 to 2.04. gamma_G needs the Hessian: not on disk.
Consequences, each a statement about one matrix read on the normalised stream, x' = cos(theta) x + sin(theta) nu:
    s = cos^2(theta) + sin^2(theta) R + cross,     R = E|Utilde nu|^2 sum.../E|Utilde x|^2 = rho_nu omega gamma_G,
rho_nu in [1/(omega gamma_G), about 1] the innovation share of the gap's direction (1 for a white direction).
- GPTQ's Y. Y = 1 + iota - 2 kappa is an identity; a grid adds energy because its error is uncorrelated with the
  response. *Computed*: Y = 1.10 (MLP) and 1.39 (attention) for GPTQ 3 on the 0.6B, 1.16 and 1.19 for rounding 3,
  1.03 at 4 bits. GPTQ's iota on MLPs (.125) is BELOW rounding's (.165) although its weight error is 1.64 times
  larger: the increments along the gap are read at rho = .76/1.64 = .46 of the white value (post hoc).
- The crossover. Split s - 1 into its odd and even parts in the scale of the gap (out/w2.txt, MLPs, raw error):
      arm                 even     odd      a_c = -odd/even     t
      0.6B rounding 3     +.14     -.18     1.29                .26
      0.6B GPTQ 3         +.46     -.39     .83                 .15
      1.7B rounding 4     +.026    -.002    .07                 .04
      1.7B GPTQ 3         +.20     -.17     .82                 .08
      0.6B container 1.0  +.53     -.86     1.6                 .20
      0.6B container .5   +.62     -1.04    1.7                 .29
      1.7B container 1.0  +.53     -.89     1.7                 .27
  (Rounding and GPTQ rows: medians over the 27 MLPs of each group's parities; container rows: from the medians of s(1)
  and s(-1).) The even part per unit of t is .54 and .67 (rounding), 3.1 and 2.6 (GPTQ): GPTQ's anisotropy multiplies the
  incoherent drive by 4 to 6 (the journal's 6.94 against 2.47, point 186). Its odd part is multiplied too, by less
  (3.7 on the 0.6B). So GPTQ's crossover is under 1 (.83 and .82 on two models) because its error field is steep
  in every direction off calibration, the even term gaining more. A container's is over 1 for another reason: its
  odd part is the removed neurons' own loss of output along the gap (M1 4.2, M2 T6), -.86 to -1.04, with an even part
  of the size of GPTQ's. "Under 1 for GPTQ, over 1 for containers" is two mechanisms, not one scale. OBSERVATION,
  three models of one family for the split; I derive the direction of each inequality, not the values.
- Sequential calibration: THEOREM F3'. Let H' be the Hessian on the damaged inputs and assume the gap's direction
  uncorrelated with the clean input (true at first order for independent zero-mean upstream coders):
  H' = cos^2 H + sin^2 H_nu >= cos^2 H. For the sequential coder's covariance S': tr(S' H') = cos^2 tr(S' H) + sin^2 tr(S' H_nu),
  so s_seq = cos^2(theta) + sin^2(theta) R', R' = tr(S' H_nu)/tr(S' H) >= 0, and s_seq >= cos^2(theta). Proof: linearity of the
  trace. QED. Reading: a sequential calibration does not move the field's minimum to the damaged stream; it WIDENS
  the calibration set to contain the gap, so the off-calibration factor R (large) becomes R' (of order one), and
  s_seq sits near 1 on either side: under 1 when the clean stream uses as many directions as the gap, over 1 when
  the coder spends error budget on gap-only directions (in the idealisation S' proportional to inverse(H'),
  s_seq = cos^2 n/r, r the number of directions the clean input uses). OBSERVATION (*computed*, duel/windows, block
  grain e_block, and group grain r2): 0.6B 1.18, 1.20 independent, 1.05, 1.08 sequential (r2 1.17 and 1.11 to 1.07 and
  1.02); SmolLM2 1.13 to .91, .87; Llama 1.17 to .97. Five pairs, three families: the excess goes, the sign of what
  is left changes with the model. What sequential does NOT change, by the same algebra: the field's local slope
  along the gap (I = E(h+d) - E(h) of a locally linear field does not depend on where it vanishes). Indirect support
  only: on the 0.6B, K0's error under sequential (-18, -20 %) is what the cross term alone gives at path 7
  (exp(-7 x .031) = -20 %, post hoc, one model).
  What it is worth: the joint KL falls from .750 to .545 (0.6B), .697 to .499 (SmolLM2), .752 to .431 (Llama),
  *computed* from the stored joints: 27, 28 and 43 %. No law on disk separates arms that finely.

### 1.5 The leak along depth (task 2, last clause; task 4)
THEOREM (corollary of F1). No object that is linear in the group's weight error gives a term with a sign along the
carried gap: the map P and every derivative of the linear part of the error field have a zero mean cross term
with d + G under U. A leak of the laws' energy with one sign over twenty blocks needs a second moment of the coder
(F2) or a first moment (a bias). M1's conjecture is of that kind but names the wrong object for this regime: the
upstream lost response of an independent GPTQ is +.010 on MLPs and NEGATIVE in attention (-.028), and a uniform
attenuation of the writers is radial, which a pre-norm group does not see (M2 T1); and on the arrays the odd slope
of the raw error's energy, which that conjecture was about, is -.39 a unit of scale under GPTQ against -.18 under
rounding on the MLPs of the same model, where rounding's upstream lost response is the larger (.040 in attention).
The odd slope does not follow the upstream lost response. What it follows was not found here: CONJECTURE, not
tested, the starvation of upstream writers by the norm (each clean write is seen through cos(theta), a coherent loss
of amplitude t/2 that is NOT uniform over writers), times the coder's anisotropy.
What the arrays give for C3 (sections 2.1 to 2.3): the object the referee asked for exists, in attention, with
the sign and the size he computed (.0012 to .004 a group needed; +.004 read at the matrix grain in median over
blocks 8 to 27), it comes from the second part of F2 (b) by its parity, and it is offset by half in the MLPs.
What they do not give: that restoring it closes the leak. The term the blind draw drops has two parts. Against the
carried gap ("moved"): +.133 (attention) -.074 (MLPs) = +.059 over blocks 2 to 26. Against the clean error ("clean"):
-.051 and -.061. Total -.052: by a local Euclidean count the law should be 5 % HIGH on this arm, and it is 12 % low.
Two readings, not separated: (i) the two parts do not travel alike (a correlation with the accumulated gap lies in
directions the downstream transport keeps; a correlation with the group's own clean error does not), or (ii) the
"clean" part is the imperfect transfer of the maps from 24 train windows to validation (direction/RESULTS.md's own
caution), absent on the train windows where the leak was measured. R3 separates them.

### 1.6 The gain-shift form (APPROXIMATION F6)
(Part L's law S0 is this form used as a predictor; its score is there.)
From (F1) summed over the two groups of a block and M2's sensitivity theorem T4:
    ln(joint/K0) = path x mean over blocks of sum_groups [(s - 1)|e|^2 + 2 <d + G, I>]/|d|^2.
Dropped: the dependence of the downstream gains on the direction; the readout's nonlinearity (K0's energy ratio and
its KL ratio differ by .02 in log on 21 arms, M2); the difference between the mean and the realised cross term.
*Computed* (out/summary.txt, token-normalised, blocks 8 to 27), then post hoc with M2's path:
    arm                        fresh    cross     net a block   path   predicted K0    measured K0
    0.6B rounding 3 x1         +.0060   -.0178    -.0118        7-10   +9 to +13 %     not run (R1)
    same, scaled to x1.25      (x 1.56)           -.0184        7-10   +14 to +20 %    +21.1 % (journal 213)
    same, scaled to x1.5       (x 2.25)           -.0266        7-10   +20 to +30 %    +34.8 %
    0.6B GPTQ 3 independent    +.0347   +.0284    +.0631        7      -36 %           -34.5 %, -34.1 %
    1.7B rounding 4            +.0055   -.0026    +.0029        no K0 of this arm on disk
    1.7B GPTQ 3 independent    +.0088   +.0027    +.0115        no K0 of this arm on disk
The scaling in delta of the first row uses kappa proportional to delta (Oa). It is NOT a law of K0's error across bit
widths: ln(joint/K0)/delta reads -2.7 (3 bits x1.5), -.5 (4 bits), +.6 (5 bits) for the 0.6B's rounding and +8.5, +14.0
for its independent GPTQ at 3 and 4 bits; -2.05, -2.07 on SmolLM2's rounding at 4 and 5 bits (out/k0delta.txt). No
constant is claimed.

### 1.7 The lattice (task 3; CONJECTURE F7, nothing measured here)
Facts used. The paper's table (docs/llvq-paper-notes.md, tables 3 and 8): a Leech code at 2 bits/dim has a relative
error .084 (spherical bounding) or .078 (shape-gain, 1 gain bit) on Gaussian rows. The served object (docs/fiche-4b.md)
sets a row scale from the row's norm BEFORE the loop, codes with gain centroids (504 for 252 matrices), runs GPTQ's
feedback sequentially by block (smoke.rs: the within-block switch is off), and its row scales were then trained on a KL
objective. So "a least-squares code" is the right class only as far as its gain centroids and trained scales are
least-squares-like: not checked on the weights.
Placement. (a) Variance: delta .08, the weight-space error of the lab's 3-bit GPTQ (.080, *computed*): everything of
order delta (the kernel, the attention's second-order lost response, about .06) is "3 bits". (b) First moment, by the
class identity: centroid gains give <Delta, What> = 0 in each gain cell, lambda = delta = .08 a matrix, chi = 1; a gain that
keeps the norm of each 24-block gives lambda = delta/2, chi = 1/2; the unbiased lattice (nearest point, no overload)
gives 0. For an MLP with three such matrices kappa = (2 + theta) lambda: .24, .12, 0. So yes: kappa is near the relative
error of the MATRIX times the number of matrices on the path, if the gains are centroids. (c) Unshrinking: dividing
row r by 1 - lambda_r removes the lost response and multiplies the uncorrelated error energy by 1/(1 - lambda)^2
(M3's corollary 1, M1 iv): at lambda .08, +18 %. Whether that trade is good is the frontier test of the synthesis
(row 9); trained row scales that "cut the noise and do not restore the amplitude" (synthesis O7) are the same trade
taken the other way.
The 4B's bias in these terms. (1) K0 +44 to +54 % on the seven sets: on the two small models K0 is +21 to +35 % at
a lost response of .04 (attention, rounding) and +185 % at .3 to .5; a mean lost response near .10 a group sits
between. The sealed set has gate and up in Tetra everywhere, down in Tetra on 24 blocks, v and o in int4 (unbiased):
with centroid gains that is .16 to .24 on MLPs and little in attention, a mean near .10. *Estimated*, a lever
carried from two small models to a third: by the rules, not a number. (2) v4's own +9 to +14 %, all seven sets: v4
carries the lost response in its map, so this is something else. In my terms it is the cross term the blind draw
drops. Read at the matrix grain on the 0.6B it is negative for every coder and group type (rounding: -.028 and
-.033 moved, -.11 and -.20 total; container: -.063 and -.119, -.118 and -.223) EXCEPT the attention of an independently
calibrated coder (+.133). The 4B has no such attention (q and k calibrated on a coded prefix, v and o rounded), so
the sign is the common one, the law too high. This reading has one inconsistency I will not hide: the same count
predicts v4 high on the 0.6B's containers, where it is -7.5 and -1.5 %. (3) A third candidate: Tetra's field was
calibrated on the all-Tetra prefix, the law reads it on another stream (its own displacement, in a model whose
int4 matrices were grafted afterwards); by F3' the field is flat only on the set it was calibrated on. No number.
One reading decides between (2) and (3): dres.py on the 4B (one pass), with the 0.6B's table beside.

## 2. Checks on arrays (all *computed* here unless said)

### 2.1 P1: the cross term at the scalar grain (theory10/direction/d/<arm>.npz, key g; code/p1.py; out/p1_w0_m0.txt)
32 windows (0.6B validation, 1.7B train), blocks 1 to 27, sums over tokens of products over |h|^2. beta: coefficient
of d in the regression of I_1 on (G_1, d); kappa': coefficient of -G_1 in the same; in brackets the number of
groups of 27 with a positive value. gap = 2 <d + G, I>, A = |e_1|^2 - |e|^2, both summed and divided by the sum of |d|^2.
    arm, groups          kappa'         beta              gap      odd part of gap   A
    0.6B rounding 3 att  +.0400 (26)    +.0003 (15)       -.0116   -.0003            +.0050
    0.6B rounding 3 MLP  +.0069 (26)    -.0006 (12)       -.0038   +.0009            -.0009
    0.6B GPTQ 3 att      -.0285 (5)     +.0064 (25)       +.0317   +.0281            +.0287
    0.6B GPTQ 3 MLP      +.0103 (27)    +.0001 (16)       -.0039   -.0002            +.0049
    1.7B rounding 4 att  +.0085 (22)    +.00015 (16)      -.0018   +.0001            +.0010
    1.7B rounding 4 MLP  +.0015 (25)    -.00003 (13)      -.0008   +.0000            +.0030
    1.7B GPTQ 3 att      -.0187 (5)     +.0008 (20)       +.0066   +.0030            +.0058
    1.7B GPTQ 3 MLP      +.0093 (27)    +.0003 (20)       -.0041   -.0002            +.0039
Jackknife standard errors over windows of the summed terms: .0002 to .0005 on the 0.6B. Plain sums and massive
positions masked: every sign and every count within 1 (out/summary.txt; e.g. beta of GPTQ attention +.0057, 25).
Attention under GPTQ, the 0.6B, in detail: the summed gap +.0317 is +.0190 along d and +.0127 along G; its odd part
+.0281 is +.0061 along d and +.0221 along G; its even part +.0036 is +.0129 along d and -.0094 along G. So the share
along the gap is mostly EVEN (a Jacobian term: the first derivative gives +.0141) and the gained response mostly
ODD. At a quarter of the gap the odd part times 64 is +.048 for +.028 at the full gap: cubic, saturating by 40 %.
The second derivative of the error field has <v, a>/|d|^2 = +.094 here, +.014 under rounding, +.0003 on GPTQ's MLPs.
beta by block grows with depth and with the gap (rank with t +.62); the odd part of kappa' follows t (rank -.87).
On the 1.7B the same signs, three to eight times smaller at half the gap, and there the positive cross term is
more along G (+.0047) than along d (+.0019).
Verdicts: L1 holds (25 of 27, median +.0064). L2 holds by its line (+.0190 for +.0127) but its reading was half
wrong: the attention has a gained response as well. L3 holds (odd part positive on 24 of 27, sum +.0281; rounding's
ratio -.02 for GPTQ's +.875). L4 holds (+.0001). L5 holds (+.0195 a block for a window of [.004, .04]). L6 holds (20
of 27). L7 FAILS: median beta over rounding's 54 groups -.0001, window [-.05, -.003]; rounding's negative cross term
is a lost response in attention, not a share along the gap.

### 2.2 B1 to B4: the same at the matrix grain (theory10/direction/d/res_*.npz; code/p3.py; out/p3.txt)
dres.py: 16 validation windows, the law's maps fitted on 24 train windows. y = 2 <carried part, w>/|d + G|^2, w the
fresh part law v4 draws blind, the carried part d + G + Zp G + (c - 1) eps.
    arm        groups     y > 0    median, blocks 8 to 27   sum, blocks 2 to 26 (se)   part against the clean error, sum
    GPTQ 3     attention  21       +.0040                   +.1332 (.014)              -.0511
    GPTQ 3     MLP        0        -.0011                   -.0739 (.012)              -.0607
    rounding 3 attention  6        -.0018                   -.0275 (.005)              -.0850
    rounding 3 MLP        11       -.0019                   -.0327 (.011)              -.1631
    container  attention  2        -.0014                   -.0629 (.008)              -.0555
    container  MLP        1        -.0046                   -.1191 (.065)              -.1034
B1 holds (21 of 27; +.0040 in [.0015, .012]; +.133 in [.05, .26]). B2 holds for the moved part (+.059) and would
FAIL with the total (-.052): said in 1.5. B3 holds (+.43; +.53 with the total). B4 holds (-.028 for +.133).

### 2.3 P2, A4: the depth diagnostic (theory10/swap/windows/q_g3i0_{Qcf,none}.npz, key diag; code/p2.py)
v4's energy over the true one after each block (sum ratio): 1.000 to block 2, .990 at 7, .975 at 9, .948 at 14,
.917 at 17, .899 at 21, .881 at 27; v5: 1.017 at 4, .981 at 8, .901 at 14, .831 at 27. Mean loss a block .0044 (v4) and
.0062 (v5) over blocks 2 to 26. Rank correlation of the loss made in a block with: the true t of that block +.18
(P2 FAILS its line of +.30, kill line not reached); the attention's scalar shift 2 beta (1 + a) of that block +.57
(A4 holds); the gained response's shift +.51; the matrix-grain y +.43. The scalar shift summed over blocks 2 to 26 is
+.41 for a loss of .109: the laws lose about a quarter of what the scalar reading makes available.

### 2.4 A1 to A3: the block grain is another object (duel/windows/truth_*.npz, key BL; code/p2.py; out/p2.txt)
x = median over blocks 5 to n - 3 of PI/R, PI = 2 <P, I> with P the gap carried by the ORIGINAL BLOCK and I the block's
actual error minus its clean error. x is NEGATIVE on every arm but two near zero: -.0046 (q_g3i0), -.0046 (q_g3i1),
-.0001 and +.0002 (q_g3s0, s1), -.0032 (s_g3i0), -.0105 (l_g3i0), -.034 (q_r3x1.5). A2 is killed, A1 is killed
(x(r5)/x(r6) = 1.4 for [3.3, 7.5]; x(r4) = -.0045 for [-.0125, -.0049]; SmolLM2's x(r5) is zero), the first clause of
A3 is killed; its second clause holds ((RI + CI)/R falls from .020, .024 to .0065, .0088).
Why the grains differ (IDENTITY). The block's error is e_A(x) + [M(x + A(x) + e_A(x)) - M(x + A(x))] + e_M(x + Ahat(x)): the
block's clean error C contains the ORIGINAL MLP's answer to the attention's clean error, and the block's I contains
the change of that answer between the two streams, [J_M(y') - J_M(y)] e_A, a property of the original MLP. At the group
grain that piece is inside G of the MLP. By thirds of depth the block-grain x of q_g3i0 is -.025, -.002, +.008 where
the group-grain attention term is positive on 24 groups of 27. Consequence for the record: M2's A (block grain,
+.014 on this arm, all of it fresh energy at that grain) and the group-grain split (+.035 fresh, +.028 cross) are
two bookkeepings of one run; "the interaction's net rate" has no meaning without its grain.

### 2.5 W1 to W4: the weights (original 0.6B against theory10/chen/w/g3i0; code/w1.py; out/w1.txt, out/w2.txt)
Blocks 1, 4, 8, 12, 16, 20, 24, 27, seven matrices each. Medians by type:
    matrix   delta_rtn   delta_gptq   omega   lambda_rtn   lambda_gptq   kurtosis   1 - g (rtn)   1 - g (gptq)
    q        .0486       .0811        1.67    +.0001       +.0037        3.17       .046          .072
    k        .0500       .0835        1.72    +.0001       +.0043        3.19       .047          .074
    v        .0488       .0780        1.59    +.0002       +.0038        3.24       .047          .069
    o        .0478       .0863        1.81    -.0001       +.0044        3.33       .046          .076
    gate     .0478       .0726        1.52    -.0001       +.0035        3.07       .046          .065
    up       .0483       .0718        1.49    +.0001       +.0034        3.13       .046          .065
    down     .0525       .0965        1.85    +.0000       +.0050        3.37       .050          .084
The rounding error's energy over step^2/12 is .98 to 1.00 (uniform). Edge levels: .0406 of the weights under rounding,
.0418 under GPTQ. W1, W2, W3 hold; W4 fails by the point (.0486 for a floor of .050).
The bias corollary on these numbers (post hoc): lambda_gate + lambda_up + lambda_down = .0113 (median of 8 blocks) for a
measured kappa' of .0109 on the same MLPs; by block the two do not rank alike (-.22): a level, not a profile.
lambda_v + lambda_o = .0083 for the even part of the attention's kappa' at a quarter of the gap, +.0089 (median of 8).

### 2.6 The transport's error against the weight error (duel/windows/pred_*.npz, truth_*.npz; out/k0delta.txt)
    arm, 3 bits            joint    K0       plain sum    v4
    0.6B independent       .750     -34.5 %  -20.9 %      -11.3 %     (seed 1: .731, -34.1, -21.4, -11.5)
    0.6B sequential        .545     -17.9    -3.8         -6.8        (seed 1: .563, -20.3, -7.8, -7.0)
    SmolLM2 independent    .697     -13.7    -40.7        +5.2
    SmolLM2 sequential     .499     +29.7    -18.9        +10.2       (seed 1: .487, +30.9, -16.4, +13.2)
    Llama independent      .752     -25.2    -39.2        +18.5
    Llama sequential       .431     +15.9    -17.7        -12.4
ln(joint/K0) falls by .20 to .23, .41 and .44 from independent to sequential. The plain sum's error moves by 13 to 22
points with the calibration at equal coder and bits: a single constant on the plain sum cannot serve both.

## 3. The predictions and their verdicts
    line                                   sealed            decided on                         verdict
    P1 L1, L3, L4, L5, L6                  22:07 13a6ad35    direction/d                        HOLD
    P1 L2                                  same              same                               holds by its line; reading half wrong
    P1 L7                                  same              same                               FAILS (-.0001 for [-.05, -.003])
    P2                                     same              swap diag                          FAILS (+.18 for +.30), not killed
    A1, A2, A3 first clause                22:10 9854629c    duel/truth, block grain            KILLED (wrong grain, 2.4)
    A3 second clause, A4                   same              same; swap diag                    HOLD (.32 and .37 of independent; +.57)
    B1, B3, B4                             22:12 b2433e36    direction/d/res                    HOLD
    B2                                     same              same                               holds as written (moved part); fails with the total
    W1, W2, W3                             22:17 9b7cc0ee    weights                            HOLD
    W4                                     same              same                               FAILS by .0014
    P4 (kappa of rounding, 2 and 3 bits)   22:07             needs a probe pass                 OPEN
    P5 (Tetra groups of the 4B)            22:07             needs the weights or a probe       OPEN (tetra4b/ holds c and r2, not kappa)
    P6 (sequential s below 1)              22:07             needs a pass                       WITHDRAWN by F3'; would fail on the 0.6B
    R1, R3                                 22:21 933ebc2a    gpu/                               HOLD (K0 +11.2; oracle +1.1 against -12.4)
    R2, R4, R5, R6                         same              need runs                          OPEN
    G3; G5 (a), (c)                        22:44 32870741    gpu/, 14 arms                      HOLD
    G1                                     same              same                               FAILS narrowly (7 of 8; 1.9 point for 2)
    G2                                     same              same                               FAILS
    G4, G5 (b)                             same              same                               hold in part, fail in part (part G.2)
    G6                                     same              the six blind arms                 KILLED by its kill line
    CONFIRM: kill lines 1 and 2            03:38 5928364c    gpu/, 9 arms (4 blind)             NOT KILLED (G.3)
    BEFORE (K0h): (a)                      06:27 3a161c15    gpu/, 5 arms of 18 (2 blind)       KILLED; (b) fails; (c) one pair, not killed; (d) not cheaper (G.4)
    P3 (GPTQ's field on real matrices)     22:07 13a6ad35    CPU, 8 windows of 512, 2 models    HOLDS in an equivalent form (synthetic draw against a real GPTQ: within 3 %)
Hashes are local (shasum, date), with no outside stamp. Each addendum lists what had been seen before it.

## 4. What does not hold
- A closed account of the 0.6B's leak FROM THE ARRAYS ON DISK: there the complete term the blind draw drops had the
  other net sign in a local count. The GPU's oracle then closed it (part G, item 4), for the 0.6B only.
- Any constant: c_2 (.8 in attention, .15 on MLPs) is two bit widths on two models of ONE family; the gain shift per
  unit delta is not constant across bit widths on the 0.6B; the path is M2's and "short by 2.5" on one model by his own
  account.
- "The coherent term is positive under independent GPTQ" as a statement about families: at the block grain it is
  negative on the three families, and the group grain exists for Qwen3 only. Llama's independent GPTQ is predicted too
  HIGH by v4 (+18.5 %): if its attention had the 0.6B's term, v4 would be low. Not read at the group grain.
- F1 as a description of ONE rounding draw: its hypothesis is an ensemble. Supported by lambda_rtn under .0006 and by
  two seeds; violated by GPTQ's clipping at the level .004.
- The reading "beta is the loss of the original's counteraction": refuted (rank of beta with -a over blocks -.34).
- The sign rule of F3' I first sealed (P6). The bound is cos^2(theta), not 1.
- The 4B: nothing here is measured on it. Section 1.7's three candidates are not separated and one of them has a
  counter-example on disk (the containers).
- Attention has no closed form here beyond the kernels of 1.2; the sign of its second-order lost response is argued
  (participation), not proved.
- Under 2 bits with unbiased grids the first order in the weight error is broken (delta .27): F1's kernel is then a
  leading term only. The 2-bit lines extrapolate c_2 linearly and widen the window; saturation is not modelled.

## 5. What I could not check
- Anything that needs a model: the kernels of 1.2 at the displaced stream (s and C of a rounding arm with no coded
  weight); gamma_G and rho_nu of the lab's GPTQ, hence R_S = omega gamma_G against the journal's 6.94; P3 on real weights;
  the group grain on SmolLM2, Llama and on sequential arms; kappa of any Tetra-coded group.
- The matrix-grain reading on TRAIN windows, where the leak was measured (res_*.npz is on 16 validation windows).
- Whether the product's gain centroids and trained row scales are least-squares-like (weights of the sealed files
  not opened), and whether its Hessians are taken on the coded prefix (read in smoke.rs's comment, not in calib.rs).
- The classical results quoted from memory: Widrow's quantization theorem; GPTQ as nearest-plane rounding (the
  identifier 2507.18553 is from memory); Gaussian smoothing by weight noise. No web search was made.
- M2's path (7 to 10 blocks), used as given.
- The jackknife is over windows; the groups of an arm share one trajectory, so counts of groups are not independent
  trials (direction/RESULTS.md's own limit).

## 6. The experiments, in order, with their cost
0. DONE (part G): part L's laws and the two oracles on 6 new and 8 known arms, three families.
0b. DONE (G.3): v4b and K0s as sealed candidates on four new blind arms and the five 4-bit arms. NEXT: a fourth
   family (needs a download), and v4b inside a decision test (does its ranking of candidates beat v4's and the
   plain sum's on a choice, the criterion of COMMON.md).
1. R3, oracle swap (settles C3): law v4 on q_g3i0, train windows, the fresh draw replaced by the true w in attention
   only, then in MLPs only, then in both (the identity check: ratio 1). Two to three law passes of a known arm,
   about 20 minutes of Mac GPU. Outcome moves line 6 and the synthesis's C3.
2. R4, the decision (four assembled 0.6B models, about 40 minutes): independent; q and k alone on the damaged stream;
   sequential; q and k rounded. It tests the one recipe-level consequence of F2 and F3: the cost of an independent
   calibration is paid in attention's reader matrices.
3. R2 (where the map's 9 points at 3 bits come from): v1 or F with the map removed in MLPs only, in attention only,
   on two stored arms. Law passes only. It rewrites the synthesis's D1 ("a zero-mean shear").
4. The kernels of 1.2 on a rounding arm (the synthesis's row 13): one pass of the original at the stored displaced
   stream; s and C by matrix against the direction arrays. It makes F1 a prediction at 3 bits.
5. P4, R6, R5 on the 0.6B (2 bits: unbiased rounding, and a Leech code with and without unshrinking): three coded
   models and one probe pass each, about one hour. It decides whether "2 bits" is a lost-response regime by its
   attention, and places the lattice.
6. gamma_G and omega from the Hessians of an encoder run (free at encode time; a logging change), then R_S = omega gamma_G
   by matrix against the measured energy ratio.
None needs a download.
