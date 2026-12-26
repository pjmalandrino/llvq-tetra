# Linear response of a compressed transformer (fourth theory agent, approach a, 2026-12-25)
Labels: measured / computed / fitted / derived. CPU, no gradient step, one coder seed, 1.0 b/w, two models: Q06 = Qwen3-0.6B, SM = SmolLM2-360M.
KL4 = four windows of 1,024 tokens (2 validation, 2 train); KL6 = the six windows of theory/ and theory2/. "Excess" = the runs' 20 validation windows.

## 0. Verdict
NO: E0 and Z0 are not obtained from the original model by linear response. Order 1 gives E0 to 0 to 2 % on Q06 and 15 to 17 % too high on SM; the first is an accident (two corrections of a factor 2 to 3 cancel, and past the
middle of the network the predicted error points elsewhere than the true one, cosine 0.3 to 0.5). Order 2 is worse than order 1. The depth profile, the 81 % of the first block and the family gap are not derived.
YES: the loss of one group, block 0 aside; the condition for additivity; the form of the repaired share; the fact that a block cannot repair its own cut; why the global stage forgets the block stage's steps.
The honest theory needs one forward pass of the compressed model for E0, and one closed-form sweep for Z0. A rule on the map, fitted, not derived, does better than the calculation: Z0 = 0.94 (S - A0), three blind points within 5 %.

## 1. Derivation
Notation. A network is a chain of residual half steps y -> F_i(y) = y + g_i(y), i = 1..2n (attention, MLP). Compression replaces F_i by F_i + e_i, e_i(y) = g^_i(y) - g_i(y).
y_i: original stream. d_i: compressed minus original stream before step i, d_1 = 0. J_i = F_i'(y_i), H_i = F_i''(y_i), J_{i->out} = product of the later J's.
A final-state change v costs 1/2 <v, v>_F, F = Fisher matrix of the next-token law pulled back through the final norm and the token table.

R1 (exact, no assumption).  d_{i+1} = [F_i(y_i + d_i) - F_i(y_i)] + e_i(y_i + d_i).
R2 (exact, secant form). d_out = sum_i Jbar_{i->out} e_i(y_i + d_i), Jbar the product of the secant maps int_0^1 F_k'(y_k + s d_k) ds. So the compressed error IS a sum of
   transported sources, exactly; but both the sources and the transport are read on the compressed stream.
R3 (order 1). Put a factor t before every e_i, d = t d1 + t^2 d2 + ... Then
     d1_out = sum_i J_{i->out} e_i(y_i),        K_joint = t^2 (1/2) sum_ij G_ij + O(t^3),   G_ij = <J_{i->out} e_i, J_{j->out} e_j>_F,     K_i = t^2 G_ii / 2 + O(t^3).
   Hence E0 = S at leading order if and only if sum_{i != j} G_ij = 0 (sources orthogonal ON THE SUM under the transported Fisher metric; pairwise is sufficient, not necessary).
   Corollary: super-additivity does not need the perturbed input. At leading order E0/S = 1 + (sum of cross terms)/(trace), and the perturbed input enters only at relative order t.
R4 (order 2, the correction asked for).  d2_{i+1} = J_i d2_i + 1/2 H_i[d1_i, d1_i] + e_i'(y_i) d1_i,   and the loss gets t^3 (<d1, d2>_F + the cubic term of the KL).
   Two corrections: CURVATURE of the original blocks (1/2 H d d) and RESPONSE of the compressed block to an inherited error (e' d = (J^ - J) d).
R5 (resummations; each keeps one effect to all orders).
     LL  d <- J d + e(y)                      order 1
     LH  d <- J^ d + e(y)                     response to all orders of the linear map, no curvature  (J^ = Jacobian of the compressed step at the original stream)
     FF  d <- F(y+d) - F(y) + e(y)            curvature to all orders, sources frozen
     FR  d <- F(y+d) - F(y) + e(y+d)          exact, identical to running the compressed model.
   Sign (reading, not a theorem): a cut removes output channels, so J^ - J mostly shrinks the response to an inherited error.
R6 (repair at order 1). Block with kept coded activations z^(m) of its mid state m; D* the least-squares `down` on the original stream, N the code noise of the coded one.
   On the perturbed stream the residual is, at order 1,  r = -(d_m + D* z^'(m) d_m) + (own cut),   and E[(own cut) z^'] = 0 (normal equations).
   With C = E z^ z^', B = E r z^' (tokens weighted by 1/|y|^2):   dD = B C^-1,   L2 share taken back  a = tr(B C^-1 B') / tr E r r'.
   Every object is a second moment of the ORIGINAL stream and of the transported error; B is linear in the error. So with a fixed ridge and dose:
R7 (superposition of repairs). dD = sum_i dD_i over the sources i, the repaired error is d_out = sum_i T_i e_i with T_i the transport in which every MLP step of a later block l is followed by (1 - P_l),
   P_l the regression on z^_l; the final loss is 1/2 sum_ij <T_i e_i, T_j e_j>_F and the repaired share of a source is
        phi_i = 1 - <T_i e_i, T_i e_i>_F / <J_{i->out} e_i, J_{i->out} e_i>_F,       a ratio of two quadratic forms.
   phi of an MLP cut is 0 in its own block, exactly. Order 1 only: beyond, z^ moves too (z^(m + d)) and the sources interact.
R8 (which errors are readable). a_l(i) is the population R^2 of r_i on z^_l(m). An error that is a function of what the present stream shows is readable; a function of the other tokens, given the present one,
   is not. Attention output error at token t: sum_s A_ts dV x_s + (pattern error): a function of the PAST; only its conditional mean given the present stream can be read. In block 0 the stream is the token
   itself and the self-term and the token-conditional mean are what the first MLP sees. MLP cut: orthogonal to z^_l by construction; only what later blocks' neurons see that z^_l did not is left.
   This gives the order of the shares, not their size: the size is the R^2, computed below, not derived from a law of the weights.
R9 (why short local steps can hurt and the global stage erases it; derived under a frozen quadratic loss). Trained coordinates theta (scales), final error E, Phi the span of its derivatives in theta, P the
   F-projection on Phi. The global stage goes to 1/2 |(1-P)E|^2. A block stage that moves only theta changes E by Phi delta, and (1-P)(E + Phi delta) = (1-P)E: the end point does not depend on the start.
   The local stage minimises |d_l|^2/|y_l|^2, not the F-form transported to the output. A step -eta grad(local) changes the final loss by -eta <grad local, grad final> + O(eta^2): no sign is guaranteed,
   and it is the worse the more of the loss sits in directions with little L2 energy, or the more the fit follows noise of the calibration windows. So local steps are not a stable intermediate; the end is.
   The claim is on span and convergence: the closed form of `down` moves outside the scales' span, so two starts with different closed forms need not meet.

## 2. Orders of the series against the compressed model (lr.py; computed, KL4)
| E0, KL in nats | Q06 | SM |
|---|---|---|
| exact (FR, the compressed model) | 2.053 | 2.162 |
| order 1 (LL), loss read through the exact softmax | 2.050 (-0.1 %) | 2.522 (+17 %) |
| order 1, pure quadratic form 1/2 sum G | 1.642 | 2.478 |
| response only (LH) | 1.021 | 1.201 |
| curvature only (FF) | 5.455 | 7.201 |
| order 2 (O2), one window (order 1: 2.08, exact: 2.20) | 11.0 | not run |
| sum of true single losses S | 1.620 | 1.834 |
| sum of order-1 single losses, trace/2 | 1.302 | 1.620 |
| ratio joint/sum: order 1; true (compose files, same windows) | 1.245; 1.29 | 1.909; 1.20 |
KL6 (rep.py): order 1 gives 1.994 for 2.026 measured on Q06 (-1.6 %), 2.360 for 2.057 on SM (+15 %).
Check of the code: block formula against the library 1e-6, JVP against double-precision finite differences 2e-6, stream FR reproduces the measured E0, and the amplitude scan of theory/tscan.py read at t = 1/8 gives
1.62 t^2 where 1/2 sum G is 1.70 on the same three windows; singles at t = 1/4, 1.256 t^2 for 1.32. So the small-error limit is right.
Reading:
- The order-1 level is NOT a derivation of E0. On Q06 it hits because two effects of a factor 2 to 3 cancel (curvature alone multiplies the loss by 2.7 and 2.9, response alone divides it by 2.0 and 2.1).
  On SM they cancel less well. Going one order up makes it five times too large: the series is not usable at this error size, and no order reaches 10 % on both models. Exact resummation = running the compressed model.
- The direction of the error is lost. Cosine between order-1 and exact residual error at the MLP input, blocks 0, 1, 3, 6, 10, 14, 20 of Q06: .96 .79 .64 .51 .35 .34 .32 (read_q.log). SM, blocks 0, 1, 3, 6, 10, 14, 20, 30: 1.00 .92 .81 .68 .54 .49 .40 .43.
- The Gram matrix answers "where does the 1.3 come from" at order 1 on Q06: cross terms add 24 %, from the first quarter with itself and attention with attention; the mean cosine between groups is 0.007. On SM order 1
  says 1.91 and the truth is 1.20, so 1.3 on both models is not explained. theory/'s ratio of 3.4 came from full-size single errors: their second-order parts are aligned. At order 1 it is 1.2 to 1.9.
- Single groups: order 1 is right to 1 to 11 % for the rest of the attention and of the MLP on both models (true over order 1: 1.07, 1.09; 0.99, 1.11), and wrong by 3.0 for block 0's attention on Q06, 1.9 for block 0's MLP on SM.
  Rank correlation over the groups 0.97, 0.95. THIS is what linear response does derive: law 3's KL_l = 1/2 |J e_l|_F^2, block 0 excepted.
Depth, growth of the loss over the map's sum by quarter (measured: traj_*.npy over compose files; order 1: cumulative Gram over its own trace):
| | Q06 | SM |
|---|---|---|
| measured | 1.47 2.20 0.98 0.78 | 1.44 2.24 1.14 0.56 |
| order 1 | 1.02 1.28 1.88 1.22 | 2.15 2.55 1.58 1.55 |
Order 1 gives an early amplification on SM, not on Q06, and gives saturation on neither. Every order-1 ratio is above 1 here: a last quarter below 1 needs the response term or curvature. REFUTED as an account of the profile.

## 3. Repair at order 1 (rep.py; computed, 28 fit windows of 1,024, ridge on 3 held-out, dose by the original tail, KL6)
| | Q06 order 1 | Q06 measured | SM order 1 | SM measured |
|---|---|---|---|---|
| E0 | 1.994 | 2.026 | 2.360 | 2.057 |
| repaired | 1.423 | 1.457 | 1.538 | 1.786 |
| ratio (KL6) | 0.714 | 0.719 | 0.652 | 0.869 |
| ratio of the quadratic forms | 0.783 | | 0.818 | |
| taken back, everything but block 0's attention | 19.4 % | 20 % (excess, theory2) | 19.1 % | 15 to 17 % |
| taken back, block 0's attention | 31 % | 81 % | (loss 0.002, no meaning) | |
(On the 20 validation windows the measured ratios are 0.624 and 0.849; the protocol moves the Q06 number by 0.1.)
- The one-block share at block 0 is right: 0.307 computed, 0.35 measured by theory2/pair.py. The final 81 % is not: at order 1 the first block's error, once past block 0, is read at 9 %, 2 %, 1 % and then nothing. The missing part is
  nonlinear: that source costs three times its quadratic value (exponent 2.7 to 2.9 in the amplitude, theory/tscan.log), so a repair of a third of its energy, made at once, removes far more than a third of its loss
  (at exponent 2.7: 1 - 0.69^1.35 = 39 % alone) and prevents the later amplification (1.75, theory2). The product of the two is measured, not derived.
- The 19 % for the rest agrees on both models with the measured 15 to 20 %, BUT for the wrong reason: R^2 of the residual on the kept activations of the original stream (read.py, held-out):
  | Q06 block | 0 | 1 | 3 | 6 | 10 | 14 | 20 |
  |---|---|---|---|---|---|---|---|
  | order 1 | .32 | .18 | .08 | .04 | .03 | .02 | .05 |
  | exact error | .39 | .30 | .25 | .26 | .39 | .38 | .48 |
  On SM at 0, 1, 3, 6, 10, 14, 20, 30: order 1 .52 .09 .09 .09 .06 .06 .06 .04; exact .52 .12 .19 .22 .26 .34 .40 .31. Same picture. (Read on the compressed stream's own activations, which is all a real
  repair has, the exact error gives .13 to .28 on Q06 and .08 to .29 on SM past block 0.)
  Past the first blocks the transported order-1 error is almost unreadable, as R8 says it should be: it is a function of the past, orthogonal to what the present neurons show. The readable part of the true
  error (theory2's 30 %, and the 70 % that is not) is made by the network itself out of a random error: response and curvature turn it into a systematic displacement that depends on the present stream (a reading).
  So "about 70 % is not linear in the stream" is explained in kind (R8), not in size.
- SM against Q06: order 1 does not separate the families in the right direction in KL (0.652 below 0.714). Law 5's family gap remains measured.

## 4. Predictions (PREDICT.md, sha256 28bf73f5f623ee48c6c6d193b7f5937d8f2fca33df59a102ec516b82e86dd835; hashed at 22:19, the file says 22:21 by mistake; logs opened after)
They come from a RULE ON THE MAP, Z0 = 0.94 (S - A0), constant fitted on SM at 1.0 b/w alone, not from the order-1 calculation.
| run | rule | best guess | measured | rule off by | best guess off by |
|---|---|---|---|---|---|
| Q06 0.75 | 1.438 | 1.45 | 1.497 | -4.0 % | -3.2 % |
| SM 0.75 | 1.904 | 1.80 | 1.873 | +1.7 % | -3.9 % |
| SM 1.5 | 0.830 | 0.84 | 0.867 | -4.2 % | -3.1 % |
| Qwen3-1.7B 1.0 | 0.964 | 0.96 | not finished when this was written | | |
| Llama-3.2-1B 1.0 (not blind) | 1.417 | | 1.391 | +1.9 % | |
All inside the frozen bands. Weak point of the first three: the trained block stages at those rates were known to me and sit within 1 to 7 % of Z0. The 1.7B is the only clean test: 0.88 to 1.05, rivals 0.86 and 1.10.
Points used to choose the form: Q06 1.0 +1.6 %, 0.5 -1.9 %, 1.5 +2.5 %; SM 0.5 +17 % (one group of 0.89 nat). So the rule holds to 5 % on eight points of nine (one of them the fitted one), three families, and breaks when one group nears collapse.
What the 0.94 is: E0/S (1.28) times (1 - share taken back from the rest), i.e. 27 % taken back by the recipe's closed forms, against 15 to 20 % for `down` alone. Two measured numbers. S itself is a map: measured, one group at a time.

## 5. Point 121 (Llama: block-stage steps hurt, +14 %, and the global stage erases it: 1.060 against 1.057)
R9 gives the erasing part: with the same closed forms, the block stage only moves along the scales' span, which the global stage projects out. It also says law 6 must be stated on Z0 and the global stage.
Consequence that can fail: any perturbation of the scales before the global stage, even a harmful one of 10 to 20 %, must end within about 1 % after it; two starts with different closed forms or kept sets need not.
Why it hurts on Llama and not on the others: R9 only says no sign is guaranteed. That a fall of the L2 error is not a fall of the loss is measured (theory2: an MLP repair takes 14 % of the L2 and 2 % of the KL). Which of the two causes,
over-fitting of the calibration windows or a wrong metric, acts on Llama is not decided: comparing held-out block loss before and after the 56 steps would say (falls = metric, rises = over-fitting).

## 6. Where linear response fails, and the next correction
1. Size. At 1.0 b/w the inherited error is 20 to 40 % of the stream's energy. Order 1 is good to about 5 % at an eighth to a quarter of that amplitude; the level drifts by 1.4 at full size on Q06 while the direction is lost.
2. First block: its attention output is the stream; the pattern and the norm respond nonlinearly from the start. One separate forward pass (the true single loss) repairs that term, not its interaction.
3. Off-domain cliff (theory3): a coherent error met by curvature; invisible at order 1, whose loss is exactly quadratic in the error up to the softmax.
4. Next correction. Not order 2 (it diverges). The two large effects must be kept TOGETHER, that is the secant form R2, whose data are read on the compressed stream: one forward pass of the compressed model. A possible halfway object, not
   tested, is a closure on second moments: propagate the covariance of the error with averaged secant Jacobians. It would need a law for how a random error becomes systematic, which is the missing piece.
5. Cost. Order 1 for E0: about 3 to 4 forward passes, plus the coded splices at the original stream. The exact E0: one forward pass with the same splices. Order-1 repair took 620 to 850 s, the real SEQ* 370 to 520 s. So there is no saving:
   the calculation is worth what it explains, not what it computes.

## 7. What is derived, what stays measured
Derived: R1 to R4 (the identity, the condition for additivity, the two order-2 terms), R6 (no repair of one's own cut; the share as a ratio of quadratic forms), R7 at order 1, R9 under a frozen quadratic loss.
Computed from the original model and the splices: the summed single losses except block 0 (1 to 11 %), the one-block readable share at block 0 (0.31 for 0.35).
Still measured: E0/S = 1.3, the depth profile, the 81 %, the family gap in SEQ*/E0, the constant 0.94, S.
Correction to the brief: the perturbed input is not where 1.3 must come from. At leading order super-additivity is the sum of the cross terms; the perturbed input enters one order later, and with the opposite sign (it lowers the loss: LH below LL on 8 windows of 8).
Prior art: 2606.15161 (early growth then absorption at pruning scale, all growing at small scale: consistent with order 1 having no saturation), 2607.14630 (exact error recursion), CoreQ 2602.05902 (P1 of theory2), 2308.10438 (additivity to second order).
No paper found that tests the linear series against the compressed model order by order (one search, not exhaustive).
Limits: 4 and 6 windows of 1,024 tokens, one coder seed, one rate; order 2 on one window of one model; the read shares use 20 fit windows. A first cut of the 1.7B splices on CPU (about 45 min) was not run.
Files: lrlib.py, lr.py, an.py, rep.py, read.py, logs lr_*.log, rep_*.log, read_*.log, npz of the same names.
