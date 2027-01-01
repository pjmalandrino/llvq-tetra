## 1. Notation, and one identity for every group

A group k, its clean input h, the inherited gap d, tokens t with weights w_t = 1/|h_t|^2, position 0 out (the law's
convention; every statement holds for any weights). g = F(h), G = F(h + d) - F(h), e = Fhat(h) - F(h),
I = [Fhat(h + d) - Fhat(h)] - G, Ghat = G + I. <u, v> = sum_t w_t u_t . v_t, <<u, v>> = sum_t w_t u_t v_t'.
kappa = -<I, G>/|G|^2, D = |I|^2/|G|^2, Y = |Ghat|^2/|G|^2, chi = kappa/D, P = -<<I, G>> <<G, G>>^-1, n = I + P G.
Gated MLP: F(x) = W a(x), a(x) = act(z) * u, z = W_g n(x), u = W_u n(x), n the RMS norm with its gain. W = down_proj
is D x N (1,024 x 3,072 on the 0.6B). Da = a(h + d) - a(h).
Grams of the ORIGINAL model: C = <<a(h), a(h)>>, K = <<a(h), Da>>, Sigma = <<Da, Da>>, C1 = <<a(h + d), a(h + d)>> =
C + K + K' + Sigma (all N x N); S_g = W C W', S = W Sigma W' (D x D).

**1.1 IDENTITY (overlap form; elementary; OURS as a reading).** Let G_theta be the response of the group with
parameters theta on the pair of streams (h, h + d), B(theta, theta') = <G_theta, G_theta'>, R(theta) = B(theta, theta).
For the coded parameters thetahat:
    kappa = 1 - B(thetahat, theta)/R(theta),   Y = R(thetahat)/R(theta),   D = Y - 1 + 2 kappa.
The lost response is one minus the normalised overlap of two response fields on the SAME pair of streams. Nothing
of a coded error field at the clean stream enters it.

**1.2 THEOREM (first order in the weight error, exact in the gap; OURS as a statement, the object is a gradient).**
    kappa = -(1/2) D_Delta ln R(theta) + O(|Delta|^2) = -<Delta, B_theta>_F / R,     B_theta = grad_theta (R/2).
Proof. d/dtheta' B(theta, theta') at theta' = theta, applied to Delta, is <G, DG[Delta]> = (1/2) DR[Delta]. QED.
The lost response of ANY small change of ANY matrix of the group (attention included) is the Frobenius product of
the change with one matrix of the size of the weights, the gradient of half the response energy. Corollaries.
- (Euler) If F is homogeneous of degree p in a block of parameters, <theta_m, B_m> = p R: a shrink -lambda theta_m
  loses p lambda, exactly 1 - (1 - lambda)^p for that block alone. p = 1 for down, up, any column of down, any row of
  up (MLP), o and v (attention). For the gate p does not exist; theta_g = <W_g, B_g>/R is its elasticity.
- (Neuron shares) rho_i = <G_(i), G>/|G|^2, G_(i) = W[:, i] Da_i, sum_i rho_i = 1, rho = diag(Sigma W'W)/tr S. Deleting
  a set M of neurons loses EXACTLY sum_(i in M) rho_i; scaling neuron i by 1 - lambda_i loses exactly sum_i lambda_i rho_i.
- (Linear slots, exact at all orders) F is linear in W (down), in W_u (up), in W_o and W_v given the attention
  pattern. For a change of ONE such matrix, I is the response of the network in which that matrix is replaced by
  the change: I = G[W_m <- Delta_m]; kappa = -<Delta_m, B_m>/R with no remainder. Two linear slots changed together
  add the bilinear term G[W_m <- Delta_m, W_m' <- Delta_m'].
*Computed* (0.6B, `out/pass1*.jsonl`): <W_u, B_u>/R = 1.0000 on every MLP and gap; a sign code on up alone has
kappa = -<Delta_u, B_u>/R to four digits (.3495 for .3495, median of 14 MLPs).

## 2. The writer class: exact, and one statistic of the original

**2.1 THEOREM W (writer class). OURS as a statement; it contains M1's theorem A (deletion) and M3's 2.4.**
Hypothesis: the coded group is Fhat(x) = (W + L) a(x), a the ORIGINAL hidden field, L any D x N matrix (a mask of
neurons L = -W Pi; an entry mask L = -W * (1 - M); an additive code L = What - W; a rank cut L = -P_perp W or -W Q_perp).
Nothing else: any weights, any activation, any gap of any size, any size of L. Then, exactly,
    e = L a(h),   I = L Da,   G = W Da,
    kappa = -tr(L Sigma W')/tr S,   D = tr(L Sigma L')/tr S,   Y = tr((W + L) Sigma (W + L)')/tr S,
    P = -L Sigma W' S^+,   <<n, n>> = L (Sigma - Sigma W' S^+ W Sigma) L',
    raw energy and memory of the error:  |E(h + d)|^2/|e|^2 = tr(L C1 L')/tr(L C L'),   <e, E(h + d)>/|e|^2 = tr(L (C + K) L')/tr(L C L'),
    clean map of law V1:  Q = -<<e, g>> <<g, g>>^-1 = -L C W' S_g^+,   residual covariance  (L + Q W) C (L + Q W)'.
Proof: linearity in a. QED.
So for this class the coder IS the matrix L and the model IS the two-point Gram of its own activations,
Gamma = <<(a(h), a(h + d)), (a(h), a(h + d))>> (2N x 2N). Every number of laws v1, F and v4 is a trace of products of L,
W and Gamma. No coded group is evaluated anywhere, clean or displaced.

**2.2 THEOREM (clean-map splitting; OURS).** With Q as above put M = L + Q W. Then M C W' = 0 (on the range of S_g) and
    I = -Q G + M Da      for every gap, exactly;      kappa = tr(Q S)/tr S - tr(M Sigma W')/tr S.
Proof: L = -Q W + M. QED.
Reading. Any error of the writer splits into a part that acts on the OUTPUT (-Q W: a fixed D x D map after the
original group, the same at every stream) and a part M whose clean output is uncorrelated with the clean answer.
The first transfers to any gap without change: this is why a map read on the clean stream (law V1) can carry a
lost response. The second term is the metric mismatch: it vanishes when Sigma is proportional to C on the row
space of M, and it is what a clean reading cannot see.
*Computed* (27 MLPs, real gap of the 1.0 b/w container, s = 1): tr(Q S)/tr S against kappa: .340 for .351 (sign),
.396 for .410 (plain rank), .421 for .433 (pruning), .473 for .525 (neuron deletion by clean energy), .688 for .710
(activation-aware rank), .233 for .249 (the container's own mask). The mismatch term is .01 to .05.
The SCALAR clean loss -<e, g>/|g|^2 = tr(Q S_g)/tr S_g is another number: .36 for the sign code and .42 to .43 for the four
projections at the matched level (their lost responses: .35 to .70), .21 for the container's mask whose lost
response is .25 to .29, .17 for the shipped container whose lost response is .28 to .32. The clean answer sits in the directions where Q
is small and the response is spread over the others: the map transfers, its clean trace does not.

**2.3 Sub-classes (all THEOREM W; what is special in each).**
- Output side, L = -P_perp W, P_perp any projector of the stream (plain SVD cut by left singular vectors; cut in the
  eigenbasis of S_g): Fhat = (1 - P_perp) F. Then I = -P_perp G token by token: P = Q = P_perp, n = 0, chi = 1,
  kappa = D = 1 - Y = tr(P_perp S)/tr S. The one case where P is a projector and nothing is left. The only unknown is
  how the response energy is spread over the removed directions.
- Hidden side, L = -W Pi (neurons): M1's theorem A. kappa = sum of the removed shares rho_i; D = tr(W Pi Sigma Pi W')/tr S;
  chi = 1 + <G_k, G_r>/|G_r|^2. With rho_rk the correlation of the kept and removed parts and s the removed share of
  energy: kappa = (s + rho_rk sqrt(s (1 - s)))/(1 + 2 rho_rk sqrt(s (1 - s))).
- Entry mask (magnitude pruning): the same with W_p (pruned entries) and W_k: chi = 1 + <G_p, G_k>/|G_p|^2.
- Least-squares refit of the writer on the clean stream (M1's A'): L = -W R, R = Pi - Pi B (1 - Pi),
  B = C_rk C_kk^-1. kappa = kappa_mask - tr(W Pi B (1 - Pi) Sigma W')/tr S: the refit gives back on the response what its
  clean regression B predicts of the removed neurons' CHANGE; it is tuned in the metric C and judged in Sigma.
- Additive: section 3.2.

## 3. The four classes of the brief

### 3.1 Deletion of hidden neurons
- Formula: kappa = sum over removed neurons of rho_i (IDENTITY 1.2); P = (S_r + S_rk) S^-1; leftover S_r - P S P'.
  Under M1's hypothesis H (S_rk = 0): P = S_r S^-1, leftover S_r S^-1 S_k.
- What the correlation of kept and removed parts adds: chi - 1 = <G_k, G_r>/|G_r|^2; *computed* chi = 1.00 to 1.02 for
  the neurons chosen by clean energy and 1.02 for the container's mask: under .02 on kappa.
- Which Grams of the CLEAN activations suffice: none exactly. C gives the clean map Q and, through 2.2, the part
  tr(Q S)/tr S; it still needs S, the D x D Gram of the original's response to SOME gap. *Computed*: the clean scalar
  alone gives .21 for a truth of .27 (27 MLPs of 27 below the truth: the mask was chosen in that metric).
- What the coding of the kept neurons adds: (1 - kappa_mask) lambda_kept, lambda_kept = -[<dW_u, B_u> + <dW_g, B_g>] over
  the kept rows, divided by <f, f_k> (class 4, first order). What a refitted or shipped writer adds: the writer
  formula on the kept block, delta_down = -tr((What - W)(1 - Pi) Sigma W')/tr S.
- Evaluated at the clean stream only? No: Sigma is a statistic of the gap. A reference gap is enough to .02
  (section 4). Cost: one Jacobian-vector product a token in the original (about two forward passes), once.

### 3.2 Additive error of the writer
All exact by THEOREM W; what differs is the law of L.
- UNBIASED (E L = 0 over the coder, entries independent of variance sigma_ci^2). E kappa = 0;
  var kappa = sum_ci sigma_ci^2 (W Sigma)_ci^2 / (tr S)^2 (for one sigma: sigma^2 |W Sigma|_F^2/(tr S)^2, of the order of the
  relative weight error over N D: 1e-3 or less); E D = sigma^2 D_dim tr Sigma/tr S; E P = 0; the leftover is isotropic
  in the stream, E <<n, n>> = sigma^2 (tr Sigma - tr(S^-1 W Sigma^2 W')) 1. Raw energy of the error on the displaced
  stream: tr C1/tr C = |a(h + d)|^2/|a(h)|^2, a number of the ORIGINAL (M1's B (v) for down).
  *Computed*: |kappa| at most .011 on 26 MLPs and five metrics at a clean error of .43 (medians .000 to .001);
  D = .43; Y = 1.42.
- GRID WITH CLIPPING. L = -(|w| - c)_+ sign(w) on the clipped entries plus an unbiased part. Frobenius bias
  lambda = sum (|w| - c)_+ |w| / sum w^2. PROPOSITION (elementary): for a Gaussian row clipped at c sigma, lambda =
  2 Q(c) = the clipped FRACTION (toy: .0191 for .0190 at 2.344 sigma). *Computed* on the 0.6B's down rows (kurtosis
  3.9 in the median, 3.5 to 5.5): an 8-level grid of step .586 sigma (the least-squares step of a Gaussian) has kappa_F = .058 and kappa in the
  response metric .051 for D = .050 (chi 1.02); the same grid at min-max range has kappa = -.004 (14 MLPs).
- LEAST-SQUARES SCALED CODE (sign code, any code with one fitted scale a row; Tetra with row scales is of this
  kind). <L_c, What_c> = 0 row by row gives L_c = -lambda_c W_c + L_c^perp, lambda_c = |L_c|^2/|W_c|^2 (M1's (iv)). In the
  response metric kappa = sum_c lambda_c S_cc/tr S - tr(L^perp Sigma W')/tr S: the response-energy-weighted mean of the
  rows' relative errors, minus a mismatch term that is zero when Sigma is isotropic in the hidden space.
  *Computed*: sign code on down, kappa_F = .388, kappa_response = .34 to .35, chi = .82: the fitted scale is a
  least-squares one in Frobenius and not quite in the response metric (it loses .04 less than its Frobenius bias).
- GPTQ. KNOWN (the algorithm's own algebra): with H^-1 = U'U, U upper, and r_i the residual at the time column i is
  rounded, L = -r diag(1/U_ii) U. Hence, for white residuals of variance s^2/12 (APPROXIMATION),
      E tr(L X L') = sum_rows sum_i (s_i^2/12) (U X U')_ii / U_ii^2      for ANY metric X,
  = sum_i s_i^2/(12 U_ii^2) for X = H. Its use to carry the error to the increment Gram is OURS (toy with the lab's own
  gptq: 17.3 for 17.5 in H, 205 for 209 in another Gram, 937 for 951 in Frobenius, at 3 bits; `out/toy_gptq.txt`).
  kappa: 0 in the mean; a small positive Frobenius bias appears when the fed-back weights leave the fixed grid and
  are clamped (*computed* +.005 on the 0.6B's 3-bit GPTQ down, median of 14 MLPs, for .000 under plain rounding; in the
  response metric +.003).
- Evaluated at the clean stream only? Q, the clean error and its covariance: yes (C). kappa, D, P: Sigma.

### 3.3 Rank truncation
- Of the writer, by an output-side projector: section 2.3. P is the projector, the leftover is zero, at every gap
  and every size: the one fully closed case. Statistic: S (D x D) to weigh the projector, C to set the level.
- The basis decides the regime (*computed*, 26 MLPs, equal clean error .43): plain SVD keeps 314 directions of
  1,024 and loses .41 to .42 of the response; the cut in the eigenbasis of the clean output keeps 75 and loses .70
  (real gap) to .82 (isotropic gap). Fitting the projector on the clean Gram minimises the clean error at a given
  count, so at a given clean error it removes the most directions (THEOREM, trivial) and the response, which is
  spread, pays for them.
- Of the readers (an input-side projector P_in on gate and up together): Fhat(x) = f(P_in n(x)); first order in the
  gap, kappa = <J_f (1 - P_in) Dn, J_f Dn>/|J_f Dn|^2: the share of the response driven by the removed input directions.
  It is not a trace of pooled Grams (J_f changes with the token); it is one more evaluation of the ORIGINAL group
  with a projected tangent. Not computed here.
- Of a product (OV of attention): the output-side cut of o is the projector case; the cut of v is a linear slot
  (1.2): I = the original attention's response with v replaced by the removed part, pattern unchanged. QK cuts move
  the pattern: first order only (1.2). Not computed here.

### 3.4 Readers of a gated MLP (gate and up)
- UP is a linear slot: kappa_u = -<dW_u, B_u>/R exactly, B_u[i, :] = sum_t w_t q_it D[act(z_i) n]_t, q_t = W' G_t.
  For a row-scaled code, kappa_u = sum_i lambda_i rho_i - <dW^perp, B_u>/R.
- GATE: kappa_g = -<dW_g, B_g>/R + second order, B_g[i, :] = sum_t w_t q_it D[act'(z_i) u_i n]_t.
  PROPOSITION (blur of the gate; OURS; the Bussgang idea applied to the gate). If the gate error at a token,
  dz_i = dW_g[i, :] n(x), is over the coder a centred Gaussian of variance s_i^2(x), independent of the rest, the MEAN
  coded MLP is the original with act replaced by its Gaussian blur act * phi_s at each neuron. So an unbiased gate
  error loses, in the mean, the response of the blurred network: at second order kappa_g = sum_i v_i k_i, v_i the row
  energy of the gate error over D_dim, k_i = -sum_t w_t q_it (1/2) D[act''(z_i) u_i |n|^2]_t / R.
- Everything together, all orders, as a mean field (APPROXIMATION): every kept neuron has its up scaled by
  1 - lambda_u,i, its gate scaled by 1 - lambda_g,i and blurred by the rest of its gate error; the writer applied after.
- Statistics: B_u, B_g (two N x D matrices, gradients of the response energy), the curvature shares k (N numbers).
  *Computed*: the gate's elasticity theta_g = <W_g, B_g>/R is 1.02 in the median of 14 MLPs, from .21 to 1.09 over
  MLPs and from .21 to .46 across gaps at block 1: the gate's statistics move with the gap more than Sigma does.
- Evaluated at the clean stream only? No. Cost: the same pass as Sigma.

## 4. Which Gram: the reference gap, and the transfer ratio

### 4.1 The reference gap (OBSERVATION, one model, 27 MLPs, 8 windows)
kappa, D and P need Sigma, the Gram of the ORIGINAL activations' change along the gap. Candidates that need no coded
model: F (Sigma = identity: the weights alone), C (the clean Gram: the calibration Hessian of down), iso (the Gram
of the Jacobian-vector product of a along a tangent uniform in the complement of h: one product a token).
Against the real gap of the 1.0 b/w container (first order, then s = 1), medians over MLPs 1 to 26:
| candidate at clean error .43 | F | C | iso | real, first order | real, s = 1 |
|---|---|---|---|---|---|
| noise | .000 | .000 | .001 | .000 | .000 |
| sign code, row scales | .388 | .359 | .339 | .355 | .349 |
| plain SVD cut | .377 | .428 | .418 | .390 | .408 |
| entry pruning | .386 | .424 | .439 | .426 | .431 |
| neuron deletion by clean energy | .831 | .421 | .561 | .556 | .524 |
| activation-aware rank cut | .876 | .428 | .822 | .727 | .702 |
| the container's own mask (not matched) | .545 | .211 | .272 | .289 | .249 |
Readings. (i) For the four coders that never look at the activations, the three response metrics agree within
.01 to .03 and the Frobenius number is within .05: kappa is a property of (weights, perturbation), hardly of the
gap. (ii) For the two that are fitted or selected on the clean Gram, the clean metric returns the clean error
itself (.42) and the Frobenius metric the count; only a response Gram separates them, and iso overshoots the real
gap by .04 (deletion) and .12 (activation-aware rank). (iii) First order against s = 1: the finite gap moves kappa by
-.03 to +.02 on the six candidates and lowers the container's mask by .04, to .83 of its first-order value (M1's
odd slope).
Why a reference can work (THEOREM, trivial, under an assumption that is false in detail): at first order
Sigma = sum_t A_t Sigma_d,t A_t', A_t the Jacobian of a at token t. If the family (A_t) is invariant under rotations of
the stream on the right, Sigma depends on the gap through tr Sigma_d,t only. The gate pattern changes at every token,
which is what makes the pooled Sigma insensitive to the gap's direction; it is not a property one can bound.

### 4.2 PROPOSITION T (transfer ratio; OURS as a statement)
For a writer error L define the clean error D_C = tr(L C L')/tr(W C W') and the response distortion
D_Sigma = tr(L Sigma L')/tr(W Sigma W'). Their ratio
    tau(L) = D_Sigma/D_C = [tr(L Sigma L')/tr(L C L')] / [tr(W Sigma W')/tr(W C W')]
compares how the increment Gram and the clean Gram weigh the row space of the ERROR against how they weigh the row
space of the WEIGHTS. Then kappa = chi tau eps2: lost response = (type) x (transfer) x (clean single-group error).
(a) L independent of both Grams (white): tau_0 = [tr Sigma/tr C]/[tr(W Sigma W')/tr(W C W')].
(b) L = -P_perp W with P_perp the bottom eigenvectors of S_g: tau = [tr(P_perp S)/tr S]/[tr(P_perp S_g)/tr S_g]; the denominator
    is the minimum over projectors of that rank, the numerator is not.
(c) GPTQ on H, white residuals: tau = [sum_i s_i^2 (U Sigma U')_ii/U_ii^2 / tr S] / [sum_i s_i^2 (U C U')_ii/U_ii^2 / tr S_g].
(d) On the displaced stream itself the error's energy is tr(L C1 L'), C1 = C + K + K' + Sigma: r2_raw = 1 +
    [2 tr(L K L') + tr(L Sigma L')]/tr(L C L').
Proof: THEOREM W and the algebra of 3.2. QED.

### 4.3 Proposition T against the published remedy (`priorart/B-compensation.md`), line by line
| line | status |
|---|---|
| A layer coded against clean inputs errs more on the inputs the coded prefix really produces; so calibrate on those inputs (target and Hessian from Xq) | KNOWN: GPTAQ 2504.02692, QEP 2504.09629, Qronos 2505.11695, CoreQ 2602.05902; with the skip path, LoaQ 2509.06297 |
| The correction has to be damped (.25 to .5), by grid or by a closed form read on the coded prefix | KNOWN: same papers; CoreQ's reachable share |
| GPTQ's weight error is -r diag(1/U_ii) U | KNOWN: the algorithm's own algebra |
| The energy of that error in ANOTHER Gram, sum_i s_i^2 (U X U')_ii / (12 U_ii^2) | OURS as a use (toy within 2 %); no search made by me |
| tau as a ratio of two Grams of the ORIGINAL model, by coder class, before any prefix is coded | OURS; file B: "a strength or a repairable share predicted BEFORE the prefix is quantized ... not found" (5 queries) |
| The measured values: 1.0 (white), 1.3 (selection on clean energy), 1.9 (rank cut fitted on the clean Gram), 1.8 to 2.4 (the shipped down of a container, the lab's 3-bit GPTQ down) | OURS, one model |
| What it says of their gain: the runtime Hessian is C1 = C + K + K' + Sigma; the gain of changing the Hessian alone on the layer's displaced error is E_C(C1)/E_C1(C1), with E_H(X) = sum_i s_i^2 (U_H X U_H')_ii/U_H,ii^2. It is 1 at a zero gap and grows with tr Sigma/tr C | OURS as a formula; the number is in 6.4, held out on a sub-MLP only |

## 5. Beyond kappa: what the energy of the next gap needs (answer to journal 255)

**5.1 IDENTITY (energy step of one group; elementary).**
    |d'|^2 = |d + G + e|^2 + 2 <I, d> + 2 <I, G> + 2 <I, e> + |I|^2.
The transport K0 is the first term. The interaction enters through FOUR numbers a group: its lean on the gap
<I, d>/|d|^2, the lost response -kappa |G|^2 = <I, G>, the memory <I, e>/|e|^2 and its energy D |G|^2. A lost share along G
that is right fixes one of the four. Two of them are the change of the error's own energy,
2 <I, e> + |I|^2 = |E(h + d)|^2 - |e|^2.
For the writer class the four are traces (THEOREM W): <I, G> = tr(L Sigma W'), |I|^2 = tr(L Sigma L'),
<I, e> = tr(L K' L'), <I, d> = tr(L <<Da, d>>). So the complete statistic of the ORIGINAL model is the Gram of
(a(h), Da, d) at the gap. C and K and Sigma for the SAME L: the clean error and the interaction are two readings of
one operator.

**5.2 OBSERVATION (`out/read2.txt`; 27 MLPs, 8 windows, the two 0.6B containers, the REAL gap at s = 1 along the true
assembled trajectory; diagnostic, not blind).** Each surrogate of I is put in the identity with the same d, G;
"one step" is the next gap's energy over the truth's, minus 1, median over MLPs.
| surrogate of I (1.0 b/w) | along G | lean | memory | energy D | one step | its pieces: via e, via G, via energy, via d |
|---|---|---|---|---|---|---|
| truth (coded MLP on the displaced stream) | .284 | +.016 | -.680 | .348 | 0 | |
| K0: nothing | 0 | 0 | 0 | 0 | +12.6 % | +10.6, +11.9, -7.0, -3.0 |
| MA: minus the removed neurons' response, with the TRUE clean error | .249 | +.008 | -.386 | .251 | +3.6 % | +4.4, +1.8, -2.4, -.3 |
| MAd: the shipped down on the original activations' change, TRUE clean error | .239 | +.013 | -.559 | .306 | +2.6 % | +1.7, +1.9, -.9, -.3 |
| the true scalar kappa and nothing else | .284 | +.024 | -.149 | .080 | +2.6 % | +8.1, 0, -5.7, -.6 |
| V1, map from the coded group's clean pass | .266 | +.018 | -.559 | .299 | +1.1 % | +1.9, +.8, -1.4, -.1 |
| V1, map AND clean error from (L, W, C) of the writer only | .220 | +.015 | -.479 | .271 | +.9 % | |
| pure mask with ITS OWN clean error (a matched pair) | .249 | +.008 | -.386 | .251 | +.5 % | |
| writer (mask and shipped down) with its own clean error | .239 | +.013 | -.559 | .306 | -.2 % | |
At .5 b/w: K0 +21.0 %, MA +1.4 %, MAd +1.8 %, scalar kappa +2.9 %, V1 +.6 %, V1 from the weights +.5 %, matched
pairs +1.0 % and -.0 %.
Readings.
- The coordinate that carries MA's miss is the MEMORY, <I, e>. The true coded MLP's error on the displaced stream
  keeps .60 of its clean energy and .32 of its clean direction (r2 .60, c .32 at 1.0 b/w; .55 and .18 at .5 b/w).
  MA's interaction forgets .39 of the clean error where the truth forgets .68. Along G the two differ by .035, and
  the lean on the gap is worth .3 % of the step: my own candidate (the projection on d) is REJECTED.
- Why: MA adds the interaction of one object (a pure mask) to the clean error of another (the shipped container:
  kept neurons coded, down refitted). The part of the clean error that belongs to the kept coder has no partner in
  MA's interaction and is carried frozen. With the pure mask's OWN clean error the same interaction is within .5 %
  a step. This is M1's theorem G and journal 220 and 227: map and moments, here clean error and interaction, are
  a matched pair because they are two readings of one field.
- A per-step excess compounds: K0's +12.6 % a step for a measured factor 2.7 to 3.0 is an exponent near 10 (the
  number of steps a gap survives, M2's path). With it MA's +3.6 % is +42 % (measured +41.0 on the 1.0 b/w arm) and
  MAd's +2.6 % is +29 % (measured +28.4). At .5 b/w the same rule gives +19 % for MAd (measured +15.4) and +15 % for
  MA (measured -.3): MA walks its own stream and its pieces there have opposite signs; one step along the TRUE
  trajectory is a diagnosis, not a law.
- The scalar kappa alone, even exact, leaves +2.6 to +2.9 % a step: it has the right projection on G and a fifth
  of the memory.

**5.3 What a from-the-weights predictor must carry for the KL to follow (THEOREM W plus the observation).**
(i) ONE operator for the clean error and the interaction: L, hence e = L a(h), Q and M = L + Q W. For the writer
class this is weights and the clean Gram. (ii) The ORIGINAL model's two-point function at the law's own gap, for
the memory and the energy of the part M that Q does not carry. Law V1 takes it from the original's OUTPUT:
c = 1 + <g, G>/|g|^2 and r2 = |g + G|^2/|g|^2 a token; the exact values are tr(M (C + K) M')/tr(M C M') and
tr(M C1 M')/tr(M C M'), which are the assembled pass. (iii) Not an isotropic reference: it gives kappa and the
response gain b (.315 for .292 at the container's gap) but neither the memory, whose first-order part is the
journal's odd slope, nor the original's own counteraction (a = -.14 isotropic, -.08 at the real gap).
So tonight's recipe predicts, per candidate: kappa, D, Y, the map Q and the clean residual with its covariance,
all before any pass. It does NOT predict the joint KL by itself: that is V1's walk fed with these objects, one
pass of the ORIGINAL a candidate, at the price of an assembly.
