# A-weights: the lost response, and the law's clean map, from the weights before any pass of the compressed model (unify3, 2026-12-28)
**1. THEOREM W (exact, OURS as a statement; contains M1's A and M3's 2.4).** Any change of the WRITER, Fhat = (W + L) a(x) with a the ORIGINAL activations (neuron mask, entry pruning, rank cut, additive code), gives e = L a(h), I = L Da, G = W Da at every gap and every size. With C, K, Sigma the Grams of (a(h), Da) of the ORIGINAL: kappa = -tr(L Sigma W')/tr(W Sigma W'), D = tr(L Sigma L')/tr(W Sigma W'), P = -L Sigma W' S^-1, leftover L (Sigma - Sigma W' S^-1 W Sigma) L', memory tr(L K' L')/tr(L C L'), and law V1's clean map Q = -L C W' (W C W')^-1. The coder is one matrix, the model is one Gram; no coded group is run, clean or displaced.
**2. THEOREM (splitting, OURS).** I = -Q G + M Da with M = L + Q W, exactly, at every gap: the clean map is the part of the error that acts on the output and it transfers unchanged; kappa = tr(Q S)/tr S minus a mismatch term, *computed* .01 to .05 on 27 MLPs (.340 for .351 sign, .396 for .410 rank, .421 for .433 pruning, .473 for .525 deletion, .688 for .710 activation-aware rank). The SCALAR clean loss is another number (.36 to .43 for five candidates whose lost responses run from .35 to .70; .17 for a container whose lost response is .28): the map transfers, its clean trace does not.
**3. IDENTITY and THEOREM (any group, OURS as a reading).** kappa = 1 - <Ghat, G>/|G|^2 is an overlap of two response fields; to first order in the weight error, exactly in the gap, kappa = -<Delta, B>/R with B the gradient of half the response energy: one matrix of the size of the weights gives the lost response of every small change, attention included. Exact at all orders for one linear slot (down, up, o, v); neuron shares rho_i sum to 1 and a deletion loses their sum.
**4. PROPOSITION T (OURS).** kappa = chi x tau x eps2: type (0 noise, .82 sign code, 1 projection) x transfer ratio tau = D_Sigma/D_C x clean single-group error. tau is a ratio of two Grams of the original: *computed* 1.0 for coders that ignore the activations (noise, sign, pruning, plain SVD), 1.3 for a selection on clean energy, 1.9 for a rank cut fitted on the clean Gram, 1.8 to 2.4 for the two coders FITTED on it (the lab's 3-bit GPTQ down, the container's shipped down). For GPTQ the weight error's covariance is closed (KNOWN algebra, OURS use; toy 82 for 83).
**5. CLASS 4 (readers).** Up is a linear slot (exact). The gate is not: first order plus a BLUR of the activation by the gate error's variance (PROPOSITION, OURS). *Computed* on 14 MLPs: first order in the weight error gives the kept coder's loss of a container to .001 of its exact value in the same metric and to .012 to .016 of the disk's (.075 for .063; .071 for .054); 3-bit GPTQ .0102 for .0102 exact (.0097 on disk); 3-bit rounding .0083 for .0085, of which .0051 is the blur; a sign code on all three matrices loses .753 where the product rule gives .751 and the mean-field form .760; an unbiased noise of relative energy .37 a matrix loses .035 by blur alone.
**6. OBSERVATION (reference gap; 27 MLPs, one model).** An isotropic Jacobian product in the original gives kappa of the container's mask to .018 of the disk's value (rank .97) and the kappa of noise, sign, pruning, plain SVD to .001 to .010 of their value at a real gap; it overshoots by .04 and .12 for the two candidates selected or fitted on the clean Gram, and it does NOT give the original's counteraction (a = -.14 for -.08) nor any memory.
**7. OBSERVATION (journal 255; what kappa does not give).** The next gap's energy needs four coordinates of I: along d, along G, along e, and its energy. On both 0.6B containers MA's miss is carried by the MEMORY <I, e> (-.39 for a true -.68), because MA adds a pure mask's interaction to the shipped container's clean error: an unmatched pair. One-step excess: K0 +12.6 %, MA +3.6 %, MAd +2.6 %, exact scalar kappa alone +2.6 %, V1 +1.1 %, V1 with map and clean error from the weights +.9 %, matched pairs +.5 % and -.2 %. My own candidate (the lean on the gap) is rejected.
**8. OBSERVATION (a third class coordinate, found on the way; one model, a proxy).** At EQUAL clean error energy in every MLP the transport of the clean errors alone spans .38 to 7.6 nat over five classes at clean error .15 (1.6 to 19.9 at .43), and .35 to .76 once each MLP's error gets a random sign: one group at a time the classes hardly differ, the COHERENCE of their errors across blocks separates them (.9 noise, 3 for rankA, pruning, deletion, 12 for plain SVD). No formula from one group's Grams; it is what makes joint/sum a class number and not the constant 1.135.
**9. WHAT FAILED.** My hashed lines B4 (KILLED: plain SVD loses .98 of its clean error, not 1.2 times) and B5; B1 by the point; "from the weights" in the Frobenius sense (wrong by .3 for anything fitted on activations); "one reference Gram" for fitted coders; first order in the weight error at a sign code's level; held-out D x D maps on 8 windows (noise); the lean on the gap as the carrier of MA's miss; my sentence in PREDICTIONS-KL.md that single-group KLs would rank the classes (my own level-2 walk says they hardly differ).
**10. COMPASS.** For the writer class the map (candidate) -> (clean error, Q, residual covariance, kappa, D, Y) is closed form in (L, W, one or two Grams of the original): seconds of algebra a candidate, zero passes. Candidates at EQUAL clean error then differ by kappa from 0 to .7 and by one step from .97 to .78 of the transport; a rule that looks at the clean error alone cannot see it. This is an input of f, with its class labels; it is not f.
**11. CRITERION.** It changes the COST side only: V1 no longer needs any pass of a coded group (its two clean passes become traces), and a zero-pass screen by (chi, tau, eps2) exists. It does not make a KL cheaper than assembling: V1's walk is one pass of the original a candidate. Regret against the plain sum and the real gradient: NOT tested; tonight's class test is the first place where the sum of clean energies is equal by construction and the law must separate six arms.
**12. PREDICTIONS.** `PREDICTIONS.md` (sha256 140504ff, 22:05, before any model): A1 and A1b hold at 1.0 b/w, B2 and B3 hold, B1 fails by the point, B4 killed, B5 fails; A1 holds at .5 b/w too, A2 and A3 hold (A3 at .5 b/w by .006), B6 holds for the three coders it names and not for the activation-aware cut. `RECIPE.md` section 4 (sha256 fc8f6f43, 22:36): kappa per candidate (noise .00, sign .35, rank .41, prune .43, del .52, rankA .71) with brackets, their order, V1's map within .04 to .08, three conjectures on the joint. `PREDICTIONS-KL.md` (a8e04ff1, 23:25) and `PREDICTIONS-KL-2.md` (bb2b4dad, 23:42): V1 fed from the weights gives joint KLs of 1.30, 2.03, 2.49, 3.04, 5.66, 6.09 nat at the sign code's level (noise, rankA, del, prune, rank, sign; K0 1.6 to 19.9) and .36, .43, .60, .85, 1.65 at clean error .15 (noise, rankA, prune, del, rank; K0 .38 to 7.6), with kill lines and a predicted joint/sum by class (.86 to 2.7); decided by the class test now running.
**13. FIRST EXPERIMENT.** The class test now running (six writer-only arms at the sign code's clean error and five at clean error .15, V1 fed from the weights, C1 = 1.135 x the sum of single-group KLs beside it): about one hour of Mac GPU, no download. Then the same six on o_proj (THEOREM W holds there), and a second model.
**14. COST, FILES, LABELS.** One clean pass of the original for C (N x N a MLP: 75 MB in float64, 2.0 GB for 26); one Jacobian product a token for the reference Sigma (about two more forward passes); then O(N^2 D) flops a (group, option). All numbers: Qwen3-0.6B-Base, 8 validation windows of 512, CPU; containers on disk walked as diagnostics. One model, one family: no number is a constant. Files: `RECIPE.md`, `PREDICTIONS.md`, `code/{passw,pass1,pass2,pass3,passv,read*,toy_gptq}.py`, `PREDICTIONS-KL.md`, `PREDICTIONS-KL-2.md`, `out/{passw,pass1,pass2,pass3}.jsonl`, `out/passv*.json`, `out/read*.txt`, `out/score_w.txt`, `out/toy_gptq.txt`. Nothing written outside `unify3/A-weights/` but the CPU lock files. Labels: IDENTITY, THEOREM, PROPOSITION (a theorem with a named approximation), OBSERVATION, CONJECTURE; OURS, KNOWN or PUBLISHED on each; numbers *computed* by me unless a journal point is given. No web search tonight: "OURS" means not in the five prior-art files, nothing more.


## 0. Reading guide
Read in full: `unify3/COMMON.md`, `unify2/SYNTHESIS.md`, `unify2/DOSSIER.md`, `unify2/M1/NOTE.md`, `unify2/M3/NOTE.md`,
journal points 210 to 212 and 249 to 253, `theory10/mask/RESULTS.md` (after the coordinator's message on journal
255), `priorart/B-compensation.md`, the scripts of `theory10/direction/`. Not read: M2's and the referee's notes
beyond the synthesis, the other leads of `unify3/`, `theory10/class/`, `theory10/e1/`, any paper, the test split.
Run by me: the ORIGINAL Qwen3-0.6B-Base on CPU (2 threads, nice 10, 8 validation windows of 512, under the CPU
locks), six passes (`passw` 22:31, `pass2` 22:50, `passv` 23:20 and again at level 2 at 23:36, `pass3` 23:41, `pass1`
23:47 on the MLPs of odd blocks only, in two parts, to stay inside the ten minutes of the short slot); as DIAGNOSTICS, the walk of three assembled coded
models already on disk (containers 1.0 and .5 b/w, 3-bit GPTQ) to have real gaps, and Jacobian products of their
coded MLPs at the clean stream. Rounding at 3 bits and the six candidates of the class test exist in memory only,
as matrices; none of them was assembled or run. One toy without a model (`toy_gptq.py`).
Deviations, declared. (1) The brief's "check on the stored maps and their spectra": I did not reopen `rot/fit/*.pt`;
M1's reading of them is quoted. (2) After the coordinator's three messages the order of work changed: RECIPE.md
first, then the mask failure, then the transfer ratio. (3) From 22:31 on I had seen my own numbers on the six
candidates; RECIPE.md's section 4 was sealed after them and is a prediction of the PROBE and of the joint, not of
the predictor. (4) Seven rows of `by_block_k.csv` were seen before PREDICTIONS.md was hashed (said in that file).
The incident of 00:00 (the shared Python environment emptied, rebuilt at the same path at 00:03): every model
pass above ran before midnight on the old environment, except the last three MLPs of `pass1` (blocks 23, 25, 27),
started at 23:58:10 and ended at 00:01:46 across the incident with no error, its modules already in memory.
After the rebuild: only the readers of my own files (`read1.py` on the merged pass, 00:04) and the assembly of
this note. No number here was computed twice on the two environments, so no comparison of them is offered.
Figures sent at the 22:25 checkpoint from block 1 on two windows are superseded where this note differs: the
transfer ratio of fitted coders is 1.8 to 2.4 (not 2.4 to 3.3), a large unbiased noise on the gate loses .035 (not
.12, which is block 1), the container's scalar clean loss is .17 (not .12).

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

## 6. Checks on what is on disk and on the model

All *computed* by me tonight on Qwen3-0.6B-Base, 8 validation windows of 512, CPU, 2 threads, token weights
1/|h|^2, position 0 out. Truth on disk: `theory10/direction/by_block_k.csv` (32 validation windows of 1,024, real
gap, first order). Scripts in `code/`, raw rows in `out/*.jsonl`, summaries in `out/read*.txt`, `out/score_w.txt`.

### 6.1 The mask part of the 1.0 b/w container with no real gap (`passw.py`)
| metric | median over 27 MLPs | median error against kp (.266) | rank over MLPs | below the truth on |
|---|---|---|---|---|
| F (share of the removed columns' weight energy) | .545 | .272 | -.46 | 0 of 27 |
| C (clean Gram) | .211 | .075 | .93 | 27 of 27 |
| iso (Jacobian product, isotropic tangent) | .272 | .018 | .97 | 14 of 27 |
| the container's real gap, first order, my 8 windows | .289 | .017 | .99 | 0 of 27 |
| the container's real gap, s = 1 | .249 | .029 | .99 | 25 of 27 |
The isotropic reference is as near the disk's value as my own recount of the real gap on other windows is. The
finite gap lowers the mask's kappa to .83 of its first-order value (M1's odd slope); for the six candidates of the
class test the same ratio is .95 to 1.05.

### 6.2 The container's three terms, .266 + .046 - .002 = .321 (M1's identity)
`pass1.py`, `out/read1.txt`; 14 MLPs (odd blocks 1 to 27), medians. First column: the disk (`by_block_k.csv`, real gap, first
order, 32 windows). Second: my prediction with NO pass of the coded MLP at a displaced stream (isotropic reference;
mask by THEOREM W, kept coder by 1.2 at first order in its weight error, shipped down by the writer formula).
Third, diagnostic: the same formulas at the container's own real gap on my windows.
| container | term | disk | from the weights, iso reference | at its real gap, my 8 windows |
|---|---|---|---|---|
| 1.0 b/w | mask | .273 | .270 | .295 |
| | kept coder, (1 - kappa_mask) lambda_kept | +.048 | +.052 | +.047 |
| | shipped down | -.001 | +.025 | +.004 |
| | sum, against kap | .321 | .350 (median error .038, rank .89) | .342 (.022, .95) |
| .5 b/w | mask | .520 | .521 | .539 |
| | kept coder | +.028 | +.033 | +.028 |
| | shipped down | -.029 | +.010 | -.025 |
| | sum, against kap | .509 | .565 (.064, .92) | .538 (.025, .99) |
Readings. The mask and the kept coder come out of the weights and the isotropic reference within .005; lambda_kept
reads .075 and .071 for the disk's .063 and .054 (first order in the weight error is exact to .001 against the
coded tangent in the same metric, so the .012 to .016 is the reference gap, not the order). The term the reference
MISSES is the shipped down's give-back: +.025 for -.001, +.010 for -.029. A refit tuned on the clean Gram gives
back along the real gap and takes along an isotropic one; it is the gap-specific term, .03 to .04 of kappa.
Beside: the container's clean single-group error is .206 (1.0 b/w) and .336 (.5 b/w), its scalar clean loss
-<e, g>/|g|^2 is .172 and .306, its lost response .32 and .51.

### 6.3 Class 4 on the model
`pass1.py`, 14 MLPs, medians. "Exact" = the coded gate and up applied to a tangent at the CLEAN stream (first order
in the gap, all orders in the weight error): a diagnostic, not part of the predictor.
| coder on the MLP | first order in the weight error (down + up + gate) | + second order, gate-gate | exact, same metric | disk (own real gap) |
|---|---|---|---|---|
| 3-bit GPTQ, three matrices (disk) | .0081 (.0030 + .0031 + .0021) | .0102 | .0102 | .0097 |
| 3-bit rounding, three matrices | .0023 (.0002 + .0029 - .0006) | .0083 | .0085 | .0103 |
| kept coder of the 1.0 b/w container (lambda_kept) | .0753 | | .0762 | .0633 |
| sign code on up alone | .3495 | | .3495 (linear slot) | |
| sign code on gate alone | .408 | .424 | .399 | |
| sign code on the three matrices | 1.10 (.343 + .350 + .408) | | .753 | |
| unbiased noise, relative energy .37 a matrix | -.002 | .036 | .035 | |
- Rounding's lost response (.002 to .011 in M1's table, "never negative") is, on this model, .005 of blur of the
  gate by its own rounding error plus .003 of first-order terms of one draw: the white form of the blur (row
  energies of the gate error only) gives .0052 for the exact second-order .0051.
- For GPTQ the white form overstates the blur five times (.0081 for .0016): its gate error is fitted against the
  clean input and is not white on it. Its first-order terms are positive on the three matrices (Frobenius biases
  +.005, +.003, +.003): the fed-back weights are clamped by the fixed grid.
- Product rule (APPROXIMATION, exact for pure scales): 1 - (1 - k_down)(1 - k_up)(1 - k_gate) = .751 for the sign
  code on the three matrices, exact .753, median error .004. Mean-field form of 3.4 with Frobenius row biases and
  a white blur: .760 (median error .010); pruning on the three matrices .809 for .832; noise .030 for .035. With
  row biases read in the CLEAN metric of the input it is worse (.671 for .753): the response is driven by the
  CHANGE of the input, whose Gram is near isotropic, not by its clean Gram.
- The row-scale shortcut sum_i lambda_i rho_i with Frobenius biases overstates a sign code on up by .03 to .05
  (.381 for .350): use the gradient B_u.

### 6.4 Proposition T on the model
`pass3.py`, `out/read3.txt`; 27 MLPs, medians (range). The Grams are mine (8 windows); the coders are the lab's
real weights on disk (3-bit GPTQ `g3i0`, the 1.0 b/w container) and 3-bit rounding in memory.
| writer error | clean error D_C | tau to iso | tau to the 3-bit GPTQ arm's real gap | tau to the container's real gap |
|---|---|---|---|---|
| white, in expectation | | 1.03 (.91 to 1.19) | 1.01 | 1.00 |
| rounding 3 bits, min-max grid | .055 | 1.04 (.91 to 1.19) | 1.00 | 1.03 |
| GPTQ 3 bits, the lab's down (Frobenius error .095) | .028 | 2.39 (1.70 to 10.8) | 1.99 (1.43 to 7.4) | 1.80 (1.39 to 5.3) |
| the container's shipped down (mask and refit) | .183 | 2.19 (1.63 to 5.9) | 1.91 | 1.80 (1.35 to 4.4) |
Beside, from `passw.py` (section 4.1): neuron deletion by clean energy 1.33, activation-aware rank cut 1.89, sign
code .96, pruning 1.05, plain SVD .98.
So on this model a writer error that was FITTED on the clean Gram is about twice as large, per unit of response,
as its clean error says (1.8 to 2.4 in the median; my first figure of 2.4 to 3.3, sent at the checkpoint, was block
1 on two windows and is withdrawn); one that was SELECTED on it, 1.3; one that ignores it, 1.0.
The closed form (c) against the real GPTQ. With the Hessian of my 8 windows (4,088 tokens for 3,072 dimensions) it
is useless: it predicts a clean error of .010 for an actual .028 and tau = 11 for 2.4. The factor U overfits a
Hessian with 1.3 tokens a dimension. Held out it works: on a sub-MLP of the first 512 neurons, factor on half the
tokens, energies on the other half, tau = 2.03 (iso), 1.73 and 1.73 (the two real gaps), for the actual 2.39, 1.99,
1.80 of the full matrix. A proxy on a sub-matrix, not the lab's Hessian: status OBSERVATION, consistent, not a test.
The error on the displaced stream itself, |L a(h + d)|^2/|L a(h)|^2 (part d): rounding .92 at the GPTQ arm's own gap
(the original's activation energy there: .94) and .80 at the container's (.83); GPTQ's down 1.00 and .65; the held-out
closed form 1.08 and .77. On its own stream the 3-bit GPTQ error does not grow: the fall of the activations' energy
along the gap offsets the transfer. "A calibrated coder's error grows off the clean stream" is true per unit of
RESPONSE (tau = 2), not in absolute energy on this arm.
What it says of the published remedy (the Hessian part only; the shift of the target is not modelled). Gain
E_C(C1)/E_C1(C1) of calibrating GPTQ on the runtime Gram, held out on the sub-MLP: 1.16 (1.00 to 1.34) at the 3-bit
GPTQ arm's own gap, 1.15 (.98 to 1.39) at the container's. In sample the same ratio reads 1.8 to 2.0: an
under-sampled Hessian doubles the apparent gain, which is the overfitting those papers damp with a strength of
.25 to .5. PREDICTION of ours on their method, unsealed and untested (it needs their code): on Qwen3-0.6B at 3
bits, replacing the clean Hessian by the runtime one, target unchanged, lowers the down layers' local error on
the runtime stream by about 14 %, no more; whatever GPTAQ or QEP gain beyond that on this model comes from the
target, not from the Hessian.

### 6.5 The six candidates of the class test (`out/readw.txt`, `out/score_w.txt`): section 4.1 and RECIPE.md.
Beside kappa, at the container's real gap (medians, MLPs 1 to 26): the lean <I, d>/|d|^2 is +.027 (sign), +.042
(rank), +.039 (prune), +.030 (del), +.060 (rankA), .000 (noise), against -kappa a = +.029, +.034, +.036, +.039, +.055:
for writer errors that are not the container's the lean IS the lost response times the original's counteraction,
within .01. The memory <I, e>/|e|^2 is -.33 to -.42 for five of them and -.50 for rankA; for the noise it is
tr K/tr C = <a(h), Da>/|a(h)|^2 = -.35, a number of the original at that gap. The error's energy on the displaced
stream is .83 of its clean energy for the noise, .81 to .85 for sign, rank and prune, .80 for rankA, .78 for del.
One step against the transport: .97 (noise), .86 (sign), .84 (rank), .82 (prune), .82 (del), .78 (rankA).

## 7. The recipe for the class test
`RECIPE.md` (97 lines, sha256 fc8f6f43..., 22:36:45), read by the experiment agent: six writer-only candidates at
the sign code's clean error per MLP, blocks 1 to 26; the statistics of one pass; the formulas in order; sealed
numbers with kill lines. What it predicts and what it does not: section 5.3.
`PREDICTIONS-KL.md` (sha256 a8e04ff1..., 23:25:33; `code/passv.py`, `out/readv.txt`): the joint KL that V1 fed from the
weights predicts, original model only, 8 validation windows of 512, one draw; K0 beside it.
| arm | V1: KL nat (se) | V1: top-1 agreement | K0: KL nat | K0 over V1 | share of Q on G along V1's own gap |
|---|---|---|---|---|---|
| noise | 1.30 (.08) | .515 | 1.63 | 1.26 | .000 |
| rankA | 2.03 (.15) | .372 | 6.00 | 2.96 | .703 |
| del | 2.49 (.20) | .392 | 7.43 | 2.98 | .461 |
| prune | 3.04 (.15) | .293 | 8.67 | 2.85 | .410 |
| rank | 5.66 (.12) | .022 | 19.89 | 3.52 | .415 |
| sign | 6.09 (.28) | .146 | 10.71 | 1.76 | .343 |
OBSERVATION that needs no assembly: at EQUAL clean error energy in every MLP the transport alone spans 1.6 to 19.9
nat over the six classes. The energy of the clean errors does not fix the damage. The trivial rival (equal sums
of clean energies) is void; C1 = 1.135 x the sum of single-group KLs is the rival V1 has to beat.
CORRECTION to a sentence of the sealed file: I wrote there that "the single-group KLs will already rank the
classes". The level-2 walk below, run after, says the opposite: one group at a time the classes hardly differ;
the spread comes from the coherence between blocks. The sealed file is left as it is.
Regime warning, written in the sealed file: at this level (clean error .43 a MLP) the law's own gap has .3 to 2.3
times the stream's energy; V1 was never scored there. A second level near .15 is where the class question reads
cleanly.

LEVEL 2, asked by the coordinator after the warning above: `PREDICTIONS-KL-2.md` (sha256 bb2b4dad..., 23:42:48, before
any level-2 measurement of the class run by the names of its files; `out/readv_l2.txt`). Clean error .150 a MLP,
five tunable arms. "K0 signs": the same clean errors with one random sign a MLP (two draws), the coherence between
blocks removed: my PROXY of the plain sum of single-group KLs.
| arm | V1: KL nat (se) | V1: top-1 | K0: KL nat | K0 over V1 | K0 signs, two draws | V1 over their mean | share of Q on G |
|---|---|---|---|---|---|---|---|
| noise | .360 (.021) | .709 | .382 | 1.06 | .42, .41 | .86 | .000 |
| rankA | .434 (.029) | .695 | 1.289 | 2.97 | .37, .48 | 1.01 | .403 |
| prune | .598 (.045) | .664 | 1.448 | 2.42 | .35, .59 | 1.27 | .146 |
| del | .845 (.059) | .646 | 1.824 | 2.16 | .51, .60 | 1.51 | .181 |
| rank | 1.645 (.122) | .445 | 7.599 | 4.62 | .47, .76 | 2.68 | .140 |
OBSERVATION (*computed*, one model, a proxy, two draws): with the coherence between blocks removed the transport
gives .35 to .76 nat for ALL five classes; with the true signs .38 to 7.6. One group at a time the classes hardly
differ at equal clean energy; what separates them is the coherence of their clean errors ACROSS blocks: a factor .9
for noise, 3.0 to 3.3 for rankA, pruning and deletion, 12 for the plain SVD cut. CONJECTURE sealed (L5): the joint
over the plain sum is not one constant over classes (.86, 1.0, 1.3, 1.5, 2.7), so C1 with its container constant
1.135 fails by class, low on rank and high on noise.
This coherence is a THIRD class coordinate beside chi and tau, and it is not in sections 1 to 5: the error of a
projection is minus a fixed part of each group's own answer, and those parts add up along the stream like the
answers themselves; a white error adds in energy. It is a property of the PAIR (coder, model) across groups and
needs the cross-Grams between different groups' clean errors after transport: one pass of the original with the
errors injected, which is K0 itself. I have no formula for it from one group's Grams.

## 8. Predictions and their scores

`PREDICTIONS.md`, sha256 140504ff..., Mon Dec 28 22:05:34 CET 2026, before any model was loaded by me. Seen before:
medians quoted in the notes, and seven rows of `by_block_k.csv` (declared in the file).
| line | statement | verdict | numbers |
|---|---|---|---|
| A1, 1.0 b/w | mask part in the iso metric against kp: median error at most .05, rank at least .80 | **holds** | .018; .97 |
| A1, .5 b/w | the same, .06 and .80 | **holds** | .032; .93 (14 MLPs, odd blocks) |
| A1b | clean metric below the truth on 20 MLPs of 27 | **holds** on both | 27 of 27 at 1.0 b/w; 14 of 14 at .5 b/w |
| A2 | lambda_kept from the weights, first order | **holds** | medians .075 and .071 (lines [.035, .10]); median errors .012 and .016 against the disk's .063 and .054 (line .03) |
| A3 | the three terms assembled against kap | **holds**, at .5 b/w by .006 | median errors .038 (rank .89) and .064 (rank .92) for lines of .06 and .07 |
| B1 | noise: abs(kappa) at most .01 at every MLP and metric | **fails by the point** | .0107 on blocks 1 to 26, .035 at block 27 (a second draw: .021 there); medians .000 to .001 |
| B2 | sign code: kappa_F in [.36, .48]; iso within .08 of it on 20 MLPs; chi in [.75, 1.15] | **holds** | .388; 26 of 26; .82 |
| B3 | pruning: chi at least .90 on 20 MLPs, median in [.95, 1.40] | **holds** | 26 of 26; 1.00 |
| B4 | plain SVD: kappa at least 1.2 times the clean error on 18 MLPs; kill under 1.0 | **KILLED** | 1 of 26; median .98 |
| B5 | plain SVD above pruning and above the sign code | **fails** (above sign, under pruning; kill line not reached) | .418, .439, .339 |
| B6 | one reference Gram: spread over (iso, container gap, GPTQ gap) at most .08 | **holds** for the three coders it names: .019 sign, .022 prune, .027 rank (largest single MLP .13) | the two added candidates are outside it: .10 rankA (not sealed in B6) |
B4 is the instructive failure. My a-priori argument (the response is spread, so a cut at a given clean error
removes more of it) is right for a cut FITTED on the clean Gram (1.89 times the clean error, 26 MLPs of 26) and
wrong for the plain SVD, which does not look at the activations: the argument was about selection, and I put it
on the wrong candidate.
Deviation: A1 at .5 b/w, A2, A3 and B6 are scored on the 14 MLPs of odd blocks (the reader pass was cut to fit the
short CPU slot), where the lines speak of 27; the counts "20 of 27" are read as the same share.
Sealed for tonight's class test, in RECIPE.md section 4: kappa per candidate with a bracket, the order of the six,
V1's map within .04 to .08 of the probed kappa, and three conjectures on the joint (J1 to J3). Needs: the six coded
models assembled (the experiment agent's run).

## 9. What does not hold
- "kappa from the weights" in the plain sense. The Frobenius number is right to .05 for coders that ignore the
  activations and wrong by .3 for anything selected or fitted on them (.83 for .52, .88 for .70, .55 for .27).
- "The clean Gram suffices." The scalar clean loss is the clean error itself for every least-squares or projection
  candidate (.36 to .43 for five lost responses from .35 to .70). Only the MATRIX Q carries the response loss,
  and it needs the response's own Gram to be read.
- "One reference Gram is enough" for coders fitted on the clean Gram: iso overshoots by .04 (deletion) and .12
  (activation-aware rank).
- An isotropic reference for anything beyond second moments of Da: it gives a = -.14 where the real gap gives -.08,
  and it has no first-order memory.
- "Unbiased, hence no lost response" beyond linear slots: a large unbiased error on the GATE loses response by
  blur (.035 in the median of 14 MLPs at a relative error of .37 a matrix; .12 at block 1).
- "A right kappa gives the KL" (journal 255): one coordinate of four; the memory carries MA's miss (section 5).
- My candidate for that miss, the lean on the gap: .3 % of the step.
- My lines B4 and B5, and B1 by the point.
- The first order in the weight error for readers at a sign code's level: the sum of the three first-order terms
  is 1.10 for an exact .753 (14 MLPs); the product rule gives .751 and the mean-field form .760.
- Held-out D x D maps on 8 windows of 512 (4,088 tokens for 1,024 squared numbers): the half-split scores of a map
  are noise (explained share .02 to .46). Every matrix statement here is either exact algebra or a scalar trace.
- A joint KL in nat from the weights without a walk: not produced. The scalar closures I tried on the way (a gain
  1 + 2 (1 - kappa) a + Y b a block) gave the noise arm four times the transport, because they drop the memory; the
  one-step table says .97. They are not in the recipe.

## 10. What I could not check
- Anything assembled: the six candidates' real gaps, their probed kappa, their joint KL. Tonight's class test.
- V1's map against the lab's own V1 code (ridge, intercept, weighting, windows): I wrote the algebra of RESULTS.md's
  one-line form; I did not read `duel/laws.py` beyond M1's description.
- The transfer ratio with the lab's true GPTQ Hessian (not on disk; mine has 8 windows).
- The gain of runtime calibration on a full MLP, held out: 4,088 tokens cannot hold out a 3,072 x 3,072 Hessian.
- Attention: the o_proj writer obeys THEOREM W with the Gram of the heads' outputs; v is a linear slot; q and k are
  first order. Nothing computed.
- SmolLM2, the 1.7B, any second model: one model only. No number here is a constant.
- Input-side rank cuts and products (3.3): formulas only.
- The classical names: Bussgang gain, Wiener filter, Weierstrass transform (Gaussian blur), Babai's nearest plane
  for GPTQ: quoted from memory; no web search was made tonight.
- Whether the "exponent near 10" that turns a one-step excess into a KL excess is more than a fit on K0 at one
  rate of one model: it is one number read after the fact.
