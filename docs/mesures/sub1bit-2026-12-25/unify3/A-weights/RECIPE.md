# RECIPE for the class test (A-weights, 2026-12-28, written 22:45 for the experiment agent)

Model: Qwen3-0.6B-Base. Perturbed: `down_proj` of the MLP of blocks 1 to 26, nothing else (block 0 and block 27
original: see 1.3). Notation for one MLP: W = down_proj (D x N, D = 1024, N = 3072), a(x) = silu(gate n(x)) * (up n(x))
the ORIGINAL hidden activations, coded writer What = W + L, so Fhat(x) = F(x) + L a(x) EXACTLY, at every stream.
Every token vector is divided by |h_t| (h the clean input of the MLP), position 0 out: the law's own convention.
Status of every number below: *computed* by me tonight on 8 validation windows of 512, CPU, medians over MLPs 1 to
27 (`out/passw.jsonl`, `out/readw.txt`), with the ORIGINAL model only, plus, as a diagnostic, the real gap of the
1.0 b/w container walked from disk. Not blind for me from here on; blind for your assembled arms.

## 1. The six candidates and how to set each to the target
Clean error of a candidate at one MLP: eps2(L) = tr(L C L') / tr(W C W'), C = sum_t a_t a_t' / |h_t|^2 (NOT centred).
1.1 TARGET: tgt_l = eps2 of the sign code at MLP l. The sign code is the only candidate with no free level; the
    five others are tuned to it, MLP by MLP. *Computed*: tgt = .36 to .53 over blocks 1 to 26, median .43.
1.2 Candidates (all deterministic given the seed of the noise):
  - `sign`: What[c, :] = s_c sign(W[c, :]), s_c = mean_j |W[c, j]| (one least-squares scale a ROW of the stored
    matrix, that is, an output channel). No tuning.
  - `noise`: L = sigma Z, Z independent standard Gaussian entries; sigma^2 = tgt tr(W C W') / tr(Z C Z') (exact
    normalisation on the drawn Z, not in expectation).
  - `prune`: L = -W * 1(|W| < thr), one threshold for the matrix; bisection on thr (16 steps on the quantile) until
    eps2 = tgt. *Computed*: sparsity .83 to .95, median .845.
  - `rank`: plain SVD W = U S V'. Keep the r largest singular values, L = -U_t U_t' W with U_t the removed left
    vectors. eps2(r) = sum_(j>r) |g U_j|^2 / |g|^2 (g = clean output); take the r whose eps2 is nearest tgt.
    *Computed*: r = 154 to 369 of 1024, median 314; reached within .002.
  - `rankA` (activation-aware): eigenvectors of S_g = W C W' (D x D), keep the r largest, L = -E_t E_t' W. eps2(r) =
    tail share of the eigenvalues. *Computed*: r = 12 to 111, median 75; reached within .003.
  - `del` (hidden neurons): score_i = |W[:, i]|^2 C_ii (clean output energy of neuron i alone); remove the m
    neurons of smallest score, m by bisection on the EXACT eps2 (cross terms in). L = -W on those columns.
    *Computed*: .67 to .97 of the neurons removed, median .80.
1.3 Who cannot reach what. At block 27 the sign code's clean error is .83 and `rank`, `rankA`, `del` reach it
    only by deleting the whole MLP (their eps2 jumps to 1; pruning stops at .81 with every entry gone). Leave
    block 27 original in all six arms. `sign` cannot reach any other target: a second level (for instance eps2 =
    .15, near the lab's containers) is possible for the five others only. `rank` and `rankA` move by steps of one
    direction and `del` by one neuron: on blocks 1 to 26 the steps were under .003 of the target.

## 2. Statistics of ONE pass of the original
On the windows the law uses for its clean fit (32 train windows; my numbers: 8 validation windows of 512).
- per MLP: C (N x N, accumulate in float64, 75 MB each, 2.0 GB for 26; float32 on disk is enough), abar = sum_t
  a_t / |h_t| (N) and the token count T (for the intercept). That is ALL the law's map needs.
  No low-rank form is exact (T > N); if memory is short, build the six L and their Q MLP by MLP inside the pass
  and keep only D x D objects (S_g, Q, the residual covariance: 8 MB each).
- optional, for the predictions of kappa only: one Jacobian-vector product a token along v_t drawn uniform in the
  complement of h_t, |v_t| = |h_t| (`torch.func.jvp` on h -> a(h)): Sigma_iso = sum_t a1_t a1_t' / |h_t|^2 (N x N), or
  only S_iso = W Sigma_iso W' (D x D) if kappa is read through Q (3.3).

## 3. Formulas, in the order to compute them
3.1 Clean map of law V1 from the weights (IDENTITY: it is the ridge of e on g, since e_t = L a_t and g_t = W a_t):
    Cc = C - abar abar' / T ;  S_g = W Cc W' ;  Q = -L Cc W' (S_g + ridge)^-1  (the law's own ridge; I used .01 of the
    mean diagonal) ;  b = (L + Q W) abar / T ;  M = L + Q W ;  eps_t = M a_t / |h_t| - b ;  Cov(eps) = M Cc M' / T.
    So V1 needs NO pass of a coded MLP: Q, b, eps on any window and the covariance shape come from (L, W, C) and
    the original's clean activations. Exact splitting, any gap: I = -Q G + M Da (Da = a(h+d) - a(h)).
3.2 Reference lost response (no gap needed), with Sigma = Sigma_iso and S = W Sigma W':
    kappa = -tr(L Sigma W') / tr S ;  D = tr(L Sigma L') / tr S ;  Y = 1 - 2 kappa + D ;  P = -L Sigma W' S^-1 ;
    leftover covariance <<n, n>> = L Sigma L' - P S P'.
    For `rank` and `rankA`: P = Q = the projector on the removed directions, n = 0, chi = kappa/D = 1 (IDENTITIES:
    use them as a code check, explained share .995 to .997 with the ridge).
3.3 Cheaper, and what V1 does implicitly: kappa_Q = tr(Q S) / tr S = <Q G, G> / |G|^2 on any response G (S its Gram). *Computed* against
    the true kappa at the container's real gap: prune .421 for .433, rank .396 for .410, sign .340 for .351,
    rankA .688 for .710, del .473 for .525.
3.4 What the recursion needs. V1: Q, b, eps, Cov(eps) of 3.1 and the original's G at the law's own gap: nothing
    else. The exact law of the writer class, d' = d + G + L a(h + d) with a from the ORIGINAL at the law's gap,
    is the assembled forward pass under another name: use it only as a code check (it must equal the joint).
3.5 Where the isotropic reference is enough. kappa_iso against kappa at a real gap (container 1.0 b/w, s = 1),
    median |difference| over MLPs: noise .001, sign .008, prune .008, rank .010; del .051 (iso too high);
    rankA .125 (iso .82, real .71). So: iso is enough for the four coders that do not look at the activations;
    for `rankA` and `del` (fitted or selected on the clean Gram) read kappa on the law's own G through 3.3.

## 4. Predicted numbers, each with a kill line (medians over MLPs 1 to 26 of the probed value at the assembled
## gap, s = 1, same weighting; kappa = -<I, G>/|G|^2, I = L Da)
| candidate | kappa predicted | kill if the median is outside | chi = kappa/D | Y | response distortion D over clean error |
|---|---|---|---|---|---|
| noise | .000 | [-.02, .02] | 0 | 1.42 | 1.0 |
| sign | .35 | [.29, .41] | .83 | .72 | .96 |
| rank | .41 | [.34, .48] | 1.00 exact | .59 | .98 |
| prune | .43 | [.36, .50] | 1.01 | .57 | 1.04 |
| del | .52 | [.44, .62] | 1.01 | .47 | 1.2 to 1.3 |
| rankA | .71 | [.58, .86] | 1.00 exact | .29 | 1.7 to 1.9 |
ORDER of kappa: rankA > del > prune >= rank > sign > noise. KILL: rankA not first, or noise not last, or sign
above prune. (prune against rank is not predicted: .02 apart.)
V1's map from the weights carries that kappa: <Q G, G>/|G|^2 within .04 of the probed kappa for sign, prune,
rank; within .08 for del and rankA. KILL: beyond .08 on any of the first three.
JOINT KL (CONJECTURES, my odds .5 each; I could not compute the transport of the clean errors by class):
  J1. Ratio joint / K0 (K0 = the clean errors carried through the original network): noise the highest, in
      [.7, 1.3]; sign in [.3, .8]; prune, rank, del in [.2, .7]; rankA the lowest, in [.1, .6].
      Source: the one-step energy at a real gap, |d + G + e + I|^2 / |d + G + e|^2 = .97 noise, .86 sign, .84 rank,
      .83 del, .82 prune, .78 rankA (*computed* at the container's gap, not at each arm's own).
      KILL: noise below .6, or any of the five others above .9, or rankA above sign.
  J2. Joint / (plain sum of single-group KLs) is NOT one constant over the six: largest over smallest at least
      1.5. KILL: under 1.25 (then one constant times the sum does what the law does).
  J3. V1 with the map of 3.1 is within 15 % of the joint on rank, rankA, del, prune, sign. KILL: three of five
      outside. For noise V1 carries only the visible part of L (Q explains .57 of |I|^2): no line.
THE FAIR RIVAL. The sum of clean error ENERGIES is equal over the six by construction and predicts six equal KLs:
it is the trivial rival, not the fair one. The fair rival is C1 = 1.135 x (sum of the six arms' own single-group
KLs), constant frozen from the containers (mask run), each single-group KL measured with one group coded alone.
Report it beside V1 on every arm, with joint / sum.
MISSING: a predicted joint KL in nat for each class (it needs K0 by class, which I did not run); the attention
writers (o_proj): same algebra, not computed.
