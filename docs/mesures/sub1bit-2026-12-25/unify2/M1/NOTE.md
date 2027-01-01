# M1, the operator: are the lost response, the memory and the fresh energy one object? (unify2, 2026-12-28)
**ANSWER.** Not one operator in general. Two objects always: (i) the regression gain of the coded response on the original response, `Ghat = (1 - P) G + rho` (the lost response is `P`); (ii) the two-point function of what that regression leaves (memory = its off-diagonal, energy = its diagonal: these two are ALWAYS one object, a 2 x 2 Gram). The three collapse into one operator for one class only, and there it is a theorem: coders that delete (a mask of hidden neurons, with or without a least-squares refit of the output matrix).
**ONE OBJECT, projection class (THEOREM A, exact at every displacement, for ANY weights, random ones included).** A mask makes the whole error field a fixed linear readout of the ORIGINAL activation field, `E(x) = -W_d Pi a(x)`. Then `-I = G_r`, the part of the original response carried by the removed neurons, and when it is uncorrelated with the kept part `G_k`: `P = S_r S^(-1)` (`S_r`, `S_k`, `S = S_r + S_k` the Grams of `G_r`, `G_k`, `G`), the Wiener filter that extracts the removed part from the whole response, similar to `T = S^(-1/2) S_r S^(-1/2)`, `0 <= T <= 1`; covariance of what it leaves `= S_r S^(-1) S_k = S^(1/2) (T - T^2) S^(1/2)`, the parallel sum of the two Grams. `P` is not a projector and not a scalar; its idempotency defect IS the unexplained interaction. Memory and energy are then the original model's own two-point function of the removed activations: no coder parameter is left. "The lost response predicts under 1 bit" is therefore, for its mask part (.266 of .321), an accounting identity of deletion, not a property of trained models.
**TWO OBJECTS, additive class (THEOREM B, first order in the weight error, any displacement).** `E(x) = Phi_x[Delta]` is linear in the weight error. An unbiased coder (min-max rounding, GPTQ on an unclipped grid) has NO lost response at first order: `P` is a zero-mean matrix, the visible part of `Delta` through the block; memory and energy are ratios of the block's tangent kernel. The interaction is not small for all that: its energy is `iota |G|^2` with `iota` proportional to the squared step. A biased coder has `kappa = lambda_down + lambda_up + theta_g lambda_gate`, its weight-space bias (the Bussgang gain of the quantizer); for a least-squares step that bias equals the relative weight error.
**MINIMAL FORMALISM.** Hilbert module `H` of token fields over D x D matrices, `<<u,v>> = sum_t w_t u_t v_t'`. `P = -<<I,G>> <<G,G>>^(-1)`, `rho = I + P G`, `eps' = eps + rho`, `c = <eps,eps'>/|eps|^2`, `r2 = |eps'|^2/|eps|^2`. Scalar shadows per group: `kappa = -<I,G>/|G|^2` (lost response), `iota = |I|^2/|G|^2` (interaction per unit of response), `chi = kappa/iota` (projection index: 1 for an orthogonal projection of the response, 0 for an unbiased noise). The operator's equation 2 is then EXACT: `d+ = d + (1 - P) G + (e + rho)`.
**IDENTITY.** The recursion (published); `I = -P G + (c - 1) eps + w` with the true `w` (law v4 is exactly this, sequential Gram-Schmidt on the module of `G` then on `eps`); `|I|^2 = |P G|^2 + |rho|^2`; `|rho|^2 = (1 + r2 - 2c) |eps|^2`; the three-term split of a container's lost response, `kappa = kappa_mask + (1 - kappa_mask) lambda_kept + delta_down` (.321 = .266 + .046 - .002 with medians not adding exactly; at .5 b/w +.027 and -.027 cancel).
**THEOREM.** A (mask), A' (a least-squares refit is still a projection, oblique for increments), B (additive, with the bias corollary and the centroid corollary), C (refit on the clean stream: `Q = S_e S_g^(-1)`, `cov(eps) = (1 - Q) S_e`), G (gauge: map and moments are coordinates of one vector; a map from one source with moments from another is wrong by exactly `(A - P) G`: the "matched pair" of points 220 and 227 is a property of the decomposition, not an artefact; each swap moves the piece `(A - P) G` between the mean, the noise and a cross term; it does not say how much KL that costs), R (bounds on what `I = -P G` leaves out: at most `kappa (1 - kappa) |G|^2` for a mask; at least the invisible share `1 - alpha` of a white error on `down`).
**APPROXIMATION.** v4 replaces `w` by a blind draw (drops its cross terms), takes the memory as a scalar and the map as token-independent; Theorem B drops the second order in the weight error (relative size = the relative weight error: a few per cent at 3 bits, about a quarter at 2 bits, *estimated*); "generic position" (free compression) gives the share of `I` a matrix map can explain: `alpha + (1 - alpha) kappa` for a mask, `alpha = D/N` for a white error on `down`.
**CONJECTURE.** (1) The first-order contraction of the residual along the inherited error (points 177 to 181) is the downstream shadow of the upstream lost response: under 1 bit, first order in the weight error; for unbiased coders, second order. Not derived, not tested. (2) The masks the containers choose are in generic position with respect to the row space of `down` (the spectra below say so, post hoc).
**PREDICTION P1, frozen 19:22, HOLDS (*computed*).** The mask is an orthogonal projection of the response: `chi_Pi = <f,f_r>/|f_r|^2` has medians 1.037, 1.026, 1.053 on the three containers (27, 27, 26 MLPs of 27 inside [.85, 1.15]); the unexplained part is .95, .945, .93 of `kappa (1 - kappa)`.
**PREDICTION P2, frozen 19:22, MIXED (*computed*).** P2a FAILS by the point on one arm of three: real containers have `chi(1)` = .798, .884 and .692 (1.7B, floor .70). P2b HOLDS: unbiased coders have `|kappa(1)|` = .007, .010, .002, .009 and `chi` .04 to .08. P2c HOLDS: `kappa(s)` is flat within 2 to 4 % at s = +-.25 and 8 to 17 % at s = +-1 (12 cells of 12 under .20).
**SPECTRA of the stored D x D maps, expectation frozen 19:35, 4 lines of 6 hold (*computed*, `rot/fit/*.pt`).** Container: eigenvalues of `P` have real parts from -.09 to .92 (0.6B) and .98 (SmolLM2), mean .373 and .442; rounding and GPTQ: a disc around 0, mean .006, .007, .002 (X2, X3, X5, X6 hold). X1 FAILS on one clause (my window on the imaginary parts was too tight: .55 inside for .85). X4 FAILS: the variance index is .317 and .359, AT generic position (.333, .375), not above it as I had bet. Post hoc: the spectrum is the free compression of a projector quantile by quantile with one input, its mean (0.6B: -.015, .144, .335, .588, .842 read for .011, .104, .325, .609, .837).
**NOT FROZEN, found on the way (*computed*).** `iota` of min-max rounding is proportional to the squared step to 2 % from 3 to 6 bits (8.39, 8.30, 8.30, 8.24 on the 0.6B; 6.16, 6.48, 6.48, 6.50 on SmolLM2), at displacements from .005 to .61: Theorem B's linearity seen on disk, and the size of the interaction at 3 bits is given within 2 % by its value at 6 bits. What it does to the KL is not given (the kernel's memory needs the model).
**OPEN PREDICTIONS P3, P4** (need a run, any model, Llama-3.2-1B and Pleias included): a least-squares-step rounding loses at least 4 times the response of the min-max rounding at equal levels, by an amount read on the weights; `lambda_kept` in [.045, .075] on an unopened family.
**FILES.** `M1/PREDICTIONS.md` (sha256 b9205b15...), `M1/PREDICTIONS-SPECTRA.md` (af675e5c...), `M1/code/` (p1, p2, c3, c5, spec, wachter, toy, toy2), `M1/out/`.

## 0. Reading guide, sources, two deviations
Labels: IDENTITY, THEOREM (proof and assumptions given), APPROXIMATION (assumption and size), OBSERVATION (journal point or
file), CONJECTURE. Numbers: *computed* by me from arrays on disk unless a journal point is cited (*measured* there).
Read: DOSSIER.md, v4/V4.md, v4/GRAM.md, journal points 149 to 151, 162 to 165, 169, 170, 177 to 182, 204, 205, 210 to
220, 226 to 237, duel/laws.py, theory10/direction/{dread,kder,dres,an}.py, theory10/resp/resp.py (lines 60 to 88).
Not read: unify2/M2, M3, CRIT; theory10/mask (tonight's test); any model; the test split; Llama-3.2-1B; Pleias.
DEVIATION, declared: the dossier lists `theory10/direction/by_block.csv` and `by_block_k.csv`. I read the raw arrays those
two tables are computed from, `theory10/direction/d/<arm>.npz` (key `g`) and `d/k_<arm>.npz`, read-only, because the
tables do not hold `|f_r|^2` nor the products at s = +-1: `q_c1.0`, `q_c0.5`, `q_r3`, `q_g3i0`, `b_one1`, `b_r4`, `b_g3i0`
(with their `_w8` halves) and `k_q_c1.0`, `k_q_c0.5`, `k_b_one1`. Accepted by the main session at the checkpoint. The full
D x D maps are in `rot/fit/{one1,r3,g3i0,s_one1,s_r3}.pt` (not in the list): opened after the main session's yes, read
only, one file at a time, CPU with 2 threads, memory free 74 % before, expectation hashed at 19:35:36 before the first
file was opened. Nothing was written outside `unify2/M1/`.

## 1. The canonical decomposition

### 1.1 The space
Tokens t = 1..n of the windows (position 0 out), weights w_t > 0. Law v4 uses w_t = 1/|h_t|^2 ("state-normalised",
`duel/laws.py`: every vector is divided by q = |h|); "plain" is w_t = 1. Every statement below holds for any weights.
    H = { u = (u_t), u_t in R^D },   <u, v> = sum_t w_t u_t . v_t,   <<u, v>> = sum_t w_t u_t v_t'  (a D x D matrix).
`<u,v> = tr <<u,v>>`. A matrix A acts token by token, `(A u)_t = A u_t`, and `<<A u, v>> = A <<u, v>>`: H is a Hilbert
module over the D x D matrices. The module of u is `M_u = { A u }`; the projection of v on it is
    Pi_u v = <<v,u>> <<u,u>>^(-1) u            (pseudo-inverse if <<u,u>> is singular),
and Pythagoras holds with matrix values: `<<v,v>> = B <<u,u>> B' + <<v - B u, v - B u>>`, `B = <<v,u>> <<u,u>>^(-1)`.
For a group k: clean stream h, inherited gap d, `g = F(h)`, `G = F(h+d) - F(h)`, `e = E(h)`, `I = E(h+d) - E(h)`,
`Ghat = Fhat(h+d) - Fhat(h) = G + I`. For an attention group the fields are the same (one vector a position); only
Theorem A and the explicit kernels of Theorem B are specific to the MLP.

### 1.2 Identities
- I1, IDENTITY (PUBLISHED, arXiv 2607.14630 lemma 1; 2608.08188 eq. 11): `d+ = d + G + e + I`.
- I2, IDENTITY (Hadamard's lemma): `I = A_E d`, `G = A_F d`, with `A_X = int_0^1 DX(h + u d) du` the Jacobian of X averaged
  on the segment. Both the response and the interaction are images of the SAME d under two averaged Jacobians, those
  of F and of E = Fhat - F. Token by token in an MLP there is an exact operator, `I_t = -P_t G_t`, `1 - P_t = A_Fhat,t
  A_F,t^(-1)`; it depends on the token and on d, and it is not unique (one vector equation for a matrix).
- I3, IDENTITY (definition and decomposition). Let
      P = -<<I, G>> <<G, G>>^(-1),      rho = I + P G,      so that  <<rho, G>> = 0  and  Ghat = (1 - P) G + rho.
  `1 - P` is the least-squares gain of the coded response on the original response (the Bussgang gain, see 2.2), and P is
  the mean over tokens of the exact P_t weighted by the Gram of G: `P = <<P_t G, G>> <<G,G>>^(-1)`. The remainder is the
  dispersion of P_t around that mean, `rho_t = -(P_t - P) G_t`.
  With the clean decomposition of v4, `e = -Q g + b |h| + eps`, put `eps' = eps + rho`, `c = <eps, eps'>/|eps|^2`,
  `r2 = |eps'|^2/|eps|^2`, `w = eps' - c eps`. Then `<w, eps> = 0`, `|w|^2 = (r2 - c^2) |eps|^2`, and
      I = -P G + (c - 1) eps + w.                                                         (exact)
- I4, IDENTITY (the operator's equation 2). `d+ = d + (1 - P) G + (e + rho)`: the proposed propagation law
  `d+ ~ d + (1 - P) R(d) + e` is exact, not approximate, when its local term is read as `e + rho = -Q g + b |h| + eps'`, the
  local error AT THE DISPLACED STREAM with its regression on the response removed. Memory and energy live in that term.
  The same regression one level up, on the logits, is the operator's equation 3 (`z~ = alpha z + b + eps`); how alpha
  composes from the P_k is the dynamics, not treated here.
- I5, IDENTITY (energies): `|I|^2 = |P G|^2 + |rho|^2`; `|rho|^2 = (1 + r2 - 2c) |eps|^2` (polarisation, point 170 b);
  with the scalars `kappa = -<I,G>/|G|^2`, `iota = |I|^2/|G|^2`, `chi = kappa/iota`: `|I + kappa G|^2 = (iota - kappa^2) |G|^2`.

### 1.3 Is law v4 this decomposition? Yes, and what it drops
`duel/laws.py` (fit4) computes Z = ridge regression of `r = I` on G, both over |h|, sets `Q' = -Z`, and reads c and r2 on
`ep1 = eps + r - G Z'`. So `Q' = P` up to the ridge, and v4's interaction is I3 with the TRUE w replaced by a draw. The
decomposition is sequential (first the module of G, with a matrix; then the line of eps, with a scalar): the first term
is orthogonal to the sum of the two others, the second to the third, but `(c - 1) eps` alone is not orthogonal to `M_G`
(eps is orthogonal to the module of g by construction, not to that of G).
APPROXIMATIONS of v4, each with what it drops:
- A1, the blind draw. w is replaced by `sqrt(r2 - c^2) |eps_t| z_t L'`, independent of d, h, G and of the blocks after.
  Dropped: every cross term `<w, X>`. Size, OBSERVATION (point 210, added reading): `2 <o, w>` is -.57, -.32, -.82 % of
  the output error energy a group (rounding 3, GPTQ 3, container 1.0), same sign on 26 or 27 MLPs of 27; and at fourth
  order a cross term with the curvature of the blocks after (point 170 e), size not derived.
- A2, scalar memory. The canonical object is the matrix `C = <<eps',eps>> <<eps,eps>>^(-1)` and the Schur complement
  `<<eps',eps'>> - C <<eps,eps>> C'`; v4 keeps `c = tr <<eps',eps>> / tr <<eps,eps>>` and gives the fresh part the
  covariance shape of eps. Dropped: the anisotropy of the memory. Size: not on disk.
- A3, one map for all tokens and all scales: P is read at one scale and used at the displacement the law reaches.
  Size, OBSERVATION (P2c, section 4.2): the scalar kappa moves by 2 to 4 % between s = 0 and +-.25 and by 8 to 17 % at
  s = +-1, with a common odd slope `d ln kappa / ds = -.11 to -.14` on the three containers.
- A4, the ridge and the passage from train to validation windows. Size: the map explains .76 of |I|^2 on the probe's own
  windows (0.6B, .5 b/w, `theory10/resp`), and `1 - (1 + r2 - 2c) E_eps / E_I` = .70 on the assembled validation run
  (`duel/windows/truth_q_n0.5.npz`): .06 lost in the passage, two different weightings, an order of magnitude only.

### 1.4 THEOREM G (gauge): map and moments are coordinates of one vector
For ANY matrix A, `I = -A G + rho_A` with `rho_A = rho + (A - P) G`, and, because `<<rho, G>> = 0`,
    <<rho_A, rho_A>> = <<rho, rho>> + (A - P) <<G,G>> (A - P)'.
Proof: substitution, and Pythagoras in the module. QED.
Only the vector I is intrinsic; `(P, c, r2)` are its coordinates in the frame "module of G, then eps". Consequences:
- With `u = (A - P) G`: `rho_A = rho + u`, and `<-A G, rho_A> = -|u|^2 - <P G, u>`. In the least-squares gauge, and only there,
  the residual is orthogonal to the map's output. A law that DRAWS its residual blindly is therefore exact in energy
  only in that gauge: with another map A and the true moments of `rho_A` it states `|A G|^2 + |rho_A|^2 = |I|^2 + 2 |u|^2 +
  2 <P G, u>`. The blind draw and the least-squares map belong together.
- The four laws of points 218 and 220, as vectors (A = a computed map, P = the probe's):
      probe map, probe moments (v4):        -P G + rho               = I
      computed map, probe moments ("cf"):   -A G + rho               = I - u        (a coherent vector added, the same on every draw)
      probe map, computed moments ("Q"):    -P G + a draw like rho_A  = I with a fresh energy too large by |u|^2
      computed map, computed moments (v5):  -A G + a draw like rho_A  = I with the cross term -2 |u|^2 - 2 <P G, u> lost
  None of the three others is v4 with one family swapped: each swap moves the piece u between the mean, the noise and
  a cross term. This is why "a map from one source with moments from another is worse than either law" (points 220,
  227) is a property of the decomposition and not an artefact, and why the table of point 220 cannot add up: the
  columns are not independent families, they are three coordinates of one vector read in two frames.
- OBSERVATION, the identity on the stored numbers (*computed*, `M1/out/c5.txt`, from the `dist` rows of
  `theory10/resp/windows/*_R2.npz`): `rel_dist^2 x (share explained by the probe)` against `left_by_map - left_by_probe`, MLP
  medians: .0405 for .0356 and .0405 for .0380 (containers, map from first derivatives), .0423 for .0385 and .0409 for
  .0374 (GPTQ), .1495 for .1493 (rounding 3 bits x1.25). The piece is 4 % of |I|^2 on the containers, where the whole
  fresh part is 6.5 to 12 % of |I|^2 (truth files): a third to two thirds of the fresh energy.
- NOT EXPLAINED, and said plainly: the signs and the sizes of the hybrids' KL errors. By energy alone, `<P G, u>` being
  small (the stored slopes of A G on P G are 1.00 to 1.01), the four laws order as v4 <= cf, Q <= v5; the KLs read on the .5 b/w container of the 0.6B are cf -16.3, v5 -7.6, v4 -7.5, Q +2.6
  (point 218). And with the second-order map the piece is four times smaller (.004 to .012 of |I|^2 off the
  roundings) while the "cf" error stays (-14.8, point 227). So the hybrids' loss is not the energy of the piece: it is
  how the coherent vector u stands against the transported error over 54 groups, which is the dynamics. I first
  wrote this consequence as "counted twice against counted nowhere"; that was wrong and is withdrawn.
- What "simpler parametrisation" can and cannot mean. `(P; c, f = r2 - c^2)` has no redundancy (the third energy,
  `1 + r2 - 2c`, is a function of the two others, point 170 b). It has a gauge freedom: any A does, with its own moments.
  The least-squares P is the gauge that leaves the least energy to the moments. Fewer numbers come from the structure
  of the coder (section 2), not from a change of variables: in each class, two of the three are functions of the
  original model.

## 2. The structure of P, class by class

### 2.1 (a) Whole-neuron removal in a gated MLP: THEOREM A
The MLP is `F(x) = W_d a(x)`, `a(x) = act(W_g n(x)) * (W_u n(x))` in R^N, n the normalisation. Pi = the coordinate
projector on the removed neurons.
THEOREM A (pure mask). If `Fhat(x) = W_d (1 - Pi) a(x)` then for every x, `E(x) = -W_d Pi a(x)`, and for every d
    I = -G_r,     G = G_r + G_k,     G_r = W_d Pi Da,   G_k = W_d (1 - Pi) Da,   Da = a(h + d) - a(h),
with no remainder and no order: minus the interaction is the part of the ORIGINAL finite response carried by the removed
neurons. Let `S_r = <<G_r,G_r>>`, `S_k = <<G_k,G_k>>`, `S_rk = <<G_r,G_k>>`, `S = <<G,G>>`. Then
    P = (S_r + S_rk) S^(-1)                                                   (always).
Under hypothesis H, `S_rk = 0` (the removed and the kept parts of the response are uncorrelated in the stream):
    P = S_r S^(-1) = S^(1/2) T S^(-1/2),     T = S^(-1/2) S_r S^(-1/2),     0 <= T <= 1,     1 - T = S^(-1/2) S_k S^(-1/2),
    <<I,I>> = S_r = S^(1/2) T S^(1/2),       <<rho,rho>> = S_r - S_r S^(-1) S_r = S_r S^(-1) S_k = S^(1/2) (T - T^2) S^(1/2).
Proof. `E = -W_d Pi a` is the definition; I and G follow by difference. `<<I,G>> = -<<G_r, G_r + G_k>>`, hence P. Under H,
`S = S_r + S_k`, so T and 1 - T are positive and sum to 1. `<<rho,rho>> = <<I,I>> - P S P'` (Pythagoras) `= S_r - S_r S^(-1)
S_r = S_r S^(-1) (S - S_r)`. QED.
Reading.
- P is the Wiener filter that extracts the removed part from the whole response, and what it leaves has for covariance
  the parallel sum `S_r : S_k = (S_r^(-1) + S_k^(-1))^(-1)`, the error of that filter. Lost response and unexplained
  interaction are the first and second moment of ONE operator T, as the mean p and the variance p (1 - p) of a
  Bernoulli variable. Everything is computed from two D x D Grams of the ORIGINAL model along d.
- When is P a scalar, a projector, anisotropic. Scalar attenuation `tau 1`: if and only if `S_r = tau S`, the removed
  neurons write in the same directions as the kept ones, in proportion. Projector: if and only if `S_r S^(-1) S_k = 0`,
  that is `ran S_r` and `ran S_k` meet only at 0: removed and kept neurons write in complementary subspaces of the
  stream (impossible exactly when each set spans R^D, the usual case with N = 3 D). Otherwise anisotropic: the
  eigenvalues of T are the generalised eigenvalues of the pair (S_r, S), anywhere in [0, 1].
- Scalar shadow, with or without H: `-<I,G> = <G, G_r>` and `|I|^2 = |G_r|^2`, so `chi = <G, G_r>/|G_r|^2 = 1 + <G_k, G_r>/
  |G_r|^2`. `chi = 1` is the trace of H; then `iota = kappa`, and the part of I that no SCALAR multiple of G explains is
  `kappa (1 - kappa) |G|^2`, at most a quarter of the response energy. The matrix P explains more: by Jensen,
  `|rho|^2 = tr S (T - T^2) <= kappa (1 - kappa) |G|^2`, and the gap is the variance of the spectrum of T under the
  weights of S.
- What P depends on: the mask (which neurons), the weights (W_d), and the perturbation received ONLY through the second
  moments of the response it causes in the original model (S_r, S_k). Not on its size at first order. Nothing of a
  coded weight.
- Hidden-space form and GENERIC POSITION. With `C = <<Da,Da>>` (N x N) and the isometry `V = C^(1/2) W_d' S^(-1/2)`, if C
  commutes with Pi then `T = V' Pi V`: the compression of the mask projector to the D-dimensional subspace `ran V` (the
  row space of `down`, whitened by C); its eigenvalues are the squared cosines of the principal angles between that
  subspace and the removed coordinates. THEOREM in the free limit (classical: free compression of a projector, the
  MANOVA or Wachter law; quoted from memory, for the bibliographer to check): if `ran V` is in generic position with
  respect to the mask and S is isotropic, T has mean tau, spectral variance `alpha tau (1 - tau)` with `alpha = D/N`,
  support `[(sqrt(tau (1-alpha)) - sqrt(alpha (1-tau)))^2, (same with +)^2]`, and the matrix map explains the share
  `alpha + (1 - alpha) tau` of |I|^2. For alpha = 1/3 and tau = .32 the spectrum spreads from 0 to .88: anisotropic is
  the rule, and a scalar attenuation needs a very wide hidden layer (alpha to 0). Checked on a toy (`M1/out/toy.txt`:
  chi .9997, explained .6442 for .6412, variance .0839 for .0828, residual over `tr S (T - T^2)` .9995; with unequal
  neuron energies the explained share rises to .92: few strong neurons make T nearer a projector).
- OBSERVATION (spectra of the stored maps, section 4.5): on the shipped 1.0 b/w containers the eigenvalues of P have
  real parts from -.09 to .92 (0.6B) and to .98 (SmolLM2), with the quantiles of the free compression at the same
  mean. P is neither a scalar (the spectrum would be a point) nor a projector (two points): it is the generic case.

THEOREM A' (mask with a least-squares refit of `down`). Let `down` be refitted on the kept activations of the clean
stream, `What_d = argmin | What (1 - Pi) a(h) - W_d a(h) |^2`. Then `Fhat(x) = W_d (1 - R) a(x)` with
    R = Pi - Pi B (1 - Pi),   B = C_a,rk C_a,kk^(-1)   (C_a = <<a(h), a(h)>>, r = removed, k = kept),
`R^2 = R`, and `R C_a = diag(0, C_a,rr - C_a,rk C_a,kk^(-1) C_a,kr)` is symmetric: R is the projector on the removed
coordinates that is orthogonal for the metric `C_a^(-1)`. So `E(x) = -W_d R a(x)` for every x: still a fixed linear
readout of the original activation field, and Theorem A holds with `G_r = W_d R Da`, `G_k = W_d (1 - R) Da`.
Proof. The normal equations give `What_d (1 - Pi) = W_d (1 - Pi) + W_d Pi B (1 - Pi)`, hence R. `Pi (1 - Pi) = 0` gives
`R^2 = R`; the block computation gives `R C_a`. QED.
The refit is orthogonal in the geometry C_a of the clean activations; the increments live in the geometry C. If C were
proportional to C_a the refit would give back on the response exactly what it gives back on the clean output. It does
not have to: the refit is tuned to one Gram and judged on another.

IDENTITY (real containers: mask, coded kept neurons, shipped `down`). With `f = J_F d` the first-order response,
`f_k` its kept part with the original weights, `f_g` the kept part with the CODED gate and up and the original `down`,
`f_q` the coded MLP's response:
    kappa = 1 - <f, f_q>/|f|^2 = kappa_mask + (1 - kappa_mask) lambda_kept + delta_down,
    kappa_mask = <f, f_r>/|f|^2,    lambda_kept = <f, f_k - f_g>/<f, f_k>,    delta_down = <f, f_g - f_q>/|f|^2.
`lambda_kept` is the lost response of the kept neurons' own coder (class (b) inside the kept block); `delta_down` is what
the shipped `down` gives back (negative) or takes (positive). Checked to 1e-5 on the three containers (`M1/out/p1.txt`).
OBSERVATION, why .27 is read .32 (point 212; *computed* from `theory10/direction/d/k_*.npz`, medians over 27 MLPs):

| container | kappa_mask | (1 - kappa_mask) lambda_kept | delta_down, shipped | kappa read | a closed-form refit would give back |
|---|---|---|---|---|---|
| 0.6B, 1.0 b/w | .266 | .046 (lambda_kept .063) | -.002 | .321 | .033 |
| 0.6B, .5 b/w | .502 | .027 (lambda_kept .053) | -.027 | .500 | .048 |
| 1.7B, 1.0 b/w | .279 | .045 (lambda_kept .070) | -.005 | .330 | .028 |

So .27 is the projection part alone. The kept neurons are coded and answer 5 to 7 % less; the shipped `down` gives
nothing back on the response at 1.0 b/w although a least-squares refit would give 3 points; at .5 b/w it gives back 2.7
points, which cancels the kept coder's loss: the agreement .502 for .500 is that cancellation (point 212 said "partly").
`lambda_kept` is not a constant of depth (.077, .057, .061 by thirds on the 0.6B at 1.0 b/w; .028 on the last MLP).

### 2.2 (b) Additive weight error: THEOREM B
`Fhat = F` with weights `W_m + Delta_m` (m = down, up, gate; q, k, v, o in attention).
THEOREM B. (i) `E(x) = Phi_x[Delta] + R_2(x)`, with `Phi_x = dF/dW` at x, linear in Delta, and for the gated MLP
    Phi_x[Delta] = Delta_d a(x) + W_d [ act(z) * (Delta_u n) + act'(z) * u * (Delta_g n) ],   z = W_g n(x), u = W_u n(x),
    R_2 = Delta_d [ act(z) * Delta_u n + act'(z) u * Delta_g n ] + W_d [ act'(z) (Delta_g n)(Delta_u n) + (1/2) act''(z) u (Delta_g n)^2 ] + O(Delta^3).
So at first order in the weight error and for EVERY displacement d, `I = (Phi_(h+d) - Phi_h)[Delta]` is linear in Delta, and
`iota = |I|^2/|G|^2` is quadratic in the size of Delta.
(ii) Unbiased coder. `<<I,G>>` is, at first order, a sum of bilinear forms in (Delta_m, W_m), such as `Delta_d C W_d'`. Call
the coder unbiased when they vanish in mean (exactly for a dithered or stochastic rounding; up to the sampling
fluctuation for rounding to nearest on an unclipped grid, and for GPTQ's feedback on such a grid, in its own metric).
Then the mean of `<<I,G>>` over the coder is zero at first order: P is a zero-mean random matrix and the scalar lost response is `kappa = O(|Delta|^2)`,
carried by R_2 (the mean of `(1/2) act''(z) u (Delta_g n)^2` is a smoothing of the gate).
(iii) Biased coder (BIAS COROLLARY). Write `Delta_m = -lambda_m W_m + Delta_m^perp`, `lambda_m = -<Delta_m, W_m>/|W_m|^2`,
with `Delta^perp` as in (ii). F is homogeneous of degree 1 in W_d and in W_u, so
    P = (lambda_d + lambda_u) 1 + lambda_g Theta_g + P^perp,       kappa = lambda_d + lambda_u + theta_g lambda_g + O(|Delta|^2)
(to first order in the lambdas; for down and up alone the exact factor kept is `(1 - lambda_d)(1 - lambda_u)`),
`Theta_g` the regression on G of the derivative of the response in the log-scale of the gate (`theta_g` its scalar, about
1 for SiLU: 1.146 on the toy). Down and up shrinks are EXACT scalar attenuations.
(iv) CENTROID COROLLARY. If the coder's scale is chosen by least squares for a fixed assignment (one step a row
minimising the row's error; a scaled sign; any Lloyd-Max or k-means codebook), then `<Delta, What> = 0`, hence
`lambda = |Delta|^2/|W|^2`: the lost response of the matrix equals its relative weight error. An unbiased coder with the
same noise would lose nothing and keep the noise; rescaling a centroid coder by `1/(1 - lambda)` removes the lost
response and multiplies the noise energy by `1/(1 - lambda)`. This is the Bussgang decomposition of a quantizer (gain
plus uncorrelated distortion; classical, quoted from memory).
(v) Kernel. For a white error, rows independent with variance sigma_m^2: mean over the coder of `<<E(x), E(y)>>` =
`sum_m sigma_m^2 K_m(x, y)`, with, token by token,
    K_down = <a(x), a(y)> 1_D,   K_up = <n(x), n(y)> W_d diag(act(z_x) act(z_y)) W_d',   K_gate = <n(x), n(y)> W_d diag(act'(z_x) u_x act'(z_y) u_y) W_d'.
The raw memory and energy are `sum tr K(h, h+d) / sum tr K(h, h)` and `sum tr K(h+d, h+d) / sum tr K(h, h)`: one object, the
tangent kernel of the ORIGINAL block weighted by the coder's variances (point 164 has the statement; the explicit
forms and "exact in d" are what is added). For `down` alone, `r2 = |a(h+d)|^2/|a(h)|^2`: point 212's "sign of the slope =
sign of the change of the activations' energy" is the first derivative of this, and the formula needs no expansion in d.
(vi) Visible share. For a white error on `down`, `E |P G|^2 / E |I|^2 = tr(V' C V)/tr C`, equal to `alpha = D/N` when C is
isotropic: a D x D map on the stream cannot see more of an N-dimensional error than the share the row space of `down` shows.
Proof. (i) Taylor in Delta at fixed x. (ii) `<<I,G>>` is linear in Delta at first order and G does not contain Delta. (iii)
homogeneity: `F` with `(1 - lambda) W_d` is `(1 - lambda) F`, same for W_u; the gate by the chain rule. (iv) the derivative
of `|W - s q|^2` in s at the optimum is `-2 <W - s q, q> = 0`. (v) expectation of the squares in (i), cross terms vanish.
(vi) `<<I,G>> = Delta_d C W_d'`, `E |Delta_d X|^2 = sigma^2 D |X|^2` for any fixed X. QED.
Checked on a random gated MLP (`M1/out/toy2.txt`): unbiased, kappa = +.0004 and +.0043 for a relative noise of .01
and .04 a matrix; biased, kappa = .090 for `(2 + theta_g) lambda` = .094 (lambda .03) and .291 for .315 (lambda .10);
`iota / noise` = 3.33, 3.41 (three matrices).
OBSERVATIONS on disk (*computed*, section 4): kappa = .007, .010, .002, .009 on MLPs for min-max rounding and GPTQ;
`iota` proportional to the squared step to 2 %; the matrix map explains .31 of |I|^2 for GPTQ (alpha = .33 and .375).
When is P what: for an unbiased coder P is NOT an attenuation at all. It has no scalar part (kappa about .01) and yet
explains .31 to .49 of |I|^2 as a matrix: the coded group's response is the original's sheared by a fixed random map of
relative size about sqrt(.4 iota), not shrunk. "Lost response" is the right name only for the part of P that has a sign.

### 2.3 (c) A refitted output matrix: THEOREM C
THEOREM C. Let the output matrix of a coded group be refitted by least squares on the clean stream against the original
output, over all D x K matrices, no ridge, on the windows where the Grams are taken: `Fhat(h) = What phi(h)` with
`What = <<g, phi>> <<phi, phi>>^(-1)`, phi any coded features. Then `ghat = Pi_phi g`, `<<e, ghat>> = 0`, and with
`S_e = <<e,e>>`, `S_g = <<g,g>>`:
    Q = S_e S_g^(-1) = S_g^(1/2) T_0 S_g^(-1/2),    T_0 = S_g^(-1/2) S_e S_g^(-1/2),  0 <= T_0 <= 1,     <<eps,eps>> = (1 - Q) S_e = S_g^(1/2) (T_0 - T_0^2) S_g^(1/2),
`-<e,g> = |e|^2`. The clean map Q and the covariance shape of the clean residual are both functions of S_e and S_g: the
fitted `Q` and the fitted shape `L L'` of v4 are one operator, with no commutation assumed.
Proof. e is orthogonal to the module of phi, which contains ghat; `<<e,g>> = <<e, ghat - e>> = -S_e`; Pythagoras. QED.
Checked to 1e-14 on the toy. For the shipped containers the refit has a dose (1 on 13 blocks, .5 on 11, 0 on 4, point
151), so the identity is approximate there; the journal's `c1 = +.07, +.03` (point 149) is this orthogonality, and point
149 already showed that it is a correlate of a low joint KL, not its cause. Nothing new is claimed on it.
On the displaced stream Theorem C does not carry over: the refit is optimal for the clean Gram (Theorem A').

### 2.4 Summary: what P is, and what it depends on
| class | E as a field | P | scalar kappa | what P depends on | memory and energy |
|---|---|---|---|---|---|
| mask | `-W_d Pi a(x)`, exact | Wiener filter `S_r S^(-1)` of the removed part, anisotropic, 0 <= T <= 1 under H | removed share of the response, .27 and .50 | mask, W_d, Grams S_r and S_k of the ORIGINAL response | two-point function of the original removed activations through `W_d Pi` |
| mask + least-squares refit | `-W_d R a(x)`, exact | same with the oblique projector R | smaller by what the refit gives back | also the clean Gram C_a | same through `W_d R` |
| additive, unbiased | `Phi_x[Delta]`, first order | zero-mean matrix, visible share of Delta | `O(relative weight error)`, .002 to .011 | Delta, the weights, the increments | tangent kernel of the original block, weighted by the coder's variances |
| additive, biased | same | `(lambda_d + lambda_u) 1 + lambda_g Theta_g` + the above | the weight-space bias | the coder's bias, read on the weights | same |
| real container | mask field + additive field on the kept block | sum of the two | `kappa_mask + (1 - kappa_mask) lambda_kept + delta_down` | all of the above | sum |

### 2.5 Two questions of the main session, answered plainly
(1) THE MASK THEOREM, ITS EXACT HYPOTHESES, AND RANDOM WEIGHTS.
- "A deletion with nothing else changed" is: `Fhat(x) = W_d (1 - Pi) a(x)`, the SAME gate, up and down weights on the kept
  neurons, the removed columns of down set to zero. For that coder Theorem A's first line (`I = -G_r`) has no hypothesis at
  all: any weights, trained or random, any activation, any normalisation in front, any displacement, any size.
- Hypothesis H (`S_rk = 0`) is needed only for the closed forms `P = S_r S^(-1)` and `S_r S^(-1) S_k`; without it
  `P = (S_r + S_rk) S^(-1)` and everything is still computed from the original model. OBSERVATION: the trace of H holds
  to 3 to 5 % (P1). The matrix form of H is not checked (the cross Gram is not on disk).
- What the rest of a real container adds, exactly (identity of 2.1): the kept neurons' own coding, `(1 - kappa_mask)
  lambda_kept` = +.046, +.027, +.045; the shipped down, `delta_down` = -.002, -.027, -.005. In energy the additions are
  larger than in response: `iota - kappa` = .06, .05, .11 (a coder inside the kept block adds interaction energy that
  carries little lost response), which is why chi falls from 1.03 to .80, .89, .70.
- Does it hold for random weights? YES. For a pure deletion the statement "the interaction is minus the lost response,
  and the lost response is the removed neurons' part of the original response" is algebra. So the success of "the lost
  response predicts under 1 bit" (points 226, 230, 232) is, for the mask part, .266 of .321 at 1.0 b/w and the whole
  at .5 b/w by cancellation, a consequence of DELETION, not a fact about trained language models. With random weights
  the same accounting holds, and generic position holds by construction.
- What is NOT automatic, and is where a trained model enters: (a) the VALUE of kappa at a given rate: with equal
  neurons, removing .516 of them removes .516 of the response; the trained 0.6B loses .266 because half the neurons
  carry a quarter of the response (point 212, K2); (b) how much of `-G_r` a token-independent map catches: the scalar
  catches the share kappa (.27 to .50), the matrix `alpha + (1 - alpha) kappa` in generic position, .47 and .58 read
  held out on the shipped containers (`rot/fit`, R1) and .76 on the probe's own windows at .5 b/w; (c) what `(1 - P) G`
  does to the KL through the blocks after, which is the dynamics. The law's claim under 1 bit should therefore be
  worded on (a) and (c), and its test on random twins should be expected to PASS for the accounting part: a pass
  there is no evidence for a property of LLMs.
(2) WHAT THEOREM B LEAVES OF THE MEASURED INTERACTION AT 3 BITS.
- It does not make the interaction small. It makes it zero-MEAN: kappa = .007 to .010 at 3 bits. Its energy is
  `iota |G|^2` with `iota` = .166 on MLPs and .26 on attentions (0.6B, 3 bits, step x1), .385 at step x1.5: against
  the clean error, `|I|^2/|e|^2` = .71 at the real displacement (`q_r3`, MLPs). Most of the 3-bit error field is
  REPLACED between the clean and the damaged stream.
- Does `iota` proportional to the squared step predict it? Its SIZE, yes: from the 6-bit arm alone, `iota` at 3 bits
  x1.5 is predicted .378 for .385 read (0.6B MLPs, -2 %), .172 for .163 (SmolLM2, +6 %, a saturated arm), and Llama's 4
  bits from its 5 bits .056 for .057. In attention the same rule is 33 and 37 % too high at 3 bits (the softmax
  saturates). On the residual, `1 + r2 - 2c` over the squared step reads 62, 55, 51 at 6, 5, 4 bits and 38 at 3 bits
  x1.5 (medians of c and r2 of the truth files, approximate): proportional up to 4 bits, saturating at 3.
- Its EFFECT on the KL, no. The regime table's 22.7 % (interaction dropped), 11.5 (with the map), 8.4 (with memory
  and energy) at 3 bits is not a function of iota: at 4 bits x1.53 the interaction is already half the residual's
  energy (c = .80, r2 = 1.12) and dropping it costs 4 %. What decides is how the replaced part stands against the
  rest: r2 - 1 (nearly conserved under rounding: Theorem B (v) gives `|a(h+d)|^2/|a(h)|^2` for down) and c (the
  kernel's off-diagonal), plus the cross terms with the transported error. Theorem B gives both as closed forms in
  the ORIGINAL model at the displaced stream; I could not evaluate them (no model). And the half of the gain that
  the map brings at 3 bits (22.7 to 11.5) is not a lost response: it is the zero-mean matrix P, a shear of the
  response that explains .38 of |I|^2 held out (`rot/fit`, r3), near the visible share alpha = .33 of (vi).
- So at 3 bits: size predicted, sign predicted (none), matrix share bounded, effect on the KL NOT predicted here.

## 3. Bounds on what "I = -P G" leaves out: THEOREM R
R1, IDENTITY (any coder). `|rho|^2 = |I|^2 - |P G|^2 = sum_t w_t |(P_t - P) G_t|^2`: the remainder is the dispersion of the
tokenwise operator around its mean. With a scalar map: `(iota - kappa^2) |G|^2`. All three numbers are read on one probe.
R2, THEOREM (mask, hypothesis H). `<<rho,rho>> = S_r S^(-1) S_k <= S_r`, `<= S_k`, `<= S/4` (order of positive matrices), so
    |rho|^2 <= min(kappa, 1 - kappa, 1/4) |G|^2,      and by Jensen      |rho|^2 <= kappa (1 - kappa) |G|^2,
with equality in the last one if and only if T is scalar on the support of S. Computed from the original model and
the mask only. Without H: `|rho|^2 = tr S_r - tr (S_r + S_rk) S^(-1) (S_r + S_rk)'`, same inputs.
Proof. The parallel sum of two positive matrices is below each; `T (1 - T) <= 1/4`; `tr S T (1 - T)` is the mean of
`lambda (1 - lambda)` under the probability weights `<v_i, S v_i>/tr S` on the eigenvectors of T, whose mean of lambda is
kappa; `x (1 - x)` is concave. QED.
R3, THEOREM (white error on down, first order). `E |rho|^2 = (1 - tr(V' C V)/tr C) E |I|^2`, at least the share of the
hidden increments' variance that the row space of down does not show: `1 - alpha` when C is isotropic. A stream-side
map, whatever its form, leaves two thirds of such an interaction when N = 3 D. (For errors on gate and up the error
enters through the D-dimensional input, and more can be seen: not bounded here.)
R4, APPROXIMATION (the first order in the weight error). `R_2` in Theorem B (i) has energy of relative order the relative
weight error delta of ONE matrix (each of its terms is a first-order term with one more factor Delta). *Estimated*,
not read on the weights: a min-max grid on groups of 128 Gaussian weights has a range of 5.4 standard deviations, so
`delta = 2.4 (m/(2^b - 1))^2`: .05 at 3 bits, .11 at 3 bits x1.5, .27 at 2 bits. The linear theory is safe at 4 bits
and more, strained at 3, broken at 2. Consistent with it: `iota / (m/(2^b-1))^2` = 8.3 on the 0.6B for 3.3 x 2.4 = 7.9,
where 3.3 is the toy's `iota / delta` for three white matrices (post hoc, one coincidence, not a test).
What blocks more. (a) For a general coder no bound on the dispersion of P_t follows from quantities of the original
model: one needs the coder's field. (b) The bound that matters for the law is not on `|rho|^2` but on the cross terms
the blind draw drops (A1); they involve the blocks after and I have no bound. (c) For attention the Jacobians act on
whole sequences and Theorem A has no analogue here. CONJECTURE: for real containers `iota - kappa^2 <= 1/4 + iota_kept`,
with `iota_kept` the kept coder's own interaction; read: .28, .30, .33 for a mask value of .19 to .25.

## 4. Checks against the arrays (*computed*; scripts in `M1/code`, outputs in `M1/out`)
Token-normalised sums (over |h|^2), position 0 out, massive positions kept, 32 windows, medians over the 27 MLPs of
blocks 1 to 27 unless said. The plain weighting gives the same verdicts (`out/p2_plain.txt`, `out/p1.txt`).

### 4.1 P1: the mask alone (`theory10/direction/d/k_*.npz`; `code/p1.py`, `out/p1.txt`, `out/p1_*.csv`)
| container | chi_Pi median (min, max) | in [.85, 1.15] | kappa_mask | `|f_r|^2/|f|^2` | corr(kept, removed) | unexplained over kappa (1 - kappa) |
|---|---|---|---|---|---|---|
| 0.6B 1.0 b/w | 1.037 (1.008, 1.107) | 27 of 27 | .266 | .260 | +.022 | .952 |
| 0.6B .5 b/w | 1.026 (1.011, 1.145) | 27 of 27 | .502 | .489 | +.028 | .945 |
| 1.7B 1.0 b/w | 1.053 (1.013, 1.423) | 26 of 27 | .279 | .264 | +.033 | .930 |
P1a and P1b HOLD. The kept and the removed parts of the response are nearly orthogonal (correlation +.02 to +.03,
always positive: a small common push). The unexplained part of a mask is the Bernoulli value within 5 to 7 %.

### 4.2 P2: kappa, iota, chi at the real displacement (`theory10/direction/d/<arm>.npz`; `code/p2.py`, `out/p2.txt`)
MLPs, first order then s = 1, -1, .25, -.25:
| arm | kappa | iota | chi | flatness `|kappa(s)/kappa_1 - 1|` at 1, -1, .25, -.25 |
|---|---|---|---|---|
| 0.6B container 1.0 | .321, .273, .352, .310, .327 | .380, .335, .432, .365, .394 | .805, .798, .808, .804, .807 | .165, .119, .038, .030 |
| 0.6B container .5 | .500, .419, .554, .490, .516 | .548, .467, .587, .533, .559 | .893, .884, .900, .894, .894 | .158, .077, .033, .020 |
| 1.7B container 1.0 | .330, .285, .363, .320, .340 | .439, .419, .504, .427, .450 | .709, .692, .722, .706, .712 | .113, .094, .032, .028 |
| 0.6B rounding 3 | .009, .007, .010, .009, .009 | .166, .165, .166, .165, .167 | .061, .044, .063, .057, .064 | |
| 0.6B GPTQ 3 | .011, .010, .009, .011, .011 | .130, .125, .137, .129, .132 | .079, .082, .066, .080, .073 | |
| 1.7B rounding 4 | .002, .002, .002, .002, .002 | .036, .035, .035, .036, .036 | .048, .043, .048, .048, .049 | |
| 1.7B GPTQ 3 | .010, .009, .009, .010, .010 | .138, .136, .138, .137, .138 | .070, .069, .067, .070, .070 | |
- P2a: .798 and .884 inside [.70, 1.10]; .692 outside by .008 on the 1.7B: FAILS by its rule, on one arm of three.
- P2b HOLDS on the four arms. P2c HOLDS on 12 cells of 12.
- Not predicted, read: chi is an invariant of the group. Over the five readings its range is .035, .023, .052 on the
  containers (medians over MLPs) while kappa and iota each move by 25 to 30 %: they move together, with one odd slope,
  `d ln kappa/ds` = -.137, -.133, -.114 and `d ln iota/ds` = -.131, -.129, -.090. Along the real inherited error the
  coded MLP loses LESS of the response than at first order, against it more.
- Attention (beside, no theorem): the product containers have kappa = .42 to .59 and chi = .84, .90, .78 at s = 1, the
  same class by this invariant; GPTQ's attention has kappa of both signs (-.028 to +.033).
- Raw error along the path (containers, MLPs): `c, r2` = (.35, .68), (.18, .57), (.29, .64) at s = 1 and (1.26, 2.39),
  (1.31, 2.66), (1.26, 2.42) at s = -1; slopes at 0, `dc/ds` = -.51, -.67, -.60 and `dr2/ds` = -1.01, -1.32, -1.19.
  To first order the clean error of a container is SCALED by `1 - s/2` or more along the inherited error. With
  `E = -L a` this is a statement on the original model: the removed neurons' output falls along d. Journal points
  177 to 181 and 212 have the slope; conjecture (1) is my reading of it and is not tested.

### 4.3 The interaction per unit of response is proportional to the squared step (`duel/windows/truth_*.npz`; `code/c3.py`)
`iota = E_I/E_G` at each arm's own true displacement, medians over groups, divided by `(m/(2^b - 1))^2`:
| model | 3 bits | 4 bits | 5 bits | 6 bits | t from, to |
|---|---|---|---|---|---|
| 0.6B MLP | 8.39 (x1.5) | 8.30 | 8.30 | 8.24 | .61 to .005 |
| 0.6B attention | 12.1 | 15.8 | 15.3 | 16.0 | |
| SmolLM2 MLP | 6.16 (x1.14) | 6.48 | 6.48 | 6.50 | 4.8 to .004 |
| SmolLM2 attention | 10.8 | 13.4 | 14.8 | 14.9 | |
| Llama-3.2-1B MLP (arms of the duel, already on disk) | | 5.70 | 5.58 | | |
Theorem B (i) on disk: a constant of the model to 2 % over a factor 110 in iota. Also flat in depth (0.6B rounding 3,
thirds: .160, .166, .165) and equal on the direction arms (`q_r3` .165 x 49 = 8.1; `b_r4` .035 x 225 = 7.9). GPTQ on
the same grid: 6.1 to 6.8 (0.6B, 3 and 4 bits). NOT frozen: I looked for it after Theorem B.

### 4.4 How much of I a matrix explains (`theory10/resp/windows/*_R2.npz`, key `dist`; `duel` truth; `code/c3.py`, `c5.py`)
| arm | probe's matrix, own windows, MLP | attention | held out, `rot/fit` R1, MLP | scalar map `kappa^2/iota` |
|---|---|---|---|---|
| 0.6B container .5 | .763 | .856 | | .376 |
| SmolLM2 container .5 | .806 | .888 | | |
| 0.6B container 1.0 | | | .473 | .22 |
| SmolLM2 container 1.0 | | | .579 | |
| 0.6B GPTQ 3 | .316 | .352 | .226 | .0008 |
| SmolLM2 GPTQ 3 | .309 | .483 | | |
| 0.6B rounding 3 (x1.25, x1.5; x1 held out) | .492, .474 | .597, .624 | .380 | .0003 |
| SmolLM2 rounding 3 | .446, .441 | .599, .586 | .327 | |
The matrix explains twice the scalar on containers: P is anisotropic. For unbiased coders the scalar explains nothing
and the matrix a third to a half: P is a zero-mean matrix. Generic position (2.1, 2.2 vi) gives .33 and .375 for a white
down error (GPTQ reads .32 and .31) and, crudely (*estimated*), .52 and .63 for the two 1.0 b/w containers (read .47
and .58 held out). Energy-weighted projector index at .5 b/w, `(matrix - scalar)/(1 - scalar)`: .61 (quartiles .57, .64); it is
above alpha because it weights the directions of large response and includes the kept coder; the unweighted
spectrum (4.5) is at alpha.

### 4.5 Spectra of the stored maps (`rot/fit/*.pt`; `code/spec.py`, `out/spec_*.csv`, `out/spec_*.txt`; expectation frozen 19:35)
`P = -Zp`, `Q = -Z`, ridge fits on 20 train windows of the assembled coded stream (about 20 tokens a dimension, not
corrected). Medians over MLPs of: mean of the real parts m, share of imaginary mass im, variance index pi, rms modulus,
quantiles 5, 25, 50, 75, 95 of the real parts, largest real part.
| arm, map | m | im | pi | rms | quantiles of Re | max |
|---|---|---|---|---|---|---|
| 0.6B container 1.0, P | .373 | .240 | .317 | .474 | -.015, .144, .335, .588, .842 | .922 |
| free compression, alpha 1/3, same mean (`code/wachter.py`) | .367 | 0 | .333 | | .011, .104, .325, .609, .837 | .906 |
| SmolLM2 container 1.0, P | .442 | .206 | .359 | .545 | .007, .189, .420, .705, .917 | .975 |
| free compression, alpha .375, same mean | .447 | 0 | .375 | | .025, .159, .428, .727, .923 | .970 |
| 0.6B container 1.0, Q (clean map) | .333 | .245 | .313 | .441 | -.029, .114, .295, .543, .811 | .900 |
| 0.6B rounding 3, P | .006 | .606 | | .155 | -.187, -.079, .010, .096, .187 | .303 |
| 0.6B GPTQ 3, P | .007 | .629 | | .129 | -.148, -.061, .009, .079, .155 | .202 |
| SmolLM2 rounding 3, P | .002 | .624 | | .138 | -.164, -.075, .005, .079, .158 | .203 |
| 0.6B container 1.0, attention, P | .700 | .078 | .364 | .759 | .159, .477, .813, .946, .981 | .990 |
| SmolLM2 container 1.0, attention, P | .746 | .097 | .607 | .839 | .013, .570, .946, .991, .998 | .999 |
- X2, X3, X5, X6 HOLD: an unbiased coder's map is a disc around zero (im .61 to .63; an isotropic disc gives 2/pi =
  .64), a container's map has a real spectrum between 0 and 1 (im .21 to .24, under half); the clean map Q has the same
  shape and a smaller mean than P on 25 MLPs of 27 and 29 of 31 (+.044 and +.025: the lost share of the response to
  an inherited error is larger than the lost share of the clean output, as selection on the clean output implies).
- X1 FAILS on one clause: only .55 of the eigenvalues have |Im| under .10 (I asked .85). The scatter around the real
  spectrum is larger than I allowed; the real parts themselves stay between -.09 and .92 (.98).
- X4 FAILS: pi = .317 and .359 for a window of [.35, .80]. I had bet ABOVE generic position; the spectrum is AT it
  (alpha = .333 and .375, ratios .95 and .96). Post hoc, the quantiles are those of the free compression with ONE input,
  the mean. So the shipped masks, chosen by output energy, are in generic position with respect to the row space of
  down. Status: OBSERVATION on two models, one rate, after the fact; the fit's own noise is not separated.
- The unweighted mean of the spectrum (.373) is above the energy-weighted kappa (.27 to .32): the directions where the
  response is large lose less.
- Attention containers pile their spectrum near 1 (median eigenvalue .81 and .95): the coded attention answers an
  inherited error in a subspace only. No derivation here.

### 4.6 The matched pair on the stored numbers (`code/c5.py`, `out/c5.txt`)
Theorem G's Pythagoras, `|rho_A|^2 - |rho_P|^2 = |(A - P) G|^2`, on the `dist` rows (map from first derivatives against
the probe's map; left = piece computed from `rel_dist`, right = difference of the two unexplained shares), MLP medians:
containers .0405 / .0356 and .0405 / .0380; GPTQ .0423 / .0385 and .0409 / .0374; roundings .1495 / .1493, .1619 / .1602,
.1599 / .1542, .1476 / .1370. The identity holds. With the second-order map the piece falls to .004 to .012 off the
roundings and the KL of the hybrid does not follow (point 227): see 1.4, not explained.

## 5. What does not hold
- The unification itself, outside deletion. For an additive coder the lost response (a bias, or nothing) and the pair
  memory and energy (a kernel) are two objects; a centroid coder ties them by one scalar relation only (`lambda` = the
  relative weight error).
- "P is a projector" and "P is an attenuation": both false on the data. Projector: the spectrum is spread over [0, .9],
  not on {0, 1}. Attenuation: the matrix explains twice the scalar on containers, and for unbiased coders the scalar
  part is zero while the matrix explains a third to a half.
- My P2a, on the 1.7B (.692 for .70), and my X1 and X4 on the spectra. X4 is the instructive one: nothing in the data
  says the trained masks are better aligned than random ones.
- The quarter bound for real containers: `iota - kappa^2` = .28, .30, .33, above 1/4, because of the kept coder.
- `lambda_kept` as a constant of the coder: it moves with depth (.077, .057, .061 by thirds; .028 on the last MLP).
- "The memory and the energy of a container are those of the original OUTPUT" (what law F assumes, and what Theorem
  A would give if the readout `W_d Pi` were generic with respect to the activation field along d): the removed
  neurons' output energy falls two to three times faster along d than the activations' energy (point 212: -1.03 for
  -.34, -1.35 for -.57). Generic position holds for the response (spectra) and fails for the levels. I did not
  derive why, and conjecture (1) is only a reading.
- Theorem G as an explanation of the hybrids' KL: it names what each swap moves; it gives neither the sign nor the
  size of the KL error, and the loss does not shrink when the mismatched piece does (1.4). My first wording of its
  consequence was wrong and is withdrawn (1.4).
- Flatness is not exact: the odd slope of kappa (-.11 to -.14 a unit of s) is real and v4's single map ignores it.
- Theorem C on the shipped containers: the refit has a dose, so `Q = S_e S_g^(-1)` is approximate there; not measured.
- No theorem for attention. Its containers behave as a projection class by chi and by spectrum; unexplained.

## 6. What I could not check
- Hypothesis H as a matrix statement (`S_rk = 0`), and the closed form `P = S_r S^(-1)` against the stored map: the
  Grams S_r, S_k are not on disk. One pass of the ORIGINAL model with the mask gives them (no coded weight).
- The memory and energy of a container from the original activations (Theorem A's last sentence): this is tonight's
  mask test, which I did not read.
- The kernels of Theorem B (v) at the real displacement, hence c and r2 of a rounding arm with no probe and no
  expansion in d: needs the original model at the displaced stream. This is the one thing Theorem B offers that the
  failed derivative laws (v5, V2) did not try: an expansion in the weight error, exact in the displacement.
- The bias of a coder on the weights (`lambda_m`), so P3 and the weights-only value of `lambda_kept`: no model loaded.
- `delta = 2.4 (m/(2^b-1))^2` (the range of a group of 128 weights): estimated for Gaussian weights, not read.
- Q against P in the energy weighting (the Gram does not hold g); only the unweighted means of the spectra (4.5).
- The effect of any of this on a KL: I ran no law.
- The classical results I quote from memory: the Bussgang decomposition and the centroid condition of a quantizer;
  the free compression of a projector (Wachter, MANOVA); the Wiener filter and the parallel sum. No web search made.
- Noise of the spectra: the maps are ridge fits on 20 windows; I did not refit with more.
- Conjecture (1). Test, one pass: remove from the real d its regression on the upstream clean outputs (the part a
  lost response makes) and read the slope of r2 again; dead if less than half the container's excess slope goes.

## 7. The predictions and their scores
| line | frozen | decided on | verdict | numbers |
|---|---|---|---|---|
| P1a, P1b, corollary | 19:22:17, sha256 b9205b15 | `direction/d/k_*.npz` | HOLD | 1.037, 1.026, 1.053; 27, 27, 26 of 27; .952, .945, .930 |
| P2a | same | `direction/d/<arm>.npz` | FAILS by the point, 1 arm of 3 | .798, .884, .692 for [.70, 1.10] |
| P2b | same | same | HOLDS | .007, .010, .002, .009 for .05; chi .044 to .082 for .25 |
| P2c | same | same | HOLDS, 12 of 12 | largest .165 for .20 |
| P3 (bias of a least-squares step) | same | needs a run | OPEN | |
| P4 (lambda_kept on an unopened family) | same | needs a run | OPEN | |
| X1 | 19:35:36, sha256 af675e5c | `rot/fit/*.pt` | FAILS on one clause of three | im .240, .206; m .373, .442; inside .545, .554 for .85 |
| X2 | same | same | HOLDS | m .006, .007, .002; im .606, .629, .624 |
| X3 | same | same | HOLDS | .240 against .606; .206 against .624 |
| X4 | same | same | FAILS | .317, .359 for [.35, .80] |
| X5 | same | same | HOLDS | im(Q) .245, .203; 25 of 27, 29 of 31 |
| X6 | same | same | HOLDS | .155 for [.06, .30] |
Seen before P1 and P2 were frozen: four values of `left_by_probe` (declared in PREDICTIONS.md). Not frozen, so
OBSERVATIONS only: 4.3 (iota and the squared step), 4.4, the invariance of chi, the free-compression quantiles of 4.5.
What I would freeze next, for a family never opened: P3; P4; iota over the squared step constant to 5 % from 6 to 4
bits on MLPs; the spectrum of a container's P at the free compression of its mean (variance index within 10 % of D/N).
