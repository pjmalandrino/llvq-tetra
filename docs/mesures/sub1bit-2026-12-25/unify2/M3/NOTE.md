# The four levels from the top down: what is a derivation, what is published, what is a gap

**1. Verdict.** The chain optimisation, propagation, outputs, decision can be written in one notation with ONE identity used N + 1 times (a norm turns an additive gap into a rotation: cosine kept, sine added). Two of its four links are identities, one is a class theorem with a closure assumption, and the last one, (alpha, b, Sigma) to KL and top-1, **does not close as the operator wrote it**: a Gaussian noise of the measured covariance errs by 4 to 6 points of four-token top-1 on running text (too many flips) and by 2 to 7 points on MMLU (too few), with the letters' KL 14 to 58 % too low (*computed*, section 7).
**2. Level 1, optimisation (definition).** `Q* = argmin over Q in C_B of K_mu(M, Q)` under `T_mu(M, Q) >= tau`; mu the target text is an argument of the cost, like the budget. No lattice, no quantisation in it.
**3. Level 2, propagation (IDENTITY, published; reading ours).** `d_(k+1) = d_k + J_k d_k + e_k + D_k d_k`: `J_k` the original group's path-averaged Jacobian, `e_k = E_k(h_k)` the coder's clean error, `D_k` the path-averaged Jacobian DEFECT of the coded group. The interaction is the single vector `D_k d_k`.
**4. Level 3, outputs (IDENTITY).** `zhat_t = cos(theta_t) z_t + sin(theta_t) P_S u_t`, theta_t the angle between clean and damaged final stream; and `alpha_S = sum_j phi_j (1 - q_j)`, the direct-logit-share weighted mean of the groups' kept answers. alpha, b, Sigma are moments of these.
**5. Level 4, decision (exact functional of the JOINT law of (z, zhat); APPROXIMATION once reduced to three moments).** Second order: `KL = (1 - alpha)^2 V_M / 2 + noise term + offset term`; the first term is paid to a contraction that changes no answer and is computable from the original alone (9 to 19 % of the letters' KL on the six 2-bit 4B arms, *computed*).
**6. The operator's question (one operator?).** Yes as an IDENTITY: lost response, memory and fresh energy are the three Gram-Schmidt coordinates of the one vector `D_k d_k` in the frame (original response `G_k`, coder's clean residual `eps_k`, the rest). No as a saving: three coordinates stay three numbers unless `D_k` has structure. For an idealised gap (independent of the token, isotropic) the structure exists and is one operator, the noise operator `T_rho`, `rho = cos(theta_k)`: memory = noise stability of the error field, energy conserved, lost response = regression of two spectra (THEOREM, section 2.5); for the real gap it breaks at first order (the odd term, journal 177 to 181).
**7. What decides the regime (THEOREM for a linear writer, section 2.4).** `kappa = (D + 1 - E) / 2`: the lost response is half the distortion plus half the energy lost. Unbiased noise: 0 at any level. Norm-preserving code: D/2. Least-squares code or deletion: D. So the interaction is first order when the defect is correlated with the Jacobian, whatever the damage: the journal's "type, not level" (point 206) is this identity. Removing the shrink of a least-squares code costs distortion `D / (1 - D)`: under 1 bit the lost response is the price of the rate, not an accident of deletion.
**8. Is alpha the accumulated lost response?** No. alpha loses by three causes: the coder's static loss of answer, the starvation of the original groups fed a damaged stream, the final norm. The lost response multiplies the second and REDUCES it: a group that is gone cannot be starved. That is why the transport alone gives .40 and .09 on the two containers where the truth is .66 and .44 and the lost-response walk .66 and .44 (*computed* here with a rank intercept).
**9. Prediction P2, hashed 19:18 before the arrays were read: HOLDS.** On running text the token's noise size is common to all coders (cross-family rank correlation .20 to .55, median .32), and a noise of size `s_arm g_t`, `g_t` read on the OTHER coder families, gives the four-token top-1 change within 1.2 points in mean against 4.9 for one size, and the four-token KL within 6.8 % against 15.5 (*computed*, 0.6B, one text, eight arms).
**10. Prediction P1, same hash: REFUTED.** On MMLU the shape of the letters' noise covariance is not the original's: cosine between AWQ and Tetra-type deviations .00 to .34 on the 8B, -.03 and -.15 on the 14B (kill line .30). The deviation is small (a tenth of the isotropic shape) and belongs to the encoding lineage.
**11. Prediction P3: half dead, half held.** Energy ratio of coded over original logits: 1.24 to 4.24 on the eight running-text arms (line [.85, 1.15]: KILLED, 0 of 8); .33 to .50 on the six 2-bit 4B arms and 1.01, .94 on AWQ (line held). The amplitude lost is not the shadow of the noise on either readout.
**12. Prediction P4, for a family never opened (not run):** unbiased noise, magnitude pruning and rank truncation at the SAME single-group error; kappa from the weights by line 7; transport right for the first, wrong by more than 60 % for the two others.
**13. What the dumps add (*computed*, post hoc).** Trained row scales cut the letters' noise by 12 to 21 % on four pairs of arms and do NOT restore the amplitude: it moves by -.020, -.037, -.040 on the three dclm pairs (4B, 8B, 14B) and by +.029 on the bare Tetra pair, around .5 to .7. The MMLU gain of row scales is a noise reduction; the lead of journal point 224 (amplitude restored) falls.
**14. Not ours:** the recursion and its remainder (2607.14630, 2608.08188), the rotation formula for scores (2609.11716 eq. 6), the margin model and the invariance of answers under a rescale (2608.06564), the square root (2610.00694), calibrate on the target (2608.21019). **Ours if it holds elsewhere:** the interaction read as a lost response and its class formula, the three-cause account of alpha, the separation of the token scale. **Gaps:** the closure on a task readout; any predictor cheaper than assembling; the sub-1-bit recipe, which the law does not explain.
**15. Labels.** IDENTITY, THEOREM, APPROXIMATION, OBSERVATION, CONJECTURE on every statement; numbers *measured* (others' runs), *computed* (my scripts on arrays on disk), *estimated*. No model loaded, no GPU, test split never read. Third mathematician, 2026-12-28.

---

## 0. Objects, one notation for the four levels

Network M: `h_0` the embedded input, `h_(k+1) = h_k + F_k(h_k)` for k = 0..N-1, a group `F_k` being the attention or the MLP of one block WITH its own pre-norm, `F_k(h) = f_k(nu(h))`, `nu(h) = sqrt(n) h / |h|` (RMS norm; its gain is put inside `f_k`). Output `z = U Gamma nu(h_N)` (final norm with gain Gamma, unembedding U), `p = softmax(z)`.
Transformation Q of the parameters: any map theta to theta-hat. It gives coded groups `Fhat_k`, the damaged stream `hhat_k`, the gap `d_k = hhat_k - h_k`, and `zhat`, `phat`.
Per group: `g_k = F_k(h_k)` the clean answer; `G_k(d) = F_k(h_k + d) - F_k(h_k)` the original's response; `E_k = Fhat_k - F_k` the error field; `e_k = E_k(h_k)`; `I_k = E_k(h_k + d_k) - E_k(h_k)` the interaction.
Inner products are pooled over the tokens of the target text mu and over channels; `t_k = |d_k|^2 / |h_k|^2`; `theta_k` the angle between `h_k` and `hhat_k` at a token.
Readout S: a candidate set at each token (the whole vocabulary; the original's four best tokens; four fixed letters). `C` centres over S. `R_S = C U_S Gamma` is the linear readout before the division by the norm.

## 1. Level 1: the general statement

**DEFINITION.** A budget is a function `cost(Q)` (bits, bytes, time) and a bound B; `C_B = {Q : cost(Q) <= B}`. A target is a law mu over (context, position) and a readout S. The two costs are functionals of the joint law of `(z_t, zhat_t)` under mu:
`K_mu(M, Q) = E_t KL(p_t || phat_t)`, `T_mu(M, Q) = P_t(argmax_S zhat_t = argmax_S z_t)`.
The problem: `Q* = argmin_{Q in C_B} K_mu(M, Q)` subject to `T_mu(M, Q) >= tau`. The operator's `f(targets[], existing, KL, top-1) = optimum` is this with `targets = (mu, S, B, tau)` and `existing = M`.
Three remarks, each with its status.
- IDENTITY (trivial). K and T depend on Q only through the fields `E_k` restricted to the segments `[h_k, hhat_k]` of mu's streams. Nothing else of the perturbation is visible. This is the whole content of "the propagation law is an input".
- OBSERVATION (journal 222, 223; published advice 2608.21019). mu is not a detail: a choice that lowered the KL by 15.5 % on WikiText-2 windows changed nothing on MMLU's prompts (four-letter KL -.1 %, se 1.2 %). A cost read on another text is another cost.
- IDENTITY. The constraint is not redundant with the objective: a uniform contraction of the logits raises K and leaves T (section 4.2). The two functionals differ at first order in (1 - alpha).

## 2. Level 2: propagation

### 2.1 The exact recursion (IDENTITY; PUBLISHED: 2607.14630 lemma 1, 2608.08188 eq. 11)
`d_(k+1) = d_k + G_k(d_k) + e_k + I_k`. Applied exactly it is the forward pass of the assembled model.

### 2.2 The Jacobian defect (IDENTITY, elementary)
For fields differentiable along the segment, `G_k(d_k) = J_k d_k` and `I_k = D_k d_k`, with
`J_k = int_0^1 DF_k(h_k + s d_k) ds`, `D_k = int_0^1 [DFhat_k - DF_k](h_k + s d_k) ds`.
*Proof.* Fundamental theorem of calculus on `s -> F_k(h_k + s d_k)` and on `s -> E_k(h_k + s d_k)`. []
So `d_(k+1) = (1 + J_k + D_k) d_k + e_k`. The coder enters through two objects only: a vector field read at the clean point, `e_k`, and an operator, `D_k`, the difference between the coded and the original group's derivative averaged along the gap. Appendix B of 2607.14630 writes `D_k d_k` as its remainder and calls it second order; that holds when the operator norm of `D_k` is small, and section 2.4 says when it is not.
A reading that follows at once (ours): **a calibration fits the VALUES of `Fhat_k` to those of `F_k` on the clean stream; the interaction is the misfit of their DERIVATIVES along the gap.** A refit can make `e_k` small and leave `D_k` of order one: the containers after the refit of `down` are that case.

### 2.3 One vector, three coordinates (IDENTITY; answers the operator's question)
Write the clean fit of the law, `e_k = -Q_k g_k + b_k |h_k| + eps_k`, and regress the interaction on the response, `I_k = -Q'_k G_k + iota_k`. Put `eps'_k = eps_k + iota_k` (the residual on the displaced stream, as V4.md defines it), `c_k = <eps_k, eps'_k> / |eps_k|^2`, `r2_k = |eps'_k|^2 / |eps_k|^2`. Then
`D_k d_k = -Q'_k G_k + (c_k - 1) eps_k + w_k`, `w_k` orthogonal to `eps_k`, `|w_k|^2 = (r2_k - c_k^2) |eps_k|^2`.
*Proof.* `iota_k = (c_k - 1) eps_k + w_k` is the orthogonal decomposition of `iota_k` on `eps_k`; `|eps_k + iota_k|^2 = c_k^2 |eps_k|^2 + |w_k|^2`. []
So the lost response, the memory and the fresh energy are the coordinate of `D_k d_k` along `G_k`, its coordinate along `eps_k`, and the squared length of what is left. v4/GRAM.md had the last two as a Gram matrix; the point added here is that the first one sits in the same frame and that the vector decomposed is one operator applied to the gap.
What this gives and what it does not.
- It gives the sizes (APPROXIMATION, first order in d). All three terms are linear in `|d_k|`; they differ by their coefficient. `|Q' G| = Q' gamma_k |d|` with `gamma_k = |G_k| / |d_k|` the original's response gain. `(c - 1) = <DE_k d, eps> / |eps|^2 = L/2`, half the first-order slope of the residual's energy (the "odd part of c equals half the odd part of r2 within 5 %" of journal 177 is this line), so `|(c-1) eps| = a_L (|eps|/|h|) |d|`. `|w| = sqrt(I2) |eps|`, about `1.7 (|eps|/|h|) |d|` with the journal's `I2 / t` near 3. The second and third carry the coder's own relative residual `|eps| / |h|` as a factor; the first does not. **The lost response is the only coordinate that does not vanish with the size of the coder's clean error.** The regime table of journal 226 (response indispensable under 1 bit, memory and energy worth 3 points at 3 bits, nothing at 4) is that ordering of coefficients.
- It does not reduce three numbers to one. A frame is not a theory. A reduction needs structure in `D_k`, which the next two subsections give in two cases.

### 2.4 The lost response of a linear writer from the weights (THEOREM, elementary; the classes are the content)
Let the group's last matrix be W (`down_proj`, `o_proj`), coded as `What = W + dW`, the rest of the group unchanged, and let `delta a` be the change of that matrix's input when the stream moves from `h_k` to `h_k + d_k`. Then `G = W delta a`, `I = dW delta a`. With `Sigma = E[delta a delta a']`, define
`D_Sigma = tr(dW Sigma dW') / tr(W Sigma W')` (distortion), `E_Sigma = tr(What Sigma What') / tr(W Sigma W')` (energy kept), `kappa_Sigma = -<I, G> / |G|^2` (scalar lost response).
**Theorem (polarisation).** `kappa_Sigma = (D_Sigma + 1 - E_Sigma) / 2`.
*Proof.* `|What delta a|^2 = |W delta a|^2 + 2 <dW delta a, W delta a> + |dW delta a|^2`; divide by `|W delta a|^2`. []
It is the identity `1 - c = I2/2 + (1 - r2)/2` of journal 170 one level down: the same polarisation, for the weights instead of the residual.
**Classes.**
1. Noise independent of W with mean zero (dither, Gaussian noise, a fine uniform grid): `E = 1 + D`, `kappa = 0` in expectation, whatever D. Fluctuation of order `sqrt(D / rank)`.
2. Norm-preserving code (`E = 1`; shape on a sphere, gain copied from the row's norm): `kappa = D / 2`.
3. Least-squares code (the reproduction is the conditional mean of its cell, or the row gain is fitted by least squares in the metric Sigma): `tr(dW Sigma What') = 0`, so `E = 1 - D` and `kappa = D`.
4. Deletion (`What = W Pi`, Pi a projector on the kept inputs): `kappa = tr(W (1 - Pi) Sigma W') / tr(W Sigma W')`, the removed inputs' share of the response, cross terms included. This is the formula of journal 212 (rank .95 to .98 over MLPs).
5. A signed update (fine-tuning delta, low-rank adapter BA): `kappa = -tr(BA Sigma W') / tr(W Sigma W')`, of either sign. A negative value is a GAINED response. No evidence here.
**Corollary 1 (the price of unshrinking).** Rescale a least-squares code of distortion `D_c` by `lambda`: `kappa(lambda) = 1 - lambda (1 - D_c)`, `D(lambda) = 1 - 2 lambda (1 - D_c) + lambda^2 (1 - D_c)`. The unbiased point `lambda = 1 / (1 - D_c)` has `kappa = 0` and `D = D_c / (1 - D_c)`.
*Proof.* `<What, W> = |What|^2 = (1 - D_c) |W|^2` in the metric Sigma; expand `|lambda What - W|^2`. []
At `D_c = .086` (the true Tetra set's mean energy per weight for a row rms of 1, *computed* by the first mathematician) the price is small: .094. At `D_c = .5` it is 1.0: the code that answers fully carries as much noise as signal. **Under 1 bit a lost response is what a low rate costs any least-squares code; it is not special to deleting neurons.** A row scale is the knob lambda: this is the weight-level form of the Wiener statement P9 of the first mathematician.
**Corollary 2 (rate).** For a Gaussian source and a code that meets the rate-distortion bound in the metric Sigma, `kappa(R) = 2^(-2R)`: .50, .25, .0625, .0156 at .5, 1, 2, 3 bits. OBSERVATION, two points, coincidence not excluded: the containers read .500 at .5 b/w and .321 at 1.0 b/w (*measured*, by_block_k.csv). The weights are not a Gaussian source and a container is not an optimal code, so this is a mark on the page, not a law.
**What the theorem does not cover.** (a) Sigma is the second moment of `delta a`, which needs the original group at the displaced stream; the closure `Sigma ~ H` (the calibration second moment, which every GPTQ loop already holds) is an APPROXIMATION, untested. (b) Readers (gate, up, q, k, v): their error is multiplied by quantities that move with d (the gain part, 55 to 71 % of an MLP's first-order term, journal 204); the formula then needs the Jacobian of what follows them and is no longer a statement on weights alone. (c) Post hoc consistency only: the kept neurons' coded gate and up add .046 and .027 to the mask's kappa (journal 212's table), that is 6.3 % and 5.4 % of the kept response, inside the band `[D/2, D]` of classes 2 and 3 for a code near 2 bits. I had the journal's medians when I wrote the band; it is not a prediction.

### 2.5 The pre-norm makes the gap a rotation; for an idealised gap the three coordinates are one operator
**IDENTITY.** `nu(h + d) = cos(theta) nu(h) + sin(theta) sqrt(n) u`, u the unit vector of the part of d orthogonal to h, theta the angle between h and h + d.
*Proof.* Write `d = a h + d_perp`; `h + d = (1 + a) h + d_perp`; divide by its length. []
Consequences, exact: a gap along h is invisible to every group (`J_k h_k = 0`) and to the readout; a group sees the gap through `(theta_k, u_k)` only; the natural state of the recursion is the angle, `tan^2(theta_k) = |d_perp|^2 / ((1 + a)^2 |h|^2)`.
**THEOREM (idealised gap).** Assume u is drawn uniformly in the orthogonal complement of h, independently of the token, and n is large enough for `nu(h)` to be treated as a standard Gaussian vector. Then `(nu(h), nu(h + d))` is a Gaussian pair of correlation `rho = cos(theta)`, and for any square-integrable field `phi`, `E[phi(nu(h + d)) | h] = T_rho phi`, the Ornstein-Uhlenbeck (noise) operator, which multiplies the Hermite component of degree p by `rho^p`. Hence, with `w_p(phi)` the share of `|phi|^2` in degree p:
- kept answer of the ORIGINAL group: `S_k(theta) = <T_rho f_k, f_k> / |f_k|^2 = sum_p rho^p w_p(f_k)`;
- memory of ANY coder: `c_k = sum_p rho^p w_p(eps_k)`, the noise stability of its residual field;
- energy: `r2_k = 1` (the displaced input has the law of the clean one), so the fresh energy is `1 - c_k^2`;
- lost response: `Q'_k = -<(1 - T_rho) E_k, f_k> / <(1 - T_rho) f_k, f_k>`, the regression of the error field's spectrum on the map's, each degree weighted by `(1 - rho^p)` (from `<I, G> = 2 <(1 - T_rho) E, f>` and `|G|^2 = 2 <(1 - T_rho) f, f>`).
*Proof.* Mehler's formula; the three lines are its first and second moments. []
For a linear map `c = cos(theta) = (1 + t)^(-1/2)`, for a product of two `(1 + t)^(-1)`: the two "closed nulls" of journal 163 and 164, measured on trained MLPs under an isotropic displacement (exponent 1.06 to 1.12). What is added here is only that the three quantities are matrix elements of ONE operator on two fields (`f_k`, `E_k`) and that the same rotation acts at the readout (section 3).
**Where it breaks (OBSERVATION, journal 164, 177 to 181).** Under the REAL gap the memory exponent is 2.2 to 5.9, `r2` leaves 1 with a sign that flips with the sign of d, and the departure is first order. The assumption that fails is independence: the real gap has a part that is a function of the token, `d = m(h) + nu`. The independent part acts through `T_rho` (even in d, energy kept); the token-tied part moves the input along a vector field and acts through `DE_k` itself (odd). So: **one operator for the part of the gap that is noise, one more for the part that is a function of the text.** The two-term reading `r2 - 1 = L s + Q s^2` of the journal is the trace of these two. Nothing here derives L.

### 2.6 The regime is set by the type of the perturbation (THEOREM 2.4 plus OBSERVATION)
The interaction is first order in the gap with an order-one coefficient exactly when `D_k` is correlated with `J_k` along the gap. Rounding at 3 bits does more damage than the 1.0 b/w container (KL 1.48 for 1.17, journal 206) and has `kappa = .009` for .321: its grid adds energy (class 1). The published finding that the 3-bit recursion needs no interaction term (2608.08188) is a property of energy-adding grids, not of 3 bits: by class 3 a least-squares code at 3 bits would carry `kappa = D`, about .03 (CONJECTURE until run).

## 3. From propagation to the outputs

### 3.1 Definitions (so that alpha, b and the noise are one thing for everybody)
On a readout S, pooled least squares over the tokens of mu: `C zhat_t = alpha C z_t + b + eps_t`, alpha a scalar, b a fixed centred vector over S (by letter when S is four fixed letters, by rank when S is the original's k best tokens), eps the residual, `Sigma = Cov(eps)`, `n^2 = E|eps|^2 / E|C z - mean|^2`, `rho_E = alpha^2 + n^2` the energy of the coded readout over the original's (exact).
Per token, `alpha_t = <C zhat_t, C z_t> / |C z_t|^2`; the pooled alpha is the mean of `alpha_t` weighted by `|C z_t|^2`.
Two cautions. (i) alpha depends on the intercept: with a rank intercept the eight running-text arms read .908, .811, .623, .435 (rounding), .958, .850 (GPTQ), .663, .443 (containers); without it .906, .872, .687, .524, .971, .909, .718, .537, the second mathematician's values (*computed*, the same arrays). (ii) alpha depends on S: the same file has one alpha on running text and another on the letters.

### 3.2 The rotation identity at the readout (IDENTITY; the formula is in print as 2609.11716 eq. 6, with the angle measured on the coded model)
`zhat_t = cos(theta_t) z_t + sin(theta_t) P_S u_t`, `P_S = sqrt(n) R_S`, theta_t the final angle.
*Proof.* Section 2.5 applied to the final norm, then the linear map `R_S`. []
So `alpha_t = cos(theta_t) + sin(theta_t) beta_t`, `beta_t = <P_S u_t, C z_t> / |C z_t|^2`: the amplitude kept is the cosine of the final rotation plus the readout's view of the orthogonal gap along the clean pattern. If `beta = 0` in mean and the readout gains of the gap and of the signal are equal, `rho_E = 1` and (alpha, n) is one number (P10 of the first mathematician). Section 7 shows this is false on both readouts I could reach: `rho_E` is 1.2 to 4.2 on the four best tokens and .14 to .65 on the letters of the eighteen 2-bit arms. The readout gain of the gap over that of the signal, `n^2 / (1 - alpha^2)`, is 2.6 to 5.6 on running text (the four best tokens are close together, the gap separates them more than the signal does) and .10 to .33 on the letters of the 2-bit arms (the answer state points at the letters far more than a gap does).

### 3.3 The kept answer (IDENTITY, bookkeeping; ours as a reading; not measured)
`hhat_N = h_0 + sum_j ghat_j`, `ghat_j = Fhat_j(hhat_j)` (telescoping, exact). With `r_t = |h_N| / |hhat_N|` at token t, define on a readout S, pooled over t,
`phi_j = sum_t <R_S g_(j,t), z_t> / rms_t / sum_t |C z_t|^2` (the direct share of group j in the clean readout; the shares and that of the embedding sum to 1),
`1 - q_j = sum_t r_t <R_S ghat_(j,t), z_t> / rms_t / sum_t <R_S g_(j,t), z_t> / rms_t` (the kept answer of group j in that readout).
Then `alpha_S = phi_0 (1 - q_0) + sum_j phi_j (1 - q_j)` (for the fit without intercept; with one, z is replaced by its deviation from the mean over tokens).
*Proof.* `zhat_t = r_t R_S hhat_N / rms_t`; substitute the telescoped sum; divide by `sum_t |C z_t|^2`. []
**The three causes (APPROXIMATION: scalar Q', the projection of the fresh part on the clean pattern dropped).** Put the law's form of the coded answer, `ghat_j = g_j + e_j + (1 - Q'_j) G_j(d_j) + iota_j`, in the definition:
`1 - q_j ~ rbar [ 1 - Q^S_j - (1 - Q'_j) chi^S_j ]`,
`Q^S_j = -<R_S e_j, z> / <R_S g_j, z>` the coder's STATIC loss of answer in the readout (zero in mean for class 1, D for class 3, the removed share for a deletion);
`chi^S_j = -<R_S G_j(d_j), z> / <R_S g_j, z>` the STARVATION: what the original group loses of its own answer when its input is the damaged stream (under the idealised gap, `1 - S_j(theta_j)` of section 2.5);
`rbar` the final norm's factor, the shadow of the orthogonal gap.
**Answer to "is alpha the accumulated lost response?" No.** The lost response multiplies the starvation and shrinks it. Read on the arrays (*computed*, rank intercept): transport, which lets deleted neurons be starved, gives alpha .398 and .088 on the 1.0 and .5 b/w containers; the lost-response walk gives .660 and .441; the assembled model .663 and .443. On the six other arms the two walks agree within .02. "The lost response predicts alpha to .006" (journal 230) is true of the walk that carries it, and the term's role is to stop a double count, not to be the loss.
**Does propagation give the cause that 2608.06564 states unknown?** It gives its FORM: three causes with a definite sign each, summed with the direct logit shares. It does not give their sizes: no array on disk holds `phi_j` or the per-group kept answers on any readout, and I could not load a model. Status: derivation of an accounting identity; the split is a GAP that one pass with hooks would fill.

### 3.4 What the arrays say about the causes (OBSERVATION, *computed*, section 7)
- On running text the containers sit on the roundings' curve alpha(n) within .005 (.663 for .661 interpolated, .443 for .447); GPTQ at 3 bits sits .10 above it. So on a generic readout the amplitude kept by a deletion code is what a rounding code of the same output noise keeps: the loss there is starvation and norm (causes 2 and 3), not the deletion's own static loss. Post hoc, one model, eight arms; a conjecture to test, not a result.
- On the letters the 2-bit arms have a different alpha at the same n (.23 to .58 for n between .30 and .47 over twelve 4B arms): two numbers. The amplitude kept rises with the clean spread of the question (.32 to .57 by quintile on the 4B Tetra arm) and has a dispersion between questions that AWQ does not have (parallel over across variance 1.8 to 2.4 against .87 and .98).
- Row scales trained on running text cut the letters' noise and leave their alpha where it was, within -.04 to +.03 (line 13 of the summary). Perplexity came back to 1.007 times the original's on that file (jobs.csv, 2026-09-19) while its letters keep .515 of their amplitude: the repair is of mu's readout, not of the task's.

## 4. From the outputs to the decision

### 4.1 Exact statement (DEFINITION)
K and T are functionals of the joint law of `(z_t, zhat_t)` under mu. With section 3.1, `zhat = alpha z + b + eps`; they reduce to functions `K_M(alpha, b, Sigma)`, `T_M(alpha, b, Sigma)` of three moments and of the original's logits ONLY IF eps is independent of z, Gaussian and of one covariance for all tokens. That is the assumption to test, not a fact.

### 4.2 Second order (APPROXIMATION: `|zhat - z|` small against 1 on the tokens that carry the probability; elementary)
`KL(p || phat) = Var_p(zhat - z) / 2 + O(3)`. With `F_t = diag(p_t) - p_t p_t'`:
`K ~ (1 - alpha)^2 V_M / 2 + E[eps' F_t eps] / 2 + E[b' F_t b] / 2 - (1 - alpha) E[z' F_t b]`, `V_M = E_t Var_(p_t)(z_t)`.
- `V_M` is the original's susceptibility to temperature on mu; the first term is the KL of a pure contraction, exactly `E KL(p || softmax(alpha z))` at all orders, computable from the original alone.
- T is untouched by alpha alone and depends on `(s / alpha, b / alpha)` (PUBLISHED: 2608.06564 section 4.3; proposition 10 of the second mathematician).
- So a KL objective pays for amplitude that no answer needs, and two arms of equal KL differ in answers when their alpha differs. *Computed* on the dumps: the contraction alone costs .054 to .110 nat of the .46 to .76 nat of the six 2-bit 4B arms (9 to 19 %), .35 of .87 on the arm with alpha = .23, and .0001 to .0003 on AWQ.

### 4.3 What is published, what is a theorem here, what the data add
- PUBLISHED: flips go as the square root of the KL, with a coefficient that moves fourfold with the corpus (2610.00694); the margin model and its Gaussian flip probability, constants fitted on the coded model (2608.06564).
- THEOREM (second mathematician, today): for a calibrated original and small noise, flips are first order and lost accuracy second order; measured exponent 1.90 over 29 dumps.
- OURS, *measured* (journal 230): on running text the KL alone gives the top-1 of any arm within 2.2 points.
- ADDED HERE, *computed*: the reduction of 4.1 fails on both readouts, in opposite directions.
  - Running text, four best tokens, eight arms: a Gaussian of the measured size predicts 4.0 to 6.2 points too many changes of the best token and a four-token KL 7 to 31 % too high. The residual is isotropic over the four (parallel over across variance .94 to 1.13) and of one size across the clean spread; what is wrong is that its size varies from token to token with a heavy tail. With the token scale `g_t` (P2) the errors fall to 1.2 points and 6.8 %.
  - MMLU letters, twenty arms of three models: the same Gaussian predicts 4.1 to 7.2 points too FEW changes on the 2-bit arms (1.6 and 2.2 on AWQ) and a KL 14 to 43 % too low (52 and 58 % too low on AWQ). Replacing the Gaussian by the arm's own residual resampled within a bin of clean spread does no better (.548 for .763); keeping each question's own amplitude change and re-orienting the rest at random recovers about half of the gap (.659 for .763, 64.7 for 62.7 %). So on a task readout the missing information is the link between the residual and the clean pattern: first its component along the pattern (a dispersion of alpha between questions), then its orientation across it.
- CONSEQUENCE. The operator's fourth equation holds as an exact functional of the joint law and fails as a function of (alpha, b, Sigma). The minimal object that closes it on running text is (alpha, b, s) plus a map `g_t` of the ORIGINAL on mu. On a task readout no minimal object is known to me.

## 5. What is intrinsic to quantisation, and what holds for any perturbation

**General (IDENTITIES 2.1 to 2.3, 2.5, 3.2, 3.3, 4.1).** Nothing in the chain refers to a grid. Any perturbation of the parameters of a pre-norm residual network enters through `(e_k, D_k)` and leaves through `(theta_N, P_S u)`.
**Class statement (THEOREM 2.4).** For a perturbation of a writer matrix the scalar lost response is computable from the perturbation, the original matrix and one second moment: whole-neuron removal (class 4, tested), magnitude pruning and rank truncation (class 4 with another projector, NOT tested), least-squares codes (class 3, not tested as such), plain noise (class 1, kappa = 0), signed updates (class 5, no evidence).
**Intrinsic to quantisation.** (i) The frontier of corollary 1 between distortion and lost response at a given partition, and the rate that bounds the distortion from below. (ii) The codebook enters through the distortion alone (the two mathematicians' theorems of today). (iii) That ordinary grids at 3 bits and above are energy-adding, hence without lost response: a fact about uniform grids.
**What the evidence covers, strictly.** Lost response read by probes: three small families (Qwen3-0.6B, SmolLM2-360M, four arms of a Llama of 1B) and the sealed Qwen3-4B for the KL only. Lost response from the mask: MLPs of the 0.6B at two rates and of the 1.7B at one, containers from one builder, the real gap used. Amplitude, noise and top-1 before assembly: the 0.6B, one text, eight arms. Everything about pruning, low rank, fine-tuning updates, noise at a container's error level, attention in the mask formula, and any model above 4B is extrapolation. P4 is the test.

## 6. The optimisation level

### 6.1 What a predictor must give to be worth using
- R1, ranking. At equal budget, the sign of the difference between two candidates, for differences above the noise of one calibration draw (.03 to .05 nat on the 0.6B, second mathematician). A bias common to all candidates is harmless (v4 is 9 to 14 % high on the seven 4B sets and ranks them with a rank correlation of 1.00, journal 222).
- R2, separability. The cost of scoring one COMBINATION must be far under one forward pass. That needs coefficients per (group, option) that do not depend on the rest of the combination, and a state of low dimension carried from group to group.
- R3, cost. Coefficients: `N x |menu|` readings. A direct search scores each combination by one assembled pass on 32 windows (within .9 % of the validation KL, journal 232). A predictor wins only when the search needs far more combinations than passes one can pay: a global search over `|menu|^N`, not a comparison of seven sets.
The laws on disk fail R2: the walk calls the ORIGINAL group at the walked displacement, one group pass per group per combination, which is the price of the assembled pass (journal 236).

### 6.2 The cheapest form that could support a search (APPROXIMATION with three named assumptions; a form, not a result)
State: `T_k = E|d_k|^2 / E|h_k|^2`. From `d_(k+1) = d_k + (1 - kappa) G_k + e_k + iota_k`:
`(1 + eta_k) T_(k+1) = Gamma_k(kappa_(k,o)) T_k + sigma^2_(k,o)`,
`Gamma_k(kappa) = 1 + 2 (1 - kappa) c_k gamma_k + (1 - kappa)^2 gamma_k^2`,
`gamma_k = |G_k| / |d_k|` and `c_k = cos(d_k, G_k)` of the ORIGINAL group, `sigma^2_(k,o)` the clean error energy of option o over `|h_k|^2`, `eta_k` the growth of the clean stream.
Assumptions: (A1) the source is uncorrelated with the transported gap (true at 4 bits, 2609.11716; false in the containers, where the weight part leans on the gap, journal 210); (A2) the memory and the fresh energy are dropped (worth 3 points at 3 bits, nothing elsewhere, journal 226); (A3) `(c_k, gamma_k)` are read ONCE on a reference gap and reused for every combination (their transfer across coders is untested; the gains of 2608.08188 are read on each assembled run).
With `kappa = 0` this is the published scalar recursion. The one change is that the gain depends on the option through its lost response, and by theorem 2.4 that number comes from the weights. Per option: two scalars, both without a pass (`sigma^2 = D_H tr(W H W') / |h|^2`, `kappa = (D_H + 1 - E_H)/2`). Search: the state is a scalar and the recursion is monotone in it, so the best combination at budget B is a shortest path over (group, bits used, T on a grid), cost `N x |menu| x |B grid| x |T grid|` additions, no pass.
Two consequences one can read off the form (CONJECTURES).
- `dGamma/dkappa = -2 gamma (c + (1 - kappa) gamma)`: a lost response LOWERS the gain when `(1 - kappa) gamma > -c`, and the best share of response is `(1 - kappa*) gamma = -c`, where `Gamma = 1 - c^2`. This is the dose formula of both mathematicians seen from the other side (their `lambda* = 1 + cos |e| / |R|`).
- The benefit of a lost response is proportional to `T_k`: a deletion-type option is cheaper late in depth than its single-group damage says, a noise-type option cheaper early.

### 6.3 The test that would show the formalism explains why one recipe beats another at equal budget (designed, not run)
What cannot be tested: the product result against ShamAN-Q. Their weights are not here, and a binary code with least-squares scales is itself of class 3 (`kappa = D`, about .36 at 1 bit for a Gaussian row), so "they add noise, we delete" is not even the right contrast. What the law can be asked is the ordering of OUR variants before training, and one design choice.
**Frontier test.** One 0.6B, no training, the test split not read.
- Arms at one rate (.97 b/w): (a) the container; (b) a 1-bit sign code with least-squares row scales; (c) and (d) the same two with every row rescaled to its unbiased point `1 / (1 - D_c)`; (e) to (g) the container with rows scaled by lambda = .9, 1.1, 1.2.
- Before assembling, hash for each arm: the plain sum, the transport K0, the walk with kappa from the weights (no probe), and the scalar closure of 6.2; and the predicted order of the seven joint KLs.
- Lines. F1: the closure's order agrees with the measured order on every pair separated by more than .05 nat. F2: K0 misorders at least two such pairs that the closure gets right (if K0 gets them all, the lost response explains nothing here). F3: the closure's best lambda is within one step of the measured best. F4: (c) is worse than (a) by at least the closure's predicted sign.
- Kill: F1 under 80 % of the pairs, or F2 false.
- Cost: seven assembled passes and about twenty single-group readings on a Mac, minutes; 0 dollar.
For the TRAINED recipe the formalism can only audit: read `(sigma^2, kappa)` of the final weights and say which of the two the block stage and the global stage moved. That is an accounting after the fact and I would not call it an explanation.

## 7. Checks against arrays that exist (all *computed* here; scripts in `code/`, outputs in `out/`)

No model was loaded and nothing was run on a GPU. Arrays read: `encoder-law/B/d/lad_true_<arm>.npz` and `lad_laws_<arm>.npz` (the second mathematician's ladder: the original's logits on its four best tokens and the coded model's on the same four, 32 windows x 256 positions, eight arms, Qwen3-0.6B, WikiText-2 validation), the FULL MMLU dumps of `docs/data/mmlu-dumps/` (14,042 questions, four letters), `theory10/direction/by_block_k.csv`. Everything in 7.2 to 7.4 beyond the hashed lines is POST HOC.

### 7.1 Running text, four best tokens (`ladder_p2.py`, `closure.py`, `ladder_se.py`)
Pooled fit with a rank intercept. KL and "top-1 changed" are the full-vocabulary values stored with the arrays. S: Gaussian of one size. H: Gaussian of size `s g_t`, `g_t` from the other coder families. Errors of S and H in points of the four-token change, with the standard error over the 32 windows.

| arm | KL | alpha | n | rho_E | four-token change, % | S | H | four-token KL: S, H |
|---|---|---|---|---|---|---|---|---|
| rounding 4 bits x1.0 | .246 | .908 | .672 | 1.28 | 24.1 | +4.2 (.5) | +.5 (.4) | +17 %, +6 % |
| rounding 4 bits x1.5 | .569 | .811 | 1.100 | 1.87 | 31.8 | +4.8 (.5) | +.0 (.5) | +19 %, +7 % |
| rounding 3 bits x1.0 | 1.666 | .623 | 1.593 | 2.92 | 44.4 | +5.0 (.6) | +.5 (.6) | +13 %, +3 % |
| rounding 3 bits x1.25 | 3.226 | .435 | 2.014 | 4.24 | 54.1 | +3.9 (.7) | -.2 (.6) | +9 %, -1 % |
| GPTQ 4 bits | .138 | .958 | .572 | 1.24 | 17.7 | +5.2 (.4) | +2.6 (.3) | +31 %, +24 % |
| GPTQ 3 bits | .742 | .850 | 1.250 | 2.28 | 33.1 | +5.1 (.6) | +1.0 (.5) | +19 %, +11 % |
| container 1.0 b/w | 1.268 | .663 | 1.493 | 2.67 | 41.5 | +6.1 (.6) | +2.6 (.5) | +10 %, +1 % |
| container .5 b/w | 2.437 | .443 | 1.988 | 4.15 | 52.5 | +5.1 (.7) | +2.0 (.7) | +7 %, -1 % |
| mean absolute error | | | | | | 4.9 | 1.2 | 15.5 %, 6.8 % |

- The clean signal has a variance of 1.34 logit^2 a coordinate on this readout; the noise is .6 to 5.4. The four best tokens are a noise-dominated readout.
- The residual is isotropic over the four (parallel over across variance .94 to 1.02 for rounding and GPTQ, 1.13 for the containers) and does not grow with the clean spread. Its SIZE is what a Gaussian gets wrong: the top tenth of the tokens carries .37 to .43 of the residual energy where one size would give .28.
- `g_t` is not a function of the four clean logits: rank correlation +.16 with the top probability, +.16 with the margin, +.09 with the clean spread, +.06 with the position in the window. Its sign explains the direction of S's error: the noise is a little larger where the decision is safer.
- With the arm's OWN size by token and a random direction the error is +.6 to +2.5 (mean 1.4): the scale read on other coders does as well as the arm's own.
- The walks carry that scale: rank correlation of the token's residual energy between the walk and the assembled model, same arm, .73 to .93 for the lost-response walk, .64 to .91 for the transport. alpha of the lost-response walk against the truth (rank intercept): .909/.908, .823/.811, .630/.623, .421/.435, .955/.958, .836/.850, .660/.663, .441/.443; of the transport on the two containers: .398 and .088.
- alpha against n: the two containers sit on the four roundings' curve (.663 for .661, .443 for .447, linear interpolation in n); GPTQ at 3 bits is at .850 for .754.

### 7.2 MMLU letters (`mmlu_p1.py`, `mmlu_disp.py`, `closure.py`)
Pooled fit with a letter intercept. G: Gaussian with the arm's full covariance; an isotropic one of the same trace gives the same numbers within .006 nat and .3 point on every arm.

| arm | alpha | n | rho_E | KL over four letters | agreement % | G: KL, agreement | KL of the contraction alone |
|---|---|---|---|---|---|---|---|
| 4B tetra | .481 | .467 | .450 | .763 | 62.7 | .590, 68.5 | .087 |
| 4B dclm | .535 | .444 | .483 | .652 | 65.6 | .493, 72.2 | .063 |
| 4B dclm, row scales trained | .515 | .355 | .391 | .462 | 70.5 | .358, 76.2 | .071 |
| 4B tetra, row scales trained | .510 | .395 | .416 | .576 | 67.1 | .434, 73.4 | .073 |
| 4B dclm-v4 | .438 | .372 | .330 | .593 | 64.5 | .484, 71.3 | .110 |
| 4B dclm, 12 down_proj in int4 | .559 | .428 | .496 | .606 | 67.0 | .439, 74.1 | .054 |
| 4B corrige (gain map) | .226 | .301 | .142 | .866 | 51.4 | .748, 57.0 | .351 |
| 8B AWQ 4 bits | .978 | .233 | 1.012 | .120 | 90.7 | .058, 92.9 | .0001 |
| 8B tetra | .611 | .458 | .583 | .624 | 71.4 | .419, 78.1 | .036 |
| 8B dclm | .608 | .408 | .537 | .521 | 74.2 | .341, 80.6 | .036 |
| 8B dclm, row scales trained | .571 | .324 | .431 | .377 | 78.1 | .250, 83.8 | .047 |
| 14B AWQ 4 bits | .957 | .150 | .938 | .057 | 93.9 | .024, 95.4 | .0003 |
| 14B dclm | .702 | .312 | .590 | .281 | 82.7 | .167, 87.6 | .018 |
| 14B dclm, row scales trained | .662 | .276 | .514 | .232 | 84.4 | .147, 88.6 | .025 |

(Six more 4B arms are in `out/mmlu_p1.txt`. My alpha carries a letter intercept and differs from the journal's .58, .65, .77, read on other files and without it.)
- **Row scales.** Four pairs. dclm to its trained version, 4B, 8B, 14B: alpha -.020, -.037, -.040; noise -20, -21, -12 %; `n / alpha` .83 to .69, .67 to .57, .44 to .42. Bare Tetra to its trained version, 4B: alpha +.029, noise -15 %, `n / alpha` .97 to .77. So the noise falls on four pairs of four and the amplitude is not restored on any (it stays between .51 and .66). The identification of the "ft" files with row-scale training is the registry's (`docs/data/jobs.csv`, 2026-09-19: 57.95 to 61.11). Reading by section 2.4: a scale trained to reduce an output error moves each row toward its least-squares point; that lowers the noise and puts the amplitude where that point is, not at 1.
- **Closure.** G is 14 to 43 % low on the KL of the 2-bit arms and 4.1 to 7.2 points high on their agreement; on AWQ 52 and 58 % low, 2.2 and 1.6 points high. Nonparametric repairs on nine arms: the arm's own residual resampled inside a twentieth of the clean spread does no better than G (4B tetra: .548, 69.0 %); each question's own amplitude change kept and the rest re-oriented at random: .659, 64.7 % for .763, 62.7 %; an amplitude dispersion drawn as a Gaussian: .582, 68.0 %.
- **Structure of the residual on the 2-bit arms.** Its part along the question's clean pattern has 1.8 to 2.4 times the variance of a part across, and grows with the clean spread (1.8 to 9.2 by quintile on the 4B tetra arm, the across part 1.5 to 2.6); the amplitude by quintile rises from .32 to .57. On AWQ the ratio is .87 and .98 and alpha is flat (.93 to .99).
- **Across arms** the residual's size by question correlates at .19 to .29 between AWQ and a Tetra-type arm, .28 to .43 between Tetra lineages, .71 to .82 between an arm and its row-scale version. The per-question amplitude: .13 to .18, .44 to .61, .83 to .91.

### 7.3 The lost response against the classes of section 2.4 (`theory10/direction/by_block_k.csv`, medians over 27 MLPs, *measured* by the direction agent, read here)
| arm | kappa measured | removed share of neurons | mask part | mask + coded gate and up | floor `2^(-2R)` |
|---|---|---|---|---|---|
| 0.6B rounding 3 bits | .009 | 0 | | | (class 1: 0) |
| 0.6B GPTQ 3 bits | .011 | 0 | | | (class 1: 0) |
| 1.7B rounding 4 bits | .002 | 0 | | | (class 1: 0) |
| 0.6B container 1.0 b/w | .321 | .516 | .266 | .312 | .250 |
| 0.6B container .5 b/w | .500 | .773 | .502 | .529 | .500 |
| 1.7B container 1.0 b/w | .330 | .516 | .279 | .324 | .250 |
Consistent with classes 1 and 4. The last column is the mark of corollary 2, not a test.

## 8. The predictions and their verdicts

`PREDICTIONS.md`, sha256 `64d096145ca120bf401db2ca1382a139bb046cc996febcbcfbdf14b1333d376e`, dated Mon Dec 28 19:18:28 CET 2026 (`PREDICTIONS.date`), written after listing the names, keys and shapes of the arrays and before any value was printed. The hash is local, with no outside stamp.

| line | statement | verdict | numbers | my odds |
|---|---|---|---|---|
| L1a | the letters' covariance shape is not the trivial one (gate) | informative | median deviation .061 to .090 of trace-one shapes, 12 % of the isotropic shape | .60 |
| L1b | the deviation is the same for the arms of one original, mean cosine at least .80, kill .50 | **killed on the 4B and the 14B** | .41, .64, .25 (4B, 8B, 14B) | .60 |
| L1c | AWQ and Tetra-type arms share it, at least .70, kill .30 | **killed on both models** | 8B: .00, .11, .34, .29; 14B: -.03, -.15 | .50 |
| L2a | the token's residual energy is rank-correlated across coder families, median at least .25, each pair at least .15 | **holds** | median .32, range .20 to .55, 20 pairs | .70 |
| L2b | the scale from the other families brings the decision error to 2.0 points at most and half of one size's | **holds** | 1.17 against 4.91 | .50 |
| L2c | that scale grows with the clean spread, at least +.15 | fails, not killed | +.09 | .60 |
| L3a | energy ratio in [.85, 1.15] on 6 of 8 running-text arms | **killed** | 0 of 8: 1.24 to 4.24 | .55 |
| L3b | energy ratio at most .75 on the six 2-bit 4B arms, at least .88 on AWQ | **holds** | .33 to .50; 1.01 and .94 | .70 |
| P4, P5 | the classes on a family never opened; Tetra writers from the weights | not run | | |

Reading. P1's sequel (the shape as the Gram matrix of the letters' rows) falls with it. Within one encoding lineage the deviations agree (cosine .80 to .99), between lineages they do not (-.14 to .59): the small anisotropy of the noise is a signature of the calibration and coding run. It costs nothing in the functional (the isotropic and the full Gaussian agree), so P1's failure does not by itself forbid one noise number an arm; what forbids it is 7.2's closure.
**Disclosure on L2b.** The first run of the script multiplied the noise of BOTH models by `sqrt(4/3)` (I had rescaled a centred normal whose energy was already 3). With it the line failed: 7.77 against 4.09. I found it by comparing the Gaussian functional of two scripts on MMLU (.583 against .744 for the same arm), corrected the one factor, and reran; the corrected one-size error (3.9 to 6.2 points) is the one the second mathematician reports for his own one-size model (4.4 to 7.4). The corrected model is the one PREDICTIONS.md defines ("s read on the arm"), but the correction was made after a failing result had been seen, and a reader should weigh the line with that in mind. L2a does not depend on it.

## 9. What does not hold

- **`K_M(alpha, b, Sigma)` and `T_M(alpha, b, Sigma)` as functions of three moments.** They fail on both readouts with opposite signs (7.1, 7.2). The level exists as a functional of the joint law.
- **"alpha is the accumulated lost response."** It is not; see 3.3.
- **"The amplitude lost is the shadow of the noise" (one number).** False on the four best tokens (energy ratio 1.2 to 4.2) and on the letters (.14 to .65). My line L3a is dead. What survives is weaker and post hoc: on running text the containers and the roundings share one curve alpha(n).
- **"Row scales restore the amplitude, hence their MMLU gain" (lead of journal 224).** On four pairs the noise falls by 12 to 21 % and the amplitude moves by -.04 to +.03.
- **"The shape of the output noise belongs to the original" (my P1).** It belongs to the encoding lineage.
- **"One operator" as a reduction.** True as an identity (2.3); true as a theorem for a gap that is noise (2.5); false for the real gap, where the part tied to the token needs the error field's derivative itself. I found no single object that gives L, the odd slope.
- **"The interaction is second order" (2607.14630, appendix B).** Right when the Jacobian defect is small; a deletion or a least-squares code at low rate makes it of order one (2.4). This is a regime statement, and BORDER.md's forbidden sentence stays forbidden: I say nothing on their recursion's accuracy.
- **Corollary 2's match (.500 and .321 against .50 and .25).** Two points; the weights are not a Gaussian source. Not a law.
- **The scalar closure of 6.2.** It is a form. Its assumption A1 is known to fail in the containers, A3 has never been tested, and the journal has killed three one-constant closures (kappa of point 164, the saturating energy, the derivative law). I give it as the cheapest thing that COULD support a search, with the test that would kill it.
- **My guess that the four best tokens carry a clean variance near 7.** It is 1.34; the hand computation declared in PREDICTIONS.md misled me on L3a.

## 10. What I could not check

- **The three causes of alpha (3.3) are not measured.** No array holds the direct logit shares or the per-group kept answers. One pass of the original and of one coded arm with hooks on the readout would fill it; I was not allowed a model.
- **Theorem 2.4 is tested on the deletion class only, on MLPs, with the real gap** (journal 212). The closure `Sigma ~ H`, the classes 2, 3 and 5, attention, and the walk with kappa from the weights are untested: P4 and P5.
- **P2 is one model, one text, one calibration draw a coder, the four-token readout.** The full-vocabulary top-1 also counts escapes outside the four (second mathematician); I did not model them. `g_t` was read on coded runs of other families: that it can be read on the original ALONE (a synthetic gap, no coder) is the step that would make it useful, and it is not done.
- **MMLU closure.** I stopped at "the link between the residual and the clean pattern is missing". I did not find the object.
- **The identification of the dumps** rests on their header lines and on jobs.csv; the t7 dumps of `tetra4b/` were not opened (rule of the dossier).
- **Papers.** I read no paper myself; every reference is taken from the three audits and the two notes, with their caveats.
- **Independence.** I did not open `unify2/M1`, `M2`, `CRIT`, and listed no process. I read both encoder notes in full, as the brief asked, so sections 3 and 4 are not independent of them.
- **Deviations.** The scale error of section 8. The 4B arms of P1 include six FULL dumps I had not named in L3b (corrige, temoin, four q5 files): P1 says "every FULL dump", L3b is scored on the six it names. Standard errors over windows were added after the hash.

Files: `NOTE.md`, `PREDICTIONS.md`, `PREDICTIONS.sha256`, `PREDICTIONS.date`, `code/{mmlu_p1,mmlu_disp,ladder_p2,ladder_se,closure}.py`, `out/*.txt`, `out/*.npz`. The two outputs made with the scale error are kept as `out/ladder_p2_first_run_scale_error.txt` (copied by hand, the original was overwritten) and `out/mmlu_disp_first_run_scale_error.txt`. Nothing outside `unify2/M3/` was written.
