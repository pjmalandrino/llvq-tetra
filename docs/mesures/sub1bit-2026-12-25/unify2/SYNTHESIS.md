# Synthesis of the unification study: the one statement that survives (unify2, editor, 2026-12-28). Lines 2 to 20 are the summary
1. STATEMENT, propagation (IDENTITY, PUBLISHED): the gap between the coded and the clean stream obeys d+ = d + G + E(h + d), G the ORIGINAL group's response to the inherited gap, E = Fhat - F the coded group's error field taken at the stream it reads (arXiv 2607.14630 lemma 1; 2608.08188 eq. 11; it is the global-error recursion of a one-step integrator). Run exactly it is the assembled forward pass.
2. STATEMENT, the one decomposition (IDENTITY; the algebra is the matrix Bussgang decomposition): Ghat = (1 - P) G + n, P the least-squares gain deficit of the coded response on the original response, n uncorrelated with G. The lost response is P; the memory and the fresh energy are the 2 x 2 Gram of n against the clean residual. Three coordinates of ONE vector, the interaction I = Ghat - G. With kappa = -<I,G>/|G|^2, D = |I|^2/|G|^2, Y = |Ghat|^2/|G|^2: kappa = (D + 1 - Y)/2, so kappa = 0 for an unbiased noise, D/2 for a code that keeps the energy, D for a least-squares code or a projection. The TYPE of the perturbation sets the regime, not its level.
3. STATEMENT, the theorems: (a) deletion of hidden neurons: I = minus the removed neurons' part of the original response, exact at every gap and for ANY weights, random ones included; P is then a Wiener filter with spectrum in [0, 1] and what it leaves is at most kappa (1 - kappa) |G|^2 (M1 2.1, 3; same first line in M2 T6, M3 2.4, CRIT 1.5). (b) additive weight error, first order in that error: no lost response in the mean for an unbiased coder, the weight-space bias for a biased one, memory and energy = ratios of the block's tangent kernel (M1 2.2; M2 T5). (c) pre-norm: groups and the head see the gap as a rotation only, zhat = cos(theta) z + sin(theta) zeta (M2 T1, T2; M3 2.5, 3.2; in print as 2609.11716 eq. 6).
4. STATEMENT, what does not close: no scalar energy recursion is a tool (23.4 % on 21 arms without the interaction; it fails under 1 bit); (amplitude, offset, noise covariance) do not give KL and top-1 (a Gaussian of the measured covariance errs by 4 to 6 points on running text and by 4 to 7 on the 2-bit MMLU arms, in opposite directions); no form costs fewer passes than assembling the model, and the assembled model on 32 train windows is nearer the truth than any law (.9 against 3.1 %, four arms).
5. EVIDENCE, counted: the lost response is read on 3 containers and 4 rounding or GPTQ arms of ONE family (Qwen3 0.6B and 1.7B); the KL claim under 1 bit on 8 arms, 2 small models, 1 builder, 1 kind of coder, 1 calibration draw; about ten independent cells in all (CRIT 4.1). No number of this file was measured on a family never opened: Llama-3.2-1B and Pleias-350m were opened on 2026-12-26 (journal 144, 150), Llama is one of the duel's three families, and M2 read its four stored arms tonight.
6. ONE OPERATOR? Agreed by M1, M2, M3 and the bibliographer, independently: ONE FIELD (the coded group's error field); the lost response is its mean slope along the original's response, the memory and the energy its two-point function; as an identity this saves nothing. ONE OPERATOR exactly for one class, the coders that delete (all four notes), and, as a theorem, for an idealised gap that is isotropic noise (the noise operator T_rho, M3 2.5), which the real gap breaks at first order.
7. ONE OPERATOR? Not agreed: CRIT says yes and names it, law v1 (a random linear operator on the original group's OUTPUT, already scored, 7.7 % on 25 arms). M1 says no outside deletion: two objects, a gain and a kernel; his R3 shows that a map on the output sees of a white error on down only the share its row space shows, D/N, a third, for isotropic increments; v1 forces P = Q while the stored maps read P above Q by .025 to .044 (M1 4.5). At the level of the KL the two are not separated (v1 against F: -1.1 points, CI95 [-3.3, +.9]; v1 was run on 2 container arms of 8).
8. CLAIM (1): for the lab's sub-1-bit containers (whole MLP neurons deleted, attention cut to low rank, every group coded alone, .5 to .9 b/w, Qwen3-0.6B and SmolLM2-360M, eight arms) carrying each group's clean error through the original network overstates the assembled KL 2.7 to 3.0 times (*measured*), and a fitted linear map of the original group's response brings it within 7 %; for a pure deletion the mechanism is a theorem that needs no training: the coded group answers an inherited gap with the original's answer minus the removed neurons' part.
9. CLAIM (2): which coders lose response is fixed by their type through one identity, kappa = (D + 1 - Y)/2; *computed* on disk it reads .32 to .50 on three containers (.27 to .50 for their mask part alone) and .002 to .011 on four rounding or GPTQ arms of two Qwen3 models; the algebra is the gain of a quantizer, known for one layer, and its use on the response to an inherited error was not found in 95 web searches and 45 citing works (absence in a search is not proof).
10. CLAIM (3): nothing here predicts what assembling on the same 32 train windows does not predict as well or better; no law changed a decision that held on a benchmark; an untrained stack shows the same effect; under 1 bit the plain sum of single-group KLs times one constant is not yet separated from the law (4.7 against 3.0 %, CI95 of the difference [-1.5, +5.9]).
11. EXPERIMENT 1 (CRIT's E1, frozen as theory10/e1/LINES-E1.md, about one hour of Mac GPU, no download): on the ten known container arms, F against v1, against the map cut to a scalar, a diagonal, rank 8 and 64, against a map fitted off the trajectory, against the plain sum times a constant, with the train assembly beside. Every outcome moves lines 7, 8 and 10.
12. EXPERIMENT 2 (M3's P4 with M1's P3 and CRIT's E3a, merged): one model, four perturbations at the SAME single-group error (unbiased noise, magnitude pruning, rank truncation, a sign code with least-squares scales), kappa computed from the weights before any pass, then probed, then assembled. It turns line 2 from an identity into a prediction or kills it, and decides whether the scope is "under 1 bit" or "least-squares code or projection". Known models first (half a day); the blind part needs a family NEVER downloaded.
13. EXPERIMENT 3 (CRIT 1.6 with M2's N5): a random-weight twin of the 0.6B through the same builder, and the same transport-over-joint ratio on a third model's containers. It says what in lines 8 and 9 is a property of trained networks, and whether "2.7 to 3.0" is a number or a ratio of two decay rates that moves with the model. Fourth, not in the three: the lab's own trained recipe at .970 b/w (CRIT's E3b), the only test of whether line 8 touches the 21.77 result.
14. SETTLED TONIGHT ON DISK by the editor (three CPU scripts, seconds, unify2/SYNTH/): (i) M2's T7 does not answer the tension with 2608.08188: the recursion with the ORIGINAL block's gain read on the assembled gap reproduces the journal's 2.33, 4.09 and .69, so that gain does not contain the interaction; it closes within 15 % on 18 arms of 21, and the two things it drops (the interaction's net energy and the overlap of the carried gap with the clean error) have opposite signs on 18 arms of 21 and cancel in part (0.6B independent GPTQ: +26 and -18 % of the final gap energy). (ii) CRIT's "6 to 12 % of I the map leaves" is what the map AND the memory term leave; the map alone carries .70 and .77 of |I|^2 on MLPs at .5 b/w, as M1 says. (iii) CRIT's dimension count gives .847 with the neuron count and .667 with the response share; .70 is read.
15. PROOFS CHECKED: right as written: M1's G, A, A', B (iii, iv, vi), C, R2; M3's 2.4 and corollary 1; CRIT's 3.9; M2's criterion, coded gain, T5, T2. Gaps: M2's T0 drops the term 2 <dP G, P G> (M1's G has it right); M3's 2.5 gives the memory as a noise stability, which holds only when Q' = Q (the general value adds (Q' - Q)^2 |G|^2 / (2 |eps|^2); r2 = 1 survives); M2's T4 bound 1/(1 - gamma) needs sources that do not decrease with depth; M1's B (ii) defines "unbiased" over an ensemble of coders, an assumption for rounding to nearest and GPTQ; M3's "theorem" 2.4 is the polarisation identity and holds for every group.
16. JOURNAL 249, corrected: (b) pairs two conjectures that are not about the same thing (M1's is on the odd slope, CRIT's on the GPTQ leak), and the one reading on disk (journal 210) has the sign opposite to CRIT's on MLPs; (3) the "thinned network" was scored by nobody; (5) M2's refutation on Llama is on pooled energies with about 30 massive positions in; (7) M2 and M3 disagree on running text; missing: T7, M2's N5 (sealed on a premise its author then refuted), M3's P5 and frontier test, and the fact that the three mathematicians' sealed lines call Llama and Pleias "never opened".
17. MUST LEAVE EVERY DOCUMENT: "Llama or Pleias unseen"; "the lost response alone predicts under 1 bit, blind" as a finding about language models; "under 1 bit" as the scope; "memory and fresh energy are worth 3 points at 3 bits" (-3.1, CI95 [-7.3, +1.2], one model); "near marginal stability", "about 3 nat per unit of gap", "a coder-free gain", "a factor near 3" as constants (two models; all four lines failed on Llama); "predicted before assembly" for F, v4, MA, MB; "the law holds on the 4B"; "alpha is the accumulated lost response"; "amplitude and noise are one angle"; "row scales restore the amplitude"; the word "law" for 3.1 million fitted numbers a group.
18. NOT OURS: the recursion and its remainder; the three-term split and the scalar transport; compensation of inherited error and both targets (the target is in print since 2020, arXiv 2010.15979); the compensable share and a closed-form strength (CoreQ 2602.05902; 2610.16020); the margin model (2608.06564); flips as the square root of the KL (2610.00694); calibrating on the target (2608.21019); the rotation at the readout (2609.11716 eq. 6); the Bussgang gain, the Wiener filter, the tangent kernel of a weight perturbation, the free compression of a projector, the noise operator.
19. OTHER TENSIONS FOUND (part D, fifteen beyond the four of journal 249): who carries the 9 points at 3 bits (nobody split v1's gain between its map and its two-point terms); scalar or matrix (CRIT's toy, M1 and M2 against M3's closure 6.2); Frobenius or activation metric for the class formula (M1's P3 against M3's P4); the containers' amplitude loss (M2: their lost response; M3: starvation and the norm, since they sit on the roundings' curve); "under 1 bit" against "any least-squares code"; the size of CRIT's coherent share (.0012 assumes 54 groups of path; M2's path gives about .004).

Labels: IDENTITY, THEOREM, APPROXIMATION, OBSERVATION, CONJECTURE on every line of part A, with OURS, PUBLISHED (identifier) or
KNOWN UNDER ANOTHER NAME (name). Numbers: *measured* (a run of the lab, journal point given), *computed* (by a note's
author or by me from arrays on disk, said which), *estimated*. "Not found" always means "not found in the stated number
of searches".

## 0. What was read, what was run

Read in full, in the order asked: `unify2/DOSSIER.md` (sha256 396da88f), `CRIT/NOTE.md` (50e48c95), `M1/NOTE.md`
(3120fa18) with `PREDICTIONS.md` and `PREDICTIONS-SPECTRA.md`, `M2/NOTE.md` (66695f5e) with `PREDICTIONS.md` and
`PREDICTIONS-2.md`, `M3/NOTE.md` (b64cfa23) with `PREDICTIONS.md`, `priorart/A` to `E`, journal points 226 to 249, and
journal points 144, 147, 150, 171, 175, 210, 215 where a note leaned on them. The hashes of the three notes and of the
five prediction files were recomputed and equal the journal's.

Not read: anything under `theory10/mask`, `theory10/e1`, `theory10/ladder`, `tetra4b` (the dossier's rule; the mask test
and E1 are running or queued), the two encoder notes, `v4/V4.md`, the laws' code, any paper. No model, no GPU, the test
split not read, no array of Llama or Pleias opened.

Run by me, CPU, nice 10, two threads, load 1.3 before, seconds each, scripts and outputs in `unify2/SYNTH/`:
- `t7.py`: reads `M2/c1_block_terms.npz` only (M2's extraction of `duel/windows/truth_[qs]_*.npz`). Settles D5.
- `r2b.py`: reads `duel/windows/truth_*.npz` for six arms of the 0.6B and SmolLM2. Settles D6 and D7.
- `alg.py`: pure algebra on random numbers, no array of the lab. Checks two proofs (D.3, items 1 and 2).

In M3's and CRIT's notes "the first mathematician" and "the second mathematician" are the authors of the two encoder
notes of journal points 221 to 231, not M1 and M2.

## A. The statement

### A.1 Objects (one notation)

A group k is the attention or the MLP of one block with its pre-norm. h_k: clean stream entering it. d_k: gap between the
coded and the clean stream. F_k, Fhat_k: the group and its coded version. g_k = F_k(h_k).
G_k = F_k(h_k + d_k) - F_k(h_k): the original group's response to the inherited gap.
E_k = Fhat_k - F_k: the error field. e_k = E_k(h_k): the clean error. I_k = E_k(h_k + d_k) - E_k(h_k): the interaction.
Ghat_k = G_k + I_k: the coded group's response.
<u, v>: sum over tokens (weights w_t, position 0 out) and channels. <<u, v>> = sum_t w_t u_t v_t': a D x D matrix.
P_k = -<<I_k, G_k>> <<G_k, G_k>>^-1: the lost-response map. n_k = I_k + P_k G_k: the unexplained interaction.
Scalars a group: kappa_k = -<I, G>/|G|^2 (lost response), D_k = |I|^2/|G|^2 (distortion of the response),
Y_k = |Ghat|^2/|G|^2 (energy kept), chi_k = kappa_k/D_k (projection index).
Clean fit: e_k = -Q_k g_k + o_k |h_k| + eps_k. eps'_k = eps_k + n_k. Memory c_k = <eps, eps'>/|eps|^2. Energy
r2_k = |eps'|^2/|eps|^2.
Transport, a block: R = |d|^2/|h|^2, a = <d, G>/|d|^2, b = |G|^2/|d|^2, eta = growth of the clean stream's energy,
Gam = (1 + 2a + b)/(1 + eta), q = clean error energy over the next stream's, s = |E(h + d)|^2/|e|^2, X the cross term.
Readout on a candidate set: zhat = alpha z + beta + zeta (pooled least squares), theta_N the angle between the clean and
the coded final stream at a token.

### A.2 The statement on one page

One row a line; hypotheses, proofs and counts are in A.3 under the same label.

| id | kind | whose | the line | where |
|---|---|---|---|---|
| I1 | IDENTITY | PUBLISHED 2607.14630 lemma 1, 2608.08188 eq. 11; KNOWN: global error of a one-step integrator | d+ = d + G + E(h + d) = d + G + e + I; run exactly it is the assembled pass | published |
| I2 | IDENTITY | KNOWN: Hadamard's lemma | G = J d, I = Jd d, averaged Jacobians of F and of E = Fhat - F | M1 1.2; M3 2.2 |
| I3 | IDENTITY | KNOWN: matrix Bussgang decomposition; its use on the response is OURS | Ghat = (1 - P) G + n, n uncorrelated with G; so d+ = d + (1 - P) G + (e + n), exactly | M1 1.2; M2 0; M3 2.3 |
| I4 | IDENTITY | OURS | lost response, memory, fresh energy = coordinates of the one vector I; c drops out of the residual's energy | M1 1.4; M2 T0 |
| I5 | IDENTITY | KNOWN: polarisation, the centroid gain of a quantizer; the reading is OURS | kappa = (D + 1 - Y)/2: 0 for an unbiased noise, D/2 if energy is kept, D for a least-squares code or a projection | M3 2.4; M1 2.2 |
| T1 | THEOREM | OURS; closed forms KNOWN: Wiener filter, parallel sum | pure deletion of neurons, ANY weights, any gap: I = -(removed part of the original response); P a filter with spectrum in [0, 1]; remainder at most kappa (1 - kappa) \|G\|^2 | M1 2.1, 3 |
| T2 | THEOREM | KNOWN: free compression of a projector | random mask, Gaussian down, isotropic increments: a matrix carries p + (1 - p) D/N of \|I\|^2, a scalar p | CRIT 3.9 |
| T3 | THEOREM | KNOWN: Bussgang gain, tangent kernel; the statement on I is OURS | additive error, first order in it, any gap: no lost response in the mean if unbiased; the weight-space bias otherwise; memory and energy = kernel ratios | M1 2.2; M2 T5 |
| T4 | THEOREM | PUBLISHED 2609.11716 eq. 6 | pre-norm: the gap is seen as a rotation; zhat = cos(theta) z + sin(theta) zeta; alpha is a readout | M2 1; M3 2.5, 3.2 |
| T5 | THEOREM | KNOWN: the noise operator, noise stability | a gap that is isotropic noise: one operator T_rho gives the three terms; false for the real gap at first order | M3 2.5 |
| T6 | IDENTITY, THEOREM | transport KNOWN and PUBLISHED; the coded step is OURS | R' = Gam R + s q + X; contraction iff 2a + b < eta; a block that answers less contracts more iff (2 - kappa) b > -2a | M2 2; M3 6.2 |
| T7 | IDENTITY, APPROXIMATION | parts PUBLISHED (2608.06564, 2610.00694); the contraction term is OURS | KL and top-1 are functionals of the joint law of (z, zhat); KL = (1 - alpha)^2 V/2 + noise + offset at second order | M3 4.1, 4.2 |
| A1 | APPROXIMATION | OURS | the fitted surrogate (v1, F, v4): n drawn independently of the gap, one map for all tokens and scales, D^2 numbers a group | CRIT 1.1; M1 1.3 |
| A2 | APPROXIMATION | form OURS; transport half PUBLISHED | scalar closure R' = (Gam - p + Lambda q) R + q: 23.4 % without p and Lambda; does not close under 1 bit | M2 5; M3 6.2 |
| A3 | APPROXIMATION | form PUBLISHED 2608.06564; test OURS | (alpha, offset, Gaussian noise) to KL and top-1: FAILS on both readouts, opposite signs | M3 4.3, 7 |
| A4 | APPROXIMATION | OURS | first order in the weight error: safe at 4 bits, strained at 3, broken at 2 | M1 3 |
| O1 | OBSERVATION | OURS | containers, 8 arms, 2 models, 1 builder: transport 2.7 to 3.0 times the joint KL; a fitted linear map of G within 7 %; one constant 4.7 %; train assembly .9 % | journal 175, 232, 239; CRIT 4.1 |
| O2 | OBSERVATION | OURS | kappa .32 to .50 on 3 containers (mask part .27 to .50), .002 to .011 on 4 rounding or GPTQ arms; 2 models, 1 family | M1 4.1, 4.2 |
| O3 | OBSERVATION | OURS | D over the squared step constant within 2 % from 3 to 6 bits, MLPs, 2 models; not frozen before | M1 4.3 |
| O4 | OBSERVATION | OURS | a container's map: spectrum from 0 to .9, at generic position; it carries .70 and .77 of \|I\|^2 on MLPs at .5 b/w | M1 4.5; SYNTH/r2b |
| O5 | OBSERVATION | OURS | 31 arms, 3 models: no law needed at 4 bits and more; at 3 bits the first map is worth 9 points, the further terms are not separated | journal 226; CRIT 2.1 |
| O6 | OBSERVATION | OURS | block balance on 2 models (leak 4 to 8 %); four lines frozen from it all fail on Llama's stored arms (pooled energies) | M2 2, 4, 6 |
| O7 | OBSERVATION | OURS | outputs, 1 model, 8 arms: the walk with the lost response gives alpha; alpha is not one angle; a token scale common to coders; row scales cut noise, not the amplitude loss | M2 1; M3 3, 7 |
| O8 | OBSERVATION | OURS | the sealed 4B: +14.3 %, too high 7 times of 7; no gain on MMLU | journal 222, 223 |
| O9 | OBSERVATION | OURS | random weights reproduce the regime table; a component along the gap outside the span of G breaks every law built on G | CRIT 3 |
| O10 | OBSERVATION | OURS | every law costs more coded passes than assembling | journal 236 |
| C1 | CONJECTURE | OURS | the class statement predicts from the weights; the scope is "projection or least-squares code", not "under 1 bit" | M3 2.4; M1 2.2 |
| C2 | CONJECTURE | OURS | under 1 bit the zeroth order is the thinned network | M2 4 |
| C3 | CONJECTURE | OURS | a coherent share of n along the gap is the 0.6B's GPTQ leak | CRIT 3.4 |
| C4 | CONJECTURE | OURS | a second moment (amplitude) closes the readout; alpha = sum over writers of logit share times kept answer | M2 5; M3 3.3 |
| C5 | CONJECTURE | OURS | masks at generic position; the residual's contraction is the shadow of the upstream lost response | M1 |
| C6 | CONJECTURE | OURS | the odd slope lives in the span of the token's own clean writes | M2 P3 |

### A.3 The same lines in full

**I1. IDENTITY. PUBLISHED** (arXiv 2607.14630 lemma 1 and corollary 1; 2608.08188 eq. 11). **KNOWN UNDER ANOTHER NAME**:
the global-error recursion of a one-step integrator, in its form "the exact step transports, the local error is taken at
the numerical point" (Hairer, Norsett, Wanner; quoted from memory by the bibliographer, file E).
`d_(k+1) = d_k + G_k + E_k(h_k + d_k) = d_k + G_k + e_k + I_k`. Run exactly, it is the assembled forward pass.

**I2. IDENTITY. KNOWN UNDER ANOTHER NAME**: Hadamard's lemma; it is the remainder written in 2607.14630 appendix B.
`G_k = J_k d_k`, `I_k = Jd_k d_k`, J_k and Jd_k the Jacobians of F_k and of E_k averaged on the segment from h_k to
h_k + d_k (M1 1.2 I2; M3 2.2). The coder enters through one vector, e_k, and one operator, Jd_k. Reading, OURS (M3 2.2):
a calibration fits values on the clean stream, the interaction is the misfit of derivatives along the gap.

**I3. IDENTITY. KNOWN UNDER ANOTHER NAME**: the matrix Bussgang decomposition (arXiv 2005.01597 eqs. 3 and 21), that is,
linear least squares. `Ghat_k = (1 - P_k) G_k + n_k`, `<<n_k, G_k>> = 0`, hence
`d_(k+1) = d_k + (1 - P_k) G_k + (e_k + n_k)`. The operator's level-2 equation is EXACT when its local term is the error at
the displaced stream with its regression on the response removed (M1 1.2 I3, I4; M2 section 0, I2; M3 2.3).
**OURS**: applying the decomposition to a group's response to an inherited gap (not found in 95 searches and 45 citers).

**I4. IDENTITY. OURS** (v4/GRAM.md, journal 170; elementary). `n = (c - 1) eps + w`, `<w, eps> = 0`,
`|w|^2 = (r2 - c^2) |eps|^2`, `|n|^2 = (1 + r2 - 2c) |eps|^2`, `|I|^2 = |P G|^2 + |n|^2`. Law v4 is this with w replaced by
a blind draw. Only I is intrinsic: (P, c, r2) are its coordinates in the frame (module of G, eps, the rest). With another
map A the same vector reads `-A G + [n + (A - P) G]`, so a map from one source with moments from another misstates I by
the piece (A - P) G (M1 1.4, theorem G; M2 T0, whose energy formula lacks one term, D.3). The memory c drops out of the
energy of the residual source, r2 |eps|^2 whatever c; it enters cross terms only.

**I5. IDENTITY. KNOWN UNDER ANOTHER NAME**: polarisation; for one quantizer it is the centroid gain 1 - D/sigma^2
(2005.01597 eqs. 14 to 16) and the constant 2/pi of sign weights (2605.18933 theorem 4). `kappa = (D + 1 - Y)/2`.
chi = 0: an error uncorrelated with the response, Y = 1 + D. chi = 1/2: energy kept, Y = 1. chi = 1: a least-squares
code or an orthogonal projection, Y = 1 - D. M3 2.4 proves it for a linear writer (a group whose last matrix alone is
coded), where D and Y are traces of the weights against the second moment of that matrix's input increments. The
identity itself is |Ghat|^2 = |G|^2 + 2 <I, G> + |I|^2 and holds for every group (editor's remark; M1's triple
(kappa, iota, chi) and M3's (kappa, D, E) are the same three numbers). **OURS**: the reading "the type of the
perturbation, not its level, sets the lost response", and the price of unshrinking a least-squares code, a distortion
D/(1 - D) (M3 2.4, corollary 1; M1 2.2 iv).

**T1. THEOREM (deletion). OURS as a statement** (proof M1 2.1; the same first line in M2 section 3, T6; M3 2.4, class 4;
CRIT 1.5). **KNOWN UNDER ANOTHER NAME** for its closed forms: the Wiener filter and its error covariance, the parallel
sum of two Gram matrices. Relatives **PUBLISHED** for the SIGNAL, not for the response to an inherited error:
2502.15790 eqs. 11 and 52 (a retention factor from the mask), 1808.08558 (removed nodes refitted from kept ones).
Hypotheses: a gated MLP F(x) = W_d a(x); Fhat(x) = W_d (1 - Pi) a(x), Pi the coordinate projector on the removed neurons;
gate, up and down unchanged on the kept ones. Nothing else: any weights, any activation, any norm in front, any gap of
any size. Then E(x) = -W_d Pi a(x) and `I = -G_r`, G_r the removed neurons' part of the ORIGINAL response, G = G_r + G_k,
`P = (S_r + S_rk) S^-1` with S_r, S_k, S_rk, S the Grams of G_r, G_k, their cross Gram and the Gram of G. Under hypothesis
H (S_rk = 0): P = S_r S^-1, similar to T = S^(-1/2) S_r S^(-1/2) with 0 <= T <= 1; <<n, n>> = S_r S^-1 S_k;
|n|^2 <= kappa (1 - kappa) |G|^2, with equality iff T is scalar (M1 3, R2). P is a projector iff the removed and the kept
neurons write in complementary subspaces, a scalar iff they write in proportional ones. With a least-squares refit of
down on the clean stream the same holds with an oblique projector R (M1 2.1, A'). A real container is this plus an
additive coder on the kept neurons: `kappa = kappa_mask + (1 - kappa_mask) lambda_kept + delta_down` (IDENTITY, M1 2.1,
checked to 1e-5 on three containers). No theorem for attention.

**T2. THEOREM (generic position). KNOWN UNDER ANOTHER NAME**: the free compression of a projector, the MANOVA (Wachter)
law. Hypotheses: W_d Gaussian, a mask drawn at random with share p, an isotropic change of the hidden activations. Then
the best matrix map carries the share p + (1 - p) D/N of |I|^2, the best scalar the share p, and the spectrum of T has
mean p and variance (D/N) p (1 - p). Proof: CRIT 3.9, at finite sizes, on a ratio of expectations; M1 2.1 quotes the
limit from memory. I checked that the two agree (second moment of two free projectors).

**T3. THEOREM (additive weight error; first order in the weight error, any gap). KNOWN UNDER ANOTHER NAME**: the
Bussgang gain of a quantizer for the bias and the centroid statements; the Gaussian-process kernel of a weight
perturbation, J(x) Sigma J(y)' (2008.08400 section 3.5), for the kernel. **OURS**: the statement on the interaction.
Proof: M1 2.2 (i to vi) and 3 (R3, R4); M2 section 3, T5, has the kernel for one matrix with an anisotropic covariance.
(i) E(x) = Phi_x[Delta] is linear in the weight error Delta, so D is quadratic in its size. (ii) If the bilinear forms
that make <<I, G>> vanish in the mean over the coder, then E[P] = 0 and kappa = O(|Delta|^2). That condition is the
DEFINITION of "unbiased" here: exact for a dithered rounding, an assumption for rounding to nearest and for GPTQ.
(iii) With Delta_m = -lambda_m W_m + rest: kappa = lambda_down + lambda_up + theta_gate lambda_gate; down and up shrinks
are exact scalar attenuations. (iv) For a scale fitted by least squares, lambda = |Delta|^2/|W|^2 in the Frobenius metric.
(v) Raw memory and energy are K(h, h + d)/K(h, h) and K(h + d, h + d)/K(h, h), K the block's tangent kernel weighted by
the coder's variances; for one matrix of error covariance S read at activity x: r2 - 1 = -2k + k^2 + R_S nu (k the
coherent loss of drive, nu the incoherent drive, R_S the anisotropy of the coder's error). (vi) Of a white error on down, a map on the stream
sees in the mean the share tr(V' C V)/tr C, which is D/N when C is isotropic.

**T4. THEOREM (pre-norm). PUBLISHED**: 2609.11716 eq. 6, with the angle measured on the coded model; 2605.18933
theorem 2; 2402.15390 section 3.1. Hypothesis: every group and the head read the stream through an RMS norm whose
epsilon is negligible. Then no group answers the radial part of the gap; a group sees the gap through the rotation
nu(h + d) = cos(theta) nu(h) + sin(theta) sqrt(n) u only; and `zhat_t = cos(theta_N,t) z_t + sin(theta_N,t) zeta_t`
(proofs: M2 section 1, T1 and T2; M3 2.5 and 3.2). Consequence: alpha is formed at the last norm; it is a readout, not
a state of the recursion (CRIT 3.7).

**T5. THEOREM (idealised gap). KNOWN UNDER ANOTHER NAME**: the Ornstein-Uhlenbeck (noise) operator T_rho, noise
stability, Mehler's formula. Hypotheses: the orthogonal part of the gap uniform and independent of the token, n large.
Then (nu(h), nu(h + d)) is a Gaussian pair of correlation rho = cos(theta); the energy of any residual field is
conserved (r2 = 1); its raw memory is its noise stability; the lost response is a regression of two Hermite spectra
(M3 2.5). One operator on two fields. The memory formula holds for v4's c only when Q' = Q (D.3). **OBSERVATION**
(journal 164, 177 to 181): under the real gap the memory exponent is 2.2 to 5.9 for 1.06 to 1.12, and r2 leaves 1 at
first order with the sign of d. The theorem does not describe the real gap.

**T6. IDENTITY and THEOREM (energy). KNOWN UNDER ANOTHER NAME** for the transport: the gain of 2608.08188 eq. 14,
chi_1, noise stability; the negative alignment a < 0 is **PUBLISHED** (counteraction, 2609.11716). **OURS**: the coded
step. A block: `R' = Gam R + s q + X`. The clean block contracts the relative gap iff 2a + b < eta. With a scalar
kappa in the carried gap the gain is Gam - kappa [2a + (2 - kappa) b]/(1 + eta): a block that answers LESS contracts
MORE iff (2 - kappa) b > -2a, and the gain is smallest at (1 - kappa) b = -a (M2 section 2; M3 6.2 has the same
recursion). Sensitivity: d ln R_N / d ln(gain of block j) = the share of R_N that crossed block j (M2 T4).

**T7. IDENTITY, then APPROXIMATION (decision).** The KL and the top-1 agreement are functionals of the joint law of
(z, zhat) under the target text (M3 4.1). Second order: `K = (1 - alpha)^2 V_M / 2 + noise term + offset term`
(M3 4.2); the first term is exactly E KL(p || softmax(alpha z)), is computed from the original alone once alpha is
known, and changes no answer. **PUBLISHED**: answers do not change under a rescale of the logits (2608.06564 section
4.3); flips go as the square root of the KL (2610.00694); the margin model c m + b + noise, fitted on the coded model
(2608.06564). **OURS**, *computed*: the reduction to three moments fails (A3).

**A1. APPROXIMATION (the fitted surrogate: the journal's v1, F, v4). OURS.** n_k is replaced by a draw independent of
d: every cross term is dropped (the one read: -.57, -.32, -.82 % of the output error energy a group on the 0.6B's MLPs,
journal 210, not separated from an imperfect map). One map serves all tokens and scales (the scalar kappa moves by 2 to
4 % at a quarter of the gap and by 8 to 17 % at the full gap, M1 4.2). The map is a ridge on 24 train windows: D^2
numbers a group. v1 further sets P := Q, read on the clean stream, and gives the residual the two-point function of
the original's OUTPUT; by T3 (v) the first-order kernel is on the hidden activations and the normalised inputs, and
M2 T6 calls the output's "the natural assumption for a deletion and for no other coder".

**A2. APPROXIMATION (scalar energy closure). OURS as a form; its transport half is the published scalar recursion.**
`R' = (Gam - p + Lambda q) R + q`, KL = lam_M R_N (M2 section 5; M3 6.2 with Lambda = 0). Drops the matrix structure of
P, the cross term (cosine under .02 off the containers, -.06 and -.10 in them), and the dependence of the coefficients
on depth and direction. *Computed* (M2): 23.4 % on 21 arms with p = Lambda = 0, plain sum 16.7; under 1 bit one number an
arm leaves the final R at .68 and .37 of the truth.

**A3. APPROXIMATION (three-moment decision). FAILS. The form is PUBLISHED** (the margin model of 2608.06564, fitted
on the coded model); **the test is OURS.** zhat = alpha z + beta + zeta with zeta Gaussian, of one
covariance, independent of z. *Computed* (M3 7.1, 7.2): 4.0 to 6.2 points too many changes on running text, 4.1 to 7.2
too few on the 2-bit MMLU arms, the letters' KL 14 to 58 % too low.

**A4. APPROXIMATION (first order in the weight error, T3). OURS** (M1). Dropped: terms of relative size the relative
weight error of one matrix, .05 at 3 bits, .11 at 3 bits with a 1.5 step, .27 at 2 bits (*estimated*, M1 3, R4). Safe
at 4 bits, strained at 3, broken at 2 and below.

**O1. OBSERVATION. OURS** (*measured*, journal 175, 232, 239; counted by CRIT). Containers: 8 arms (.5, .6, .75, .9 b/w),
2 models (Qwen3-0.6B, SmolLM2-360M), 1 builder, 1 kind of coder, 1 calibration draw. Transport by the original (K0):
2.7 to 3.0 times the joint KL. F: within 7 % on the 8. v1: -2.0 and +4.1 % on the 2 arms where it was run. Plain sum
times 1.135: 4.7 % on 6. Train assembly: .9 % on 4. On another bench (1.0 b/w, raw splices, 8 windows) the same errors
carried through the original cost 3.1 to 3.6 times the joint on the 0.6B and on Pleias-350m (journal 144 iii, as I read
it; not recounted).

**O2. OBSERVATION. OURS** (*computed* on disk: M1 4.1, 4.2; M3 7.3). Three containers (0.6B at 1.0 and .5 b/w, 1.7B at
1.0 b/w, 27 MLPs each): kappa .321, .500, .330; mask part .266, .502, .279; chi of the mask alone 1.04, 1.03, 1.05; chi
of the real container .80, .88, .69. Four rounding or GPTQ arms (0.6B, 1.7B): kappa .002 to .011, chi .04 to .08. From
M1's table and I5 (*computed* by me): Y = .79, .63, .85 on the containers and 1.03 to 1.15 on the four others. One
family (Qwen3). Attention containers read chi .78 to .90, with no theorem.

**O3. OBSERVATION. OURS** (*computed*, M1 4.3; not frozen before it was read). D over the squared step is constant
within 2 % from 3 to 6 bits on the MLPs of the 0.6B and of SmolLM2 (two Llama arms agree); 33 to 37 % off in attention
at 3 bits.

**O4. OBSERVATION. OURS** (*computed*: M1 4.5, two models, one rate, post hoc for the match; my `r2b.py`). The stored
map of a container has eigenvalues with real parts from -.09 to .92 and .98, at the free compression of its mean; a
rounding or GPTQ map is a disc around 0. On the two .5 b/w arms the matrix map carries .70 and .77 of |I|^2 on MLPs
(.80 and .85 in attention), the memory term .15 (.07 to .09), the fresh part .06 to .12.

**O5. OBSERVATION. OURS** (*measured*, journal 226; intervals *computed* by CRIT 2.1). 31 arms, 3 models. At 4 bits
and more (12 arms) K0 is at 3.9 %: no law is needed. At 3 bits (11 arms) K0 to v1: -9.3 points, CI95 [-14.6, -3.2]; v1
to F: -2.6 [-7.0, +1.8]; F to v4: -3.1 [-7.3, +1.2], carried by the 0.6B. The best law changes with the model.

**O6. OBSERVATION. OURS** (*computed*, M2 sections 2, 4, 6; pooled energies). 21 arms, 2 models: Gam .96 and .92,
a -.14 and -.13, b .49 and .33; the interaction's net rate A over the leak 1 - Gam is -3.2 and -2.9 on the two .5 b/w
arms and at most .20 in size at 4 bits and more; K0's signed error follows it (rank .98; an accounting, A is read on
the assembled arm). On Llama-3.2-1B's four stored arms: Gam .81, b 1.16, cosine -.54: four lines frozen from the two
models all fail there. Massive positions (about 30 on Llama) are in the pooled sums.

**O7. OBSERVATION. OURS** (*computed*, M2 section 1, M3 3.3, 7.1, 7.2). Running text, the 0.6B, eight arms: the walk
that carries the lost response gives alpha .660 and .441 on the two containers for .663 and .443 true, the transport
alone .398 and .088; alpha is not the cosine of the final angle; the size of a token's noise is common to coder
families (rank .20 to .55) and, read on the OTHER families, brings the top-1 error from 4.9 to 1.2 points (the line
passed after a scale error was corrected, disclosed by its author). MMLU dumps (20 arms, 3 models): the contraction
term is 9 to 19 % of the letters' KL on the six 2-bit arms of the 4B; trained row scales cut the letters' noise by 12
to 21 % on four pairs and do not restore the amplitude.

**O8. OBSERVATION. OURS** (*measured*, journal 222, 223). Outside the bench, one object: the sealed 4B, +14.3 %, too
high on 7 allocations of 7; the law's pick did not raise MMLU (63.12 for 63.37).

**O9. OBSERVATION. OURS** (*computed*, CRIT section 3; toys with RANDOM weights, D = 48, 8 blocks). Deletion: K0 1.4 to
2.05 times too high and any linear map of G within 1 to 4 %, the one read on the clean stream and the one read off
the trajectory included. A coder calibrated on the clean stream: K0 and the response-only laws 9 to 12 % LOW, r2 above
1. White noise: nothing needed. An error component along the gap and outside the span of G: every law built on G
fails by 2 to 16 times.

**O10. OBSERVATION. OURS** (journal 236). Every law costs more coded passes than assembling the model.

**C1. CONJECTURE. OURS** (M3 2.4, 2.6; M1 2.2 iv); the one-layer fact is KNOWN (centroid gain; 2/pi for sign weights).
The class statement predicts from the weights: a least-squares code at a low rate loses a share of response equal to
its distortion (a sign code about .36 a matrix for Gaussian rows), a min-max grid none. The scope of O1 would then be
"projection or least-squares code", not "under 1 bit". Tested on deletion only.

**C2. CONJECTURE. OURS** (M2 section 4). Under 1 bit the right zeroth order is the thinned network, each original group
times what it keeps of its answer, not "the clean error plus a correction". Scored by nobody; v1 is its nearest
scored form.

**C3. CONJECTURE. OURS** (CRIT 3.4). n_k has a coherent component along the gap, outside the span of G, of a few
thousandths a group, and it is the 0.6B's GPTQ leak (.88). The one reading on disk has the other sign on MLPs (D2).

**C4. CONJECTURE. OURS** (M2 section 5; M3 3.3); the final norm as a common factor on the logits is PUBLISHED for
ablations (2402.15390 section 3.1). A second moment, the amplitude, closes the readout: alpha = a sum over
writers of (direct logit share) x (kept answer), with three causes (the coder's static loss, the starvation of
original groups fed a damaged stream, the final norm). The sum is an IDENTITY as an accounting; no array holds its
terms.

**C5. CONJECTURE. OURS** (M1). Masks chosen by output energy are in generic position (post hoc, O4). The first-order
contraction of the residual along the gap is the downstream shadow of the upstream lost response.

**C6. CONJECTURE. OURS** (M2, P3). The odd slope of a group's error energy lives in the span of the token's own clean
writes.

### A.4 Removed as redundant, and what stays with its reason

- The memory c, as a term and as a name. CRIT 2.2: "The memory c is not a term of the KL". M2 section 5: "The memory c
  does not appear: in an energy closure it enters only through X". It stays as a coordinate (I4).
- The energy r2: NOT removed. Reasons quoted: CRIT 3.6, calibrated coder, "only an energy read at the displaced
  stream repairs it"; M2 section 4, "the source's susceptibility changes the injected energy by Lambda Q R". On the
  lab's arms it is not separated from zero (O5).
- The displaced probe of P: not separated from the clean reading on 25 arms (CRIT 1.4). It stays open, because v1 ran
  on 2 container arms of 8 and because M1 4.5 reads P above Q; E1 decides.
- alpha, the noise, the top-1, the compensable share, the crossover a_c: "readouts of the predicted gap, not terms"
  (CRIT, line 6). The compensable share is PUBLISHED (CoreQ 2602.05902). a_c stays as an observation on probes (its
  sign by coder type on four models; its values depend on the averaging form by 7 to 59 %).
- The outputs' amplitude as a state propagated block by block (T4).
- M1's theorem C (a refit on the clean stream gives Q = S_e S_g^-1): true, used by no line here; its author:
  "Nothing new is claimed on it".
- M3's corollary 2 (kappa = 2^(-2 rate)): two points; its author: "a mark on the page, not a law".
- The word "law". CRIT 2.3: "Closure of the published recursion by a fitted linear surrogate of the interaction".

### A.5 Dictionary

| here | journal, dossier, v4 | M1 | M2 | M3 | CRIT |
|---|---|---|---|---|---|
| G_k | G_k (R_k in the operator's text) | G; f at first order | G | G = J_k d_k | G |
| E_k, e_k, I_k | same | E, e, I | E, e (C at block level), I | E, e, I = D_k d_k | same |
| P_k (matrix) | Q'_k | P | P_k; a scalar "P" in sections 2 and 5 | Q'_k, a scalar | Q' |
| n_k | (c - 1) eps + sqrt(r2 - c^2) \|eps\| z | rho | (c - 1) eps + w | iota_k (a vector) | I + Q' G |
| Q_k, o_k, eps_k | Q, b, eps | Q, b, eps | Q, b, eps | Q, b, eps | Q, b; N_k for the random part |
| c_k, r2_k | c, r2 | c, r2 | c, r2; c_block, e_block for the raw error of a block | c, r2; I2 = 1 + r2 - 2c | c, r2 |
| kappa_k | kappa (journal 210, 212) | kappa | P (scalar), "kappa by block" | kappa_Sigma | kappa, "scalar share" |
| D_k | none | iota | none | D_Sigma | E_I/E_G |
| Y_k | none | none | none | E_Sigma | none |
| chi_k | none | chi | none | the class (0, 1/2, 1) | none |
| a, b, eta | cosine of journal 206 | none | chi, rho, eta | c_k gamma_k, gamma_k^2, eta_k | none |
| Gam | the published gain | none | gamma | Gamma_k(0)/(1 + eta_k) | none |
| R | t (a per-token mean) | none | R | T_k | t |
| q, s | none | none | Q_l, e_l | sigma^2; none | E_C; none |
| A; A/(1 - Gam) | none | none | A; iota | none | none |
| lam_M | "level constant" | none | kappa (per model) | none | none |
| alpha, beta, zeta | alpha, b, eps | none | alpha (no intercept), zeta | alpha, b, eps (rank or letter intercept) | alpha |
| Pi (REMOVED neurons) | mask | Pi | M (removed set) | Pi is the KEPT projector | P (removed columns) |
| D/N | none | alpha | none | none | D/n |

Clashes to keep in mind when reading the notes side by side. iota: D_k in M1, A/(1 - Gam) in M2, the vector n_k in M3.
chi: kappa/D in M1, <d, G>/|d|^2 in M2. rho: n_k in M1, |G|^2/|d|^2 in M2, cos(theta) in M3, <g, G>/|g|^2 in the code
of v1. kappa: the lost response everywhere, but also the loss of drive of a matrix's input in M2 T5 and the nat per
unit of gap in M2 section 4. P: the map in M1, also the carried gap d + G in M2's energy step, the mask in CRIT 3.9.
Q: the clean map, also the clean error energy in M2, also the second-order coefficient of r2 in the journal. alpha:
the readout amplitude, also D/N in M1, also the strength of a compensation in file B. gamma: the gain in M2, |G|/|d|
in M3. E: the error field, also the energy kept in M3 2.4.

## B. The operator's four levels after tonight, and his question

**Level 1, optimisation.** Derived: nothing. It is a definition (M3 section 1): Q* = argmin over the transformations
within a budget of the KL on the target text, under a floor on the top-1 agreement; the target text is an argument,
like the budget; the constraint is not redundant with the objective, because a contraction of the logits raises the
KL and changes no answer. Published by others: forecasting an assembled model from pieces above 3 bits (HIGGS
2411.17525, Puzzle 2411.19146, 2611.12634, SaturQ 2607.12266), pair terms at 2.5 to 3 bits (2609.09867), the advice
to calibrate on the target (2608.21019). Gap: every decision use tried here failed or tied (the 4B pick on MMLU, the
dose, the K-list, the matched-KL control); a predictor is worth using only if it ranks candidates above the
calibration-draw floor (.03 to .05 nat), scores a combination without a pass, and serves a search over far more
combinations than one can assemble (M3 6.1); the laws on disk fail the second condition; the scalar form that could
meet it (A2) has never chosen anything. The link from level 1 to the product result (21.77) is not made by any note.

**Level 2, propagation.** Derived: the operator's equation is exact with its remainder named (I3); the remainder is
one vector with three coordinates (I4); its mean part is fixed by the type of perturbation (I5), exactly for a
deletion (T1) and to first order for an additive error (T3). Published by others: the recursion, the three-term
split, the scalar transport, the opposition of the original's response to the gap. Gaps: P for a real container
needs the kept neurons' coder and the shipped down (two measured corrections of opposite signs); the source's change
of energy on the displaced stream for calibrated coders is not computed by anyone; attention has no theorem; reader
matrices (gate, up, q, k, v) are outside M3's formula; nothing is evaluated without the true gap, which is the
assembled trajectory (CRIT 1.1, 1.5).

**Level 3, outputs.** Derived: zhat = cos(theta) z + sin(theta) zeta (T4, in print); alpha is a readout formed at the
last norm; alpha depends on the intercept and on the candidate set (.718 and .537 without an intercept, .663 and .443
with one, same arrays). Refuted by their authors' own sealed lines: amplitude and noise as one angle (M2 P1 on MMLU;
M3 L3a on running text); the noise covariance's shape as a property of the original (M3 P1). Published by others:
the amplitude loss observed, its cause stated unknown (2608.06564), the rotation formula. Gap: the three causes of
alpha are an accounting whose terms no array holds; a cause of an amplitude below 1 is known for ONE quantizer and
nobody, here or in print, carries it through the layers to the logits.

**Level 4, decision.** Derived: the exact functional; its second order, with a contraction term that costs KL and no
answer. Published by others: the margin model fitted on the coded model, the square root, the invariance under a
rescale. Gap: the reduction to (alpha, beta, Sigma) fails on both readouts, in opposite directions; on running text a
token scale read on other coders repairs most of it (one model, one text, one draw); on a task readout the missing
object is not known (M3 4.3: the link between the residual and the question's clean pattern). On this bench the
decision has one measured degree of freedom, the KL.

**"Are the lost response, the memory and the fresh energy three properties of one operator?"**
Agreed, independently, by M1 (1.2, 1.4), M2 (section 0), M3 (2.3) and the bibliographer (file E, line 10): they are
the first moment and the two-point function of ONE field, the coded group's error field E_k, read along the gap; in
the frame (response, clean residual, rest) they are three coordinates of one vector. This is an identity and replaces
no coefficient.
Agreed by all four notes: for coders that delete there is one operator, exactly, at every gap, for any weights: the
readout of the removed neurons, -W_d Pi, applied to the ORIGINAL group's activation field. The lost response is its
Wiener filter on the response, the unexplained part is that filter's error (mean T, covariance T - T^2, a Bernoulli
law), and memory and energy are the two-point function of the removed neurons' own output. No coder parameter is
left.
Stated by M1 (2.2, 5) and by the bibliographer (file E, lines 7 and 10), with CRIT's table K as the toy: for additive
and for calibrated coders there are two objects, a gain (zero in the mean, or the coder's bias) and a kernel (the
coder's variances through the block's tangent features); a centroid code ties them by one scalar relation. M3 (2.5)
splits otherwise: one operator for the part of the gap that is noise, and the error field's own derivative for the
part tied to the token; he finds "no single object that gives L, the odd slope".
Not agreed: (1) whether the one operator can be taken on the group's OUTPUT (CRIT's v1, scored) or must be taken on
its hidden field (M1's theorems A and B and bound R3; M2 T6 calls the output form an approximation); the KL tables do
not separate them. (2) M3's theorem of one noise operator for an idealised gap is true and describes no measured arm.
The form that covers both classes, which M1's table 2.4 contains and no note states as one line: E_k(x) = L_k[psi_k(x)],
psi_k a feature field of the ORIGINAL group (its activations for a mask, its tangent features for a weight error), L_k
a linear map fixed by the coder (-W_d Pi, exact; the weight error, to first order). Status: THEOREM in the two
classes, with their hypotheses; not a reduction, since L_k has as many numbers as the coder.

## C. The referee's thirteen questions

| # | question, short | answered by | answer, or "not answered by any note" |
|---|---|---|---|
| 1 | is your operator v1; what do you add; on which arm do the two differ | M1 1.3, 2.4, 3 (R3), 4.5; M3 2.3 | M1: not v1 in general. The difference as a formula: v1 sets P := Q and the residual's two-point function to the original output's; the exact forms are P = S_r S^-1 for a mask and a kernel on hidden features for a weight error; P reads above Q by .025 to .044. M3 adds the class formula. The arm of `duel/figure.csv` where they differ by more than its standard error: **not answered by any note** |
| 2 | which quantity is not a readout of the recursion; one prediction the train assembly cannot make | M1 2.2 (iv), 4.3, P3; M3 2.4, P4 | Quantities from the weights before any pass: the bias lambda of a coder, kappa of a writer, D at 3 bits from its value at 6 bits. All are statements about terms of the form. A KL or top-1 that the train assembly cannot give: **not answered by any note**; M2 section 5 says the closure "is worth nothing below the accuracy that the probes were supplying" |
| 3 | is c in the final form | M2 section 5 step 4; M1 1.2 I5, 1.3 A1; M3 2.3 | M2: it goes from the energy closure. M1 and M3 keep it as a coordinate. The cross term it enters, with its measured size: only the term the blind draw drops is sized (-.3 to -.8 % a group, journal 210). No note renames |
| 4 | Q': one object or two | M1 2.2, 2.4, 5; M3 2.4 | Two, under one definition. A filter with spectrum in [0, 1] for a mask; a zero-mean matrix, the visible share of the weight error, for an unbiased coder. M1 5: "The unification itself, outside deletion" does not hold. M3's identity gives both scalar regimes, not the matrix that carries 28 to 66 % of I at 3 bits |
| 5 | calibrated and projection coders as two limits of one expression | M2 section 3 (T5), section 4; M1 2.2 (v) | The expression exists: A = Lambda q - p, with the anisotropy R_S of the coder's error raising Lambda and the lost response making p. It is evaluated for no calibrated coder ("for GPTQ it is not computed", M2). So: fitted after the fact |
| 6 | what is a property of trained networks; what fails on a random twin, with its size | M1 2.5 (1), 4.5 | The accounting passes on a twin. What differs: the value of kappa at a rate (.266 trained for a neuron count of .516; on a twin with equal neurons, .516), the share a token-independent map catches, the dynamics. The spectrum's shape does not differ (masks at generic position). Sizes on a twin: kappa = the count (.516, .773); the matrix share by T2, .68 and .85; the excess of the transport: **not answered** (CRIT's toy, 8 blocks and D = 48, gives 1.4 to 2.05) |
| 7 | bound the error of the independent-draw assumption; the GPTQ leak and the 4B's bias, with sign | M1 3, "What blocks more" (b); M2 T4 | M1: "I have no bound". M2 gives the lever (a gain off by 1 % moves the level by 7 to 11 %). The .88 and the +9 to +14 %: **not answered by any note** |
| 8 | numbers a group; error against rank; smallest sufficient statistic | M1 1.4, 4.5; M2 section 5; M3 6.2 | M1: (P; c, r2 - c^2) has no redundancy; for a mask two D x D Grams of the original give everything; in generic position the spectrum of P has one input, its mean (post hoc). M2: six numbers a block and one a model, and it does not close under 1 bit. Error against rank: **not answered by any note** (E1 tests it) |
| 9 | alpha: state or readout; a second quantity at level 4 | M2 section 1 (T2), 5; M3 3.2, 3.3, 4.2, 7.1 | A readout (both). M2's conjecture and M3's accounting make it a SUM over writers, not a propagated state. Second quantity: on running text the token scale of the noise (4.9 to 1.2 points, eight arms); on a task readout the amplitude (9 to 19 % of the letters' KL is contraction that changes no answer). In points of top-1 on a task readout: **not answered** |
| 10 | which decision does the form change, against the floor | M3 6.1 to 6.3 | None is claimed. A design: seven arms at .97 b/w on the 0.6B, the order of the joints hashed. An expected size against .03 to .05 nat or against .32 point of MMLU: **not answered by any note** |
| 11 | quantisation against any perturbation; place a low-rank update, a pruned network, a fine-tune delta | M3 2.4, 5; M1 2.4 | Pruning of units and rank truncation: the projection class. A fine-tune delta and a low-rank adapter: a signed update, kappa of either sign, "a GAINED response" when negative, no evidence. The last two fall in none of CRIT's three classes (projection, calibrated, white noise): M3 adds a class for them |
| 12 | a number and a kill line for: a scalar Q'; a Q' off the trajectory; Pleias at .5 and .6; a sign code | M3 L4c, 6.3; M1 P2c, P3, P4; M2 N5 | Scalar: M3 L4c (the walk with kappa from the weights within 15 % on three classes, his odds .35), not on the containers; M1 R2 gives what a scalar leaves of the interaction, kappa (1 - kappa) \|G\|^2, and no KL. Off the trajectory: **not answered** (M1's P2c is on the scale along the same direction: flat within 20 %, held on disk). Pleias at .5 and .6: no line on the KL; M1 P4 and M2 N5 give lines on kappa's kept part and on the ratio of decay rates. Sign code: M3 gives kappa about .36, with no kill line |
| 13 | identity, theorem or fit; measured size of each violated assumption | M1 4.1, 4.2, 3 (R4); M2 section 5; M3 2.5 | Labelled in all three. Sizes: hypothesis H in trace, 3 to 5 % (correlation of kept and removed parts +.02 to +.03); one map for all scales, 2 to 4 % then 8 to 17 %; first order in the weight error, .05 at 3 bits (*estimated*); the cross term, under .02 off the containers and -.06, -.10 in them; independence of the gap from the token, violated at first order. H as a matrix: not checked (two Grams missing) |

## D. Contradictions and tensions

### D.1 The four of journal 249

**D1. At 3 bits, what buys the points.** M1 (2.5, item 2): half of K0's error goes with the map, and the map there is
"a zero-mean matrix", a shear, not a lost response (kappa .009); the rest is decided by memory, energy and cross
terms, which he could not evaluate. M3 (2.3, 6.2) builds on "3 points at 3 bits" for memory and energy. CRIT (2.1):
K0 to v1 is real (-9.3, CI95 [-14.6, -3.2], 11 arms); v1 to F and F to v4 are not separated, and the 3 points are the
0.6B's GPTQ arms. M2 (section 4): at 3 bits the interaction's net rate changes sign with the coder and the model
(+.011 to +.015 independent GPTQ, -.018 sequential GPTQ on SmolLM2, -.028 rounding on the 0.6B). What no note did:
split v1's 9 points between its map (Q on G) and its two-point terms (both computed from the original's output).
Settles it: on the 11 arms, v1 with its map set to zero and v1 with c = 1 and r2 = 1 (no pass beyond v1's own); then
CRIT's three more calibration seeds.

**D2. The 0.6B's GPTQ leak (v4 at .88 of the true final energy).** CRIT (3.4 i): a coherent share of the residual
along the gap, .0012 a group, would give .88 over 54 groups. Against, three things. (a) Journal 210's added reading,
which M1 quotes in 1.3: the term a blind draw drops is NEGATIVE on 27 MLPs of 27 for GPTQ at 3 bits (-.32 % of the
output error energy): from that term the law should be too high, not low; attention was not read. (b) M2's T4: the
final gap of that arm crossed 7.1 to 7.3 blocks on average, not 54 groups, so the share needed is about .004 a group
(*computed* by me from the two notes; M2 adds that his path count is short by 2.5 on this model). (c) M2's own account
needs no new term: on this arm the interaction is a gain shift of +1.5 % a block (A = +.015), and by T4 a law that
misses .7 to 1.8 % of gain a block ends at .88 (*computed* by me: ln .88 over 7 to 18 blocks). v4 would then be
missing half of that shift or more; why is not said. M1's conjecture (1) is NOT a rival here: it is about the odd
slope of the residual's energy under 1 bit. Settles it: CRIT's reading, with <w, d> apart from <(c - 1) eps, d> (the
law carries the second) and attention apart from the MLPs, on the assembled train windows of that arm. One pass.

**D3. One object or two.** Part B. Settles it: E1's columns (v1; the map cut in rank), and one pass of the original
with the mask for the two Grams.

**D4. Near-marginal stability.** M2 section 2: two models, a leak of 4 to 8 % a block made of terms several times
larger. M2 section 6: four lines frozen from them, all refuted on Llama's four stored arms (leak 19 %). Two cautions
his note gives and the journal dropped: the block arrays are pooled, and by journal 208 about 30 massive positions
may carry half of Llama's pooled stream energy; the two-model medians start at block 5 for the same reason. So "not
general" is safe as "not shown to carry", and "Llama leaks 19 % a block" is not established per token. Settles it:
the same block terms with positions kept (one pass a model).

### D.2 The others

**D5. M2's T7 against file A (settled, `SYNTH/t7.out`).** M2: a recursion whose gains are read on the assembled run
"has gamma + A in place of gamma" and so needs no interaction term; journal 247 took this as the answer to the tension
with arXiv 2608.08188. File A: that paper's gain (eq. 14) is the ORIGINAL block fed the assembled model's state, and
what it drops (eq. 17) is the interaction's energy and all three overlaps. *Computed*: from M2's own block terms, the
recursion R' = Gam R + q with each arm's own Gam = Rprop/R gives a final R over the true one of 2.33 and 4.09 on the
two .5 b/w arms and .69 on SmolLM2's 3-bit rounding: the three values journal 175 reports for its implementation of
the published recursion. So that gain does not contain the interaction (if it did, the .5 b/w arms would close). Why
it closes elsewhere (within 15 % on 18 arms of 21): the two dropped pieces, the interaction's net energy sum A R and
the overlap of the carried gap with the clean error, have opposite signs on 18 arms of 21 and are each at most 30 % of
the final R off the containers and the 3-bit roundings (0.6B independent GPTQ: +26 and -18 %); on the two containers
they are -5.4 and +3.4, -5.8 and +3.6 times the final R. T7 is true of a recursion with NET gains and false of the
published one as file A reads it and as the lab implemented it. The lab's implementation failed its reproduction gate
(journal 171): this is a statement on our arrays, not on their paper. Eq. 14 should be read once more by a person.

**D6. "6 to 12 % of I the map leaves" (CRIT, lines 2 and 1.2) against ".70 to .76 explained" (M1 1.3, 4.4).** Settled
(`SYNTH/r2b.out`, validation, assembled displacement, medians over groups). On the two .5 b/w arms the map alone
carries .70 and .77 of |I|^2 on MLPs (.80, .85 in attention); the memory term (c - 1) eps a further .15 (.07 to .09);
the fresh part w is the .06 to .12. CRIT's figure is what the map and the memory term leave together, as his own
caveat says. Consequence for "the memory is redundant": on containers the read c is .23 and .13 on MLPs and its term
is a sixth of |I|^2; what CRIT showed is that READING it adds nothing to computing it from the original's output.

**D7. Which share enters the dimension count.** CRIT 1.3: p + (1 - p) D/N = .847 at p = .77, the count of removed
neurons, beside "72 and 83 %". M1 2.1, 4.4: the mean of the spectrum is the response share; with kappa = .50 the same
formula gives .667 on the 0.6B at .5 b/w. Read: .70 (MLPs, validation, D6). The response share is the one that
matches; the count overstates. The trained network enters exactly there (half the neurons carry a quarter of the
response). SmolLM2's kappa is in no note, so its .77 is not compared.

**D8. One angle on running text.** M2 (section 1, P1c): "HOLDS" (log-log slope .989 of the noise on 1 - alpha^2, eight
arms), with a constant that moves from 3.4 to 12.1. M3 (L3a): "KILLED" (energy ratio 1.24 to 4.24 for a line of .85
to 1.15; his constant 2.6 to 5.6 with a rank intercept). Not the same line: M2's allows any constant, M3's asks for
1. By M2's own rule on the MMLU dumps (a spread above 3 refutes) his running-text spread of 3.6 would refute. Both
end on "two moments". The journal's "held on running text" should read: a slope of 1 across eight arms of one model.

**D9. Where the containers' amplitude loss comes from.** M2 (section 1, N5): a coherent loss that follows the lost
response (.20 and .38 for a mean lost response of .31 and .50; sealed ratio .55 to .85). M3 (3.4, 7.1): the containers
sit on the four roundings' curve alpha(noise) within .005, and roundings have no lost response (.009): so the loss is
starvation and the final norm, and the lost response REDUCES it ("a group that is gone cannot be starved"). Same
eight arms, opposite attributions; both post hoc. Settles it: M3's pass with hooks on the readout (direct logit
shares and kept answers by group), or two arms of equal output noise and different kappa (the container with its
rows rescaled, M3 6.3, arms e to g).

**D10. Scalar or matrix.** CRIT 3.1: the exact scalar a block is 12 to 19 % too high in KL for a pure deletion in the
toy (with the remainder drawn as noise). M1 4.4, 5: the matrix explains twice the scalar on containers; "P is an
attenuation" is false on the data. M2 section 5: the scalar gives the level of the pull (.116 to .167 for .138 to
.154) and none of its order over blocks (rank -.05, +.03). Against these, M3 6.2 and L4c rest on one scalar an
option (his odds .35). Settles it: E1's scalar column, scored with and without the remainder drawn.

**D11. The metric of the class formula.** M1 (2.2 iv, P3b): the bias is read on the weights, Frobenius. M3 (2.4, P4):
in the metric of the input increments, closed by the calibration second moment H, "an APPROXIMATION, untested". M1
A': a refit is "tuned to one Gram and judged on another"; M1 4.5: the lost share of the response exceeds the lost
share of the clean output by .025 to .044; journal 212: the removed neurons' output falls two to three times faster
along the gap than the activations' energy. Three metrics (Frobenius, clean activations, increments along the gap)
and the evidence says they differ at the size of M3's own tolerance (.03). Settles it: experiment 2, with kappa
computed in the three metrics before the probe.

**D12. Is a container's clean error small?** M3 2.2: a refit can make e small and leave the derivative defect of
order one, "the containers after the refit of down are that case". M1 4.5: the clean map Q of the 1.0 b/w container
has the same spectrum as P and a mean of .333 for .373; M1 2.1: the shipped down "gives nothing back on the response
at 1.0 b/w". On M1's numbers the clean loss and the response loss are of one size. M1's means are unweighted (his
caveat). Settles it: the energy-weighted -<e, g>/|g|^2 beside kappa on the same windows, from arrays on disk.

**D13. "The only coordinate that does not vanish with the clean error" (M3 2.3).** By M3's own class 3 and M1's (iv),
kappa = D for a least-squares code: it vanishes with the distortion, linearly; the two other coordinates carry
|eps|/|h|, of the order of the square root of D. The ordering that follows is the regime table: the residual terms
dominate at a small distortion, the lost response at a large one, and it is zero at any level for an unbiased noise.
M3's sentence holds only across classes, not inside one. A wording to fix, not a result to change.

**D14. Law F's assumption.** M2 T6: giving the residual the two-point function of the whole block's output is "the
natural assumption for a deletion", and under 1 bit F is "the model that fits that coder". M1 5: it "fails for the
levels" (the removed neurons' output is not representative of the block's). CRIT: on the KL, F, v1 and v4 are not
separated under 1 bit. Settles it: the removed neurons' own two-point function against the block's, one pass of the
original (tonight's mask test covers it; not read).

**D15. The scope.** CRIT (attack 5, E3): "under 1 bit" or "projection, coded alone"? His kill line: K0 within 30 % on
a sign code. M3 (2.4, 6.3): a sign code with least-squares scales has kappa = D, about .36; the lost response is "the
price of the rate". Applying M1 2.2 (iii) and (iv) with file E's constant 2/pi (my application, not his): for down and
up both coded the kept factor is (1 - .36)^2, about .41, before the gate. M3's number is for the writer alone. Nobody
ran a sign code. Settles it: experiment 2.

**D16. M2's N5 against M2's N2.** N5 was sealed (an interaction three times the leak, K0 at 2.5 to 4 times the true
energy, on a family never opened) before the Llama arms were read; N2 then failed there. By M2's own form the ratio
is one minus A over the leak and moves with the model: with Llama's stored medians and a lost response of .5 I get an
excess of about 2.0 to 2.3 (*estimated*, pooled energies, not sealed, D4's cautions apply). The other way: journal
144 (iii) has 3.5 on Pleias at 1.0 b/w. The ratio on a third model's containers is therefore informative whichever
way it falls; N5 as sealed tests a premise its author no longer holds.

**D17. "Never opened".** The dossier's rule 6 said it; M1's P3 and P4, M2's P3 and N5, M3's P4 repeat it. CRIT 4.1
and journal 240: Llama has four duel arms and a 1.0 b/w container; Pleias has containers at 1.0, .75 and 1.5 b/w. M2
read the Llama arms. Every "blind on Llama or Pleias" in the three prediction files is at best "a quantity never
read on a family already opened".

**D18. Inside CRIT.** Line 5: "REDUNDANT, the memory and the energy". Section 3.6: for a calibrated coder "only an
energy read at the displaced stream repairs it". Both stand once split: c is redundant (identity and toy); r2 is a
second mechanism for calibrated coders in the toy and is not separated on the lab's arms.

**D19. The factor near 3.** CRIT's toy: 1.4 to 2.05, levelling near 1.9 with depth. M2: a ratio of two decay rates,
4.2 and 3.9, reached in part after 28 or 32 blocks; "whether that equality is more than a coincidence is not known".
The bench: 2.7 to 3.0 on two models; journal 144: 3.1 to 3.6 on the 0.6B and Pleias. No note derives 3.

### D.3 Proofs

Checked line by line and right as written: M1's theorem G, A, A', B (iii), (iv), (vi), C, R2; M3's 2.4 with its
classes and corollary 1; CRIT's 3.9; M2's criterion T3, the coded gain p, T5, the readout identity T2.

1. **M2, T0.** "its energy is wrong by |dP G|^2 - 2 <dP G, I + P G>". The represented vector is I - dP G, so the energy
   changes by |dP G|^2 - 2 <dP G, I>, that is |dP G|^2 + 2 <dP G, P G> - 2 <dP G, I + P G>. The middle term is missing; in
   the least-squares frame it is the only cross term left, and it is the one "of the size of the lost response
   itself". M1's theorem G has it (`alg.out`: true 1,112,179; M1's form 1,112,179; M2's as written 426,432).
2. **M3, 2.5.** With eps' = eps + I + Q' G as defined in his 2.3, eps' = eps(nu') + (Q' - Q) G. Then r2 = 1 exactly, as
   he says, and c = (noise stability of eps) + (Q' - Q)^2 |G|^2 / (2 |eps|^2). The memory formula needs Q' = Q, which his
   own lost-response formula does not give in general (`alg.out`: c .719, stability .676, corrected .719).
3. **M2, T4.** "at most min(N, 1/(1 - gamma))": true when the sources do not decrease with depth; a source
   concentrated in the first blocks has a path of N whatever the leak. The computed paths (7.0 to 10.8) do not use
   the bound.
4. **M2, T7.** Its premise on what an assembled-run gain contains is false for the published form (D5).
5. **M1, B (ii).** "Unbiased" is defined by the vanishing of the mean over an ensemble of coders. Rounding to nearest
   and GPTQ are one deterministic draw; the measured kappa is .002 to .011 and never negative on 27 MLPs (CRIT 2.2):
   small, with a sign, consistent with his second-order term, not derived.
6. **M3, 2.4.** A theorem by its classes only; its formula is the polarisation identity and needs no linear writer
   (I5). The hypothesis "the rest of the group unchanged" excludes every real container (gate and up are coded).
7. **M1, 2.1, free limit.** Quoted from memory; equal to CRIT's 3.9 in the limit; CRIT's is the proof to cite.
8. **M1, I2.** "1 - P_t = A_Fhat,t A_F,t^-1" assumes an invertible averaged Jacobian; behind a pre-norm the Jacobian at a
   point is singular along the stream (M2 T1). Not used further.

### D.4 Journal point 249, checked

- Agreed (1), (2), (4), (6): right. Add to (2) that M1's and M3's statements are one identity (I5) in two metrics
  (D11).
- Agreed (3), "the thinned network (M1, M2, CRIT)": M2 states it; M1 proves the masked form for a pure deletion; CRIT's
  v1 is a surrogate of it; nobody scored it; and it is for the lab's containers, not for "under 1 bit".
- Agreed (5): add the pooled-energy caution (D4).
- Agreed (7): M2 and M3 differ on running text (D8).
- Not agreed (b): mispaired (D2). (a), (c), (d): right; see D1, part B, D4.
- Missing: D5 to D19; M2's N5; M3's P5 and his frontier test; M1's list of lines to freeze next; CRIT's two cheap
  controls (the random-weight twin, the coherence reading) and his four send-backs.
- "All sealed by their authors": the hashes are local, with no outside stamp (M2 and M3 say so); E2, E3 and M3's
  frontier test are designs, not hashed lines.

## E. Trained network or not; quantisation or not

**Reproduced with random weights** (CRIT's toys; M1's theorem A holds for any weights): the interaction of a deletion
is minus the removed part of the response; the transport overstates the damage of a deletion, the more so with the
share removed and with depth; a linear map of the original's response repairs it, read on the clean stream or off the
trajectory as well; the share of the interaction a matrix carries is a count of dimensions; a coder calibrated on the
clean stream has an error that grows off it (K0 low, r2 above 1); white noise needs nothing; a bias, a gain above 1,
a saturation, a norm do not break the regression.

**Not reproduced, or measured only on trained models** (each is where a statement about language models could live):
- which units a container removes: .52 of the neurons for .27 of the response, .77 for .50 (M1 2.5; CRIT 1.3). On a
  twin with equal neurons the lost response is the count.
- the size of the excess: 2.7 to 3.0 measured for 1.4 to 2.05 in the toy (not a twin of the 0.6B: 8 blocks, D = 48).
- the sign of the plain sum's error: 6 to 23 % LOW on real containers, 30 % high in the toy; M2 section 4: the KL per
  unit of gap is 8 nat for the containers' coherent gap against 3 to 4 elsewhere.
- the large interaction of real 3-bit rounding (its energy 1.4 to 1.65 times the clean error's) where white noise in
  the toy has none that matters.
- the failure of derivatives at the clean point on real arms (CRIT 3.5: "NOT a generic effect").
- the opposition of the original's response to the gap (a < 0): published for pretrained networks (2609.11716).
- everything at level 4: margins, the contraction term, the token scale.
What the data say is NOT specific to training: the shape of the map's spectrum given its mean (M1's X4 failed in that
direction: the masks are at generic position, not better aligned).

**Holds for any perturbation of the parameters of a pre-norm residual network**: I1 to I5, T4, T6's identities, T7's
functional. Nothing in them refers to a grid (M3 section 5).
**Holds by class**: T1 for any removal of hidden units, and with another projector for rank truncation of a writer;
T3 for any small additive change: noise, a fine-tuning delta, a low-rank adapter (a signed update: kappa of either
sign). Only the deletion class and two grids were measured.
**Specific to quantisation**: the frontier between distortion and lost response at a given partition (unshrinking a
least-squares code costs D/(1 - D)) and the rate that bounds the distortion from below; that ordinary grids at 3 bits
and more ADD energy (Y = 1.03 to 1.15 on four arms) and so lose no response: a fact about uniform grids, not about 3
bits.

## F. The claim that can be defended today, and the claims that must leave

**The claim, three sentences.**

(1) For the lab's sub-1-bit containers (whole MLP neurons deleted, attention cut to low rank, every group coded alone,
one builder, .5 to .9 b/w, Qwen3-0.6B and SmolLM2-360M, eight arms), carrying each group's clean error through the
original network overstates the assembled KL 2.7 to 3.0 times, and a fitted linear map of the original group's
response brings it within 7 %; for a pure deletion the mechanism is a theorem that needs no training: the coded group
answers an inherited gap with the original's answer minus the removed neurons' part.

(2) Which coders lose response is fixed by their type through one identity, kappa = (D + 1 - Y)/2: nothing for an
unbiased noise, the distortion itself for a least-squares code or a projection; on disk it reads .32 to .50 on three
containers (.27 to .50 for their mask part alone) and .002 to .011 on four rounding or GPTQ arms of two models of one
family; the algebra is the gain of a quantizer, known for one layer, and its use on the response to an inherited error
was not found in 95 web searches and 45 citing works.

(3) Nothing here predicts what assembling the model on the same 32 train windows does not predict as well or better;
no law has changed a decision that held on a benchmark; an untrained stack shows the same effect; no number was
measured on a family never opened; and under 1 bit the plain sum of single-group KLs times one constant is not yet
separated from the law.

**Must leave every document.**
- "Llama-3.2-1B and Pleias-350m are unseen", "never opened", "kept for the blind test". They were opened on
  2026-12-26 and Llama is in the duel.
- Presented as ours: the recursion; the three-term split; "the interaction is never explained" (SSRN 7737138 explains
  why it is small at 4 bits); compensation of inherited error and its two targets (LoaQ, GPTAQ, QEP; the target dates
  from 2010.15979, 2020); the compensable share (CoreQ); a closed-form strength (CoreQ; 2610.16020); a compensation
  built before the prefix is coded (2610.07522); the margin model; the square root of the KL; calibrating on the
  target; the rotation at the readout; the opposition of the response to the gap; "blind" for a KL at 4 to 8 bits
  (2611.12634); the sweep in the size of the gap (SSRN 7506679, to cite before our two-term reading).
- A number from two models stated as a constant: "a factor near 3"; "near marginal stability" as the reason for the
  regimes; "about 3 nat per unit of relative gap"; "the gain is coder-free"; "the crossover is above 1 for containers
  and below 1 for GPTQ" as a law; "the kept neurons answer 5 to 7 % less" as a constant of the coder (three arms, one
  family, and it moves with depth); "kappa = 2^(-2 rate)".
- "The lost response alone predicts KL, amplitude, noise and top-1 under 1 bit, blind": F was chosen after the fact,
  the amplitude ladder is one model with known KLs, and the mechanism is not about trained networks.
- "Under 1 bit" as the scope. It is "the lab's containers" until a sign code or the trained recipe is run.
- "Memory and fresh energy are worth 3 points at 3 bits."
- "Predicted before assembly", "no coded group is run on a displaced stream", "MB carries a probe-free claim": the
  displacement is the assembled trajectory's, and for a deletion the masked original at that stream IS the coded
  group.
- "The law holds on the 4B." "The law explains the 21.77 result." "They add noise, we delete" as the contrast with
  ShamAN-Q.
- "alpha is the accumulated lost response." "Amplitude and noise are one angle." "Row scales restore the amplitude."
- "Three properties of one operator", without "for coders that delete".
- "The published 3-bit recursion needs no interaction because its gains contain it" (journal 247). "The map leaves 6
  to 12 % of the interaction."
- The word "law" for the fitted surrogate. The word "susceptibility" without saying of what to what.
- Still forbidden (BORDER.md section 7): "the published recursion fails below 1 bit".

## G. The programme

Needs: **disk** = arrays on disk only; **orig** = a pass of the original model; **asm** = a coded model built and
assembled; **new** = a family never downloaded. Ranked by what the outcome would change in part A.

| rank | experiment or sealed line | author | tests | needs, Mac hours | changes in part A |
|---|---|---|---|---|---|
| 1 | E1: on the ten known container arms, F against v1, the map cut to a scalar, a diagonal, rank 8 and 64, a map fitted off the trajectory, the plain sum times a constant, the train assembly | CRIT 5 (frozen, queued) | A1; the "one operator" disagreement; D10 | asm, known arms; about 1 h | O1, the third sentence of the claim, whether P is a matrix, whether "law" can be said |
| 2 | Class test: four perturbations at the same single-group error (unbiased noise, magnitude pruning, rank truncation, sign code with least-squares scales), with the 8-level least-squares step against min-max; kappa from the weights in three metrics, hashed, then probed, then K0 and the joint | M3 P4 (and P5); M1 P3; CRIT E3a | I5 and C1 as a prediction; the scope (D15); the metric (D11) | asm + probes on the 0.6B, half a day; the blind part: **new** | I5 from identity to predictive class statement, or C1 struck; "under 1 bit" replaced or kept |
| 3 | Random-weight twin of the 0.6B through the same builder; K0 over the joint on Llama-3.2-1B containers at .5 b/w (opened: say so) | CRIT 1.6; M2 N5; editor's estimate (D16) | part E; whether "2.7 to 3.0" is a number or a ratio of decay rates | asm on random weights, 1 to 2 h; Llama builds, 2 to 3 h; no download | O1's wording, T6's use, the first sentence of the claim |
| 4 | E3b: the lab's trained recipe at .970 b/w, before and after its global stage: K0, v1, F, plain sum, train assembly, hashed | CRIT 5 | whether O1 reaches a model coded sequentially and trained | asm (on disk), hours | O1's scope; any link to the product result |
| 5 | The two Grams of the ORIGINAL with the mask (S_r, S_k, S_rk) on known containers: H as a matrix, P = S_r S^-1 against the stored map, the removed neurons' two-point function | M1 6 (tonight's mask test covers part; not read) | T1 on real containers; D14 | orig; under 1 h | T1's reach; A1's v1 clause |
| 6 | Coherence reading: <w, d>/\|d\|^2 a group, attention and MLPs apart, on the 0.6B's independent GPTQ arm | CRIT 3.4 (i), amended in D2 | C3; A1's dropped term; a cause for the 4B's bias | one pass of a known assembled arm | C3 kept or struck; A1 |
| 7 | E2: Pleias-350m neuron containers at .5 and .6 b/w, after rechecking joint over sum = 1.40 on 32 windows (opened on 2026-12-26: say so) | CRIT 5 | F against the one-constant rival | builds + asm, 2 to 3 h; no download | the last clause of the claim |
| 8 | v1 with its map set to zero, and with c = 1, r2 = 1, on the 11 arms at 3 bits; then three more calibration seeds on SmolLM2 and one other model | editor (D1); CRIT 4.3 item 2 | what carries the 9 points; whether r2 is separated | v1's own passes; then asm, hours | O5; A.4's line on r2 |
| 9 | Frontier test: seven arms at .97 b/w on the 0.6B (container, sign code, their unbiased versions, three row scales), the order of the joints hashed from the scalar closure | M3 6.3 (a design, not hashed) | level 1; A2; D9 through arms e to g | 7 assembled passes, about 1 h | the first decision use, or A2 struck as a tool |
| 10 | Hooks on the readout: direct logit share and kept answer by group, original and one coded arm | M3 10 | C4; D9 | orig + one known arm | level 3's gap |
| 11 | P3: the odd slope carried by the gap's part in the span of the clean writes | M2 P3 | C6; the ground of a two-moment closure | orig + coded pass; the 1.7B first; the blind part: **new** | C6 |
| 12 | P4: the kept neurons' loss, .045 to .075, on another family's containers | M1 P4 | T1's identity for real containers | Llama or Pleias containers (opened); blind: **new** | one clause of T1 |
| 13 | The tangent kernels at the displaced stream: c and r2 of a rounding arm with no probe | M1 6 | T3 (v) as a prediction at 3 bits | orig at the displaced stream | T3; O5 |
| 14 | The closure as a tool: P from the mask, Lambda from T3 and T1, blind score | M2 5 | A2 | orig + disk | A2 |
| 15 | Two arms at matched KL with alpha apart by .1 or more, a second model | CRIT 4.3 item 3 | T7's second quantity | asm | T7 |
| 16 | The 4B in the served form (block 0 coded, position 0 not restored) | CRIT 4.3 item 4 | O8's bias | the 4B, hours | O8 |
| 17 | Block terms with positions kept, the two bench models and Llama | M2 8; D4 | O6 per token | one pass a model | O6 |
| 18 | P5: kappa of Tetra-coded writers from the sealed weights | M3 P5 | C1 on the served format | disk (weights) | C1 |
| 19 | D over the squared step constant to 5 % from 6 to 4 bits; a container's spectrum at the free compression of its mean | M1 7 (to freeze) | O3, O4 blind | **new** | O3, O4 from post hoc to tested |
| 20 | The token scale read on the original alone, with a synthetic gap | M3 10 | T7 on running text | orig | O7 |
| 21 | N5 as sealed (ratio of decay rates -4 to -2 on a family never opened) | M2 N5 | superseded by row 3; re-derive first (D16) | **new** as written | none until re-derived |
| 22 | Read SSRN 7737138 and 7506679, and eq. 14 of 2608.08188 | bibliographer; editor (D5) | the OURS of I3 and T6 | reading | wording only |
| 23 | The gap with its regression on the upstream clean outputs removed: does the slope of r2 lose half of the container's excess | M1 6 (test of his conjecture 1) | C5 | one pass, known arm | C5 |
| 24 | The energy-weighted clean loss -<e, g>/\|g\|^2 beside kappa on the same windows | editor (D12) | whether a container's clean error is small against its response loss | disk | the reading in I2 |

A new download is needed by: the blind parts of rows 2, 11, 12, and rows 19 and 21. Everything else runs on models
already on disk. Before any model is called unseen, list the model cache and the journal for its name.
In progress and not read by me: `theory10/mask` (the main session's lines M1 to M8, with the random-mask control and
v1 added by addendum).

## H. In plain words (for a phone)

When a network is compressed piece by piece, the compressed network drifts away from the original as the text goes
up through the layers. At each piece the drift becomes: the drift that came in, plus the way the ORIGINAL piece
would have reacted to that incoming drift, plus the compressed piece's own mistake on the stream it really reads.
That sentence is exact. It is published by others, and it is the same bookkeeping as in the numerical solution of
differential equations.

What the notes add is one reading of the last part. Compare how the compressed piece reacts to the incoming drift
with how the original would have reacted. One share of the difference is proportional to the original's reaction:
the factor is the lost response. The rest has nothing to do with that reaction; the memory and the fresh energy only
describe this rest. So the three names describe one thing, the difference between two reactions.

Whether a compressed piece loses response depends on the kind of compression, not on how strong it is. A piece whose
neurons are deleted reacts with what the remaining neurons give: this is plain arithmetic, true for any network,
even an untrained one. A piece whose weights are rounded with an error that leans neither toward nor away from the
weights loses nothing on average. A code tuned for the smallest error always shrinks what it codes, and loses a
share of response equal to its own relative error. The mathematics is old in signal processing (the gain of a
quantizer). What we did not find elsewhere is its use on the reaction to an inherited drift.

What it gives: on our own sub-1-bit containers, on two small models, forgetting the lost response makes the
predicted damage about three times too large, and putting it back brings the prediction within seven per cent, on
eight cases.

What it does not give. It is not cheaper than assembling the compressed model and measuring it, and assembling is
more accurate. An untrained network shows the same effect, so this is not a discovery about trained language models.
No number was checked on a model family never opened. The step from the outputs to right and wrong answers does not
reduce to three numbers. It changed no decision that held on a benchmark, and it does not explain why our 21.77
recipe beats others.

Three experiments decide what stays: the control table on the ten known containers; four kinds of damage at the
same local error, with the lost response computed from the weights beforehand; an untrained twin of the small model
and a third model's containers.

## What I could not check

- No model was run. Everything I added is algebra, or a recount of arrays that the notes' authors had already read.
- The laws' code, `v4/V4.md` and the two encoder notes were not read. The description of v1 (P := Q, a kernel on the
  original's output) is from CRIT's text and the toy's listing, not from `law.py`.
- What 2608.08188's eq. 14 is: taken from files A and C. D5 shows that the lab's implementation behaves as file A
  describes; it does not show what the paper does.
- Journal 144 (iii) and 210 (added reading) are quoted as I read them; I did not open their arrays. That "o" in 210 is
  the group's output error, and that 144's "carried through the original network" is the K0 quantity, are my readings.
- `r2b.py` covers six arms; the shares are medians over groups on the first draw of the validation walk, with the
  weighting of the truth files. `t7.py` uses pooled energies, with the cautions of D4, and M2's extraction, not the raw
  files.
- The estimate of D16 (2.0 to 2.3 on Llama) uses Llama's pooled medians and a lost response of .5 that nobody measured
  there. It is not sealed and should not be quoted as a prediction of M2.
- CRIT's bootstrap intervals, his count of 34 lines of 56, M1's spectra, M2's Llama table and M3's dump tables were
  not recounted. M3's line L2b passed after a correction made once a failing result had been seen (his disclosure).
- Proofs not checked: M2's sufficiency statement (section 5, a); M1's R3 and R4 beyond a reading; the Hermite algebra
  of M3's 2.5 beyond the scalar case I ran; anything quoted from memory by the bibliographer (Hairer, Norsett and
  Wanner; Widrow; Gersho and Gray). The two SSRN papers were opened by nobody.
- The mask test and E1 were not read. Either can move O1, T1's reach and D10 before this file is used.
- Whether a family never downloaded exists on this machine: not looked at.
- The count "fifteen tensions beyond the four" is D5 to D19; several are wordings, three are settled (D5, D6, D7).
- "95 web searches" is the sum of the five audits' own counts (22, 14, 26, 15, 18); "45 citing works" is file D's.
