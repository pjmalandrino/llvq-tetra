# G-general: the theorem for any perturbation of the parameters, what it fixes and what it does not (unify3, 2026-12-28). Lines 2 to 15 are the summary
1. THEOREM G1 (factorisation; proof written; OURS as a statement, the algebra is range inclusion and the Wiener filter). Write a group F = W o a o norm. Where the perturbation SITS decides whether the gain deficit is its own. OUTPUT side, What = (1 - A) W (shrink, weight decay, layer drop, every SVD cut of a writer, plain or activation-weighted): I = -A G for every gap, P = A, no remainder, nothing else enters. HIDDEN side, any change Delta of the writer (neuron or HEAD deletion, magnitude pruning, noise, a delta, a merge): I = Delta da exactly; the gap enters through ONE second moment C of the ORIGINAL's hidden increments, kappa = <M, C>/<K, C>; gap-free iff Delta = -A W. INPUT side (one matrix on everything the group reads, norm gains, width pruning): the coded group is the original on a transformed stream, the operator lives on the GAP and a map on G does not exist in general: the referee's counterexample in its natural form.
2. THEOREM G2 (first order in the perturbation, anywhere): kappa = minus the derivative, along the perturbation, of the log of the group's response energy; exactly kappa = (D + 1 - Y)/2 with Y the ratio of two response energies. One gradient of the original gives kappa for every small perturbation; Euler gives shrinks exactly; a merge is a centroid, kappa = D = (1 - rho)/2. THEOREM G3 (KNOWN: scale invariance): embedded input and all writers times c is a symmetry of a pre-norm network. IDENTITY G4: the transport by the original overstates iff kappa [(2 - kappa) b + 2a] > 0, and the exact step needs THREE functionals a group (kappa; the error at the displaced stream over the clean error; its overlap with the carried gap), all traces of Delta against the original's hidden Gram at (clean, displaced): this is why "kappa right, KL wrong" (journal 255) is no contradiction.
3. MEASURED, sealed before (8ea84bb0; original Qwen3-0.6B-Base, CPU, 8 windows, perturbations of the 28 MLP writers that are NOT quantisations): gates to 1e-7 (shrink kappa = .2000; a rank cut of down_proj is a fixed projector of the stream, remainder 7e-12; global rescale KL 1.2e-7). Same Frobenius error, two classes: white noise kappa .00004, magnitude pruning kappa .073 with chi 1.004. kappa from clean statistics within 0.4 and 2.4 % (18 % on a destroyed arm); from the weights alone off by 1.22 to 1.94. K0/joint = .75, 1.05, 1.26, 2.45 for kappa = -.2, 0, .07, +.2 (rank .83 over six arms).
4. MEASURED, sealed (odds .7): shrinking all 56 writers by 30 % costs .0016 nat; the 28 MLP writers alone .318; the 28 attention writers alone .298. More perturbation, 200 times less damage. The plain sum cannot say it; K0 can.
5. THE FACTOR (IDENTITY, reading OURS): joint/sum = Cs x (1/R), Cs = K0/sum (the clean errors carried together by the original against one at a time), R = K0/joint. *Computed* on 35 scored arms and the 4B: R follows the class (min-max rounding .997 to 1.076 on 8 arms of 8 at 4 bits and more; containers 2.68 to 3.04; the 4B's lattice code 1.44 to 1.54; clean-calibrated GPTQ .655 to .985 on 8 of 8); Cs does not: within .91 to 1.14 under .3 nat, then growing with the damage in every class (2.0 to 3.4 at 3-bit rounding, 2.9 to 3.8 on containers). So the lost response pushes toward SUB-additivity and the size of the damage toward SUPER-additivity: "super-additive for lost response" is not a class law; the containers' 1.07 to 1.29 is 3.4 over 2.9 and the 4B's .62 is .93 over 1.49.
6. NUMBERS FOR CLASSES NOT MEASURED BEFORE (0.6B, 4 windows, 28 and 56 singles): joint/sum = 1.05 white noise (Cs 1.10, R 1.05), 1.08 magnitude pruning (1.39, 1.28), .88 the fine-tuning delta (1.53, 1.73); 4.5 and 2.4 on a plain rank-512 cut and a column-norm deletion, which destroy the model (6 and 13 nat). Sealed: .97, .93 (wrong side), "above 2" (KILLED), .85 (KILLED).
7. THE FINE-TUNING DELTA (Qwen3-0.6B chat minus Base, same family; weights read with the main session's yes): cos_F(tau, W) is NEGATIVE on all 196 matrices (-.11 to -.24): the base shrunk by 1.6 to 2.4 % a matrix plus an orthogonal part of relative size .11 to .15. Through the network: kappa = +.052 an MLP, 27 of 27 positive (Euler from the weights: .061; the writer's part .0190 for .0185), chi .84, Y .953, K0/joint 1.73. The answer to "Y above 1, kappa negative?" is no: a model post-trained with weight decay answers upstream change LESS than its base. Three of my sealed lines die on it.
8. A ZERO-BYTE CHOICE (GEN-4, sealed 026d7e26): my bet "equalise the kept gains" is KILLED (+.6 %, not separated). Post hoc, two arms: the best relative gain of a path is its local LEAST-SQUARES gain <ghat, g>/|ghat|^2: for white noise the Wiener factor 1/(1 + D) = .936, fitted optimum .946, worth 3.4 to 3.8 % of the KL (8 windows of 8); for pruning .9995, fitted 1.03, worth nothing. Curvature 3.1 to 3.2 nat per squared unit of mismatch on both. So an unbiased code should be shrunk, a least-squares code left alone, and the lost response of a least-squares code is the shrink a noisy path should have.
9. WHAT BREAKS (toys, random weights, seeds fixed): restoring blocks reverse the accumulation rule at the same kappa (R .82 to .90 at kappa = .300); width pruning makes K0 2.37 times and the plain sum 1.62 times too high while "embedding and writers only" equals the joint; without a norm the symmetry costs .19 nat; on the input side a map on G carries .04 to .31 of the interaction. Hypotheses of each theorem: section 3.
10. SEALED LINES, 31 scored (four files, hashes in section 0): 19 hold, 4 fail without being killed, 8 are killed. What held: the classes by type, the exact projector, the symmetry, the side of R. What died: every bet on a SIZE (the factor of the rank cut, R against a container's rate), on the delta, on coherence (sequential against independent GPTQ), on the superposition of the singles (25 % above K0 after the last norm, within 18 % before it, and no nearer the joint than the plain sum), on equalising gains.
11. FOR THE COMPASS: general and exact: G1, G2, G3, the split of the factor. By class, with evidence: the side of R; the least-squares gain of a path. Vocabulary only: the names, the placement of deltas and merges, "variance collapse is a lost response", the probe-free P of a rank cut inside a law. FOR THE CRITERION: the answer stays NO for the level; within a class nothing here beats the plain sum times a constant. Two places where a choice changes at no pass: scales (the plain sum has the sign wrong on a rescale of the other writers) and menus that mix classes (the side of the correction is known before any pass; its size is not, and on my two live arms Cs and R nearly cancel, 1.05 against 1.08).
12. TRAINING SIDE (CONJECTURE, not run): compressibility is CONCENTRATION of the response (over units for deletion, over the writer's singular directions for a rank cut and for noise); no class gains from a response spread over more units. The quantity to read is the Lorenz curve of the units' shares of the response; the penalty and the experiment with its kill line are in section 4. Read at no cost in any run: lambda_m = -<W_t - W_0, W_0>/|W_0|^2 by matrix.
13. THE ONE EXPERIMENT FIRST (two assembled passes an object, no re-encoding, no byte): multiply each group's writer by its clean least-squares gain c_k on the lab's assembled objects; predicted no change beyond 1 % where c_k is within .01 of 1 (Tetra with row scales, refitted containers), a gain near half of D where it is not (min-max rounding, unclipped GPTQ). KILL: a loss on an arm whose c_k are under .97.
14. NOT OURS: the recursion, the Bussgang split, the Wiener filter and the centroid shrinkage, scale invariance, Euler, variance collapse of merges, structured-sparsity penalties. OURS if it holds elsewhere: G1 as a statement with its converse; the factor's split and the table of R by class; the delta's class read on cos_F(tau, W); the path-level least-squares gain. Could not check: any quantisation arm, any GPU run, a second delta, readers and heads on the real model (section 8.2). Files: NOTE.md, PREDICTIONS*.md with .sha256 and .date, code/{toy,gen1_full,gen1b,gen2,gen4,cr,cr2,delta_w}.py, out/. Nothing was written outside unify3/G-general; no process I did not start was stopped; the test split was never read; no download.

Labels: IDENTITY, THEOREM (proof written, hypotheses stated), APPROXIMATION, OBSERVATION, CONJECTURE; OURS, PUBLISHED, KNOWN UNDER
ANOTHER NAME. Numbers: *measured* (my CPU runs on the original 0.6B, or the lab's journal), *computed* (my scripts on arrays or
tables on disk, or toys with random weights), *estimated*. Notation: the synthesis's A.1 (h, d, F, Fhat, g, G, E, e, I, Ghat, P, n,
kappa, D, Y, chi, a, b). Added here: a group is written F = W o a o nu, with nu the pre-norm, a the hidden field (for an MLP the
gated activations, N = 3,072 on the 0.6B; for attention the concatenated head outputs in front of `o_proj`, a function of the
whole normalised sequence) and W the writer (`down_proj`, `o_proj`); da = a(h + d) - a(h); C = <<da, da>>, the N x N second
moment of the ORIGINAL hidden increments along the gap; Ca = <<a(h), a(h)>> its clean counterpart; S = <<G, G>> = W C W'.
Coherence factor Cs = K0/sum, transport factor R = K0/joint (K0 = the clean errors carried by the original network).

## 0. What was read and run

Read: COMMON.md; unify2/SYNTHESIS.md and DOSSIER.md in full; M1 and M3 in full; M2 sections 0 to 3; CRIT attacks 1 to 3;
priorart/E in full; the second reader's report, sections 1 to 4, 7, 8; journal 251 to 256; after the coordinator's messages,
theory10/mask/RESULTS.md and tetra4b/full-reading.txt. Not read: the other leads' directories, any paper, the test split.
Run, all on CPU, 2 threads, nice 10:
- `code/toy.py` (numpy, random weights, seeds fixed, 20 s): `out/toy.out`.
- `code/gen1_full.py`, stage a, under the CPU slot: the ORIGINAL Qwen3-0.6B-Base, 8 validation windows of 512, position 0 restored
  after every block and out of every sum; 18 passes of 5 s. `out/gen1.json`, `out/gen1.log`.
- `code/cr2.py` and `code/cr.py`: Cs and R for 35 scored arms, from `duel/figure.csv`, `theory10/ladder/table.csv` and four blind
  arms of `theory10/sat/windows` (read only). `out/cr2.out`, `out/cr.out`.
- `code/delta_w.py`: the fine-tuning delta of Qwen3-0.6B (chat) against the base, from the weights alone, offline, tensor by
  tensor, after the main session's yes. `out/delta_w.out`.
- `code/gen2.py` (the same delta through the network, 8 windows, 56 singles on 4), `code/gen1b.py` (28 singles an arm and their
  superposition, 4 windows), `code/gen4.py` (the attention writers rescaled on two arms; the superposition before the last norm):
  section 6. `out/gen2.json`, `out/gen1b.json`, `out/gen4.json`. About 25 minutes of one CPU slot in all, 0 dollar.
Sealed files: PREDICTIONS.md 8ea84bb0 (22:08:56), PREDICTIONS-2.md 95bd51f8 (22:24:10), PREDICTIONS-3.md 92a9db90 (22:29:43),
PREDICTIONS-4.md 026d7e26 (22:44:50); each says what had been seen. Hashes are local, with no outside stamp.

## 1. The general theorem

### 1.1 What holds for every perturbation (IDENTITY; nothing new)
I1 to I5 of the synthesis hold for any change of the parameters of one group: the recursion, Ghat = (1 - P) G + n with
<<n, G>> = 0 (the matrix Bussgang decomposition, that is linear least squares), kappa = (D + 1 - Y)/2 (polarisation). One remark
is worth adding because it removes a list. The synthesis gives three regimes, chi = kappa/D in {0, 1/2, 1}. They are the three
cases where the error is orthogonal to something (to the response, to nothing but with the energy kept, to the coded response).
chi is not confined to them: a uniform shrink by lambda has kappa = lambda, D = lambda^2, chi = 1/lambda (5 at lambda = .2,
*measured* to seven digits on 27 MLPs), a gain has chi = -1/lambda. The index that orders perturbations is kappa itself, of
either sign, and chi only says how much distortion is paid for it.

### 1.2 THEOREM G1 (factorisation: where the perturbation sits). OURS as a statement
The algebra is the factorisation of one linear map through another (range inclusion, Douglas' lemma) and the Wiener filter.
The second reader's necessary and sufficient condition (his 3.1) is case (b), M1's theorem A is its member Delta = -W Pi.

**(a) Output side.** If What = (1 - A) W for a D x D matrix A, the rest of the group unchanged, then for every x, E(x) = -A F(x),
and for every gap, of any size and any origin: I = -A G, P = A on the range of S, n = 0, kappa = tr(A S)/tr S.
Nothing depends on the gap, on the token, on the other groups, on training.
*Proof.* Fhat = (1 - A) W a(nu(x)) = (1 - A) F. Subtract at h + d and at h. []
*Converse.* Among changes of the writer alone, What = W + Delta, if the least-squares map P is the same matrix P0 for every
positive C, then Delta = -P0 W. *Proof.* P0 = -Delta C W' (W C W')^-1 for all C gives (Delta + P0 W) C W' = 0. With
C = 1 + t v v': (Delta + P0 W) W' + t (Delta + P0 W) v (W v)' = 0 for all t, so (Delta + P0 W) v = 0 for every v outside the
kernel of W, a dense set. []
Members: a shrink or a gain of the writer (A = lambda), weight decay on the writer, the deletion of a whole group (A = 1: the
gap passes, unanswered), the removal of output coordinates, and **every low-rank truncation of the writer by a singular value
decomposition, plain or weighted on the right by any activation metric H**: the best rank-r approximation of W in the norm
|X H^(1/2)|_F is U_r U_r' W, U_r the top left singular vectors of W H^(1/2), so A = 1 - U_r U_r', an orthogonal projector of
the STREAM, fixed by the weights (and by H). *Measured* (GEN-1, RANK, 27 MLPs): |I + A G|^2/|I|^2 at most 7e-12, chi = 1
within 4e-8. For this class the lost-response map of the lab's laws needs no probe and no fit: it is read on the weights.

**(b) Hidden side.** If only the writer changes, What = W + Delta, any Delta of any size, then E(x) = Delta a(x), I = Delta da,
G = W da, exactly, and
    P = -Delta C W' (W C W')^+,    <<n, n>> = (Delta + P W) C (Delta + P W)',    kappa = <M, C>/<K, C>,
with M = -(W' Delta + Delta' W)/2 and K = W' W. The gap enters through ONE object, C, which belongs to the original network.
n = 0 for a gap ensemble iff the kernel of W C^(1/2) is inside the kernel of Delta C^(1/2), and for every gap iff
Delta = -A W (case a). kappa is a generalised Rayleigh quotient of the pencil (M, K): it is the same for every gap iff the
pencil is scalar on the reachable increments, which among the practitioner's list happens for the uniform shrink only.
*Proof.* F is linear in W at fixed hidden field; normal equations; with X = W C^(1/2), Z = Delta C^(1/2): Z + P X = Z (1 - X^+ X). []
Members: deletion of hidden neurons (Delta = -W Pi: the synthesis's T1), **deletion of attention heads** (same proof, a is the
heads' outputs: I = minus the removed heads' part of the original response, exact, any gap; T1 is therefore not without a
theorem for attention, only its reader matrices are), unstructured pruning of the writer, any quantisation of the writer, any
fine-tuning delta or merged adapter on the writer (P then has rank at most the adapter's), a merge on the writer.
Two closures replace C: C proportional to the identity (Frobenius quantities, from the weights alone) and C = Ca (clean
statistics; it is the Bussgang assumption, one gain for every companion signal). Their errors are *measured* in section 5:
the clean closure is within 0.4 and 2.4 % on two arms and 18 % on a destroyed one; the Frobenius one is off by 1.22 to 1.94.

**(c) Input side.** If every reader matrix R_m of the group becomes R_m (1 - Ain) with ONE D x D matrix Ain (a change of the norm
gain, a stream coordinate removed, a common projector of what the group reads), then Fhat(x) = f((1 - Ain) nu(x)) where
F(x) = f(nu(x)): the coded group is the original function on a linearly transformed normalised stream. Exact, any size.
Consequences. (i) E vanishes identically on every stream with Ain nu(x) = 0: a reader's clean error is conditional on the
clean input, and disappears if the gap removes what the error was about. (ii) To first order in the gap and in Ain,
I = -J Ain dnu - H[Ain nu, dnu], J and H the first and second derivatives of f: a blindness term, whose operator acts on the
GAP, and a moved base point. (iii) A token-independent map on G exists only if J_t Ain = P J_t for every token, which is not
generic: in the toy it carries .80 of |I|^2, and P moves by 15 to 26 % from one gap ensemble to another.
*Proof.* R_m (1 - Ain) nu = R_m [(1 - Ain) nu]. []
This is the referee's counterexample (an interaction along the gap outside the span of the response) in its natural form.

**(d) Anywhere else** (separate changes of gate, up, q, k, v): 1.1 and the first-order statement below, nothing more.

### 1.3 THEOREM G2 (first order in the perturbation, any gap, any place): the gain deficit is a logarithmic derivative
Let Gamma(theta) = (1/2) ln |G_theta(d)|^2, the log of the response energy of the group with parameters theta to the gap.
Exactly, kappa = (D + 1 - exp(2 [Gamma(theta^) - Gamma(theta)]))/2. For theta^ = theta + Delta:
    kappa = -dGamma/dDelta + O(|Delta|^2) = -<dG/dDelta, G>/|G|^2 + O(|Delta|^2).
*Proof.* Ghat = G_(theta + Delta), so Y = exp(2 dGamma); D = O(|Delta|^2); expand. []
The object is known under other names: Gamma is half the log of the gain b of M2 and of arXiv 2608.08188, the squared norm
of a Jacobian in the gap's metric (the quantity penalised by Jacobian regularisation, from memory), and for one quantizer the
statement is the Bussgang gain. Its use: ONE gradient of the original group, grad Gamma, gives the lost response of EVERY small
perturbation, kappa(Delta) = -<grad Gamma, Delta>. For the writer grad_W Gamma = W C/tr(W C W'), which is case (b).
Corollaries. (1) Euler: F is homogeneous of degree 1 in the writer and in `up`, so a shrink lambda of either loses lambda
exactly; of both, 1 - (1 - lambda_d)(1 - lambda_u) (M1's bias corollary). (2) An unbiased Delta has no first-order kappa.
(3) Any perturbation that is, in weight space, a shrink plus an orthogonal part loses the shrink: this is what the fine-tuning
delta turns out to be (section 2, row 4). (4) A merge by averaging two parents of equal norm and correlation rho is a
centroid: Delta = (W_B - W_A)/2 is orthogonal to What, Y = 1 - D, kappa = D = (1 - rho)/2 (toy: .199 for .200, chi 1.00).

### 1.4 THEOREM G3 (symmetry of a pre-norm network). KNOWN UNDER ANOTHER NAME: scale invariance of normalised networks
Hypotheses: every group and the head read the stream through a norm that is homogeneous of degree 0 per token (RMS norm with
a negligible epsilon), nothing is added outside the groups. Then for c > 0 the network with the embedding OUTPUT times c and
every writer times c has the same normalised streams and the same logits. *Proof.* Induction: hhat_k = c h_k. []
Consequences, each exact.
(i) A shrink common to all writers is not damage. *Measured* on the 0.6B: the 56 writers times .7 with the embedded input
times .7: KL 1.2e-7 nat. With the embedded input untouched: .0016 nat (se .00007). The 28 MLP writers alone times .7:
.318 nat (se .006); the 28 attention writers alone: .298 (se .009). **Shrinking all 56 writers costs 200 times less than
shrinking half of them** (sealed line L4, odds .7). The embedding weighs so little in the stream that the embedded input need
not even be rescaled.
(ii) "The embedded input times c" and "every writer times 1/c" are the same transformation. The question "should a code that
shrinks be unshrunk" is a one-parameter family reached by a hook on the embedding output, with no re-encoding and no byte.
(iii) The level of a common gain is free, its dispersion is not: on the 0.6B a mismatch x between the attention and the MLP
writers costs 2.9 to 3.5 nat times x^2 (the shrinks above; 3.1 and 3.2 on two other arms, section 6.4). The best dispersion
is NOT zero when the paths are unequally noisy (6.4).
(iv) First order: with J_k the Jacobian of the logits with respect to what group k writes, J_0 h_0 + sum_k J_k g_k = 0 (Euler).
The shrink components of the groups' clean errors cancel each other at the output. Any score that adds single-group damages
charges each of them: in the toy the plain sum reads .40 nat for a true 0, and K0 reads 0.

### 1.5 THEOREM G4 (accumulation; M2's criterion, restated by class) and what stands beside kappa
IDENTITY, a block: |d + (1 - kappa) G|^2 - |d + G|^2 = -kappa [2a + (2 - kappa) b] |d|^2 for a scalar kappa. So the transport
by the original (K0) overstates the carried gap iff kappa [(2 - kappa) b + 2a] > 0. The bracket is a property of the original
network on that gap, not of the class.
IDENTITY, the exact energy step (the synthesis's T6): R' = Gam(kappa) R + s q + X. Three functionals a group, not one:
kappa (how the coded group transports), s = |E(h + d)|^2/|e|^2 (its error at the stream it reads, over its clean error) and X
(the overlap of that error with the carried gap). For a change of the writer all three are traces of Delta against the
2 x 2 block Gram of the ORIGINAL hidden field at (clean, displaced): kappa uses the increment block only,
s = tr(Delta C_dd Delta')/tr(Delta C_cc Delta'), the raw memory is tr(Delta C_cd Delta')/tr(Delta C_cc Delta').
**This is the answer to "kappa right, KL wrong" (journal 255): a class theorem on kappa fixes one of three numbers.**
*Measured* beside kappa on the 0.6B (medians over 27 MLPs): s = .97 (noise), .92 (magnitude pruning), .995 (rank cut),
2.38 (deletion of half the neurons by column norm, a destroyed model); raw memory .93, .89, .27, .28.
Which side each class gives for R, and why:
- kappa = 0, s = 1 (unbiased noise, min-max rounding): R = 1.
- kappa > 0 and an original that amplifies ((2 - kappa) b > -2a): R > 1. kappa < 0: R < 1.
- a coder calibrated on the clean stream (GPTQ): kappa near 0, but its error was MINIMISED in the clean Gram and is judged in
  another: s > 1 by selection (APPROXIMATION, the argument of M2's anisotropy R_S and of the referee's toy K), hence R < 1.
  The theorem gives this side through s, not through kappa. For a coder calibrated on the damaged stream I give no side:
  its error contains a correction along -d by design and the term that matters is X.

### 1.6 The factor joint over sum (IDENTITY, then what the class fixes). OURS as a reading
    joint/sum = Cs x (1/R),    Cs = K0/sum,    R = K0/joint.
Cs compares the clean errors carried TOGETHER by the original network with the same errors carried one at a time: it holds the
coherence of the sources at the readout and the departure of the original's own transport from additivity; no coded group is
run on a displaced stream to get it. R is everything the coded groups do differently on the stream they read.
To second order at the readout, with the synthesis's T7, KL = (1 - alpha)^2 V/2 + noise: the amplitude losses of the groups
ADD (alpha = sum of logit shares times kept answers, M3's accounting), the noises add in energy. A term that is the square
of a sum over groups is super-additive; a sum of energies is not. So Cs - 1 is, at this order, the share of the contraction
term, and it must grow with the total damage: for a zero-mean noise the amplitude loss of a group is itself second order,
proportional to its noise energy, which gives Cs - 1 proportional to the joint KL (CONJECTURE for the mechanism; the form is
checked below).
*Computed* on 35 scored arms of three models and the 4B (`out/cr2.out`; the 4B from the table printed in
tetra4b/full-reading.txt; all post hoc except the sealed lines D2 to D4):

| class | arms | R = K0/joint | Cs = K0/sum | joint/sum |
|---|---|---|---|---|
| min-max rounding, 4 to 6 bits | 8 (3 models) | .997 to 1.076 | 1.008 to 1.327, rising with the joint KL | .988 to 1.287 |
| min-max rounding, 3 bits | 4 (2 models) | .92 to 1.35 | 1.99 to 3.43 | 2.17 to 3.08 |
| GPTQ, independent, 3 and 4 bits | 8 (3 models) | .655 to .985 | .82 to 1.46 | 1.06 to 1.69 |
| GPTQ, sequential, 3 and 4 bits | 7 (3 models) | .80 to 1.31 | .85 to 1.60 | 1.03 to 1.23 |
| containers, .5 to .9 b/w | 8 (2 models) | 2.68 to 3.04 | 2.86 to 3.78 | 1.07 to 1.29 |
| the 4B, Tetra and int4, 7 allocations | 7 (1 model) | 1.44 to 1.54 | .913 to .937 | .617 to .632 |

Reading. **R follows the class**: 1 for the unbiased coder (8 arms of 8 within .08 at 4 bits and more), above 1 for the
projection class and for the least-squares lattice code, below 1 for the coder calibrated on the clean stream (8 arms of 8).
**Cs does not**: it is near 1 for every class while the joint is under .3 nat (.910 to 1.143 on the 9 arms there, .91 to .94 on
the 4B) and grows with the damage whatever the class (rank correlation with the joint KL .65 over 31 arms; on the 8 rounding
arms at 4 bits and more, (Cs - 1)/joint KL = .40 to .87 nat^-1). My own arms add that at one level it is larger for the
perturbation that removes signal: 1.10 for white noise at .30 nat, 1.39 for magnitude pruning at .42 (section 6.3). So:
- under about .3 nat, joint/sum is 1/R within 15 %, and its SIDE is the class's: sub-additive for a perturbation that loses
  response (the 4B: Cs .93, 1/R .67, product .62), super-additive for a clean-calibrated coder, 1 for an unbiased one;
- above, the common growth of Cs takes over: 3-bit rounding is super-additive by 2.2 to 3.1 with R near 1, and the
  containers' 1.07 to 1.29 is 3.4 over 2.9, a ratio of two large numbers, as the referee and M2 suspected.
"Super-additive for lost response, sub-additive for additive coders" is therefore not what the data say: the lost response
pushes toward SUB-additivity (through R), the size of the damage toward SUPER-additivity (through Cs), for every class.

## 2. The practitioner's perturbations, placed

Class and accumulation are THEOREM where a case of G1 or G2 applies, CONJECTURE otherwise; "toy" = random weights,
`out/toy.out`, section B; "0.6B" = GEN-1, *measured*, medians over 27 MLPs, the 28 MLP writers perturbed.

| perturbation | where it sits | class | accumulation along depth | one sentence to test, and what it needs |
|---|---|---|---|---|
| weight noise, a random low-rank update | (b), unbiased | kappa 0, Y = 1 + D (0.6B: kappa .00004, chi .001; toy -.001) | the original's transport is right: R 1.05 (0.6B), 1.00 (toy) | "Gaussian noise of a given Frobenius size on a writer changes no gain": two passes |
| unstructured magnitude pruning | (b); in weight space a coordinate projection | kappa = D, chi 1 (0.6B: kappa .073 for a removed weight energy .058, chi 1.004, range .958 to 1.135) | sub-transport: R 1.26 (0.6B), 1.07 writer only and 1.23 all three matrices (toy) | "50 % magnitude pruning of a writer loses 1.25 times the removed weight energy of every answer to upstream damage; the same error as white noise loses nothing": two passes, original and pruned |
| neuron and head pruning, layer drop | (b), Delta = -W Pi; (a) with A = 1 for a layer | kappa = the removed units' share of the response, chi 1 (0.6B, half the neurons by column norm: kappa .73, chi 1.002) | sub-transport: R 1.60 on a destroyed model (0.6B), 1.5 (toy); 2.7 to 3.0 on the lab's containers | "a pruned head or neuron never answers upstream damage, and its share is read on the dense model at the damaged stream; column norms mislead (half the neurons, 38 % of the weight energy, 73 % of the response)": one pass of the dense model with the mask |
| low-rank truncation of a writer | (a), A a projector | kappa = D exactly, no remainder (0.6B: 7e-12) | sub-transport: R 2.93 on a destroyed model (0.6B), 1.31 (toy) | "after any SVD cut of o_proj or down_proj the layer's answer to any upstream error is the dense answer projected on the kept left singular vectors": zero pass, a check on any stream |
| low-rank truncation of a reader | (c) when the basis is shared, (d) otherwise | kappa above the dropped share (toy, half the stream hidden from both readers: .77 to .79) | sub-transport, the strongest of the list in the toy (R 1.95) | "a truncated reader is blind to the part of upstream error outside its kept input subspace": the dense group evaluated on the projected stream |
| weight decay, a shrink | (a), A = lambda | kappa = lambda, D = lambda^2 | one group: sub-transport, R 2.45 at lambda .2 and .75 at -.2 (0.6B). All groups: a symmetry, no damage | "shrink every writer by 30 % and nothing happens (.0016 nat); shrink half of them and lose .3 nat": two passes |
| fine-tuning delta (the chat model minus its base) | (b) and (d), small, signed | a shrink plus an orthogonal part: kappa +.052 an MLP, 27 of 27 positive, chi .84; from the weights .061 (section 6) | sub-transport, R 1.73; joint/sum .88 | "cos_F(tau, W) is negative on every matrix of a model post-trained with weight decay, and its MLPs answer upstream change less by the sum of the three shrinks": the two checkpoints, no pass |
| merged adapter | same, rank r | the interaction lives in r output directions; P has rank at most r | as the delta | "an adapter changes the answer to upstream change only inside the span of its B matrix": two passes |
| model merge by averaging | (b) on every matrix | a centroid: kappa = D = (1 - rho)/2 a matrix (toy .199 for .200) | sub-transport (toy R 1.22) and a loss of activation energy compounding over the matrices | "the variance collapse of a merge is (1 - rho)/2 a matrix, rho the correlation of the two parents' matrices in the activation metric; rescaling by 1/(1 - kappa) is the known repair and costs D/(1 - D) of noise": the two parents' weights and one clean pass |

Notes. Row 2: the same Frobenius error gives kappa .073 or .00004 according to the TYPE; this is the class statement of the
synthesis seen on a perturbation that is not a quantisation, with the two arms equal by construction. Row 3: the lab's
containers remove .52 of the neurons for .27 of the response because their mask is chosen on output energy; a mask chosen on
weights alone does the opposite. Row 9: the name in print is variance collapse and its repair (from memory, not re-read);
the identification with a centroid code is ours. Fine-tunes of one base have rho near 1 and lose nothing at first order,
which is the known fact that they merge without repair.

## 3. What breaks the picture

Hypotheses under which the statements hold.
- G1 (a), (b): the writer is the last linear map of the group and only it changes. Nothing else: any weights, any norm,
  any gap. G1 (c): one common matrix on everything the group reads.
- G2: first order in the perturbation. For readers it is strained as soon as gates switch (M1's R4).
- G3: a degree-0 norm in front of every group and of the head. Toy D3: with tanh in place of the norm the global rescale
  costs .19 nat instead of 0.
- G4's side: (2 - kappa) b + 2a > 0 on the gap in question.
Where each fails, with the toy (random weights, `out/toy.out`).
1. **Restoring blocks reverse the accumulation rule at the same kappa** (toy D1). Blocks that pull the stream back to the
   nearest of 12 prototypes with strength gamma, every block shrunk by .3 (kappa = .300 exactly) and given a small random
   feature: for gamma = .3, .6, .9 the bracket (2 - kappa) b + 2a is -.08, -.15, -.19 and R = .82, .86, .90: the transport
   by the original UNDERSTATES the damage, because a block that answers less repairs less. For gamma = 1.5 the bracket is
   +.39 and R = 1.84. The sign of R - 1 is the sign of kappa times the bracket on all six rows. "K0 overstates what a
   deletion costs" is a fact about networks whose response is mostly fresh energy (b much above |a|: the 0.6B, SmolLM2,
   Llama's stored arms by M2's numbers), not a theorem of the class.
2. **A coherent input-side perturbation: width pruning** (toy D2). 12 of 48 stream coordinates removed everywhere (embedded
   input, every reader's columns, every writer's rows). Joint KL 1.653; K0 3.924 (2.37 times); plain sum of the nine single
   damages 2.672 (1.62 times); the embedded input and the writers ALONE: 1.653, the joint exactly. Once the stream has no such
   coordinate the readers' pruning changes nothing, by G1 (c) (i); K0 and the sum count the same absence at every reader.
   This is the referee's case C without an artificial block.
3. **Readers in general** (toy A). For white noise or pruning on gate and up a D x D map on G carries .04 to .31 of |I|^2 and
   moves by 58 to 200 % between gap ensembles; the scalar kappa stays within .01. Only the scalar survives on the input side.
4. **The gap's own shape** (case b). P moves by 20 to 67 % between an isotropic gap, a gap that is a linear map of the stream
   and a gap confined to 4 directions; kappa by .01. On the real 0.6B the clean closure of kappa is right to 0.4 and 2.4 %
   at KL .4 and 6 nat, and 18 % low on a model destroyed to 12.9 nat.
5. **Selection on clean statistics.** A mask or a refit chosen to be small in the clean Gram is larger in the increments'
   (M1: +.025 to +.044; here +.11 on the deletion arm): regression to the mean, known as the winner's curse.
6. **Depth and size dependence.** Nothing here gives the VALUE of R: .75, 1.05, 1.26, 2.45 for kappa -.2, 0, .07, .2 on the
   0.6B, but 2.93 and 1.60 for kappa .23 and .73 on two destroyed arms, and 2.7 to 3.0 on containers whose kappa runs from
   .27 to .50. R is not a function of kappa alone (sealed line D2 was killed on exactly this).

## 4. The training side (CONJECTURE, with its experiment; not run)

What the theorems say can be read during training, per group, with one extra forward pass at a noised stream (or none, with
the clean closure, good to a few per cent in section 5):
- for deletion, pi_j = the share of the group's response carried by unit j (the diagonal of W C W' by unit); the lost response
  of the best mask at keep-rate 1 - p is the Lorenz curve L(p) of pi (T1, exact given the mask);
- for a rank cut, the same curve over the writer's left singular directions (G1 a, exact);
- for any small perturbation family, the projection of its mean on grad Gamma (G2).
In all three the model is more compressible when the response is CONCENTRATED: over few units for deletion, over few
singular directions for a rank cut, on the writer's strong directions for white noise (D = relative weight error divided by
the alignment of the increments with W). I find no class in which a response "spread over more units" lowers the damage at
a given rate; spreading only lowers the variance of what a RANDOM mask leaves. The trained 0.6B is not on the good side for
weights-only choices: the response puts 1.22 times more on the writer's weak singular half and 1.25 times more on its
small entries than their weight energy, and half the neurons by column norm carry 73 % of it (*measured*).
**Conjecture T.** Training with a penalty on the concentration of the response shares, mu x sum over groups of
(sum_j sqrt(pi_j))^2 with pi read under a stream noise of relative size .1 to .3 (a group lasso on the units' response, not
on their weights nor on their clean output; the family is KNOWN, structured sparsity and slimming, the metric is ours),
lowers L(.5) by 30 % or more and the assembled KL after deleting half the neurons by 25 % or more, at a validation loss within
1 %. *Experiment.* The second reader's residual nets (8 blocks, width 32) first, minutes of CPU; then a 4-layer pre-norm
transformer of width 128 on running text, one GPU hour. Two trainings from one seed, mu = 0 and mu > 0, matched loss; read
L(p) on held-out text; delete by clean-energy rank, no refit; measure kappa, K0, joint. KILL: the joint KL falls by less than
10 % while L(.5) falls by 30 % (then kappa is not the lever, as journal 255 warns), or the loss cost exceeds 3 %.
**What the delta shows without any experiment** (section 6): post-training with decoupled weight decay already moves every
matrix along -W by about 2 %; by G3 the common part of that move is free, and by G2 the uneven part is a lost response.
A quantity to read during any training run, at no cost: lambda_m = -<W_t - W_0, W_0>/|W_0|^2 by matrix, and its dispersion
across matrices and blocks.

## 5. GEN-1, measured on the original 0.6B (not quantisations; 8 windows; `out/gen1.json`)

The 28 MLP writers perturbed from the weights alone; medians over MLPs 1 to 27 with the token weights 1/|h|^2 (plain sums
agree to .01); KL with its standard error over windows.

| arm | joint KL (se) | K0 | R | kappa | D | chi | kappa from clean statistics | removed weight energy | s | raw memory |
|---|---|---|---|---|---|---|---|---|---|---|
| gain, writer x 1.2 | .0731 (.0023) | .0546 | .748 | -.2000 | .0400 | -5.00 | -.2000 | .040 | 1.015 | .982 |
| white noise, energy of the pruning arm | .3064 (.0090) | .3205 | 1.046 | .00004 | .0684 | .001 | .0001 | .058 | .971 | .926 |
| magnitude pruning, 50 % | .4036 (.0095) | .5093 | 1.262 | .0728 | .0726 | 1.004 | .0719 | .058 | .923 | .891 |
| shrink, writer x .8 | .1163 (.0030) | .2854 | 2.454 | .2000 | .0400 | 5.00 | .2000 | .040 | .983 | .955 |
| rank cut to 512, plain SVD | 6.054 (.094) | 17.75 | 2.932 | .2339 | .2339 | 1.000 | .2311 | .197 | .995 | .274 |
| half the neurons deleted, smallest columns | 12.85 (.21) | 20.53 | 1.597 | .7257 | .7259 | 1.002 | .6166 | .385 | 2.381 | .284 |

Symmetry arms: section 1.4. Caution on the last two rows: a plain rank cut and a column-norm deletion of every MLP destroy
this model (6 and 13 nat; K0 above the log of the vocabulary). Their class numbers are exact statements about groups; their R
is read in saturation and should not be quoted as a size.

## 6. The fine-tuning delta (GEN-2) and the singles' superposition (GEN-1b)

### 6.1 The delta from the weights alone (`out/delta_w.out`; *computed*; same family, not an unseen model)
tau = Qwen3-0.6B (chat) minus Qwen3-0.6B-Base on the 196 block matrices. Medians by matrix type over the 28 blocks:

| matrix | \|tau\|_F/\|W\|_F (min, max) | cos_F(tau, W) (min, max) | \|W_ft\|^2/\|W\|^2 | lambda_F = -<tau, W>/\|W\|^2 |
|---|---|---|---|---|
| down | .126 (.086, .163) | -.149 (-.173, -.142) | .978 | +.0185 |
| up | .124 (.085, .161) | -.152 (-.175, -.144) | .978 | +.0186 |
| gate | .154 (.060, .180) | -.160 (-.212, -.147) | .976 | +.0240 |
| o | .120 (.078, .151) | -.147 (-.202, -.128) | .979 | +.0175 |
| v | .111 (.067, .139) | -.148 (-.243, -.113) | .979 | +.0162 |
| q | .130 (.072, .153) | -.169 (-.197, -.151) | .974 | +.0216 |
| k | .150 (.068, .186) | -.155 (-.210, -.147) | .977 | +.0227 |

Every one of the 196 matrices has a NEGATIVE cosine with the weight it updates, in a narrow band. The delta is the base shrunk
by 1.6 to 2.4 % plus a part orthogonal to it of relative size .11 to .15, of high rank (stable rank 205 for down, 122 for o;
its 16 strongest directions hold 6 and 9 % of its energy). This is what decoupled weight decay leaves. In the Frobenius
metric chi_F = lambda_F/(|tau|^2/|W|^2) = 1.16 for down: the delta sits in the projection class, not in the noise class.
By G2 and Euler the prediction from the weights is kappa = lambda_down + lambda_up + lambda_gate = .061 an MLP (median),
and .0185 for the writer's part.

### 6.2 The delta through the network (GEN-2, `out/gen2.json`; *measured*, 8 windows; embedding and norm gains the base's)
- Joint KL, base against base plus delta: .9405 nat (se .033). K0 1.631. **R = 1.73.**
- The 27 MLPs at the delta's own gap: **kappa = +.052 (27 of 27 positive, .041 to .082)**, D = .062, Y = .953, **chi = .84**
  (.56 to 1.24). From the weights by Euler: .061; ratio measured over predicted .90 (median; .64 to 1.42; correlation over
  MLPs .47). The writer's part alone: kappa_w = .0190 for .0185 from the weights (ratio 1.06, every MLP within .93 to 1.12),
  chi_w = 1.12 for 1.16.
- s = 1.009, raw memory .81.
So the operator's question ("Y above 1, kappa negative?") has a measured answer on this delta: no. Y is .953 and kappa is
positive on every MLP. A post-trained model answers an inherited change LESS than its base, by 5 % an MLP, because its
optimiser shrank every matrix; and the part of that loss carried by the writer is read on the weights to 12 %.
Three sealed lines of mine are killed here (F1: an added term, chi under .25; F3: K0 too low; the factor above 2). F2 (the
sign from the weights) holds on 27 of 27. I had reasoned on an update orthogonal to the weights and forgot the optimiser.
Caution: one delta, one family; a LoRA trained without weight decay from a zero start has no such shrink, and the toy's
random low-rank update is the noise class (kappa -.002, R .99). The class of a delta is its optimiser's, read on
cos_F(tau, W) before any pass.

### 6.3 The singles and their superposition (GEN-1b and GEN-2; *measured*, first 4 windows, 28 and 56 single passes)
SUP = the KL of the clean final state plus the sum of the singles' changes of that state, taken AFTER the last norm.

| arm | sum | joint | K0 | SUP | joint/sum | Cs = K0/sum | R = K0/joint | SUP/K0 | joint/SUP |
|---|---|---|---|---|---|---|---|---|---|
| white noise | .2846 | .2995 | .3145 | .3941 | 1.052 | 1.105 | 1.050 | 1.253 | .760 |
| magnitude pruning | .3854 | .4170 | .5349 | .5664 | 1.082 | 1.388 | 1.283 | 1.059 | .736 |
| fine-tuning delta (56 groups) | .9780 | .8614 | 1.494 | 1.216 | .881 | 1.527 | 1.734 | .814 | .709 |
| rank cut (destroyed model) | 1.323 | 5.973 | 17.45 | 2.791 | 4.516 | 13.19 | 2.921 | .160 | 2.140 |
| deletion (destroyed model) | 5.460 | 13.06 | 20.99 | 24.13 | 2.392 | 3.845 | 1.607 | 1.149 | .541 |

Reading, against what I had sealed.
- The numbers asked for, for classes not measured before: **joint/sum = 1.05 (noise), 1.08 (magnitude pruning), .88 (the
  fine-tuning delta)**, and 4.5 and 2.4 on two arms that destroy the model. My sealed values were .97, .93 and "above 2":
  the first two are inside their intervals with the wrong side for pruning, the third is killed, and the rank cut (.85
  sealed, 4.5 read) is killed: I had not foreseen that a plain rank-512 cut of every down matrix costs 6 nat.
- The split works as an accounting and says where each number comes from: pruning and noise have the same weight error
  and nearly the same factor, 1.08 and 1.05, by different routes: pruning has more coherence (Cs 1.39 against 1.10) and more
  lost response (R 1.28 against 1.05), and the two nearly cancel. The delta is the only sub-additive arm: Cs 1.53 for
  R 1.73. So on one model, at .3 to .9 nat, Cs is NOT level alone: it is larger for the perturbations whose clean errors
  share a direction (they remove signal), which are also the ones with R above 1.
- **The superposition of the singles after the last norm does not give K0**: within 6 % on pruning, 25 % high on noise, 19 %
  low on the delta, off by 6 on the rank cut. Sealed line B1 fails (1 arm of 3 inside .25), B2 fails (noise reads .76 for
  [.85, 1.15], the rank cut 2.14 for "below 1"). Cause, for the noise arm: the last norm is a nonlinearity and each single
  carries its own renormalisation. Superposed BEFORE the last norm (unsealed, run after B1 failed; `out/gen4.json`), the same singles give .372 on the noise arm and .477 on the pruning arm, for K0 = .314 and .535: 18 % high and 11 % low, against 25 % and 6 % high after the norm. So the first-order superposition is within about 20 % of K0 on the two arms that leave the model alive, in either form, and it is NOT a better forecast of the joint than the plain sum there (sum -5 and -8 %, K0 +5 and +28 %, pre-norm superposition +24 and +14 %). The class run's 32 windows will say more; on my arms the proposal earns nothing.

### 6.4 A zero-byte choice whose sign depends on the class (GEN-4, sealed 026d7e26 after GEN-1 and before its passes)
The 28 attention writers multiplied by a common factor, on top of the pruning arm and of the noise arm (same Frobenius
error on the 28 MLP writers; q = .0719 is the pruning arm's clean static loss). *Measured*, 8 windows, differences paired by
window:

| attention writers x | pruning arm, KL | change (paired se) | noise arm, KL | change (paired se) |
|---|---|---|---|---|
| 1.0719 | .4313 | +6.8 % (.5) | .2948 | **-3.8 % (.9), lower on 8 windows of 8** |
| 1 | .4036 | | .3064 | |
| .9281 | .4060 | +.6 % (.5), lower on 3 of 8 | .3467 | +13.1 % (.8) |
| .8562 | .4430 | +9.8 % (1.1) | .4242 | +38.4 % (1.6) |
| optimum of the fitted parabola | x .972, gain .6 % | | x 1.057, gain 3.4 % | |
| curvature, nat per squared unit of mismatch | 3.13 | | 3.19 | |

Verdicts. E1 (the pruned model is improved by multiplying the attention writers by 1 - q, by 1.5 to 8 %): **KILLED**, +.6 %
and not separated from 0. E2 (the noised model is made worse by it): holds as a side (+13 %, above my 2 to 10 %). E3: fails
on both arms. My reading of G3, "equalise the kept gains", is wrong.
What the table says instead (post hoc, two arms, one model): the mismatch between the two paths does cost, with one
curvature for both arms, 3.1 to 3.2 nat per squared unit, the 2.9 to 3.5 read on the pure shrinks; but the best mismatch is
not zero. It is where each path sits at its own LEAST-SQUARES gain, <ghat, g>/|ghat|^2 of the group's clean output, a number
of the clean stream: .936 for the noise arm (the Wiener factor 1/(1 + D) at D = .0685) and .9995 for the pruning arm (a
coordinate projection is already at its least-squares point). In attention scale that is 1.068 and 1.0005; the fitted
optima are 1.057 and .972. So:
- **an unbiased perturbation of a writer is improved by SHRINKING that writer by 1/(1 + D)**: 3.4 to 3.8 % of the KL here, at no
  byte where a scale per matrix exists; by G3 the same gain is had by multiplying every OTHER writer by 1 + D;
- a perturbation of the projection or least-squares class should be left as it is: unshrinking it costs (toy C2: +21 to +51 %),
  and so does shrinking the rest to match it;
- the lost response of a least-squares code is therefore not a defect to repair: it is the shrink a noisy path should have.
The one-layer fact is KNOWN (Wiener filter, centroid shrinkage; arXiv 2601.17187 sets it aside as a low-rate effect). What is
read here is that the network's own optimum for a whole path coincides with the local least-squares gain within .011 and .028.
What the plain sum says of these arms: multiplying 28 attention writers by 1.07 is 28 damages, in both arms; it has the noise
arm's sign wrong.


## 7. For the compass and the criterion

The criterion: at a cost below a direct measurement, a lower regret than the plain sum times a constant, the stream target,
the real gradient at the assembled anchor, on a model not used to build the predictor.
**Changes the answer, or could, at no pass.**
1. *Scales.* By G3 the level of a common gain is free and only relative gains matter; by 6.4 the best relative gain of a path
   is its local least-squares gain, read on the clean stream. Two consequences a practitioner can use tomorrow: an unbiased
   coder's writers should be shrunk by 1/(1 + D) (3.4 to 3.8 % of the KL on the noise arm, no byte where a scale per matrix is
   stored), and a least-squares code should not be unshrunk. The plain sum cannot score a rescale of the OTHER writers (it has
   the noise arm's sign wrong, and reads .3 + .3 nat for a true .0016 on the global shrink); K0 is exact on the symmetry.
   Cost of the theory's statement: one clean pass of each coded group (D and <ghat, g>), which every bench already has.
   Two cautions: the least-squares reading is post hoc (two arms, one model, the 28 MLP writers), and applied to the coded
   writer ITSELF the shrink also lowers that group's single damage, so the plain sum agrees with it there; the two part only
   on a rescale of the others, which G3 says is the same transformation.
2. *Menus that mix classes at one site.* R's side is the class's (35 arms and the 4B). A choice between an option that loses
   response and one that does not, at equal single-group damage, is mis-ranked by the plain sum times ANY one constant, in a
   direction known before any pass. But the size is not known, Cs moves with the class too, and on my two live arms the two
   effects nearly cancel (1.05 and 1.08): I expect tonight's class run to find the factors of its six perturbations closer
   to each other than their R. If so, the class changes the transport and not the choice.
3. *Writer rank cuts and unit deletions inside a law.* P is read on the weights or the mask: the probe goes, the pass of the
   original group at the displaced stream stays. Vocabulary for the criterion.
**Does not change it.** The identities, the names, the placement of deltas and merges, the superposition of the singles
(no better than the plain sum on my arms), the training conjecture until run. Within one class nothing here ranks two
candidates better than the plain sum; the answer to the criterion stays no for the level.
**The one experiment first** (two assembled passes an object, no re-encoding, no byte; the bench's arrays give the scales):
on every assembled object of the lab that carries a scale per matrix or per row, multiply each group's writer by its clean
least-squares gain c_k = <ghat_k, g_k>/|ghat_k|^2 and measure the KL before and after. Predicted from 6.4: no change beyond
1 % where the code is least squares already (c_k within .01 of 1: Tetra with trained row scales, the containers after their
refit), a gain of about half of D (in per cent of the KL, D in per cent) where it is not (min-max rounding at 3 and 4 bits,
GPTQ on an unclipped grid). KILL: a loss on an arm whose c_k are under .97. It is cheap enough to run before the class test.

## 8. What does not hold, and what I could not check

### 8.1 What does not hold
- **"The class predicts the factor."** It predicts the side of R. The factor is Cs/R and Cs is not a class constant: it grows
  with the damage in every class and faster for the classes that remove signal. My sealed sides for pruning and for the rank
  cut were wrong, and my line "Cs and R both fall as a container's rate rises" was killed: on the eight containers R runs
  2.85, 2.90, 2.93, 3.04 (0.6B) and 2.68, 2.76, 2.93, 2.93 (SmolLM2) from .5 to .9 b/w, RISING while the lost share falls
  from .43 to .30. R is not a function of kappa. At these levels K0 sits at 4 to 7 nat, near where the carried gap saturates
  the readout, so both Cs and R measure K0's blow-up; their ratio is what is left.
- **"A fine-tuning delta is an added term" and "deltas trained together add up constructively."** Killed on the one delta
  measured (section 6.2). It loses response, and its single-group pieces add up to MORE than the whole (.88).
- **"Sequential coders have less coherent singles than independent ones"** (sealed D4). Killed on both models: Cs .854 and
  .865 against .823 to .838 on the 0.6B, 1.57 and 1.60 against 1.44 and 1.46 on SmolLM2.
- **"The superposition of the singles gives the coherence at no pass."** Not in the after-norm form (6.3).
- **"The source at the displaced stream is smaller for a deletion"** (sealed B4). On the column-norm deletion it is 2.4 times
  larger; that model is destroyed, and the containers' .54 to .69 (M2) were read on a mask chosen on data with a refit.
- **"The response of a trained network sits on the writer's strong directions."** The rank cut and the pruning both lose
  1.2 times MORE response than weight energy (kappa/phi_F = 1.22 and 1.25), and the clean signal is no better aligned
  (kappa_g/phi_F = 1.17). Sealed line L2b fails (17 MLPs of 27 for 20; not killed).
- **"Rescale the embedding by the mean kept gain"** (sealed GEN-3, not run). My toy has it at +21 to +51 %, and it is the
  same transformation as unshrinking every writer (G3 ii). On the real 0.6B the whole question is void: a 30 % common
  rescale moves the KL by .0016 nat. What matters is the mismatch BETWEEN groups (6.4).
- **kappa from the weights alone.** Off by 1.22 to 1.94. The clean Gram is needed; with it kappa is right to a few per cent.
- **A general statement on kappa alone.** One of three numbers (1.5), and even the three do not give the readout.
### 8.2 What I could not check
- No GPU, no assembled CODED model, no quantisation arm: every measured statement here is on perturbations built from the
  weights of ONE model (Qwen3-0.6B-Base), 8 windows of 512, one text, position 0 restored. The class run of tonight
  (32 windows, GPU, equal clean error) is the proper score of lines B1 to B3.
- Only the 28 MLP writers were perturbed in GEN-1. Reader perturbations, attention writers alone (except the shrink) and
  heads were not measured on the real model: G1 (c) and the head-deletion statement rest on proofs and on the toy.
- The two arms that destroy the model give exact class numbers and unusable sizes. A rank cut at a rank that keeps the
  model alive, and a deletion chosen on clean statistics, were not run.
- The conjecture that Cs - 1 is the contraction term's share: no array holds the singles' logits; the form (Cs - 1
  proportional to the joint KL on eight rounding arms, .40 to .87 a nat) is post hoc.
- The side of R for coders calibrated on the damaged stream; anything on attention readers; the q and k matrices of the
  delta (their shrink changes the softmax temperature, which Euler does not cover).
- The fine-tuning lines on a second delta, on a LoRA, on a merge of two real fine-tunes: none is on disk.
- Classical results quoted from memory, not re-read: Douglas' lemma, variance collapse and its repair for merges, Jacobian
  regularisation, structured-sparsity penalties, the winner's curse. No web search was made for this lead: "OURS" on G1's
  statement and on the factor's split means "not in the audits A to E", nothing more.
- The table of 1.6 uses the score tables' means; window errors are in `out/cr.out` for six arms only.
- The training conjecture is not run.


## 9. The sealed lines and their verdicts

| file (sha256, time) | line | verdict | numbers |
|---|---|---|---|
| PREDICTIONS.md (8ea84bb0, 22:08:56) | G1, G2, G3 (gates) | pass | kappa .2000 and -.2000 to 1e-7; remainder 7e-12, chi 1 within 4e-8; KL 1.2e-7 |
| | L1 noise: \|kappa\| <= .02, chi <= .25 | holds | .00004, .001 |
| | L1 pruning: chi >= .70, kappa/phi_F in [.6, 2.5] | holds | 1.004 (.958 to 1.135), 1.25 |
| | L1 deletion: chi in [.85, 1.25] | holds | 1.002 (.880 to 1.057) |
| | L2a: kappa over its clean-statistics value in [.8, 1.6] on three arms | holds | 1.024, 1.004, 1.175 |
| | L2b: rank cut, kappa_g < kappa on 20 MLPs, kappa/phi_F <= 1.10 | FAILS, not killed | 17 of 27; 1.22 |
| | L3: R above 1.10 (shrink), under .90 (gain), above 1.05 (rank cut), above 1.20 (deletion), in [.85, 1.15] (noise), rank at least .8 | hold, six of six | 2.45, .75, 2.93, 1.60, 1.05, .83 (the rank cut and the deletion on destroyed models) |
| | L4: the rescaled symmetry at s = .85 under half of s = 1; all 56 writers under the 28 MLP writers | hold | .00042 for .00160; .0016 for .318 |
| | F1: the delta is an added term, \|chi\| <= .25 | KILLED | .84 |
| | F2: the sign of kappa from the weights | holds | positive, 27 of 27 |
| | F3: K0/joint under .90 for the delta | KILLED | 1.73 |
| | GEN-3: embedding times 1 - q lowers a container's KL | not run | the toy has +21 to +51 %; on the 0.6B a common rescale moves .0016 nat |
| PREDICTIONS-2.md (95bd51f8, 22:24:10) | B1: SUP within 25 % of K0 on three arms | FAILS, not killed | 1.253, 1.059, .160 |
| | B2: joint/SUP under 1 for the rank cut and the deletion, in [.85, 1.15] for noise | FAILS, not killed | 2.14, .54, .76 |
| | B3: factor .97 noise, .93 pruning, .85 rank cut; deletion Cs and R above 1.3 | holds, holds with the wrong side, KILLED, holds | 1.05, 1.08, 4.52; 3.85 and 1.61 |
| | B4: the displaced source under 1 for the deletion, in [.9, 1.15] for noise | KILLED | 2.38; .97 |
| | the delta: factor above 2; joint/SUP in [.5, 2] | KILLED; holds | .88; .71 |
| PREDICTIONS-3.md (92a9db90, 22:29:43) | D2: containers, Cs and R above 1.5, both falling as the rate rises | KILLED on its second clause | all eight above 2.6; R RISES with the rate on both models |
| | D3: independent GPTQ at 3 bits, Cs in [.80, 1.25] on 4 arms of 6 | holds | .82, .83, .84, 1.23; 1.44 and 1.46 out (SmolLM2) |
| | D4: sequential GPTQ has a smaller Cs than independent | KILLED | .85, .87 against .82 to .84; 1.57, 1.60 against 1.44, 1.46 |
| PREDICTIONS-4.md (026d7e26, 22:44:50) | E1: pruning arm improved by attention writers times 1 - q | KILLED | +.6 % (se .5) |
| | E2: noise arm made worse by it | holds | +13.1 % |
| | E3: where the minimum sits | FAILS | at 1 for pruning, at 1.07 for noise |

Deviations, declared. The singles stage ran on 4 windows as sealed, but K0, the joint and the class numbers of GEN-1 are on 8.
B4 was sealed for the first 4 windows and is read on the 8 of stage a. The fine-tuning lines were run after their weights-only
reading had been seen (it already contradicted F1; I ran the passes anyway). The superposition before the last norm and the
least-squares reading of GEN-4 are post hoc. The first launch of the measurement script waited on the lock with a 20 s poll
and never got it; it was stopped by me and relaunched; a second launch was stopped by me to drop a stage at the main
session's request. No number came from either.

## 10. The toys in one table (`out/toy.out`; random weights, D = 48, N = 144, 8 groups, 4,096 tokens; *computed*)

| perturbation, every group | KL | kappa | D | chi | share of I a map on G carries | R = K0/joint | sum/joint |
|---|---|---|---|---|---|---|---|
| gain 1.2 | .050 | -.200 | .040 | -5.0 | 1.00 | .80 | 1.56 |
| white noise .27, writer | .154 | -.001 | .072 | -.01 | .38 | 1.00 | 1.01 |
| random low-rank update .3, writer | .194 | -.002 | .088 | -.02 | .42 | .99 | 1.02 |
| magnitude pruning .5, writer | .144 | .070 | .069 | 1.00 | .43 | 1.07 | 1.04 |
| magnitude pruning .5, three matrices | .398 | .206 | .208 | .99 | .32 | 1.23 | 1.10 |
| merge, rho .6, writer | .398 | .199 | .199 | 1.00 | .51 | 1.22 | 1.08 |
| shrink .2 | .057 | .200 | .040 | 5.0 | 1.00 | 1.30 | 1.46 |
| writer rank cut to half | .498 | .252 | .252 | 1.00 | 1.00 | 1.31 | 1.11 |
| neuron mask .5, random | .872 | .489 | .490 | 1.00 | .69 | 1.57 | 1.23 |
| readers see half the stream | 1.178 | .769 | .765 | 1.00 | .78 | 1.95 | 1.39 |

Rank correlation of kappa with R over twelve arms: .99. One group under three gap ensembles (section A of the file): the map P
is identical for the two output-side arms and moves by 15 to 67 % for the others, by 58 to 200 % for readers; kappa moves
by .01. A random stack has the plain sum ABOVE the joint for every class (1.01 to 1.56) where the real 0.6B has it below on two arms of three
(section 6.3: the joint is above the sum for noise and for pruning): the coherence of the sources is where the trained
network enters, as the referee had noted for deletions.
