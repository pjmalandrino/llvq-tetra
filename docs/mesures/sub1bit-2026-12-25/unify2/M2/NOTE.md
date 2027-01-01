# The law as a dynamical system along depth (mathematician M2, the dynamics; 2026-12-28)
LAW (IDENTITY). d_(k+1) = d_k + G_k(d_k) + E_k(h_k + d_k): the gap is carried by the ORIGINAL group's response G_k and fed by the coded group's error field E_k taken AT THE STREAM IT READS; E_k(h_k + d_k) = e_k + I_k, and I_k = -P_k G_k + (c_k - 1) eps_k + w_k (w_k orthogonal to eps_k, |w_k|^2 = (r2_k - c_k^2)|eps_k|^2) is ONE vector written in the frame (G_k, eps_k, rest): lost response, memory and fresh energy are its three coordinates.
ENERGY FORM (IDENTITY, per block l). R_(l+1) = gamma_l R_l + e_l Q_l + X_l, with R = |d|^2/|h|^2, gamma_l = (1 + 2 chi_l + rho_l)/(1 + eta_l) the ORIGINAL block's gain (rho: energy of its response over the gap's; chi: projection of the response on the gap; eta: growth of the clean stream), Q_l the coded block's clean error energy, e_l = |E(h+d)|^2/|E(h)|^2, X_l the cross term.
STABILITY CRITERION (THEOREM, elementary). The clean block contracts the RELATIVE gap iff 2 chi + rho < eta; the coded block iff eta - 2 chi - rho + P[2 chi + (2 - P) rho] > Lambda Q (1 + eta), Lambda = (e - 1)/R. Since (2 - P) rho > 2|chi| on every model read, a block that answers LESS contracts MORE.
NUMBERS (OBSERVATION, computed here from duel/windows/truth_*.npz, 21 arms, 0.6B and SmolLM2, pooled energies). rho .49 and .33, chi -.14 and -.13 (cosine -.21 and -.23), gamma .96 and .92 (geometric means): a leak of 4 to 8 % a block made of terms several times larger: these two models are NEAR MARGINAL STABILITY. gamma belongs to the original block: across 11 and 10 coders its median over the reference is .966 to 1.033 and .947 to 1.077. NOT GENERAL: on Llama-3.2-1B's stored arms, read blind afterwards, rho is 1.16, the cosine -.54, the leak 19 % a block (section 6).
CROSSOVER (APPROXIMATION, second order). a_c = -L/Q is above 1 iff the group's own error is SMALLER on the displaced stream (Lambda < 0). For an error of covariance S on a matrix read at activity x, r2 - 1 = -2 kappa + R_S nu: a_c = 2 kappa / (R_S nu), coherent loss of drive against incoherent drive, weighted by the anisotropy R_S of the coder's error. Calibration on the clean stream raises R_S (a_c under 1); a deletion's error is itself an output of the block (law F's assumption is exact for its raw error; observed e .69 and .54).
PHASE DIAGRAM IN ONE NUMBER (OBSERVATION, computed): iota = A/(1 - gamma), A the interaction's net energy per unit of gap per block. 4 bits and more: |iota| at most .20, additive. 3 bits: |iota| .14 to .66, the interaction is a renormalised gain (A = +.011 to +.015 independent GPTQ, -.018 sequential GPTQ on SmolLM2, -.028 rounding on the 0.6B). Under 1 bit: iota = -3.2 and -2.9, the interaction sets the level; K0's final gap energy is 3.31 and 2.99 times the true one. K0's signed KL error follows -iota with rank .98 over the 21 arms (an accounting: A is read on the assembled arm).
WHY A PUBLISHED 3-BIT RECURSION NEEDS NO INTERACTION (THEOREM at leading order). Every piece of the interaction's energy is proportional to R, so gains read on the assembled run contain it; it shows only against CLEAN gains.
CLOSURE. Smallest closed system: R_(l+1) = (gamma_l - p_l + Lambda_l Q_l) R_l + Q_l, p_l = P_l[2 chi_l + (2 - P_l) rho_l]/(1 + eta_l), KL = kappa_M R_N; solved in closed form, R_N = sum_l Q_l prod_(j>l) (gamma_j - p_j + Lambda_j Q_j). Per block: three numbers of the original (eta, chi, rho), one of the coded block alone (Q), two that need a displaced reading or a formula (P, Lambda), one constant a model (kappa, 3.3 and 3.0 nat per unit of R, the same on single groups and on joints).
CLOSURE, VERDICT (computed, not blind). With p = Lambda = 0 it scores 23.4 % on the joint KL of 21 arms, for 16.7 (plain sum), 29.3 (K0), 4.6 (v4): the form closes and earns nothing until P and Lambda come from groups alone. Near marginal stability a gain known to 1 % gives the level to 7 to 11 % (THEOREM, sensitivity = mean path length, computed 7.0 to 10.8 blocks): this, not the algebra, is why the probes resist.
WHERE IT STOPS. Under 1 bit the scalar closure fails (R_end at .68 and .37 of the truth with one e and one alignment an arm): the block's actual error keeps .12 to .21 of overlap with its clean error, so "clean error plus correction" is the wrong zeroth order; the right one is the thinned network h + (1 - P) F(h). And the KL is not a function of R alone: 8 nat per unit of R for containers against 3 to 4 elsewhere (a coherent amplitude loss), so a second moment (amplitude) is needed.
STATUS. IDENTITY: the law, the frame, the energy form, the readout split z~ = cos(theta) z + sin(theta) zeta. THEOREM: neutral radial mode and bounded arc (pre-norm), the stability criterion, the matched pair (Gram), the white-matrix formula, the two-point function of a deletion's raw error, the sensitivity bound, the Euler sum rule. APPROXIMATION: scalar P, affine e, kappa. OBSERVATION: every number above, on two models; four of them were frozen as lines for a third family and ALL FOUR FAILED there (N1 to N4, section 6). CONJECTURE: the two-moment (energy, amplitude) closure; the sign rule of the late inversion.
PREDICTION P1 (hashed f9ab0803, 19:17:25, before the arrays): output noise = lost amplitude seen through the final norm, NSR = r (1 - alpha^2). VERDICT: REFUTED on the MMLU dumps (slope .45 for .75 to 1.25; r spans 9.3 on the 8B), HOLDS on running text (slope .99, r within 3.6). Amplitude and noise are two moments, not one angle.
PREDICTION P2 (same file): the bounded arc explains the sub-linear growth of the odd part. VERDICT: rank HOLDS (.55 and .53 for a line of .30), size FAILS its line without being refuted (.44 and .49 of the measured deficit for a line of .5): the norm is half of the saturation.
PREDICTION P3 (same file, needs one forward pass, not run): the odd slope L is carried by the projection of the gap on the span of the token's own clean writes (at most k + 1 directions among D); on a family never opened, sign on 80 % of MLPs and 60 % of the size.
OPEN: why the 1.7B's late MLPs are driven MORE by the gap (point 212); reduced here to a covariance over writers, not explained.

---

## 0. Objects, notation, what is exact

h_k is the clean stream entering group k, with T tokens and D dimensions; <a, b> sums over dimensions and over
tokens, position 0 out; |a|^2 = <a, a>. N is the normalisation in front of every group (RMSNorm): per token,
N(x) = g * x sqrt(D)/|x|, g a fixed gain vector. A group is F_k = f_k o N, its coded version Fhat_k = fhat_k o N.
g_k = F_k(h_k). G_k(d) = F_k(h_k + d) - F_k(h_k). E_k = Fhat_k - F_k. e_k = E_k(h_k). I_k(d) = E_k(h_k + d) - E_k(h_k).
R = |d|^2/|h|^2 is the pooled relative gap; t is the mean over tokens of the per-token ratio (the journal's).

(I1) IDENTITY (published: arXiv 2607.14630 lemma 1, 2608.08188 eq. 11).
    d_(k+1) = d_k + G_k(d_k) + e_k + I_k(d_k) = d_k + G_k(d_k) + E_k(h_k + d_k).
The second form is the one to keep for dynamics: the source is not e_k, it is the error field at the displaced
stream. Writing Ghat_k = G_k + I_k (the coded group's own response), d_(k+1) = d_k + Ghat_k(d_k) + e_k: the coded
network carries errors with ITS response. I_k is the difference of two responses, nothing else.

(I2) IDENTITY (the frame). Take the journal's split e_k = -Q_k g_k + b_k|h_k| + eps_k. For ANY linear map P_k put
eps'_k = eps_k + I_k + P_k G_k, c_k = <eps_k, eps'_k>/|eps_k|^2, r2_k = |eps'_k|^2/|eps_k|^2, w_k = eps'_k - c_k eps_k.
Then I_k = -P_k G_k + (c_k - 1) eps_k + w_k, <w_k, eps_k> = 0, |w_k|^2 = (r2_k - c_k^2)|eps_k|^2. Law v4 takes P_k =
the least-squares (ridge) map and replaces w_k by a draw. So:
    d_(k+1) = d_k + (1 - P_k) G_k(d_k) - Q_k g_k + b_k|h_k| + c_k eps_k + w_k.
This is the operator's equation 2 with its remainder named. Answer to his question, as far as dynamics can give
it: the lost response, the memory and the fresh energy are the three coordinates of ONE vector, I_k(d_k), in the
frame (G_k(d_k), eps_k, orthogonal rest); as functions of the gap they are the first moment (P) and the two-point
function (c off the diagonal, r2 on it) of ONE field, E_k, along the segment from h_k to h_k + d_k. V4.md says the
second half already; the first half is what makes the next statement a theorem.

(T0) THEOREM (the matched pair). The triple (P, c, r2) is admissible only as the Gram coordinates of one vector:
r2 >= c^2 (Cauchy-Schwarz on eps and eps'), and if the map is changed to P + dP while c and r2 are kept, the
vector represented moves by -dP G, so its energy is wrong by |dP G|^2 - 2 <dP G, I + P G>, a term of the size of
the lost response itself, with no sign. Proof: substitute in (I2). Journal: this is points 220 and 227 (a map
from one source with moments from another is worse than either law; the loss does not depend on how good the
map is). It is not a numerical accident: the moments are DEFINED relative to the map.

## 1. Normalisation: the neutral mode and the bounded arc

(T1) THEOREM (neutral radial mode). For any per-token positive scaling s, F_k(s * h) = F_k(h) and Fhat_k(s * h) =
Fhat_k(h). Hence DF_k(h)[s * h] = 0 (Euler), the same for Fhat_k, E_k, and G_k, I_k, E_k(h + d) depend on d only
through N(h + d). Proof: N is homogeneous of degree 0 token by token, and both groups (attention and MLP) read N(h)
only; the coder changes the matrices behind N, never N's form. Assumption: the norm's epsilon is negligible.
Consequences, each exact:
 (a) The radial part of the gap is never answered. It is diluted by the growth of the stream and that is all.
 (b) The displacement a group sees is an arc: per token cos(theta) = <h, h + d>/(|h||h + d|), and
     |N(h + d) - N(h)|^2 = 2 D (1 - cos theta) for unit gains, at most 4 D. For d orthogonal to h, tan(theta) =
     sqrt(t). Any expansion must be in the arc, never in d: this is why differentiating the norm costs 10 to 33
     points on the roundings (point 227, Z4) and why v5's exact norm saves 5.6 points.
 (c) Euler sum rule. For any scalar psi of the normalised stream at group k (a hidden energy, an error energy),
     <grad psi, h_k> = 0, that is <grad psi, h_0> + sum over j < k of <grad psi, g_j> = 0: the excitations of all
     the writers sum to zero exactly.
OBSERVATION on (b), prediction P2, computed (p2_arc.txt, p2_arc_shuffle.txt; threshold/, theory10/scale/,
shuffle/ groups.csv, raw error, 817 groups kept of 962): if the odd part L is linear in the arc then
L(1)/L(.25) = arctan(sqrt t)/arctan(sqrt(t)/4), no parameter. The deficit 4 - L(1)/L(.25) rises with t (Spearman
+.55 on SmolLM2 and the 1.7B, +.53 on the 0.6B and Danube; line +.30: HOLDS), and the arc gives .44 and .49 of
its median size (line .5 to 1.5: FAILS by the point; not refuted, floor .33). On the 0.6B's MLPs the arc alone
gives the ratio (GPTQ 3.89 for 3.84 predicted, one bit 3.57 for 3.78, rounding at 4 bits 3.88 for 3.94); on
Danube it gives a sixth to a third of the deficit (2.94 to 3.08 measured for 3.62 to 3.84). The even part shows no deficit
(ratio 13.4 to 17.5 around 16): its own fourth-order term is as large as the norm's, as declared in the
prediction. So the norm is about half of the saturation of the odd part, and none of the even part's.

(T2) IDENTITY (readout). Split the final coded stream per token as hhat_N = a h_N + n, n orthogonal to h_N, a > 0.
Then the logits are z~ = cos(theta_N) z + sin(theta_N) zeta, cos(theta_N) = a/sqrt(a^2 + |n|^2/|h_N|^2), zeta the logits
of the unit direction of n. This is the operator's equation 3 with alpha, b and eps read on the stream.
What I inferred from it, and what the data did with it (prediction P1):
 - the inference: if zeta is uncorrelated with z, alpha = cos(theta), the noise is sin(theta) zeta, and
   NSR = r (1 - alpha^2) with r = E|zeta|^2/E|z|^2 a constant of the model;
 - MMLU dumps (p1_mmlu.txt, computed, 20 full-census arms on the 4B, 8B, 14B, four letter logits centred):
   slope of ln NSR on ln(1 - alpha^2) .448 (line .75 to 1.25, floor .60: REFUTED); r from .155 to 1.44 on the 8B
   (9.3, floor 3: REFUTED), .136 to .265 on the 14B (1.94: holds), .110 to .290 on the 4B (2.64: fails the line).
   Beside: r is under 1 on 19 arms of 20, the coded letters lose energy (rho_E .15 to .65 on the Tetra family);
 - running text (p1c_ladder.txt, encoder-law/B/d/ladread.txt, eight arms of the 0.6B, measured rows): slope
   .989 (line .70 to 1.30: HOLDS), noise^2/(1 - alpha^2) from 3.4 to 12.1 (factor 3.6);
 - and the amplitude is NOT cos(theta) = (1 + t)^(-1/2): .906 for .964 (rounding 4 bits), .687 for .839 and .524
   for .732 (rounding 3 bits), .718 for .902 and .537 for .871 (containers at 1.0 and .5 b/w), but .971 for .974
   and .909 for .897 (GPTQ at 4 and 3 bits).
Reading (OBSERVATION, eight arms, one model): alpha sqrt(1 + t) = 1 - abar, with abar = .06 (rounding 4 bits),
.18 and .28 (rounding 3 bits), .00 and -.01 (GPTQ), .20 and .38 (containers, whose mean lost response is .31 and
.50, theory10/direction/by_block_k.csv). The amplitude kept is the product of a geometric factor (the gap
inflates the norm the final layer divides by) and of a COHERENT loss 1 - abar that zeta carries because it is
not uncorrelated with z. GPTQ has no coherent loss; rounding with a wide step and deletion have. So the
identity T2 stands and its one-angle reading falls: amplitude and noise are two moments. This is also why the
KL is not a function of R (section 4).

MASSIVE POSITIONS (point 208). A copy of position 0 has a norm 10^5 times the median; a pooled energy is then
one token's. In the arrays used here it shows as "gains" of 7.2 (0.6B, block 2, .5 b/w) and 4.3 or 2.2
(SmolLM2, block 3): these are not gains, and every median below starts at block 5. The probes divide each
token by its own norm (point 209) and are immune; the block energies of this note are pooled, so they are
statements about energy-weighted tokens, and t (per token) is given beside where it exists. Not checked: the
block quantities per token (the arrays do not keep positions).

## 2. Stability

EXACT ENERGY STEP (IDENTITY). For a block l (attention then MLP), with P = d + G(d) the gap carried by the
ORIGINAL block and Ehat = E(h + d) = C + I the coded block's actual error (C its clean error):
    |d'|^2 = |P|^2 + |Ehat|^2 + 2 <P, Ehat>,   that is   R' = gamma R + e Q + X,
gamma = |P|^2/|d|^2 times |h|^2/|h'|^2, Q = |C|^2/|h'|^2, e = |C + I|^2/|C|^2, X = 2 <P, C + I>/|h'|^2. In the stored
columns (duel/arm.py): gamma = Rprop/R, e = e_block, X = PC + PI. Checked: the identity returns R to 10^-7.
With rho = |G|^2/|d|^2, chi = <d, G>/|d|^2, eta = |h'|^2/|h|^2 - 1:  gamma = (1 + 2 chi + rho)/(1 + eta).

(T3) THEOREM (criterion). The homogeneous step contracts the relative gap iff 2 chi + rho < eta, and the absolute
gap iff 2 chi + rho < 0. Proof: read gamma. In words: the block contracts when the restoring part of its
response, 2|chi|, plus the dilution by the growth of the clean stream, eta, exceed the fresh energy of its
response, rho.
OBSERVATION (c4_balance.txt, c1_block_terms.txt, computed, medians over blocks 5 to n - 3):
                       eta                           rho     chi     cosine   gamma (geometric mean)
    Qwen3-0.6B-Base    .03 to .20, then .35 to .62   .49     -.14    -.21     .96 (reference), .95 (6-bit arm)
    SmolLM2-360M       -.02 to .16, then .23 to .58  .33     -.13    -.23     .92 (reference), .91 (6-bit arm)
(rho, chi and the cosine are medians on the 6-bit rounding arm; eta is given as its range in the first and in
the second half of depth because it is bimodal, so that its median, .20 and .13, describes no block.)
 - Two halves on the 0.6B. Blocks 3 to 15: the stream grows little, the response restores strongly (chi -.15
   to -.29, rho .40 to .63) and the block is marginal (gamma .90 to 1.12, 2 chi + rho - eta of either sign).
   Blocks 16 to 26: the response no longer restores (chi -.11 rising to +.03, rho .25 to .67) and the relative
   gap contracts (gamma .82 to .98) only because the clean stream grows by 35 to 62 % a block. The block
   contracts (2 chi + rho < eta) on 13 mid blocks of 21 on the 0.6B and on 25 of 25 on SmolLM2.
 - The response is not a small correction: it has a third to a half of the gap's energy. Its cosine with the gap
   is -.21 and -.23 (the published cancellation, 2609.11716; point 206 reads -.20). The ABSOLUTE gap grows, by
   23 % a block on the 0.6B and 7 % on SmolLM2 (medians of 2 chi + rho): the cancellation is real and it does
   not win.
 - The RELATIVE gap leaks by 4 to 8 % a block because the clean stream grows a little faster than the gap. The
   leak is the difference of terms several times larger: the network sits near marginal stability.
 - The last block is apart: gamma 1.29 to 1.53 on every arm (0.6B: eta .01 there, the stream no longer grows).
   Whatever reaches the last block is amplified by a third to a half in relative energy.
 - gamma is a property of the ORIGINAL block. Reference = median over the model's arms with mid-depth R under
   .05. Median of gamma over the reference, by arm: 0.6B .966 (container) to 1.033 (rounding 3 bits, R .52),
   the nine other arms within .988 to 1.009; SmolLM2 .947 (rounding 3 bits, R 4.7) to 1.077 (container), the
   eight others within .994 to 1.011. So the transport half of the law closes on the original model alone, and
   it is linear up to R near .1 (rho does not move from R .004 to R .1) and bends beyond (rho .44 at R .5,
   .21 and .26 in the containers): at a large gap the response saturates, the contraction with it.
Not found in the journal in this form; nearest are point 171 (the published gain curve, read on the assembled
GPTQ run) and point 206 (the cosine).

LINEARISATION, where it is legitimate. The journal's own limits (point 211): a second-order expansion in the
scale s is within 5 % up to s = 2 (rounding 4 bits), 1.5 (GPTQ 3), 1 (rounding 3), .5 (one bit). In this note's
variables: gamma is linear to R near .1; the source ratio e is affine in R to R near .1 to .2 (below); the block
memory is linear much further: 1 - c_block = lambda R with lambda 1.5 to 3.5 over 20 arms and R from .004 to
.53 (computed, c7_iota.txt, median over blocks of the ratio, by arm; median 2.4; rounding on the 0.6B: 1 -
c_block .010, .036, .149, .725 for R .004, .021, .099, .525). Under 1 bit nothing is linear: c_block is .21 and .12, e .69 and .54.

THE CODED TRANSPORT (APPROXIMATION). Put the mean part of I, -P G with a scalar P, into the carried gap:
|d + (1 - P) G|^2/|d|^2 = 1 + 2 (1 - P) chi + (1 - P)^2 rho, so
    gamma_hat = gamma - p,   p = P [2 chi + (2 - P) rho]/(1 + eta).
Dropped: the matrix structure of P, and the cross term between w and the carried gap. Consequence (THEOREM under
that approximation): p > 0 iff (2 - P) rho > 2|chi|, true here by a factor 2.5 to 3.6: a coded block that answers
less CONTRACTS MORE. This removes an apparent paradox: the response opposes the gap, yet losing response lowers
the final damage (K0, which keeps the whole response, is too high by 168 to 204 % under 1 bit).
Check (c5_lost_response_gain.txt, computed, 0.6B, blocks 5 to 26): with P = the container's kappa by block
(median .50) and the original block's numbers read on the 6-bit arm, p = .116 (MLP alone) to .167 (both
groups); measured on the assembled container, -A = .154 and -PI/R = .138. The level is right; the order over
blocks is NOT (rank -.05 and +.03): the formula gives the size of the pull, not its profile. And the agreement
of level is weaker than it looks: with I = -P G - (1 - c) C + w, the part of -PI/R that is not the cancellation
of the clean error's own overlap with the carried gap is .038, a third of the formula's value; the two parts
are not separable when C is itself close to -P g (the split of a deletion's error into C and I is not unique). For the other
coders the same formula gives p = .0041 (rounding 3 bits, P .009), .0036 (GPTQ 3 bits, P .011), .092 (container
1.0 b/w, P .31).

THE LEAKY INTEGRATOR. Put A_l R_l = (e_l - 1) Q_l + X_l (everything the interaction and the cross term add). Then
R_(l+1) = (gamma_l + A_l) R_l + Q_l exactly, and if A_l does not depend on R (true at leading order, section 4)
    R_N = sum_l Q_l prod_(j > l) (gamma_j + A_j).
Three readings. (1) Memory length 1/(1 - gamma): about 23 blocks on the 0.6B (28 deep) and 13 on SmolLM2 (32
deep): neither a sum nor a fixed point, between. (2) Fixed point R* = Q/(1 - gamma - A): the per-token gap t
plateaus over the last third of depth on the 16 arms read, and sits at .30 to .35 on both models at .5 b/w.
(3) Sensitivity.
(T4) THEOREM (ill-conditioning). d ln R_N / d ln(gamma_j + A_j) = w_j, the share of R_N that crossed block j, and
sum_j w_j = the mean number of blocks crossed by the final gap, at most min(N, 1/(1 - gamma)). Proof:
differentiate the product. Computed with the reference gains and each arm's clean sources (c7_iota.txt): 7.0
to 9.7 blocks on the 0.6B, 9.0 to 10.8 on SmolLM2. So a common relative error delta on the gains moves the
level by 7 to 11 delta: 1 % on the gain is 7 to 11 % on the final energy, hence (section 4) on the KL. The
interaction is a gain shift of .2 to 1.5 % a block at 3 to 4 bits: the size that marginal stability turns into
2 to 16 %. Measured on K0, the effect is larger than this linear count: ln(K0/joint) = -.78 iota over the 19
arms with |iota| under 1, where leak times path gives .31 (0.6B) and .78 (SmolLM2): right on one model, short
by 2.5 on the other (the median A understates the late blocks, where the sources are largest). This is the dynamical reason for the journal's table by regime (point 226) and for the cost of removing
the probes (points 218, 227): the terms are small, the lever is long.

## 3. The crossover a_c

DERIVATION (APPROXIMATION, second order in the scale s of the gap; legitimate up to the limits of point 211).
Along s d, eps'(s) = eps + s A d + (s^2/2) B[d, d] + ..., A and B the first and second derivatives of the residual
field at the clean stream. Then r2(s) - 1 = L s + Q s^2 with L = 2 <eps, A d>/|eps|^2 and Q = (|A d|^2 + <eps,
B[d, d]>)/|eps|^2, and c(s) - 1 = (L/2) s to first order (checked by point 177: ratios .97 to 1.05 in 8 cells).
a_c = -L/Q is the scale at which the group's own error recovers its clean energy. At the true gap (s = 1):
    a_c > 1  iff  L + Q < 0  iff  the group errs LESS on the stream it actually reads  iff  Lambda < 0,
Lambda = (r2(1) - 1)/t = (Q/t)(1 - a_c). Both L and Q go as t (points 180, 181), so a_c does not depend on the
level of damage at leading order: it is a ratio of two susceptibilities of the error field, which is why it
belongs to the type of coder.

(T5) THEOREM (white matrix). If a matrix's error dW has independent centred entries of equal variance,
independent of its input x, then E|dW x'|^2/E|dW x|^2 = |x'|^2/|x|^2. With a covariance S = E dW^T dW the ratio is
x'^T S x'/x^T S x. Proof: one line. Write x' = (1 - kappa) x + u with x^T S u = 0, nu = |u|^2/|x|^2,
R_S = (u^T S u/|u|^2)/(x^T S x/|x|^2). Then r2 - 1 = -2 kappa + kappa^2 + R_S nu, and in the two-term reading
    a_c = 2 kappa / (R_S nu)   (kappa^2 dropped):
the COHERENT LOSS OF DRIVE (kappa: the gap lowers, coherently, the activity that carries the error) against the
INCOHERENT DRIVE it adds (nu), weighted by the ANISOTROPY of the coder's error (R_S: how much more the error
reads the directions the clean input does not use). By T1 the matrices that read the normalised stream
directly (q, k, v, gate, up) have |x'| = |x| up to the norm's gain vector: for a white error they give almost no
slope by reading; their
slope comes from the multipliers of the error moving (the gain part of point 204, .55 to .71 of the term), and
the reading part sits in o and down, whose input is not normalised.
What a_c depends on, and the journal's facts it gives back:
 - the upstream coder, through kappa/nu, the coherent over the incoherent part of the gap as this group's
   inputs see it: the 1-bit upstream is the strongest in every column of the cross table (point 186, X2), and
   upstream and downstream effects are nearly additive (X3b);
 - the group's own coder, through R_S: 2.47 for rounding, 6.94 for GPTQ, on gate and up (point 186, X7). A
   coder calibrated on the clean inputs makes x^T S x small and leaves the rest of S large, so a_c is divided by
   about 3: GPTQ under 1 on four models. (The amplification of calibrated coders is published, 2610.11226.)
   Sequential GPTQ is calibrated on the damaged input, so its R_S is taken at the right place: the source ratio
   e returns to 1.05 on the 0.6B and falls to .87 to .90 on SmolLM2 (computed, c1_block_terms.txt), against
   1.17 to 1.20 and 1.11 for independent GPTQ;
 - deletion. (T6) THEOREM: for a pure deletion with no refit, E = -F_M, the output of the removed neurons. The
   error field IS a part of the block: its memory is 1 + <g_M, G_M>/|g_M|^2 and its energy ratio |g_M + G_M|^2/
   |g_M|^2, the two-point function of the removed neurons' clean output. This is exact for the RAW error. Law F
   (rho and a2/g2 - rho^2 in duel/laws.py) gives the RESIDUAL the two-point function of the whole block's
   output: an APPROXIMATION, which assumes the removed set is representative of the block and that what is
   left after the regression on g behaves like the rest. It is the natural assumption for a deletion and for
   no other coder, and the lost response is then the share of the response carried by the removed neurons
   (point 212, K1). So under 1 bit law F is not a cheaper approximation of v4 but the model that fits that
   coder, and reading c and r2 on top adds little: point 232 (F 3.1 %, v4 3.7 %), point 230 (the memory terms
   hurt the containers). A deletion's L is twice the removed neurons' own loss of answer, with no anisotropy
   to pay; that it is negative enough for a_c above 1 is observed (e .69 and .54), not derived.
Same crossover at block level and on the RAW error (computed, c1_block_terms.txt; e is the block's actual over
clean error energy on the assembled run): independent GPTQ 3 bits 1.17, 1.20, 1.11; GPTQ 4 bits 1.04, 1.02,
1.01, .98; rounding 4 to 6 bits .98 to 1.04; rounding 3 bits 1.18 and 1.14 (at R .5 and beyond, the even part
has won); containers .69 and .54. Lambda, least squares of e - 1 on R over the blocks of one arm
(c2_closure.txt): +.35 to +1.7 independent GPTQ, +.45 to +.73 (0.6B) and -1.2 to -1.6 (SmolLM2) sequential
GPTQ, +.43 and +.47 rounding at 3 and 4 bits on the 0.6B and -.35 at 4 bits on SmolLM2, not resolved at 5 and
6 bits (e - 1 is under .02 there), -.5 and -1.5 containers.

THE LATE INVERSION ON THE 1.7B (point 212): OPEN, with a reduction. Point 212 found the sign of L under rounding
equal to the sign of the first-order change of the hidden activations' energy psi_k along the gap, 27 MLPs of
27. By T5 that is the theorem's statement, and by the Euler sum rule (T1c) it reduces further. Write the
coherent part of the gap as d_coh = -sum_j a_j g_j (writer j is attenuated by a_j; the embedding and the uncoded
first group have a = 0). Then for any constant abar,
    <grad psi_k, d_coh> = -sum_j (a_j - abar) <grad psi_k, g_j>,
because a uniform attenuation of ALL writers is radial and is not seen. The slope of MLP k is therefore minus
a covariance over writers between how much a writer is attenuated and how much it excites MLP k. With a common
attenuation of the coded writers it is +a <grad psi_k, h_0 + g_0>: the drive of MLP k rises iff the uncoded part
of the stream (the embedding) excites it, that is, iff the coded writers on balance inhibit it.
The obstruction: which writers excite a late MLP is a fact about the trained model, not about the recursion,
and for a centred coder a_j is itself of second order (it comes from the clean blocks answering less under
noise, point 180), so the sign hangs on small differences. The recursion says what to measure (the writer-wise
excitations of the late MLPs of the 1.7B, and whether the positive slope lives in the span of the writes:
prediction P3c), not why that model has them. The 1-bit container shows no inversion because its L is
dominated by its own term (T6), which does not go through this covariance.

## 4. The regimes as a phase diagram

At leading order every energy term the interaction adds is PROPORTIONAL to the gap, in the mean over tokens (a
term of order sqrt(R) exists token by token and has zero mean for a centred coder, point 180):
 - the lost response changes the carried energy by -p R (section 2);
 - the source's susceptibility changes the injected energy by Lambda Q R (section 3);
 - the cross term X is 2 xi sqrt(gamma R e Q), and xi (the cosine between the carried gap and the block's actual
   error) is under .02 in absolute value on the 19 arms that are not containers (computed), so it is dropped.
Hence A = Lambda Q - p, and the one number that orders the regimes is iota = A/(1 - gamma): the interaction's
pull on the gain over the leak it competes with (T4: the level moves by about iota times the mean path share).
OBSERVATION (c1_block_terms.txt, c7_iota.txt, computed, A = median over blocks 5 to n - 3 of (RI + PI + CI)/R;
leak .043 on the 0.6B, .078 on SmolLM2):
    regime                       A, per block                         iota              what K0 does (stored KL)
    4 bits and more (10 arms)    -.005 to +.009                       -.07 to +.20      -14 to +5 %
    3 bits, independent GPTQ     +.015, +.015, +.011                  +.35, +.35, +.14  -34, -34, -14 %
    3 bits, sequential GPTQ      +.010, +.014 (0.6B); -.018, -.019    +.23, +.32; -.24  -18, -20; +30, +31 %
    3 bits, rounding (0.6B)      -.028 at R .49                       -.66              +35 %
    under 1 bit, containers      -.136, -.228                         -3.2, -2.9        +185, +168 %
K0's signed error follows -iota: Spearman .98 over the 21 arms; the sign of K0's error is the sign of -A on 18
arms of 21 and on 12 of the 13 where K0 is off by 5 % or more (the exception is SmolLM2's 3-bit rounding, whose
pooled gap reads 4.7). K0 has the clean gain where the truth has gamma + A. This is an accounting, like point
179's index (rank -.64 to -.75 there): A is read on the assembled arm. What is new is that one number, a gain
shift over a leak, orders the three regimes and both signs of K0's error.
And K0's error on the KL is its error on the final gap energy: over the 21 arms the two logarithms differ by
.02 in median (rank .88; v4: .015, rank .90). The KL of a law is the final energy it carries.

WHEN THE LOST RESPONSE DOMINATES. p over the leak, from P and the original block: P [2 chi + (2 - P) rho] /
(eta - 2 chi - rho). With the 0.6B's numbers: .08 at P = .01 (3 bits), 1.8 at P = .31 (1.0 b/w), 2.3 at P = .50
(.5 b/w) (c5_lost_response_gain.txt, MLP alone). So the mean lost response is a tenth of the leak at 3 bits and
twice the leak under 1 bit; it dominates when P exceeds about (eta - 2 chi - rho)/(2 rho + 2 chi), about .13
here: no rounding or GPTQ arm of the journal is near it, every container is beyond it.
THE FACTOR NEAR 3. K0's final gap energy over the true one: 3.31 and 2.99 (stored, cos_K0); its KL over the
joint: 2.85 and 2.68. The ratio of the leaks, (1 - gamma - A)/(1 - gamma) = 1 - iota, is 4.2 and 3.9: the factor
near 3 is a ratio of two decay rates, reached in part only because neither system is at its fixed point after
28 or 32 blocks (ln of K0's energy ratio 1.20 and 1.10 for ln(1 - iota) 1.43 and 1.37). It is "near 3" on both
models because iota is (-3.2 and -2.9); whether that equality is more than a coincidence is not known.
One more thing changes under 1 bit, and it is why the affine picture is not enough there: the clean error
stops being the source. c_block (overlap of the block's actual error with its clean error) is .21 and .12, and
the alignment flips: the CLEAN error of a container block is aligned with the carried gap (cosine +.18, +.22:
coherent losses of amplitude add up, and K0 adds them), its ACTUAL error is slightly opposed (-.06, -.10).
The right zeroth order there is the thinned network hhat' = hhat + (1 - P) F(hhat), not "h plus corrections".

WHY A PUBLISHED 3-BIT STUDY NEEDS NO INTERACTION AND AGREES WITH US. (T7) THEOREM at leading order: since the
interaction's energy is A R, a recursion whose gains are read on the ASSEMBLED run has gamma + A in place of
gamma and is exact to that order without any interaction term. Its need for the term appears only (i) against
gains of the ORIGINAL blocks (K0: 14 to 35 % off at 3 bits), or (ii) when A depends on R, which happens when the
block memory has left the linear range (rounding at 3 bits, R .5) or the source is no longer the clean error
(under 1 bit). Consistent with the journal's own implementation of it: closes within 14 % on 22 arms of 25,
fails on the two .5 b/w arms (2.33 or 3.3, and 4.09) and on one 3-bit rounding (point 175, 208).

THE READOUT, level 4 (OBSERVATION, computed, c3_singles.txt and c4_balance.txt). The KL of a group coded alone is
kappa q_k Gamma_k (its clean relative error energy carried by the reference gains) with kappa 2.7 to 3.0 on GPTQ
and 3.6 to 3.9 on rounding (0.6B), 2.7 to 3.2 (SmolLM2), spread over groups a factor 2.2 to 2.7 (interquartile);
the joint KL over the final R is 2.8 to 4.0 on the 17 arms with R under .25. On these two models one constant,
about 3 nat per unit of relative gap, links the stream to the KL for single groups and for assemblies (it is
a constant of the model, not a universal one: 1.5 to 2.6 on Llama, section 6). It breaks two ways: upward
with the gap (6.3 at R .73: the amplitude term is of second order in t, and joint over sum reads 1.07, 1.29,
2.45 on the 0.6B's roundings for t about .03, .15, .7), and upward with coherence (8.1 and 8.0 for the
containers at R .30 and .40). So the plain sum fails at 3-bit rounding mostly through the READOUT and the
saturating transport, which K0 has (K0 +35 % where the plain sum is -59 %), and K0 fails under 1 bit through
the INTERACTION. These are two different non-linearities and the regime table mixes them.

## 5. The closure

WHAT IS ASKED: a system in a few numbers a group, combinable with no forward pass per candidate.
THE SMALLEST CLOSED SYSTEM this analysis supports (energy only):
    R_(l+1) = (gamma_l - p_l + Lambda_l Q_l) R_l + Q_l,        KL = kappa_M R_N,
    R_N = sum_l Q_l prod_(j > l) (gamma_j - p_j + Lambda_j Q_j).
A candidate (one coder per block) costs a product of N numbers. The table to hold: for the original model, (eta,
chi, rho) per block and kappa; per block and per coder, Q, P and Lambda.
EACH STEP, its assumption, and the journal's verdict on it:
 1. gamma_l from the original block alone. Assumes the gain does not depend on the direction of the gap.
    Computed here: within 1.1 % in median on 17 arms of 21, 3 to 8 % on the four extreme ones. Journal: the direction
    matters for the SOURCE (the upstream coder carries .55 of the variance of the slope on MLPs, X4; point 182),
    less for the transport. Supported, with the caveat of pooled energies.
 2. X dropped. Computed: |xi| under .02 off the containers, -.06 and -.10 in them, where X is as large as the
    source. Supported off the containers only.
 3. p_l from P_l (a scalar). Assumes the mean of the interaction is -P G with one number. Journal: Q' is a
    MATRIX and the scalar kappa is its trace-like summary; for a container P comes from the mask (rank .95 to
    .98, too small by .05 at 1.0 b/w, point 212); for the others it needs a displaced reading. Computed here:
    the level of p is right (.116 to .167 for .138 to .154), its order over blocks is not.
 4. e_l = 1 + Lambda_l R, Lambda a number of the block and its coder. Assumes the source's energy is affine in
    the gap. Journal: true to second order (points 181, 185), with a saturation beyond that no formula has
    given (points 211, 213, 214: the saturating form fell; the second-order form overshoots at 3-bit rounding).
    For rounding Lambda follows from the original model and the error's norms (point 212, 16 to 30 %); for a
    deletion from the block itself (T6); for GPTQ it is not computed. The memory c does not appear: in an
    energy closure it enters only through X, which is why "the memory needs no probe" (point 218) and why the
    law's name points at its smallest term (point 226).
 5. P and Lambda as a matched pair (T0): both from the same reading or both from the same formula.
 6. KL = kappa R. Assumes an incoherent gap of moderate size. Computed: within a factor 1.3 for R under .25 off
    the containers; wrong by 2 to 2.7 for a coherent gap.
VERDICT ON THE DATA (c6_closure_kl.txt, computed, NOT blind, reference gains from the model's other low-damage
arms, the arm itself left out, one kappa a model). With p = Lambda = 0 (transport and clean sources only), mean
absolute error on the joint KL:
                                   closure   plain sum   K0      v4
    4 bits and more (10 arms)      13.9      8.4         3.8     1.2
    3 bits, GPTQ (7)               17.2      18.6        25.9    9.3
    3 bits, rounding (2)           68.6      56.5        21.7    5.6
    containers (2)                 46.6      11.6        176.2   4.5
    all 21                         23.4      16.7        29.3    4.6
(the script's printed labels give the wrong counts in two rows; the counts here are the right ones.)
The scalar closure without interaction is the plain sum's equal, as it must be: both are linear transport. The
closure's content is entirely in p and Lambda. Not done: the same run with P from the mask and Lambda from T5
and T6, which is the only version that would be a tool; it needs Lambda per block and coder, which the arrays
on disk hold for the residual at the law's own displacement (the probes), not for the raw error by block.
Test of the FORM with coefficients read on the assembled arm (c2_closure.txt): one e and one alignment an arm
give the final R within 14 % on the 17 arms off the containers and 3-bit rounding (profile error .01 to .14 in
log); with every block's own numbers the identity returns R exactly; on the containers one number an arm gives
.68 and .37 of the true final R: under 1 bit the coefficients move along depth and the form does not close.

IS THERE A CLOSURE AT ALL? Three statements, in decreasing strength.
 (a) THEOREM (sufficiency): if the law of the gap at each group, jointly with the clean stream and up to its
     scale, is the same for all candidates, every coefficient is a function of R alone and the scalar system
     is exact in the mean. CONJECTURE (necessity, generic): otherwise it is not, because I_k is a functional
     of the DIRECTION of the gap (a D by D map and a kernel) and the direction is made by every upstream group.
 (b) OBSERVATION: the journal's cross-coder table is nearly rank one (upstream and downstream effects additive
     to .037 of the centred sum of squares, X3b), and the gain is nearly coder-free here. So a rank-one closure
     (one upstream number, R, times one downstream number) is a fair approximation off the containers.
 (c) THEOREM (T4): its accuracy is bounded by the path length, long where the model is near marginal stability. To give the final energy to 5 % the effective
     gain must be right to .5 to .7 % a block; the interaction is a shift of .2 to 1.5 % a block at 3 to 4 bits.
     A closure must therefore give A to a fifth of its value where A matters, and the journal's best
     no-probe coefficients are right to 16 to 30 % (rounding) or not at all (GPTQ's shape).
So: a closure exists in form, is exact to leading order, and is worth nothing below the accuracy that the
probes were supplying. What would make it a tool is not a better recursion but P and Lambda from the weights:
the mask route (deletion), the white count (rounding), and nothing yet for calibrated coders.

A TWO-MOMENT EXTENSION (CONJECTURE). The energy closure misses the containers because their gap is coherent.
Carry a second number, the amplitude lost by the writes, abar_N = sum_j omega_j [Q_j + (1 - P_j) kappa_j(R_j)]
(own loss, plus the clean block answering less under noise), and read alpha = (1 - abar_N)/sqrt(1 + R_N) and the
noise from R_N. Support: section 1's eight arms (abar .00 for GPTQ, .06 to .28 for rounding, .20 and .38 for
containers of mean P .31 and .50, a ratio .65 and .76) and the refutation of P1 (two moments, not one). Not
derived: the weights omega_j, and kappa_j(R). Not tested: nothing on disk holds the amplitude along depth.

## 6. Predictions and their verdicts

File PREDICTIONS.md, sha256 f9ab0803103fbdd1a55914d290809ec5f67c422f89f7560ef6b9bf83f0415c8f, dated
Mon Dec 28 19:17:25 CET 2026 (PREDICTIONS.date), written after the journal text, the code and the array HEADERS
and before any value of the arrays that decide P1 and P2. Not externally timestamped.
 P1a REFUTED (.448 for [.75, 1.25], floor .60). P1b REFUTED on the 8B (9.3, floor 3.0; 2.2 without the AWQ
     arm, which sits at 1 - alpha^2 = .04); holds on the 14B (1.94); fails its line on the 4B (2.64 for 2.0).
     P1c HOLDS (.989 for [.70, 1.30]). My odds were .55, .45, .55.
 P2a HOLDS (+.547 and +.531 for +.30). P2b FAILS its line, not refuted (.44 and .49 for [.5, 1.5], floor .33).
     My odds were .50 and .30.
 P3  not run: it needs a forward pass on a model, which the rules of this study forbid. Its lines are frozen in
     the same file; it is the test of the two-moment closure's ground (is the odd slope a loss of signal).
What the failures change: section 1 no longer claims that amplitude is the cosine of the stream angle, and
the closure of section 5 is stated in energy with the amplitude as a conjectured second moment.

A THIRD FAMILY, READ BLIND AFTER THE NUMBERS ABOVE. File PREDICTIONS-2.md, sha256 26a44042bda569223eba17eab1dd89dc
19f1ec053cc1c4ca9bc8f95a47a22f6f, dated Mon Dec 28 19:36:30 CET 2026, written after sections 2 to 5 and before
the four Llama-3.2-1B arms the duel left on disk were opened (the model itself is not opened; 16 blocks; arms
g3i0, g3s0, r4x1.5, r5x1.5; n_llama.txt, computed, pooled energies). The lines froze, as statements about any
family, four observations made on the 0.6B and SmolLM2. ALL FOUR FAIL:
 N1 (the gain is coder-free) REFUTED: gamma over the reference is 1.015 and 1.019 on two arms and 1.067 on
    independent GPTQ at 3 bits (floor 1.05), whose gap is large (R .36).
 N2 (near-marginal balance) REFUTED, four clauses of four: geometric mean of gamma .81 (line .90 to .99), cosine
    -.54 (line -.35 to -.10), rho 1.16 (line .20 to .70), last block .89 (line above 1.15). In blocks 2 to 10 the
    response has MORE energy than the gap and restores it strongly (rho 1.2 to 1.5, chi -.57 to -.72, gamma .66
    to .85); the leak is 19 % a block, the memory length 5 blocks, and the gap sits at its local fixed point
    from the third block on (R .031 to .044 flat on the 5-bit arm, for Q/(1 - gamma) about .05).
 N3 (sign of K0's error = sign of -A) REFUTED on the arm with the largest error: independent GPTQ, K0 -25.2 %,
    median A -.0025. On that arm the source ratio e is 1.16 to 2.2 in blocks 2 to 9 and under 1 after block 12:
    the interaction sits in the first half and a median over blocks 5 to 13 misses it. The two other arms off
    by 5 % or more have the right sign (+15.9 and +7.6 % for A -.015 and -.012).
 N4 (kappa between 2.5 and 4.5) REFUTED: joint KL over final R is 1.50, 1.75, 2.26, 2.57, rising with the gap.
What stands and what does not, after this. The FORM stands, it is made of identities: the energy step, the
criterion, the leaky integrator, its fixed point (seen directly on Llama), the frame. The NUMBERS do not carry:
"near marginal stability", "kappa about 3" and "the gain is coder-free at any gap" are facts about two models.
The consequence drawn from marginality (T4: a long lever that turns small interactions into tens of per cent)
then predicts that the interaction should weigh LESS on Llama, where the leak is four times larger: K0's mean
absolute error is 12.4 % there against 31.9 and 26.4 (point 175), but those two means contain the .5 b/w arms
and Llama has none, so this is consistent and not a test. Not known: how much of Llama's pooled numbers is its
massive positions (30 of them, up to 1,221 times the median, point 208; by that count about half of the pooled
stream energy, an estimate).

## 7. What does not hold

 - A closure in scalar energy as a tool: 23.4 % without the interaction, no better than the plain sum.
 - The one-angle reading of the readout (P1), on MMLU's letters.
 - The affine picture under 1 bit: coefficients move with depth, the cross term is as large as the source, the
   clean error is not the source.
 - The formula for p as a block-by-block predictor: level right, rank null.
 - "The norm explains the saturation": half of the odd part, none of the even part.
 - KL as a function of R alone: a factor 2 to 2.7 between incoherent and coherent gaps.
 - Near-marginal stability, kappa about 3, a coder-free gain at any gap, and the median A as the sign of K0's
   error: observed on two models, frozen as four lines for the third, all four refuted there (section 6).
 - Any claim that these observations are new without a search: the cancellation cosine and the gain curve are
   published; the coder-independence of the clean gain, the near-marginal balance, the leak ratio as the factor
   near 3 and kappa are not in the journal, and I have not searched the literature (the bibliographer's task).

## 8. What I could not check

 - Everything per token: the block arrays are pooled; t (per token) agrees with R at the end of depth on the
   arms printed, not in the first blocks of the containers.
 - Llama-3.2-1B per token, and anything on it beyond the four stored arms (no container, no 6-bit arm).
 - The closure with P and Lambda fed from groups alone (the tool version), and its blind score.
 - rho, chi, eta separately by group: the attention's and the MLP's responses are added without their cross
   term, so chi is the block's; the median of eta (.20) and of the absolute gain (1.25) are over blocks whose
   growth differs, and the criterion must be read block by block.
 - The reference gains are read on assembled low-damage arms of the same model, not on the original model
   with a synthetic gap; that they are coder-free is the observation, that a synthetic gap gives the same is
   not shown (point 182 says the level within 30 % for the source's slope, not for the gain).
 - Whether iota near -3 on both models under 1 bit is a law or two points.
 - Attention against MLP: every number here is by block.
 - The 1.7B's late inversion: reduced, not explained.

## 9. Files

PREDICTIONS.md, PREDICTIONS.sha256, PREDICTIONS.date; PREDICTIONS-2.md with its .sha256 and .date; scripts/n_llama.py
and n_llama.txt. scripts/p1_mmlu.py, p1c_ladder.py, p2_arc.py,
p2_arc_shuffle.py, c1_block_terms.py, c2_closure.py, c3_singles.py, c4_balance.py, c5_lost_response_gain.py,
c6_closure_kl.py, c7_iota.py, each with its output beside (same name, .txt) and c1_block_terms.npz. All CPU, seconds, read
only, nice 10; nothing written outside unify2/M2.
