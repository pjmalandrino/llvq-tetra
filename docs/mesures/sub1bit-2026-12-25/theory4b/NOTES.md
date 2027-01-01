# The stream as the unit of account (fourth theory agent, structural route, 2026-12-25)
Labels: measured / computed / derived / fitted. CPU, untrained, one coder seed, exploratory unless a prediction file is named.
Q06, Q17 = Qwen3 0.6B, 1.7B. SM = SmolLM2-360M. A group = attention or MLP of one block; "site" = right after a group.
D = E x s: energy of a group's error over the energy of the stream just after it. S = sum of single losses, E0 = joint loss, no repair.

## 0. Verdict
Half of what was asked. There is a clean account of law 3 and it improves it. The recursion hoped for in laws 4 and 5 is REFUTED, and we can say by which term.
- Law 3: the constant is not 1. It is k_l, the nats a small random relative error costs at depth l, read on the original model alone; the last blocks are no longer an exception and the three
  models share the remaining factor (about 1.7).
- Law 4: no recursion on energies with gains read on the original can give 1.3 (proof in section 3), and measured it is wrong by a factor 3 to 4. What the joint loss is made of is clear: the
  prediction loses its context. A law of composition for that loss (cosines multiply) gives the sign with no constant, and a level too low (section 4).
- Law 5: the linearly readable share, read without assembling the model, gives the 0.6B (0.643 for 0.624) and MISSES SmolLM2 (0.685 for 0.849).

## 1. Law 3: where the constant comes from
P1 (theorem, exact). In a pre-norm network each position's read is stream / norm. If the stream of any set of positions at site l is multiplied by position-wise positive factors, every later group writes
exactly what it wrote. So the network after l sees only directions, and an error parallel to the stream is erased as later groups write. Proof: q, k, v and the MLP input are functions of h/|h| only. (RMS norm's epsilon ignored.) []
P2 (derived, second order in the error, error isotropic). An error of relative energy r in the final stream costs kappa r, with
        kappa = 1/2 E_tokens sum_i g_i^2 Var_p(V_i),   g the final norm's gains, V the unembedding, p the model's own next-token law.
Proof: KL = 1/2 delta' F delta, F = V'(diag p - pp')V; E[delta_i delta_j] = r g_i^2 1(i=j). [] Checked (computed from the readout / measured by injection): 3.10 / 3.14, 4.29 / 4.58, 2.65 / 2.64 on Q06, SM, Q17.
Definition. Gamma_l = relative error energy at the end over relative error energy injected at l; k_l = kappa Gamma_l. Then for a group
        KL_l = c x k_l x E_l x s_l,
c = how much more harmful than isotropic noise the group's own error is.
Measured on the original model (prof.py: 1 % of the stream's energy, 4 windows of 512, 2 to 8 min a model):
| | Q06 | SM | Q17 |
|---|---|---|---|
| k_l, mean over the first 75 % of depth (sd/mean) | 0.49 (17 %) | 0.78 (13 %) | 0.34 (16 %) |
| k at the last site = kappa | 3.14 | 4.58 | 2.64 |
| energy of the stream, last site over first, | 1e4 | 1e5 | 1e5 |
| c on the maps, float, body / last 4 blocks | 1.53 / 1.51 | 1.76 / 1.74 | 1.63 / 1.61 |
The body is flat although the stream's energy grows by four to five orders of magnitude: a relative error is carried almost unchanged (blocks answer a relative error of the input by a comparable relative error of the output),
then absorbed by a factor 3 to 10 in the last quarter. An error made late is not absorbed: that is why the last four blocks cost more, and it is the whole reason (c is the same there within 2 %).
"The constant is 1" is then 1.6 x 0.49 = 0.8 on Q06, 1.8 x 0.78 = 1.4 on SM, 1.6 x 0.34 = 0.55 on Q17; the medians of KL/D read on the maps are 0.87, 1.40, 0.60. The 0.99 was the average of three models.
Over the 176 float splices, last blocks INCLUDED: log-sd of KL/D 0.74, of KL/(k D) 0.45 (Q06 0.33 or less, SM 0.36); last blocks out 0.57 and 0.43. Error that lives where the group writes (another token's output in place of this one's) does no better:
median 1.18 but log-sd 0.54. c near 1.65 is MEASURED, not derived.
Whole model at 1.0 b/w, coded: S / sum k_l D_l = 2.13, 1.88, 2.28: one number (2.1) gives S within 11 % on the three models.

## 2. The exact ledger
At a site, h the original stream, e the inherited error, b the group, b^ its compressed form, f = b^(h) - b(h) (fresh error, needs no assembled model):
        e' = U + f,   U = e + b^(h+e) - b^(h).     R' = |U|^2 + |f|^2 + 2<U,f> (each over |h'|^2).
Measured along the joint path (inject.py, ledger2.py). All fresh errors injected as constants in the ORIGINAL network ("frozen"):
| KL | Q06 joint | frozen | SM joint | frozen |
|---|---|---|---|---|
| all | 2.03 | 5.23 | 2.06 | 6.84 |
| MLP | 0.83 | 1.97 | 1.35 | 3.91 |
| attention | 1.30 | 2.43 | 0.82 | 1.99 |
So assembling does not amplify the cuts: it damps them by 2.6 to 3.3. Facts behind it (both models):
- fresh errors of different groups are orthogonal in the stream: mean cosine -0.001 (MLP), +0.007 and +0.013 (attention);
- the original network's answer to an earlier error lines up with a later cut: cosine +0.11 to +0.14 on average;
- the compressed group does not give that answer: the cosine of what it does with the inherited error is slightly NEGATIVE (-0.05 to -0.10 with the error it then makes).
Reading: an upstream loss makes a later group write less; the cut makes it write less too, of the same thing. "A group cannot lose twice what it has already lost." The frozen sum counts it twice.

## 3. The recursion asked for, and why it fails
P3 (theorem). Let R' = g_l R + D_l with gains that do not depend on R nor on the compression. Then R_end = sum_l D_l prod_{j>l} g_j = the sum of the single errors, whatever the profile of g; with a loss linear in R, E0 = S exactly.
Proof: linear recursion. [] So "amplified early" is already inside each single loss. Neither early injection nor any gain profile gives 1.3. E0/S differs from 1 only through (i) cross terms, (ii) gains that depend on the amplitude or on the
cut, (iii) a loss not linear in R.
Measured, sum of D carried by the gains actually seen, no cross term, against the true final R: compressed groups' gains 0.60 for 0.40 (Q06), 0.47 for 0.38 (SM); original groups' gains on the same path 1.53 and 1.19. The recursion is wrong by 24 to 52 %
even with the compressed model's own gains, and by 3 to 4 times with the original's. The reduced recursion G R + Q is published for 3-bit models (2608.08188), where the omitted term is small; under one bit it is not.
The attention / MLP difference: the joint ERROR over the sum of single errors is 0.76 and 0.93 for MLP, 1.15 and 1.38 for attention. It is there in the exact ledger, not explained by the recursion.

E0/S splits into two factors (measured); the second is stable on three models, the first is not:
| | Q06 | SM | Q17 |
|---|---|---|---|
| final relative error, joint / sum of singles | 0.716 | 0.722 | 0.823 |
| KL per unit of final relative error, singles -> joint | 2.96 -> 5.44 (1.84) | 3.06 -> 5.32 (1.74) | 2.74 -> 4.97 (1.82) |
| product | 1.31 | 1.25 | 1.50 |
In the stream the errors are SUB-additive. The loss is super-additive because the joint error points where it hurts more.

## 4. What the joint error is: the prediction forgets its context
Per token, take the direction (unigram of the text minus the model's logits). Share of the quadratic loss along that single direction (chan2.py, measured):
| | singles | joint | loss along it, sum of singles -> joint | off it |
|---|---|---|---|---|
| Q06 | 0.25 | 0.67 | 0.33 -> 0.94 | 0.97 -> 0.45 |
| SM | 0.23 | 0.64 | 0.34 -> 0.77 | 1.17 -> 0.43 |
Off that direction the errors are strongly sub-additive, along it super-additive by 2.2 to 2.9. Using the model's own average logits in place of the unigram gives the same. CONTROL: with another random position's logits the share is 0.50 (Q06):
part of the effect is "the logits shrink", common to all three; the context-free direction still takes the most.
In the final state: u = mean + w, w the context part; lambda = 1 - <w^, w>/<w,w>, the context lost.
- lambda is second order in the error: at a quarter of the amplitude the summed lambda is 1/14 (Q06) and 1/20 (SM) of its value, for 1/16.
- P4 (theorem under its assumption). If each group turns the context part by an angle theta_k towards a direction independent of what came before and orthogonal on average to w, then 1 - lambda_joint = prod_k (1 - lambda_k), in expectation.
  Proof: w^_k = cos_k w^_(k-1) + sin_k n_k, E<n_k, w> = 0; iterate. []
- Checked, all groups: 0.554 predicted, 0.553 measured (Q06); 0.311 and 0.349 (SM). By kind: MLP 0.325 / 0.283 and 0.233 / 0.257; attention 0.339 / 0.436 and 0.101 / 0.170. The Q06 total is right partly by compensation. Attention cuts lose more
  together than independent turns would: they remove the same context, MLP cuts do not. That is the measured difference between kinds, located but not derived.
- Level. Phi(lambda) = loss when w is turned with isotropic noise, on the ORIGINAL model (phi.py, 1 min). Phi bends upwards (Q06: 3.3 lambda at first, 6.2 lambda at one half). Then E0 = Phi(1 - prod(1 - Phi^-1(KL_k))), KL_k from the map, no constant:
  E0/S = 1.24 (measured 1.31 in KL) on Q06; 1.08 (1.24) on SM. Across rates 1.28, 1.29, 1.24, 1.18 and 1.07, 1.07, 1.08, 1.06 at 0.5, 0.75, 1.0, 1.5.
  So sign and order with no constant, level 6 and 13 % too low. And the inside does not match: the lambda implied through Phi is 0.36, the measured one 0.55 (0.15 and 0.35 on SM): real errors cost 0.46 to 0.63 of what an isotropic turn of the same angle costs.
- Against it, from data that already existed (theory/compose.log, map): cuts in FLOAT on Q06 have E0 = 1.03 for S = 1.16, a ratio of 0.89. The 1.3 belongs to the coded groups. The rotation law says 1.2 there: wrong side of 1. So law 4's constant is not a constant of
  transformers: it depends on the kind of error.

## 5. Repair
P5 (theorem, known: CoreQ). The closed form removes the projection of the inherited error on the kept activations. Hence the removed energy is at most rho = share of the error that is a linear function of the stream it is added to (kept
activations are not linear in the stream, but add 0.02 to 0.05 to R2: theory2).
P6 (theorem, small noise). Noise independent of the stream, relative energy r, cannot be repaired to first order: the part of e predictable from h + e is O(r). So what is repaired is a deterministic function of the stream, not noise. Proof: E[e h^T] = 0, regress. []
rho of each group's fresh error, on the original stream, held out (readable.py, 2 min a model, needs the compressed groups but not the assembled model):
| | attention of block 0 | other attentions | MLP |
|---|---|---|---|
| Q06 | 0.853 | 0.26 | 0.21 |
| SM | 0.47 (its loss is 0.001) | 0.35 | 0.25 (block 0: 0.57) |
Why the first attention is special: its output is the stream (share 0.99), so the error is minus a linear cut of the stream itself; elsewhere the stream holds what other groups wrote and the cut part is not visible in it.
Remaining share = 1 - sum rho_k KL_k / S, no constant:
| | predicted | measured SEQ*/E0 |
|---|---|---|
| Q06 | 0.643 | 0.624 |
| Q06, block 0's attention left original | 0.777 | 0.803 |
| that group alone, taken back | 0.853 | 0.81 |
| SM | 0.685 | 0.849 MISS |
| Q06, MLP groups only | 0.793 | 0.91 MISS |
| SM, MLP groups only | 0.699 | 0.86 MISS |
So rho explains the special group and the right level on Q06; for MLP cuts it promises 21 to 30 % where 9 to 14 % come back: what is readable in L2 is not what costs loss (theory2 saw 14 % of energy for 2 % of KL). It does NOT explain the gap between families.
What repair acts on (Q06): loss along the forgetting direction 0.94 -> 0.50, off it 0.45 -> 0.52; SM 0.77 -> 0.68 and 0.43 -> 0.65. It gives back context, never the rest.
Refuted on the way: repair as a scalar shrink of the final context part (wiener.py): ratio 1.00 at Q06's lambda and 0.74 at SM's, the wrong order.
One variable for everything? No: after repair lambda falls from 0.55 to 0.31 (Q06) and 0.35 to 0.19 (SM), the same factor 0.56, but KL / Phi(lambda) goes from 0.56 to 0.97 and from 0.41 to 0.74 (rep4.py). Repair gives back context faster than it gives back loss;
the loss after repair is not the same function of lambda. This refutes the hope of one state variable for laws 4 and 5.
Zero-step loss: 1.28 S x 0.643 x 0.887 on Q06 fits 0.5, 1.0, 1.5 b/w within 1 % with rho kept from 1.0; 0.887 is a FIT (more windows than SEQ*), and the same formula fails on SM. PREDICT.md therefore uses 0.93 (S - A0), a fit.

## 6. Quantizability from the original
Three numbers. (1) W = sum of D: how much the cut disturbs the stream. (2) k = nats per unit of relative error (kappa x absorption), original model only. (3) the readable share of the damage, dominated by whether a group that IS the stream is badly cut.
| 1.0 b/w | W | k body | kappa | c sum(k D) with c = 2.1 (fit) | S | loss-weighted readable share |
|---|---|---|---|---|---|---|
| Q06 | 1.20 | 0.49 | 3.1 | 1.49 | 1.517 | 0.36 |
| SM | 0.80 | 0.78 | 4.6 | 1.70 | 1.523 | 0.32 (0.15 observed) |
| Q17 | 1.24 | 0.34 | 2.6 | 1.09 | 1.175 | 0.30 |
Why SM takes it worse at the same S: its stream is disturbed a third LESS, but each unit of disturbance costs 1.6 times more (sharper readout, 1.46 times; weaker absorption, 1.1 times); so its loss is spread over groups that cannot be repaired, while a fifth of the 0.6B's sits
in the one group that can.
(1) needs the cut (second moments, plus the coder's noise); k needs only the original.

## 7. Qwen3-1.7B, blind
Coded splices built here (calibration 8 windows in place of the map's 32, so singles sum to 1.33 on six windows, map 1.175). Predictions hashed before.
| | predicted | line | measured | |
|---|---|---|---|---|
| E0/S, same windows | 1.29 (rotation through the map: 1.19) | 1.15 to 1.45 | 1.50 (1.99 / 1.33) | REFUTED, both |
| final relative error, joint / sum | 0.72 | 0.62 to 0.82 | 0.823 | outside, by a hair |
| KL per unit of that error, joint / singles | 1.79 | 1.5 to 2.1 | 1.82 | holds |
| attention groups alone, MLP groups alone | 1.9, 1.0 | over 1.5, under 1.25 | 2.25, 1.09 | holds |
| fresh errors orthogonal; original's answer aligned with later cuts | | under 0.03; 0.05 to 0.20 | 0.011; 0.10 to 0.15 | holds |
| frozen over joint | at least 2 | | 2.8 | holds |
| context lost, joint, from prod(1 - lambda_k) | 0.535 | 20 % | 0.567 | holds (6 %) |
| lambda second order (16 lambda(1/4) / lambda(1)) | 1 | 0.5 to 1.6 | 0.92 | holds |
E0/S is therefore 1.31, 1.25, 1.50 on three models (0.89 in float on Q06): NOT a constant. Law 4 as "about 1.3" must go.
Loss along the context-free direction: 0.25 of the singles', 0.68 of the joint's, as on the two other models.
Readable shares: first attention 0.834, other attentions 0.27, MLP 0.22.

### Post hoc: E0/S from the lambda of the singles
E0/S = Phi(1 - prod(1 - lambda_k)) / sum_k Phi(lambda_k), lambda_k read on each single splice, Phi on the original, no constant (law4.py, 508 positions, KL on 254):
1.30, 1.05, 1.40 for 1.26, 1.12, 1.54 measured there (Q06, SM, Q17): within 9 %, right order. Reason: KL / Phi(lambda) is the same for the singles and for the joint: 0.53 / 0.51, 0.44 / 0.41, 0.51 / 0.51. By kind it fails with the product (attention 1.15, 0.98,
1.11 for 2.01, 1.97, 2.38) and recovers most of it with the joint's own lambda (1.69, 1.75, 2.01): so what is missing for attention is the composition of lambda, not the loss function. Seen after the fact; three models; a fourth must confirm.
It does not save work: it needs the single splices.

### Zero-step runs opened after hashing (PREDICT.md B)
Q06 0.75: 1.43 for 1.497 (-4.5 %). SM 0.75: 1.79 for 1.873 (-4.2 %). SM 1.5: 0.82 for 0.867 (-5.4 %). All inside 10 %, all low; the rule is a fit (0.93 (S - A0)), the same as theory2's and theory4a's.
The 1.7B's zero-step run was in progress at 23:01 and is not read: 0.95 by this rule, 1.09 to 1.23 by the readable share (PREDICT-3.md).

## 8. Point 121 (Llama: per-block steps hurt, the global stage erases it), read after PREDICT.md was hashed
What the accounting offers, as a hypothesis: the block loss is an L2 energy and does not see direction, while two thirds of the joint loss lie along one direction per token. Once the closed form has taken the linear part, the steps move an energy that is mostly
harmless; the sign of their effect on KL is then not fixed by theory (-4, -5, +14 %). The global stage is trained on KL itself, sees that direction, and its end point depends on the codes, not on the scales it starts from. Test: the split along / off the
forgetting direction of the two Llama models before the global stage; the 14 % must be along it. If it is off it, this reading is dead. S = 2 on Llama (one block fewer protected than on Q06) is not explained by anything here.
Law 6 should read: final = 0.73 Z0 (0.729, 0.693, 0.760), the block-stage steps left out.

## 9. Where it breaks, what refutes it
- Kappa and k_l are small-error quantities: valid to about 5 % of relative energy at the end (at 1 the loss saturates; off domain the cliff of theory3 is not described at all: the same token always receives the same wrong vector, which is neither isotropic nor independent).
- k_l is an average over tokens; massive activations break the "natural" noise at SM's blocks 0, 11, 12 (errors amplified 15 to 90 times), not the isotropic one.
- P4 needs independent turns: false for attention. Link with theory4a, which asks how a random error becomes a systematic one: lambda is that systematic part, second order in each error, and it composes by products to 0, 11 and 6 % on the three models. Attention patterns: not separated from values.
- Refutes section 1: a fourth model whose c is outside 1.2 to 2.2 in the body, or whose last blocks need another c. Llama is the test: 1 min of forward passes once its weights are there.
- Refutes section 4: a joint error whose share along the context-free direction is not at least twice the singles'.
## 10. Prior art
Recursion of relative errors with gains read on the quantized path, 2608.08188 (method section read); amplification and absorption 2606.15161; residual stream resists small random perturbations 2606.24964 (abstract); exact recursion 2607.14630; norm growth of the stream: known. Not found in three
searches, abstracts only: k_l from the original as the missing factor of single-group losses, flat in depth; the split of the joint loss along the unigram direction; cosines multiplying across compressed groups. Not an exhaustive search.
## 11. Files
prof.py (k_l), unit.py and score.py (law 3), kappa.py (P2), inject.py, ledger2.py (section 2, 3), final.py, chan2.py, chan3.py, ret.py, phi.py, law4.py, rep4.py (section 4), readable.py, repair.py, wiener.py (section 5), build17.py, PREDICT*.md, PREDICT.sha256.
