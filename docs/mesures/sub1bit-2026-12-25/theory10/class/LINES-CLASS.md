# The class test: six classes of damage at equal clean error, the joint predicted from the weights. Lines frozen before any measurement

Experiment agent, 2026-12-28, Mac GPU under the shared lock, 0 dollar. Written and hashed before the pass of the
original model that collects the statistics, so before any number of this run exists. Test split never read.

## Why
Journal points 254 and 255: within one class of damage the joint KL is a constant times the plain sum of the
single-block KLs (1.135 on ten containers under 1 bit, .623 on the 4B at 2 to 4 bits), so no law of the level
changes a choice there. Point 258: for a change of the writer matrix alone the coded MLP is (W + L) a(x) with a
the ORIGINAL activations, so law V1's clean map is computable from the weights and one Gram of the original.
This run asks whether, ACROSS classes of damage at the same clean error, the joint over the plain sum stops
being a constant, and whether the law from the weights then orders and levels what the plain sum cannot.

## Design
- Model Qwen3-0.6B-Base, local. Perturbed: down_proj of the MLP of blocks 1 to 26. Everything else original:
  attention, gate, up, embeddings, head, all of block 0 and all of block 27.
  DEVIATION from the order I received ("every MLP from block 1 on", 27 MLPs): the recipe (section 1.3) finds
  that at block 27 the sign code's clean error is .83 and that the rank cuts and the deletion reach it only by
  removing the whole MLP. Block 27 is left original in all six arms: 26 coded MLPs, 26 single-block passes.
- Recipe: `unify3/A-weights/RECIPE.md`, sha256 fc8f6f43 (file time 22:36), read in full before this file was
  written. Followed, with the three differences listed under "Candidates".
- Windows: those of `theory10/mask/` as its code reads them (blib.Bench, core.B32, law.py): the first 32
  windows of the 2,048 grid of WikiText-2 validation and 32 train windows (permutation seed 11, first 32), the
  first 1,024 tokens of each, scored positions 1::4 (256 a window), first position restored at every group.
  DEVIATION from the order's text ("32 validation windows of 512"): mask's code uses 1,024 tokens; "the same
  windows as mask" is what I keep.
- Target, MLP by MLP: tgt_l = tr(L C L') / tr(W C W') of the sign code at MLP l, C = sum over the tokens of the
  32 train windows of a a' / |h|^2 (not centred, position 0 out, a the original's hidden activations, h the
  clean input of the MLP). The five other candidates are tuned to tgt_l at every MLP.

## Candidates (build.py, from the checkpoint read tensor by tensor and from C; no model loaded, no forward pass)
- N: independent Gaussian entries (seed 7000 + block), one scale, exact on the draw.
- P: the n smallest |w| of the matrix set to zero, no refit; n by bisection on the exact clean error.
  Difference with the recipe: ties of magnitude (the checkpoint is bf16) are broken by index, so the target
  is hit to one entry instead of one threshold step.
- R: plain SVD of W, smallest singular directions removed, L = -U_t U_t' W; the rank nearest the target.
- S: sign code, What[c, :] = mean_j |W[c, j]| sign(W[c, :]) (one least-squares scale an output channel).
- RA: eigenvectors of W C W', smallest removed, L = -E_t E_t' W; the rank nearest the target.
- M: hidden neurons deleted in increasing order of |W[:, i]|^2 C_ii (the clean answer energy of the neuron
  alone); the count whose exact clean error (cross terms in) is nearest the target.
A candidate that misses the target by more than 2 % of it at some MLP is reported apart with its own error;
none is dropped. The reached error is reported for all six, on train (by construction) and on validation
(measured after the seal).
Difference 2 with the recipe: law V1's map is `law.fitQ` reproduced EXACTLY from the moments (centred ridge of
the clean error on the clean answer over the first 24 train windows, the ridge among 1e-5 .. 1 chosen on the
last 8, the leftover's covariance read on those 8), not a ridge fixed at .01. Checked against the literal
token-level fitQ on a random test matrix at two MLPs before any candidate exists.
Difference 3: the tangent of the "iso" reference is computed by the closed-form derivative, checked against a
central difference, not by torch.func.jvp.

## What is computed BEFORE the seal, from the original model alone
One pass of the original on the 32 train windows (stats.py): C split 24 + 8 windows, the mean activation, and
Sigma_iso (Gram of the first-order change of a along one tangent a token, uniform in the complement of h).
Then, with NO coded group run on any stream (the clean error field of a candidate is L a(x), a matrix product
on the original's own clean activations):
- (c) per MLP, from the weights: kappa, D, Y in the clean metric C and in the metric iso; kappa_Q = tr(Q S)/tr S.
- (b) K0: d+ = d + G + L a(H), G the ORIGINAL group's answer to the inherited gap. One run a candidate.
- (a) LW: law V1 unchanged (laws.step "v1"), d+ = d + G + f - Q G + rho eps + sqrt(|G|^2 - rho^2 |g|^2) z L_S',
  Q, b, L_S from the weights and C; 2 noise draws with mask's seeds. Along draw 0, kappa_Q on the law's own G.
Readouts of each on the 32 validation windows, same positions: KL to the original, top-1 agreement, excess
cross-entropy on the true next token.
The plain sum is NOT computed before the seal: a single-block pass is the original network carrying L a(x) of
one MLP, which for a writer change IS the coded single-block model; the order puts it after the seal and I
keep that. So what is hashed is LW's joint in nat and ln(LW / K0), the law's prediction of the factor
joint / K0; the law's k = ln(LW / plain sum) can only be formed after the seal, with a measured denominator.

## What is measured AFTER the seal (measure.py refuses to start without both hash files verified)
- the six assembled models: joint KL, top-1 agreement, cross-entropy; the algebra (W + L) a(x) is checked at
  two groups against the module itself with its weight replaced;
- along each assembly, the displaced probe of every coded MLP that receives a gap (blocks 2 to 26; block 1's
  MLP receives none): kappa = -<I, G>/|G|^2, D, at the candidate's own real gap, weights 1/|h|^2;
- the 26 single-block KLs of each candidate, per window: the plain sum PS;
- SUP, declared here at the coordinator's request: S = sum over the 26 single runs of (f_l - f), f the clean
  final state after the last norm at the scored positions; SUP = KL(p || softmax(unembed(f + S))), per window;
- the two factors K0 / PS and joint / K0 for each candidate, with window errors.

## Rivals, named in advance
THE rival is the plain sum (condition (b) of the choice mathematician, `unify3/D-choice/NOTE.md` 5.2, read):
PS; C-best = c x PS with the one c that minimises the mean absolute relative error over the six (in sample,
refitted in every bootstrap draw: the rival's most favourable form); C-ext = 1.135 x PS and .623 x PS. K0 and
SUP are reported; K0 is not the rival (its error between classes is large and proves nothing).

## Kill lines (the order's six; sub-lines b, c, d are my sharpenings and do not replace them)
Notation: J joint KL, k = ln(J / PS), u = ln PS. Window noise: paired bootstrap over the 32 windows, 10,000
draws, seed 0, every quantity of one draw read on the same resampled windows (joint and sum together); LW by
window is the mean of its 2 draws. "Interval" = 2.5 to 97.5 % unless said.
- L1. |LW / J - 1| <= .15 on at least 4 of 6 candidates.
- L2. Spearman of LW against J over the six >= .8.
- L3. |top-1 agreement of LW - measured| <= 3 points on at least 4 of 6.
- L4. From-weights kappa within .03 of the probed one, as the median over the 25 MLPs of blocks 2 to 26 of the
  absolute difference, on at least 5 of 6. The from-weights kappa is pinned as the recipe prescribes (3.5):
  kappa_iso for N, P, R, S; kappa_Q on the law's own gap for RA and M. Reported beside, not scored: kappa_iso
  for all six, kappa_Q for all six, kappa in the clean metric.
- L5. THE POINT. J / PS differs across the six by more than its window noise: at least one of the 15 pairs has
  a paired interval of k_a - k_b, at the level 1 - .05/15, that excludes zero.
  - L5b (design rule of D-choice): at least one pair has |k_a - k_b| >= .12 with |u_a - u_b| < |k_a - k_b|.
  - L5c (a choice): at least one pair is ordered wrongly by PS while the paired interval of J_a - J_b excludes
    zero. Only such a pair can show that a law changes a choice.
  If L5 fails: a constant times the plain sum is enough again, the law changes no choice, and RESULTS.md says
  so in its first line. If L5 holds and L5c fails: the factor varies and no choice changes; said the same way.
- L6. Mean absolute relative KL error over the six: LW's is lower than C-best's, and the paired interval of
  the difference excludes zero.
  - L6d: every pair that PS orders wrongly and LW rightly, and every pair that LW orders wrongly and PS
    rightly, is listed with the paired interval of J_a - J_b (condition (d)).
Also reported with window noise (condition (a)): the spread of u and of k over the six (standard deviation and
range) and the standard error of each k.
Scored after the measurements, files not opened before my seal: the theorist's own numbers in the recipe's
section 4 (kappa by class with its kill intervals, the order, J1 to J3), and the general-theorem
mathematician's two sealed files (`unify3/G-general/PREDICTIONS.md` 8ea84bb0, `PREDICTIONS-2.md` 95bd51f8).

## Phase 2, declared now, run only if the time and the machine allow
If the six plain sums are not equal within s_k / 2 (s_k the standard deviation of k over the six), the test is
partly silent: the sum decides where it differs. Phase 2 then rebuilds five candidates (S has no free level and
stays) with their target multiplied by ONE factor a candidate, set from the measured singles so that the six
plain sums are equal; its singles are read first (they are part of its design), then LW is computed and hashed
(PREDICT-CLASS-2), then the six joints are measured. Phase 2 is not blind to phase 1's joints; said so.

## What I had read before
The order; journal points 250, 254, 255, 258 (with the smoke numbers of 258: lost response at equal clean
error .36 on block 1, noise .00, sign .35, pruning .42, SVD cut .40, activation-aware rank cut .86); the first
twenty lines of `unify2/SYNTHESIS.md`; `theory10/mask/` (lines, code, RESULTS.md: V1 within 6 % on ten
containers, C1 4.6 %); `unify3/COMMON.md`; `unify3/A-weights/PREDICTIONS.md`, `RECIPE.md` (kappa .000, .35, .41,
.43, .52, .71; one-step energies; targets .36 to .53) and its scripts pass1.py, pass2.py; `unify3/D-choice/NOTE.md`
section 5.2; the coordinator's two messages (containers: K0 / sum 3.2 to 3.8, joint / K0 .33 to .37; the 4B:
.91 to .94 and .65 to .69). No joint KL, single-block KL or K0 of any of these six candidates exists anywhere:
they are built here for the first time. A synthetic CPU check of build.py (random activations, block 5's
down_proj) was run before this file; it reads no model and no text.
