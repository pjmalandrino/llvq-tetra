# The choice experiment on the 0.6B: rule R against five rivals at equal passes. Design frozen before any candidate is read

Lead D of unify3 (theory of the choice), on the coordinator's order of 2026-12-28 ("run your first experiment now").
0 dollar, Mac GPU under the shared lock `encoder-law/GPU-BUSY`, after `theory10/e1/GPU-FREE` exists. WikiText-2
train and validation only; the test split is never read. Source of the design: `unify3/D-choice/NOTE.md` sections
3.6 and 8; every departure from that section is listed at the end of this file.

## Question (the criterion of unify3/COMMON.md)
At equal passes, does the choice made by rule R (slopes at the assembled anchor, shrunk by a reliability read on
the lot, costs with cross terms, a held-out verification, the right to do nothing) have a lower regret in KL than
each simple rival, on Qwen3-0.6B-Base, a model that built none of it?

## Object
- Model: Qwen/Qwen3-0.6B-Base (revision da87bfb6), local, offline, float32 on MPS, loaded as `theory10/mask` does.
- ANCHOR: the original model with, in every MLP of its 28 blocks, the hidden units deleted that the 1.0 b/w
  "neurons" container on disk deletes (`theory7a/w/Q06/NN.mlp.neurons.safetensors`: a unit is kept iff its down
  column, its gate row and its up row are all non-zero). Kept units are the ORIGINAL's, attention is the original's:
  a pure deletion, so that a swap is exact and all candidates cost the same number of units.
- Bench convention as mask/: windows of 1,024 tokens (the first half of a 2,048 chunk), KL from the original to
  the candidate on positions 1, 5, 9, ... (256 a window), position 0 of the stream restored to the original's
  after every group.
- SITES: the MLPs of blocks 4, 8, 12, 16, 20, 24 (six sites).

## Lots (four, disjoint; window lists written to `lots.json` with a sha256 of their token ids before any pass)
Train chunks are taken in the order of mask/'s permutation (numpy default_rng(11) over the 2,048-token grid of the
train split). FIT = chunks 0 to 15 of that order (inside mask/'s 32 train windows); PROPOSE = chunks 32 to 63, its
two halves A = 32 to 47 and B = 48 to 63; VERIFY = chunks 64 to 95; EVALUATE = the first 32 chunks of the
validation split (mask/'s 32 validation windows), read once, after `DECISIONS.json` is hashed.
Caveat written now: windows are chunks of the token stream, not documents; two lots can share an article cut by
a chunk border. The container's own calibration windows (which fixed the masks) are not excluded from the train
lots: the masks define the anchor and are not a method.

## Candidates (seeded; nothing of them is read before this file is hashed)
At each site, the POOL: 512 unit swaps forming a random matching, drawn with numpy default_rng(20261228 + block)
as 512 distinct kept units (to remove) paired in order with 512 distinct removed units (to restore). A BUNDLE is
a set of swaps of one site's pool. The identity is always allowed. Single swaps are the bundles of size one.

## Unit of compute
One unit = one forward pass of the model on 32 windows. A backward pass counts 2. A suffix pass from a site
counts 1 (rounded up). Budget of every method: 16 units a site (the local model's 11 are counted in full at each
site although one computation serves the six).

## Step 0 (PROPOSE lot only; all of it written to `step0.npz` and hashed before any bundle is assembled)
One forward pass of the anchor with a mask multiplier a unit and a window at the six sites; one backward pass
of the KL: per-window slopes of every unit, hence of every swap (slope of a swap = gradient at the restored unit
minus gradient at the removed unit); four backward passes of sum log q(y), y drawn from the anchor's own law at
every scored position, fresh draws each time: 128 window-draws b_w, split in two halves of 64 by the parity of
the window index (Gram A: even windows, Gram B: odd windows). For a set S with direction D_S (minus one on the
removed units, plus one on the restored), F(S) = mean over draws of (D_S . b_w)^2 / 256, and C(S) = F(S)/2.
Read and stored: L_A; for every pool swap its slope on A, on B, on the whole lot, its cost from Gram A, from Gram
B, from all draws; t* = -l/(2C); the alignment -l/(2 sqrt(C L_A)); sqrt(C/L_A).
GATE (go or no-go for single swaps, part of the design): for the single swap of lowest shrunk score at a site
(rule R's score below), the noise law gives the windows needed for z = 2.5: n = 2 x 2.5^2 x L_A C / g^2 / 256, g
its forecast gain. If n > 32 at a site, the single-swap arm is NOT run at that site and only bundles are scored
there. The gate's numbers are reported either way.

## Rule R (frozen; the bundle form of NOTE.md 3.6)
1. r = Pearson correlation, over the 512 pool swaps of the site, of the slope on half A and the slope on half B.
   lambda = 2r/(1 + r). If r <= 0: keep the anchor at that site.
2. mhat = mean of the whole-lot slopes over the pool. Shrunk slope of a swap: lt_c = mhat + lambda (l_c - mhat).
3. Order: sigma_c = lt_c + C_c (cost from Gram A). Path = the swaps with sigma_c < 0, by increasing sigma_c.
4. Sizes: the prefixes of the path of size 1, 2, 4, ..., and the whole path. Honest forecast of a prefix S:
   Dhat(S) = sum of lt_c over S + C_B(S), C_B(S) the cost of the whole set from Gram B (cross terms included, draws
   not used for the order). n* = the size of lowest Dhat.
5. Shortlist: the prefixes of size n*, n*/2, 2 n* (if on the path) and n*/4 (each rounded to the size grid),
   kept iff Dhat < 0 and -Dhat >= .67 sqrt(lambda) se(S), se(S) the standard error over the 32 windows of the
   set's per-window slope. At most four. Empty: keep the anchor.
6. Verification on the VERIFY lot (never read before): one suffix pass a shortlisted set. Act on the set of
   lowest mean paired KL difference among those with (a) mean/se <= -t, t the one-sided Student quantile at level
   .10/k with 31 degrees of freedom, k the size of the shortlist (1.309, 1.696, 1.899, 2.040), over the 32 windows,
   and (b) mean top-1 change - t x its se >= -.01. None: keep the anchor.
Single-swap arm (where the gate allows it): the same with candidates the 512 swaps, score lt_c + C_c (Gram A),
honest forecast with C from Gram B, se from s^2 = (1 - lambda) Var over the pool of the slopes, shortlist the four
lowest that pass, same verification.
Also reported, not rivals: "R without verification" (the first set of the shortlist, acted on), to separate the
two stages.

## Rivals (each returns one set a site, or the identity; none sees VERIFY, none sees EVALUATE)
- G1, forced top slope: the real gradient at the assembled anchor, unshrunk, diagonal: every pool swap with
  l_c + C_c < 0 (whole-lot slope, cost from all draws), all taken together, no abstention unless the set is empty.
  3 units for the slopes, 8 for the costs. "G1 verified" (the same set, kept iff it passes step 6 with k = 1) is
  reported beside it to separate shrinkage and sizing from verification.
- FL, stream target: on PROPOSE, with the anchor's own activations, the change of the energy of the stream error
  after the block if the swap is made (exact quadratic in the block's output); every pool swap whose own change
  is negative, all together. 1 unit.
- LR, local reconstruction: the same with the block's own output error at the anchor's input. 1 unit.
- PS, plain sum: the single damage of a unit is its KL when it alone is deleted from the ORIGINAL model, read at
  second order as half its sampled Fisher at the original (one forward, four sampled backward passes of the
  original on PROPOSE, 9 units); a swap's score is (damage of the unit removed) - (damage of the unit restored);
  every pool swap with a negative score, all together; a common constant changes nothing. Exact single damages
  of 16 units at block 12 are measured on FIT and reported beside the second-order ones (cost reported apart).
- CM, clean map (the second reader's 3.2, the nearest relative of the duel's V1; no assembled anchor): a block,
  U = (Y'Y + .01 tr(Y'Y)/1024 I)^-1 Y'X fitted on FIT from the original's hidden activations X and outputs Y;
  estimated trajectory h+ = h + [a(H) + (a(h) - a(H)) W U] B with B the masked down matrix, H the original's
  stream, exact original attention on the estimated stream; slopes of the estimated KL at the sites by one
  backward pass, costs by four sampled backward passes on the estimated law, all on PROPOSE (about 13 units);
  every pool swap with slope + cost < 0, all together.
- DG, direct measures, guided: the sets "k best of an order", k = 8, 32, 128, 512, for the three orders slope
  (3 units), FL and LR (1 unit): 12 sets measured on PROPOSE (12 units); the one of lowest mean paired KL
  difference if that mean is negative, else the identity. No shrinkage, no second lot.
- DR, direct measures, random: 16 random sets of the pool (sizes 8, 32, 128, 512, four draws each, rng seed
  7 + block) measured on PROPOSE; the lowest if negative, else the identity.

## Order, enforced by the code (each file hashed in `clock.txt` before the next step)
a. Lots written. Code check on FIT only with a DRY pool (seed 999): finite-difference check of the slopes, a
   suffix pass against a full pass, two identical anchor passes for the numerical floor. Nothing of the real
   pools or of the three other lots is read.
b. FIT: the clean maps. PROPOSE: step 0, the rivals' scores, the 28 sets a site measured for DG and DR.
c. `DECISIONS-A.json`: every method's set at every site except rule R's last step, R's shortlists, every
   forecast. Hashed.
d. VERIFY: the shortlists and the G1 sets. `DECISIONS.json`: final. Hashed.
e. EVALUATE, once: the anchor twice; every decided set; the curves "k best of an order" at k = 8, 32, 128, 512
   for the orders R, slope, G1, FL, LR, PS, CM, and R's order at every power of two. Per position: KL, top-1
   agreement with the original, cross-entropy on the true next token.

## Metric
PRIMARY: regret in KL at equal passes. At a site, the realised change of a method is the mean over EVALUATE of
KL(set) - KL(anchor), 0 for the identity; the best is the lowest realised change over every set evaluated at that
site and the identity; regret = realised change - best. Reported: the mean over the six sites, and for R against
each rival the paired difference of realised changes (summed over sites, per window) with its 95 % interval over
the 32 windows. Beside, on the same positions: the change of top-1 agreement and of cross-entropy; harmful
changes acted on as a count over the number acted; the abstention rate; the units actually spent.
The first line of RESULTS.md answers, for each rival: at equal passes, is R's regret lower, yes or no, with the
paired interval. "Yes" needs the interval to exclude 0.

## Lines (with kill lines; odds in PREDICT-CHOICE.md)
- F0 (noise law). For every set evaluated, r = (per-position sd of its paired KL difference on EVALUATE) /
  (2 sqrt(L_A C)), L_A the anchor's KL on EVALUATE, C the set's cost from all the draws of step 0. Holds iff the
  median r is in [.35, 1.2] and at least 80 % of the sets are, and the median design effect of a window is in
  [.4, 2]. KILL: median r outside [.35, 1.2], or median design effect above 3.
- F1 (rule R is safe and not empty). Holds iff R acts on at least 2 sites of 6, no set it acts on is harmful
  (realised change > 0), and its mean realised change over the six sites is <= 0. KILL: a harmful set acted on at
  2 sites or more, or a positive mean. Beside: G1 is harmful on at least 2 sites of 6 (if not, the shrinkage and
  the verification had nothing to protect against here).
- F2 (cross terms size the bundle). On R's order, the realised change on EVALUATE as a function of the size
  (powers of two) has its minimum within a factor 2 of n*, while the diagonal forecast (sum of sigma_c) is still
  falling at the largest size, at 4 sites of 6 or more. KILL: at 4 sites or more the realised minimum is at a size
  4 times n* or more away.
- F3' (reliability; the sealed F3 on compensation strengths needs builds this run does not make). For the G1
  set, (realised change on EVALUATE) / (its change measured on PROPOSE, from DG's or a dedicated pass) is within
  .25 of lambda at 4 sites of 6 or more. KILL: off by more than .4 at 4 sites or more.
- PRIMARY line P. R's mean regret is lower than each of G1, FL, PS, CM, DG, DR. Each comparison is reported with
  its interval; the line holds for a rival iff the interval excludes 0 in R's favour, fails iff it excludes 0 in
  the rival's, and is "not separated" otherwise.

## Departures from NOTE.md section 8, decided before any number
The anchor uses the 1.0 b/w container's masks (on disk), not the .5 b/w ones (deleted after mask/). Six sites
instead of three. Pool of 512 swaps a site (a matching) instead of 256. Windows of 1,024 with 256 scored
positions as in mask/, not 512. The plain sum is read at second order (exact singles for 16 units only). The
"direct measure on 8 windows of 48 bundles" is replaced by DG and DR on the full lot. Rule R's order is the
diagonal one and the cross terms size the bundle from draws the order did not use (a greedy on a sampled Gram
of rank 64 would fit its noise). F3 is replaced by F3'.
