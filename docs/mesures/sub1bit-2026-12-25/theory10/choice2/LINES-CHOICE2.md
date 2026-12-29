# The decision pilot at a REAL coded anchor, with a sweep of the number of groups restored. Frozen before any candidate is read

Lead D (theory of the choice), on the coordinator's order of 2026-12-29 morning (SYNTHESIS-2.md part G rank 1, tension E14;
journal 277, 295, 307). 0 dollar, Mac GPU under `encoder-law/GPU-BUSY`, released between stages. WikiText-2 train and
validation only; the test split is never read. Hard stop 09:00.

## Question
At an existing sub-1-bit model, which price chooses the k groups to restore, for k = 1, 3, 6, 12, 27 of 55: a price read
AT THE EXISTING MODEL (the gradient there, rule R), a price read AT THE ORIGINAL (single KLs, their second-order form,
a type-constant sum), a propagation-type estimate with NO assembled anchor (the clean map), the stream target, or
guided direct measures? And at which size, if any, do the prices at the original overtake the gradient?

## Object
- Qwen/Qwen3-0.6B-Base (revision da87bfb6), float32, MPS, loaded as theory10/mask does. ANCHOR: the .5 b/w container
  in every group but block 0's attention (the bench's convention): weights `theory10/e1/keep/q_n0.5.tar.gz`, read only,
  untarred into this directory and removed at the end. 55 coded groups: 27 attention groups (blocks 1 to 27, low-rank
  products) and 28 MLP groups (neuron containers with coded kept units). NOT blind as a model: its joint KL on the
  bench's 32 validation windows is known (2.402 nat) and journal 277 read its 55 restorations on 8 windows of 512.
- Bench convention as mask/: windows of 1,024, positions 1, 5, ... scored (256 a window), position 0 of the stream
  restored after every group.
- MOVES: 55 one-group restorations (group m takes the original's weights). A SET is k groups restored together.
  Sizes k = 1, 3, 6, 12, 27. The moves "group to GPTQ 3 bits" of the order are NOT run (no such single-group weights on
  disk, and no time to build them before 09:00): a departure, written now.

## Lots (four, disjoint, chunk lists and hashes in `lots.json` before any pass)
Train chunks in the order of mask/'s permutation (default_rng(11) over the 2,048 grid). FIT = chunks 0 to 15;
PROPOSE = chunks 96 to 127 (halves 96 to 111 and 112 to 127); VERIFY = chunks 128 to 159; EVALUATE = validation chunks
32 to 63 (never read by this lead; the bench's own are 0 to 31), read once after `DECISIONS.json` is hashed. None of
PROPOSE, VERIFY, EVALUATE was used in the first pilot. Windows are chunks of the stream, not documents. Code check:
the anchor on validation chunks 0 to 3 (the bench's, already public) against mask/'s stored per-window joint.

## Prices (each gives a score a group; its set of size k is the k groups of highest score, unless said)
All on PROPOSE unless said. One unit = one forward pass of one model on 32 windows; a backward pass counts 2 of its
forward; budget 40 units a method for the five sizes together.
- G, gradient at the anchor, slope alone. Each coded group gets a gate t: output = coded + t (original - coded), both
  read at the anchor's stream; score = minus dKL/dt at t = 0 (t = 1 is exactly the restoration). One forward of the two
  models, one backward: 6 units.
- R, rule R (bundle form). Slopes as G, by window; lambda = 2r/(1 + r) from the split-half correlation of the 55
  slopes (r <= 0: R falls back on G); shrunk slopes about the mean; four sampled-class backward passes give the Gram
  of the 55 moves (draws of even windows: Gram A; odd windows: Gram B). At each k three candidate sets: GREEDY (add
  one group at a time, lowest shrunk slope + F_mm/2 + sum over the set of F_mj, Gram A), DIAG (the k lowest shrunk
  slope + F_mm/2), SLOPE (G's set). The distinct ones are measured on VERIFY; R takes the lowest mean KL (tie: GREEDY).
  No abstention: the size is imposed. Honest forecast (Gram B) reported. 22 units + at most 15.
- CM, clean map, NO assembled anchor: a group, A = (G'G + .01 tr(G'G)/1024 I)^-1 G'E fitted on FIT, G the original
  group's output and E the coded group's error, both on the ORIGINAL stream (tokens 1 on, no intercept); estimated
  trajectory: a coded group answers the estimated stream h by coded(H) + [orig(h) - orig(H)] (I + A), H the original
  stream; gates as G on the estimated model; score = minus the slope of the estimated KL. About 9 units.
- PS, plain sum: the single KL of a group coded alone in the original (55 suffix passes, 28 units); score = single KL.
- TC, type-constant sum: score = c_type x single KL, c the median over six groups of the type (blocks 3, 7, 11, 15, 19,
  23) of (benefit of restoring the group at the anchor) / (its single KL), both measured on FIT. 34 units.
- O2, second-order price at the original: half the sampled Fisher of the move at the original (gate from the original
  toward the coded group, four sampled backward passes of the original's law): 18 units. O2x, reported beside: the
  same Gram with its cross terms, the set of size k chosen by greedy removal so that the groups left coded have the
  lowest predicted KL.
- FL, stream target: score = decrease of the energy of the stream error just after the group if it is restored,
  2<r, d> - |d|^2 over tokens 1 on, divided by the original stream's energy at that depth (r the error after the
  group, d the coded minus the original output at the anchor's stream). 2 units.
- DG, guided direct measures: at each k the sets of G, O2 and FL are measured on PROPOSE and the lowest mean KL is
  taken. 6 + 18 + 2 + 15 = 41 units (one over; said).
- Beside: Gc (slope + own cost F_mm/2, unshrunk), and RANDOM: 8 random sets a size (rng seed 1229 + k).

## Order (each file hashed in clock.txt before the next step)
a. lots.json; code check. b. FIT: clean maps, type constants. c. PROPOSE: slopes, Grams, singles, second-order
prices, stream prices, the clean map's slopes: `prices.npz`. Sets of every method except R's last step, DG's
measures: `DECISIONS-A.json`. d. VERIFY: R's candidates: `DECISIONS.json`. e. EVALUATE, once: the anchor; ALL 55
single restorations; every method's set at every size; the 8 random sets a size.

## Statistic
PRIMARY: regret in KL at equal passes on EVALUATE. At a size, the best set is the one of lowest mean KL among every
set evaluated at that size (random ones included); a method's regret by window is KL_w(its set) - KL_w(best set);
reported: the window MEDIAN, with the mean beside it and the paired 95 % interval of the mean (32 windows). Gain of a
set = KL(anchor) - KL(set). Beside, same positions: top-1 agreement with the original and cross-entropy on the true
next token; harmful = a set whose mean KL is above the anchor's, as a count over the sets acted on; abstention rate
(none possible here: sizes are imposed; said). At k = 1, the Spearman rank of every price with the 55 measured
benefits.
RANDOM LEVEL at a size: the mean and the standard deviation of the mean KL of the 8 random sets.

## Lines
- (a) At k = 1 and k = 3 the gradient at the anchor (G) has the lowest mean regret among G, PS, TC, O2, CM, FL, and
  PS is at the random level (its mean KL within one standard deviation of the random mean, or worse). Fails if
  either half fails at either size.
- (b) There is a size at which a price read at the original (PS or O2) has a lower mean KL than G with a paired
  interval excluding 0, and the smallest such size lies in {6, 12}. KILL: G's mean KL is lower than both PS's and
  O2's at k = 27 (interval excluding 0), or no size separates them in the original's favour.
- (c) CM keeps at least half of G's gain at every size (mean gain), and none of its sets is harmful. KILL: under
  half at two sizes or more, or a harmful set.
- (d) At k = 1, TC's regret is under half of PS's regret (it closes most of the gap). Beside: the fitted constants
  against journal 277's 3.07 (attention) and .53 (MLP).
- (e) R against G: reported with its interval at every size; no line (the first pilot did not separate them).
