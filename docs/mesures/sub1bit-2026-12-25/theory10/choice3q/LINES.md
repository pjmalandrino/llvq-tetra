# The clean map against the gradient when every group is coded at 3 bits. Frozen before any candidate is read

Replication of theory10/choice2 (journal 317) in the additive regime, on main's order of 2026-12-29. 0 dollar, Mac GPU
under `encoder-law/GPU-BUSY`, released between stages. The WikiText-2 test split is never read.

## Question
choice2: at a .5 b/w anchor the clean map CM, which reads each coded group on the ORIGINAL stream only and never
assembles the compressed model, chose the k groups to restore as well as or better than the gradient G at the assembled
model. Does it still, when every group is at 3 bits?

## Object
- Qwen/Qwen3-0.6B-Base (revision da87bfb6), float32, MPS. 55 coded groups: attention of blocks 1 to 27, MLP of blocks 0
  to 27; block 0's attention original (bench). Windows of 1,024, positions 1, 5, ... scored (256 a window), position 0
  of the stream restored after every group.
- ANCHOR A: independent GPTQ at 3 bits, stored weights `shuffle/w/q_g3i0`, read in place. ANCHOR B: plain rounding at 3
  bits on the same grid (groups of 128, min-max, zero point), `gq.py` rtng(W, 3, 1), arm r3x1.0.
- NOT blind as models: joint KL on the bench's 32 validation windows known, A .75005 (mean), B 1.61739.
- MOVES: the restoration of a group to the original's weights. A set is k groups restored together; k = 1, 3, 6, 12, 27.

## Lots (`lots.json`, sha256 inside; disjoint from each other and from choice2's)
Train chunks in the order of default_rng(11) over the 2,048 grid: FIT = 160 to 175, PROPOSE = 176 to 207, VERIFY = 208
to 239. GPTQ's calibration is 32 to 95: disjoint. EVALUATE = validation chunks 96 to 127, read once an anchor, after
that anchor's `DECISIONS.json` is hashed. Order of stages: A then B up to the decisions, then A evaluated, then B.
The same lots, and the same random sets, serve the two anchors.

## Prices, unchanged from choice2 (definitions in LINES-CHOICE2.md; code a copy, changes made by `mk.py`)
On PROPOSE. One unit = one forward pass of one model on 32 windows, a backward pass counts 2; budget 40 units a method.
- G: minus dKL/dt at t = 0 of a gate a group at the assembled anchor, slope alone. 6 units.
- CM: ridge map a group fitted on FIT on the original stream (ridge .01), the coded group's answer to an estimated
  stream h = coded(H) + [orig(h) - orig(H)](I + A); same gates, on the estimated model. About 9 units.
- PS: exact KL of each group coded alone in the original. 28 units.
- O2: half the sampled Fisher of the move at the original, four draws. 18 units.
- RANDOM: 8 random sets a size (seed 2229 + k + 1000 rep).
- Beside, in no line: Gc, R (greedy, diagonal or G's set, chosen on VERIFY), GREEDY, DIAG, TC, O2x, FL, as in choice2.
  DG (guided direct measures) is dropped: over budget and equal to G there.

## Statistic, on EVALUATE (32 windows)
PRIMARY: regret in KL, KL_w(set) - KL_w(best set of the list at that size), window MEDIAN; beside it the mean and the
paired 95 % interval (t, 32 windows). Best set = lowest mean KL among every set evaluated at that size, the 8 random and
at size 1 all 55 singles included; it is not the optimum above size 1. The paired window difference CM - G is reported
with its median, mean and interval. Top-1 agreement with the original and cross-entropy on the same positions.
Harmful = mean KL above the anchor's; counted.

## Lines, judged for each anchor apart
- (a) CM is WORSE than G at a size if the paired interval of the mean of CM - G is wholly above 0. HOLDS if that
  happens at one size of five at most; KILLED at three or more; two: fails, not killed. Two identical sets count as not
  worse, and such sizes are named. If the window median of CM - G has the other sign than the mean, it is said.
- (b) PS MATCHES CM at a size if the paired interval of CM - PS is not wholly below 0. Forecast: A at 12 and 27 only; B at
  27 only. HOLDS if the pattern over the five sizes is exactly that.
- (c) No harmful CM set at any size.
- (d) Spearman of CM's price with the 55 single benefits measured on EVALUATE at least .7.
- Code check before the measures: the anchor's KL on the bench's 32 validation windows equals the stored joint window by
  window within .002 nat (`unify3/F-threebits/gpu/windows/f3_q_g3i0.npz`, `f3_q_r3x1.0.npz`); slope by gradient within
  5 % of the finite difference; gates at 1 equal the restoration by weights within .002. If it fails, stop.

If time is short, B is cut, and it is said.
