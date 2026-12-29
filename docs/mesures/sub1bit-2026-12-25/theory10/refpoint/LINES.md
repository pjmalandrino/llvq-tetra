# Where does the plain sum overtake the gradient? Two new anchors. Frozen before any restoration of them is read

On main's order of 2026-12-29. 0 dollar, Mac GPU under `encoder-law/GPU-BUSY`, released between stages. WikiText-2
train and validation; the test split is never read.

## Hypothesis (the reference point)
G prices a restoration at the COMPRESSED model, PS at the ORIGINAL. G should win near the first, PS near the second,
and the winner should change at a fixed remaining share of the damage, not at a fixed number of groups.

## Anchors, never used for this question
- N1: SmolLM2-360M, independent GPTQ 3 bits, `threshold/w/s_g3i0` read in place, 63 groups. Known: joint KL .697.
- N2: Qwen3-0.6B-Base, 1.0 b/w container, `theory/untrained/b1.0` read in place, 55 groups. Known: joint KL 1.243.
Block 0's attention stays original. Windows of 1,024, positions 1, 5, ... scored, position 0 restored after each group.
Known to the lab as models, not as families; no restored set of either has been read by me. The four known anchors'
curves are known (part1.txt), so the lines below are blind on N1 and N2 only.

## Lots (`lots.json`)
PRICE: 32 train chunks, outside the first 240 of default_rng(11) (bench, GPTQ calibration, the pilots' lots) and outside
the containers' calibration. EVALUATE: validation chunks 64 to 95, read once an anchor, after its `DECISIONS.json` is
hashed in `clock.txt`. N1 and N2 use the same validation chunks.

## Sets
k restored groups, 15 sizes: N1 1 3 6 10 14 19 22 25 28 31 34 38 42 47 53; N2 1 3 6 9 13 17 20 22 25 27 30 33 37 41 47.
- G: the k most negative slopes of the KL at the anchor (first order, PRICE, 32 windows).
- PS: the k largest exact KLs of a group coded alone in the original (PRICE, same windows).
- RANDOM: 4 draws a size. GMIX, for line (d): G's own order, forced to PS's count of attention and of MLP groups.
- All single restorations, for the summed single benefits.

## Primary
Variable: r = KL(G's set) / KL(anchor), mean KLs on EVALUATE. Statistic: the sign of the window MEDIAN of the paired
difference KL(PS) - KL(G), by size; identical sets are skipped. r* = the bracket [r, r] of the two sizes around the
change of sign. If the sign changes more than once, the bracket runs from the size before the first PS win to the size
after the last G win, and it is said. Beside: paired mean and its 95 % interval, interpolated crossing, windows
bootstrap.

## Lines (code: `judge.py`)
- (a) On each new anchor the sign changes exactly once, G lower at small k and PS lower at large k. KILL: on either
  anchor no change, or PS lower at the first size where the sets differ.
- (b) Both brackets lie inside [.25, .55]. KILL: either bracket entirely outside [.15, .70].
- (c) Over the six anchors, the ratio of the largest to the smallest bracket midpoint is smaller for r than for the
  fraction of groups restored and than for the fraction of weights restored (G's set).
- (d) Alternative: the switch comes from the TYPE MIX. PS's sets hold more MLPs, hence more weights. Number: the share of
  PS's lead over G, summed over the sizes after the switch, that disappears against GMIX. At .5 or more on an anchor the
  type mix explains the switch there, and the reference point is not needed for it. The other volume reading (PS's sets
  have the larger summed single benefits) is reported by count; it is already false on the four known anchors.

## Known weakness of (c), stated now
A ratio max/min favours a variable that lives near 1. On the four known anchors r gives 1.88, groups restored 2.48,
weights restored 3.83, but groups LEFT coded 1.33 and weights left 1.42. So (c) can hold without r being the better
variable. Beside (c), named now: the same ratio for the fractions left; and, untouched by any change of scale, the
points on the wrong side of the best single threshold (known anchors: r 1, groups 1, weights 1 of 18). "r is the
variable" will be written only if r also wins the second.

## Code check, before any price
The anchor on validation chunks 0 to 31 within 1 % of the stored joint and within .01 nat a window; four gates' slope
within 5 % of a finite difference; gates at 1 equal the restoration by weights within .002 nat. A failure stops it.
