# Predicted quality-against-size curve of Qwen3-0.6B-Base, written before any trained point

Written 2026-12-25 at about 12:35 CET, before `rcurve.sh` has run at any rate. No trained run of `recipe.py` exists
at this time. Not third-party timestamped: the sha256 of this file is printed in the session and in FINDINGS.md.

## What is predicted
The perplexity on the 20 WikiText-2 validation windows (original 11.8176) of the small-budget recipe
(`rcurve.sh <bpw> 0`: recipe.py, 56 steps a block on 64 windows, stored first-token state, neurons in the MLP,
products in attention in the 48-bit word, then sink_global.py, 512 steps), at 0.5, 0.75, 1.0, 1.5 and 2.0 b/w,
from the untrained container map alone.

## The predictor
S(rate) = sum over the 28 blocks of the coded KL of the untrained splices, MLP in neurons plus attention in
products, with blocks 0 to 2 read with the first position restored (what the stored first-token state does).
Measured on the Mac GPU this morning (`crible/q06-bpw*`, `carto/Qwen3-0.6B-Base@da87bfb6`):

| asked | exact b/w of the map | S |
|---|---|---|
| 0.5 | 0.4604 | 3.1403 |
| 0.75 | 0.7351 | 2.0749 |
| 1.0 | 0.9813 | 1.5167 |
| 1.5 | 1.5023 | 0.8580 |
| 2.0 | 1.9852 | 0.5473 |

The recipe's exact rates differ (0.4996, 0.7499, 0.9999, 1.4997, 2.0000), so S is interpolated on log S against
log b/w: 2.921, 2.030, 1.479, 0.860, 0.541. The split between attention and MLP is not the same in the map and in
the recipe; this is ignored. At 2.0 the recipe codes attention as dense matrices, which the map did not read: 0.541
is for products, so the 2.0 prediction is expected to be an upper bound.

## Calibration, from runs that existed before today (1 b/w, small budget, excess loss = ln(ppl / 11.8176))
- Products in the MLP with the stored first-token state (`SK_s0_g512`, `SK_s1_g512`): 34.95 and 34.04, excess 1.071;
  their S, same definition with products in the MLP: 2.195.
- Neurons in the MLP without the stored state (`N1_g512`, `N1_s1_g512`): 28.83 and 28.37, excess 0.884. No run has
  both. The stored state took the products from 1.136 to 1.071 (-5.7 %); for neurons I assume between none and all of
  that, 0.834 to 0.884, central 0.859, at S = 1.5167.
The hypothesis under test: the trained excess depends on S only, whatever changes S (the container at 1 b/w in the
calibration, the rate in the test).

## Three laws, all fixed now
- W, power law through both calibration points: excess = 0.670 S^0.597.
- L, straight line through both: excess = 0.385 + 0.3125 S.
- P, proportional, through the neuron point only (rival): excess = 0.566 S.

| rate | S | W: excess, ppl | L: excess, ppl | P: excess, ppl |
|---|---|---|---|---|
| 0.5 | 2.921 | 1.271, 42.1 | 1.298, 43.3 | 1.653, 61.7 |
| 0.75 | 2.030 | 1.022, 32.9 | 1.019, 32.8 | 1.149, 37.3 |
| 1.0 | 1.479 | 0.846, 27.6 | 0.847, 27.6 | 0.837, 27.3 |
| 1.5 | 0.860 | 0.612, 21.8 | 0.654, 22.7 | 0.487, 19.2 |
| 2.0 | 0.541 | 0.464, 18.8 | 0.554, 20.6 | 0.306, 16.1 |

## The prediction and what refutes it
Headline: the measured excess lies in the band between W and L, widened by 0.05 nat on each side (two seeds of the
same small-budget run differ by 0.016 nat), at 0.5, 0.75 and 1.5; at 2.0 it lies under the top of that band. The
1.0 point is close to the calibration and counts as a check of the new code, not as a test: expected 26.5 to 28.5.
- Refuted if 2 or more of the four out-of-sample points (0.5, 0.75, 1.5, 2.0) fall outside.
- If refuted, say which of W, L, P is closest at each point and in which direction the map errs.
- A separate, weaker claim that needs no calibration: the order of the five rates and the ratios of successive
  excesses follow S; it is refuted if the measured excess at 0.5 is less than 1.3 times that at 1.0 or more than
  1.8 times (W and L give 1.50 and 1.53; P gives 1.97).
My own expectation, stated so that it can be held against me: the band is too pessimistic at 1.5 and 2.0, because
the calibration compares two containers at one rate and the intercept of L (0.385 nat at S = 0) has no reason to
hold when everything is kept.
