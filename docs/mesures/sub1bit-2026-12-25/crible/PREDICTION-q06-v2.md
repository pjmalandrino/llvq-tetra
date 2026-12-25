# Second prediction for the two points still to come (2.0 and 1.0 b/w), written before reading them

Written 2026-12-25 at about 14:55 CET. At this time `CR_b2.0_s0` is running its block stage and `CR_b1.0_s0` has not
started; neither perplexity has been read. The first prediction (`PREDICTION-q06.md`) is refuted on the three points
already read (0.5 above its band, 1.5 below, 0.75 inside).

## The law, found AFTER seeing three points (so it is a fit, not yet a prediction)
Measured excess loss (nat) against the map's sum S: 0.5 b/w S 2.921 -> 1.416; 0.75 b/w S 2.030 -> 1.044; 1.5 b/w
S 0.860 -> 0.492. The three lie on excess = 0.56 S^0.86 to better than 1 % (pairwise exponents 0.84, 0.86, 0.88).
Two parameters for three points: the fit is close but proves little.

## What it predicts for the two points not yet read
- 1.0 b/w, S 1.479: excess 0.786, perplexity 25.9. Counts as confirmed inside 0.786 +- 0.05 (24.7 to 27.3).
  For contrast, the earlier runs without the stored first-token state read 28.4 and 28.8 at this rate, and the
  first prediction said 27.6.
- 2.0 b/w, S at most 0.541 (the map read products in attention where the recipe codes dense matrices, so S is an
  upper bound): excess at most 0.330, perplexity at most 16.4. Refuted if the measured value is above 0.380 (17.3).
If both hold, the law has predicted two points it had not seen, on the model it was fitted on; the real test is a
model of another family, with its curve written before any of its trained points.
