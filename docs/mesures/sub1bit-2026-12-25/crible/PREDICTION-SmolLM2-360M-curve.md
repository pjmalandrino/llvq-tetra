# Predicted curve of SmolLM2-360M, written before any trained point of this model

Written 2026-12-25 at about 16:55 CET. No trained run of SmolLM2-360M exists at any rate (the only training on this
model so far was a 5-block mechanical smoke on CPU, whose perplexity on one window is not a result and was not used).
Not third-party timestamped: the sha256 of this file is printed in the session and recorded in the journal.

## What is known and where it comes from
- The map of this model at 1.0 b/w asked (job 6b2e83f8b24e6835cb689644, one L4, carto_any.py): summed coded KL of the
  untrained splices, neurons in the MLP plus products in attention, blocks 0 to 3 with the first position restored
  (S = 4 on this model): S = 1.5233, at 0.9446 b/w exact.
- Nothing else is measured on this model. Its S at other rates is NOT measured: it is taken from the map above times
  the rate function of the Qwen3-0.6B map (S of the 0.6B at 0.4604 / 0.7351 / 0.9813 / 1.5023 / 1.9852 b/w: 3.1403 /
  2.0749 / 1.5167 / 0.8580 / 0.5473, interpolated on log S against log b/w). This is the claim that one map gives the
  shape at all rates.
- The two constants come from the Qwen3-0.6B only, at the same small budget (56 steps a block on 64 windows, 512
  global steps): after the block stage the excess loss was 0.71 S at four rates; after the global stage the five
  points follow 0.56 S^0.86.

## The prediction (validation, 20 windows, original 10.7436; exact rates of recipe_any.py on this model)
| asked | exact b/w | S predicted | after the block stage: excess, ppl | after the global stage: excess, ppl |
|---|---|---|---|---|
| 0.5 | 0.4960 | 2.833 | 2.012, 80.3 | 1.371, 42.3 |
| 0.75 | 0.7477 | 1.963 | 1.394, 43.3 | 1.000, 29.2 |
| 1.0 | 0.9963 | 1.432 | 1.017, 29.7 | 0.763, 23.0 |
| 1.5 | 1.4966 | 0.831 | 0.590, 19.4 | 0.478, 17.3 |

## What refutes it
A point is confirmed if the measured excess is within the larger of 0.05 nat and 10 % of the predicted excess. Each
of the two columns is judged on its own: it holds with at least 3 points of 4 confirmed, it is refuted with 2 or
fewer. Three things are being tested at once and will be separated afterwards with the SAME formulas, no new
constant: (a) the rate function carried over from the 0.6B (checked by maps of this model at 0.5, 0.75 and 1.5,
launched in parallel, which give its measured S); (b) the factor 0.71 after the block stage; (c) the global stage's
law. If the columns fail with the carried-over S and hold with the measured S, (a) is what failed.
My own expectation: the block-stage column is the more likely to hold; the global stage depends on the model.
