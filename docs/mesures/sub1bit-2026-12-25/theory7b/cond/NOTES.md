# cond: are the orthogonality conditions the cause of the refit's gain? (theory7b, fourth task, 2026-12-26)
Bench of ortho/olib.py, Qwen3-0.6B. Hashes PREDICT.sha256. First launch (11:56) was stopped by a session interruption with no result (match_stopped.log); same scripts and frozen file relaunched at 12:15.
Verdict: NO as stated. The error does not have to be orthogonal to the kept activations, on either stream: half the correction, which satisfies none of the conditions, does as well or better than the full one. What the gain needs is a correction that is RELATED to the inputs and spread over all of them.

## a, b. Matched arms (match.log, an.log; joint/S'; gain share against the full refit)
| | raw | 1/4 of the activations | 1/2 | 3/4 | all | shuffled | permuted columns |
|---|---|---|---|---|---|---|---|
| deletion | 1.491 | 1.503 | 1.430 | 1.383 | 1.350 | 1.850 | 1.532 |
| gain share | | -.08 | .44 | .77 | 1 | -2.54 | -.29 |
| L2 returned over full | | .61 | .80 | .91 | 1 | .16 | -1.66 |
| noise 0.5 | 1.787 | 1.603 | 1.447 | 1.278 | 1.233 | 1.673 | 1.789 |
| gain share | | .33 | .61 | .92 | 1 | .21 | .00 |
| L2 returned over full | | .66 | .82 | .93 | 1 | .11 | -1.01 |
A (saturating early) REFUTED on both: noise .33 and .61 (asked .35, .60: the first misses), close to linear in the share; deletion nothing at a quarter, then linear.
A2 (Spearman gain, L2 returned, eight arms, .9) REFUTED: .62; 1.0 inside each kind.
B1 (shuffled, within .10 of 0) REFUTED on both: harm on deletion (-2.54), a small gain on noise (+.21). Shuffling keeps the means, so this fit is in fact a correction of the mean output: 9 to 10 % of the L2. That part of a refit is harmful to a deleted model once assembled.
B2 (permuted correction, share under 0): deletion -.29 HELD, noise .00 (-.004) HELD to the letter.
Against the dose of ortho/ (deletion): a quarter of the correction on ALL activations gave 80 % of the gain, all of the correction on a QUARTER of the activations gives none.

## c. Which stream (stream.log; natural knobs, amplitude 1, no match)
| | raw: S', joint | refit on the original stream | refit on the compressed stream |
|---|---|---|---|
| deletion 20 % | 1.115, 1.500 | .771, .957 | 1.155, .919 |
| noise 0.23 | .950, 1.537 | .484, .701 | .771, .714 |
C (compressed lower by 5 % on both) REFUTED: -3.9 % on deletion, +1.9 % on noise. The compressed-stream refit has single damages 50 to 60 % higher and c1 = +.25, and ends at the same joint: single damage is not what it optimises.

## d. Dose (dose_q.log, dose_p.log; coded neurons, closed form on the compressed stream, float `down`, ridge 0.1, one dose for all blocks; excess loss, 20 validation windows)
| dose | 0 | .25 | .5 | .75 | 1 |
|---|---|---|---|---|---|
| 0.6B | 1.682 | | 1.0693 (-3.3 %) | 1.0747 (-2.8 %) | 1.1061 |
| Pleias (blind) | | 1.2193 (-3.0 %) | 1.1936 (-5.1 %) | 1.2088 (-3.8 %) | 1.2572 |
The recipe chooses per block among 0, .5, 1, by the held-out KL of the compressed prefix followed by the ORIGINAL tail: neither one group nor the assembled model. On Z0G_Q06_b1.0 it takes 1 on 13 blocks (all among the first 15), .5 on 11 and 0 on 4: it already uses partial doses in the second half, so the gain over the recipe is unknown and may be nil.
D (no gain over 1 %) REFUTED: half a dose is better. D2 (Pleias, lowers by 1 to 5 %): lowers by 5.1 %, sign HELD, size just over the band.
Limits: not recoded, no comparison with the recipe's own per-block choice on this bench, before the global stage, dose read on the windows it is quoted on (0.6B; Pleias confirms). One seed.
