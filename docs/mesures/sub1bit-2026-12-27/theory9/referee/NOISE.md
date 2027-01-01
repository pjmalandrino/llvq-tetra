# NOISE: the floor
All computed here from arrays on disk (calc/noise.py, laws.py, extra.py, last.py and their logs), unless said.

## 1. Window to window
| arm | windows | variation between windows | standard error of the mean |
|---|---|---|---|
| 0.6B, 1-bit neurons (pa_T_neurons.npz) | 8 | 14.1 % | 5.0 % |
| 0.6B, hybrid GPTQ | 8 | 13.6 % | 4.8 % |
| 0.6B, rounding 3 ; 4 bits (key_*.npz, train) | 4 | 12.0 ; 9.4 % | 6.0 ; 4.7 % |
| 0.6B, GPTQ ; weighted GPTQ | 4 | 14.7 ; 12.5 % | 7.4 ; 6.3 % |
| Pleias, rounding 3 ; 4 bits | 4 | 31.5 ; 9.6 % | 15.7 ; 4.8 % |
| twin G, 2 bits | 8 | 5.9 % | 2.1 % |
So an 8-window joint is known to about 5 % (one standard error, median of trained arms) as an estimate of the joint on the corpus.
Independent check, two window sets, 32 train against 8 validation windows: rms of the log ratio 6.6 % on the 0.6B (11 arms, mean +3.6 %), 3.9 % on Danube, 1.0 % on Pleias. The 0.6B figure agrees with 5 %.

## 2. Draw to draw
37 pairs of draws exist for v3, F and v3 with the energy read. One draw on a trained model: 1.1 %; the mean of two: .8 %. Largest gap 3.6 % (F, rounding 4 bits). This is small beside the errors of the laws. A rerun of v3 moved three arms by .2, .7 and 2.6 %.

## 3. What matters for a law: the PAIRED error
The law and the joint are read on the same validation windows, so most of the 5 % cancels. **The paired error by window was never saved**: predictions are stored as one number. It is the main missing datum.
A proxy: replacing the fresh part of the residual by a Gaussian moves the KL by -7.1 (se .8) and -7.7 % (1.3), paired. Hence, for errors of about 10 %, a paired standard error of 1 to 3 % (estimated).
Coder seed: one. Between-seed variation of the joint and of c: unknown.

## 4. Does each headline exceed the floor?
| comparison | gap | floor | verdict |
|---|---|---|---|
| ordinary arms: sum of singles against v3 | 53 points, se 5.3 over arms | any | YES |
| ordinary arms: v1 against v3 | 10.6 points, se 8.4 | arm to arm | NO, not alone. Over the five blocks of cells 6.4, se 1.5: yes |
| ordinary arms: K0 against v3 | 5.0, se 6.6 | same | NO |
| ordinary arms: F against v3 | 2.0, se 3.1 | same | NO |
| v3 against the 32-window assembly | 3.4 points WORSE, se 1.3 | same | v3 is worse on 4 of 4 arms |
| Danube four kinds: v3 7.1 against v1 11.5 | 4.4 points, 4 of 4 same sign | paired 1 to 3 (estimated) | PROBABLY |
| Danube four kinds: v3 7.1 against plain sum 8.2 | 1.1 | same | NO |
| Danube seven kinds: 6.0 against 13.5 | 7.5 | same | YES, but 4.8 points of it are the mirror alone |
| replaced against added redraw | 6.3 against 22.3 %, 7 of 7 | same | YES |
| energy read against 1 + nu a | 1.1 points, one arm worse by 6 | draws .8, arms more | NO |
| v3 missing its 10 % line at -11.2 and -13.0 | 1 and 3 points | paired 1 to 3 | the PASS or FAIL of these lines is itself inside the noise; so is the pass at +9.8 |
| GPTQ ordinary against weighted | factor 3.34, 95 % 2.94 to 3.79 | 4 windows | YES |
| weighted 3 bits against rounding 4 bits | 1.54, 95 % 1.23 to 1.94 | same | YES against this rival |
| key of 0 exact on 3-bit rounding, 6.93 to 6.51 | 1.07, 95 % .79 to 1.48; 2 windows of 4 go the other way | same | NO. "The joint always falls" (COMPOSE.md line 84) is not shown at 3 bits |
| ordinary GPTQ against rounding, block 3 | .079 against .066, se .014 and .010 | same | NO, as P166 says |
| c between coders on MLPs, .014 | read noise of c, .008 to .015 (held-out quarter of tokens) | same | the coders agree to within the noise of the reading. For the ordinary-like four, .007 |
| covariance swap, .028 for a line at .03 | .002 | same | the line is passed by less than the noise of c |
| fresh part mismatched, T: -9.5 to -15.9 % | t -5.5 to -10.8, 8 windows of 8 | paired | YES on this model |
| frozen pattern, 26 of 27 groups | sign test on correlated groups | 1 model | YES here, no between-model floor |

## 5. Missing, exactly
1. Per-window predictions of every law (the array exists in memory and is averaged by b.kl).
2. Per-window joints for rounding 2, 3 and 4 bits on validation, products, mirror, weight noise, and every Danube arm.
3. A second coder seed anywhere: for 1-bit containers the draw, for GPTQ the calibration set. Rounding has no seed.
4. Per-window c and r2.
5. A second draw of each random twin.
Items 1, 2 and 4 cost a few lines and no extra pass if written at the next run.
