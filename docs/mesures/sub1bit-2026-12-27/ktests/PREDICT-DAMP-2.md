# PREDICT-DAMP-2: wgptq/DEVIATION-STACK-DAMP-1.md applied. Damping 1 and 10 replace .1 and .3. Written before any damping arm.

Forecast first: both levels most likely LOSE to .01. B2' .20, B3' .20, B4 .93, B6 .93. PREDICT-DAMP.md is kept as it was.

## Lines, verbatim
 B2' held-out KL before the global stage is lower at damping 1 than at .01. Odds: .50.
 B3' the best of {.01, 1, 10} before the global stage is 1 or 10. Odds: .55.
 B4  unchanged: the best level's gain over .01 is at most half of ROT's (.089 before, .076 after). Odds: .65.
 B6  new: at damping 10 the loss is WORSE than at .01 (the distortion paid outweighs the shape). Odds: .50.
B1 and B5 unchanged (B5 is done: journal point 189).

## Pinned choices
As PREDICT-DAMP.md 1 to 7, with levels 1 and 10: the Rust coder's own damping, set through the H it is handed, on every
coder call (q, k, v, o, gate, up, down), total damping exactly 1 or 10 times the mean diagonal; factor_duel.DAMP stays
.01. Runs DAMP1_Q06_b1.0 and DAMP10_Q06_b1.0, launcher k_damp.sh unchanged, after run A, one at a time.
B4 holds by default if .01 is the best level. Known now: RESULTS-GEOM.md, b5.out (B5: .996 and 1.006), not run A nor a swap D.

## Forecast (*estimated*)
Held-out KL before the global stage, against 1.25807: damping 1 +.06 (80 %: -.03 to +.16); damping 10 +.30 (+.05 to +.60).
After it, against .98858: +.04 and +.20.
Reason: K0's arm S bought .105 with 26.5 % less coding power on every matrix. Damping 1 costs 28 to 46 % more distortion
on gate, damping 10 70 to 125 % more. ROT, the full shape at no cost in distortion and on the MLP only, bought .089.
A partial shape should not repay that. What could prove me wrong: attention, where the effect of the damping is not measured.
GPU: about 40 min an arm (*estimated*).
