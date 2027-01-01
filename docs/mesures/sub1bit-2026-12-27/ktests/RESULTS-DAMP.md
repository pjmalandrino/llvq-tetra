# RESULTS-DAMP: damping 1 of the real coder (LINES-STACK-DAMP.md part B + DEVIATION-STACK-DAMP-1.md), 2026-12-27

## Verdicts
- B2' held-out KL before the global stage lower at damping 1 than at .01: **FAILS** (1.3233 against 1.2581).
- B3' the best of {.01, 1, 10} is 1 or 10: **NOT DECIDED**. 1 loses to .01; 10 was not run.
- B4 best level's gain at most half of ROT's: **holds only by default**: .01 is the best level run, so the gain is 0.
- B6 damping 10 worse than .01: **NOT RUN**, cancelled by the main session's rule once B2' failed.

## Arms (*measured*; E and differences *computed*). Qwen3-0.6B-Base, seed 0, 20 validation windows, .9999 b/w
| damping | ppl before | ppl after | E before | E after | KL before | KL after | dE before | dE after |
|---|---|---|---|---|---|---|---|---|
| .01 (U, ID arm) | 35.667167 | 27.717936 | 1.1046 | .8525 | 1.25807 | .98858 | | |
| 1 | 38.239058 | 28.550230 | 1.1743 | .8821 | 1.32330 | 1.01090 | +.0696 | +.0296 |

Coding error at damping 1 over U's, median of 28 blocks, each on its own stream:
| matrix | distortion, calibration H | distortion, held-out H | Frobenius norm (squared) |
|---|---|---|---|
| gate | 1.358 | 1.329 | .840 (.71) |
| up | 1.373 | 1.343 | .840 (.71) |
Held-out over calibration, relative distortion: .986 (U .996). Whole-product error over U's: q 1.03, k .97, v 1.05, o 1.05.
down: not available, its target is not saved.
t (energy of the inherited error over the input's, 8 held-out windows), median over blocks: attention .257, MLP .248; U .612
and .561. Yet the recipe's own block drift is higher at damping 1 in every block but one, which ties (block 9: .040 against
.022). The two readings disagree and I have not found out why; do not use t from here.

## What a real coder can take from the reshaped arms
At damping 1 the real coder gets a somewhat rounder error (norm .84 of U's, against .35 for ROT) but pays 36 % more
distortion for it and loses .07 nat before the global stage and .03 after, so this damping takes nothing of ROT's gain;
other routes to that shape are not tested.

## Forecast against result
KL before +.06 forecast (-.03 to +.16), +.065 measured; after +.04 forecast, +.022 measured. Odds given: B2' .20, B6 .93.

## Deviations
- Gate: no GPU run at .01. The wrapper returns the plain call there, checked bit for bit on two matrices.
- The coder's own damping (Rust, .01) is what was set; factor_duel.DAMP stayed at .01.
- One seed. The loss after the global stage is 1.1 to 1.9 seed gaps.
- Queue PID 61476 stopped at 17:00:28, before damping 10 started. Test split not read, 0 $.
