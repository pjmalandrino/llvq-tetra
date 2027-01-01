# Does the best precision depend on the budget? Results, 2026-12-26 10:28 CET

Verdict: YES, it depends. The invariance is refuted by the frozen line: 3 blocks of 5 fail (20, 26, 27), all at 0.5 b/w, all toward fewer bits.
The cost of ignoring it is small: keeping 2 bits at 0.5 b/w costs 2 to 8 % of KL against 1.46 bits (lattice arms).

All KL measured, one seed, single-block splices without training, Qwen3-0.6B-Base, 16 validation windows of 2,048 tokens. Source: `grid/map.csv`,
logs `gate.log`, `run_crash1.log` (stopped by a bug in the gate's own code, before any 0.5 or 1.5 read), `run.log`. Tables: `table2.py`.
Lines frozen in `PREDICT.md` (sha256 1fc2a331...), 09:19, before any run here. Changes made for time: `DEVIATIONS.md`.

## Two corrections to the order
- The claim was not entirely unmeasured: `ideas2/floor/b0.5.log` and `b1.5.log` already held blocks 9 and 20. Those two blocks are a retrodiction.
  On their 16 train windows both fail at 0.5 (tetra 4.5 and 8.4 % above the 1.46-bit lattice). On validation block 9 does not (2.4 %).
- Point 102 read its KL on 16 TRAIN windows, not on validation. The gate uses those windows, the lines use validation. No test split.

## Gate: passed
35 arms of the journal at 1.0 b/w on its own windows: from -1.19 % to +1.61 % (`gate.txt`). The cuts were read on validation only and are not gated.

## Lines
1. INVARIANCE: REFUTED. All arms (primary): 3 of 5 fail at 0.5 (block 20 by 8.0 %, 27 by 4.4 %, 26 by 3.8 %), none at 1.5. Scalar arms alone:
   2 of 5 fail (20 at 0.5 and 1.5 by 3.2 and 3.3 %, 26 at 0.5 by 5.8 %), refuted too, but block 20's margins are at the edge of the 3 % line.
   My block by block prediction was wrong on three: I said 9 and 20 fail; it is 20, 26 and 27.
2. DIRECTION (mine: fewer bits when the budget shrinks): HELD. Every move beyond 3 % goes that way. The finer reading failed: KL(1.6)/KL(2) rises
   at every step on 3 blocks of 5 only (26 and 27 do not, inside their noise at 1.5).
3. SHAPE: literal line REFUTED by one block (20: 1 bit costs 1.90 times 2 bits at 1.0 b/w and 1.15 times at 0.5, a factor 1.66). Strict line on the
   excess REFUTED everywhere for 1 bit: the excess of 25 to 90 % at 1.0 b/w falls to 8 to 18 % at 0.5. For 3 bits the ratios stay within 1.5
   (8 to 18 % more at 0.5, 15 to 22 % at 1.0, 7 to 56 % at 1.5). I had predicted that the literal line would hold.

## Limits
- One seed; the spread given is over windows only. Margins in standard errors: block 20 3.8, block 26 2.3, block 27 4.1.
- Block 26 is the fragile failure. tetra has 0.8 % fewer bits than the 1.46-bit lattice at 0.5 b/w; at equal bits (computed) its margin is 3.1 %.
  Without block 26 the claim still fails on two blocks.
- At 1.5 b/w, 1 bit and 1.46 bits keep every neuron and cannot spend the budget (1.01 and 1.48 b/w). So 1.5 says little about low precisions.
- Not run at 0.5 and 1.5: 2.67 and 4 bits (dropped as allowed), 0.958 bits. They could only add candidates for the best, so add failures.
- The lattice and scalar coders differ in quality; the primary reading mixes them, as the order asks. The scalar reading does not, and agrees.

## Post hoc, not frozen: how far does it move
Optimum of a parabola through 1.6, 2, 2.33 and 3 bits (`posthoc.py`, bootstrap 5 to 95 %). Computed; values under 1.6 are extrapolated.
Blocks 3, 9 and 20 move up with the budget, by 0.4 to 1.0 bit from 0.5 to 1.5 b/w. Block 26 is too flat to say. Block 27 does not follow.
```
block 3: q* 0.5: 1.75 [1.42, 1.91]; 1.0: 2.04 [1.94, 2.10]; 1.5: 2.18 [2.11, 2.25] | tetra over tetrak7 at 0.5: +3.9%, at equal bits +3.2%
block 9: q* 0.5: 1.73 [1.44, 1.88]; 1.0: 2.10 [2.02, 2.18]; 1.5: 2.36 [2.32, 2.39] | tetra over tetrak7 at 0.5: +2.4%, at equal bits +1.7%
block 20: q* 0.5: 1.42 [1.05, 1.63]; 1.0: 2.06 [1.98, 2.12]; 1.5: 2.37 [2.32, 2.43] | tetra over tetrak7 at 0.5: +8.0%, at equal bits +7.0%
block 26: q* 0.5: 0.68 [0.00, 1.43]; 1.0: 2.11 [2.05, 2.17]; 1.5: 2.02 [1.21, 2.21] | tetra over tetrak7 at 0.5: +3.8%, at equal bits +3.1%
block 27: q* 0.5: 1.84 [1.74, 1.91]; 1.0: 1.78 [1.59, 1.88]; 1.5: 1.52 [1.33, 1.68] | tetra over tetrak7 at 0.5: +4.4%, at equal bits +3.8%
```

## Tables
s2x is 2 bits with the largest count the budget allows; s2 keeps tetra's count, as point 102 did. T(1.0) is the tie set at 1.0 b/w.

### KL, 16 validation windows
| block | b/w | tetrak7 | tetra | s1 | s1.6 | s2 | s2x | s2.33 | s2.67 | s3 | s4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.5 | 0.0647 | 0.0672 | 0.0752 | 0.0687 | 0.0683 | 0.0677 | 0.0714 | nan | 0.0760 | nan |
| 3 | 1.0 | 0.0381 | 0.0376 | 0.0625 | 0.0445 | 0.0424 | 0.0410 | 0.0427 | nan | 0.0496 | nan |
| 3 | 1.5 | 0.0277 | 0.0211 | 0.0634 | 0.0311 | nan | 0.0247 | 0.0264 | nan | 0.0311 | nan |
| 9 | 0.5 | 0.0247 | 0.0253 | 0.0308 | 0.0263 | 0.0265 | 0.0262 | 0.0273 | nan | 0.0292 | nan |
| 9 | 1.0 | 0.0146 | 0.0132 | 0.0240 | 0.0165 | 0.0152 | 0.0149 | 0.0157 | nan | 0.0173 | nan |
| 9 | 1.5 | 0.0105 | 0.0075 | 0.0239 | 0.0124 | nan | 0.0097 | 0.0095 | nan | 0.0104 | nan |
| 20 | 0.5 | 0.0412 | 0.0445 | 0.0535 | 0.0452 | 0.0475 | 0.0466 | 0.0494 | nan | 0.0551 | nan |
| 20 | 1.0 | 0.0201 | 0.0187 | 0.0406 | 0.0239 | 0.0220 | 0.0214 | 0.0228 | nan | 0.0260 | nan |
| 20 | 1.5 | 0.0154 | 0.0092 | 0.0401 | 0.0174 | nan | 0.0122 | 0.0118 | nan | 0.0133 | nan |
| 26 | 0.5 | 0.1054 | 0.1094 | 0.1247 | 0.1092 | 0.1160 | 0.1156 | 0.1162 | nan | 0.1257 | nan |
| 26 | 1.0 | 0.0643 | 0.0607 | 0.0967 | 0.0731 | 0.0680 | 0.0680 | 0.0663 | nan | 0.0785 | nan |
| 26 | 1.5 | 0.0408 | 0.0383 | 0.0975 | 0.0470 | nan | 0.0452 | 0.0462 | nan | 0.0499 | nan |
| 27 | 0.5 | 0.1537 | 0.1605 | 0.1788 | 0.1570 | 0.1567 | 0.1574 | 0.1592 | nan | 0.1781 | nan |
| 27 | 1.0 | 0.1007 | 0.0959 | 0.1312 | 0.1046 | 0.1059 | 0.1052 | 0.1081 | nan | 0.1214 | nan |
| 27 | 1.5 | 0.0514 | 0.0484 | 0.1303 | 0.0586 | nan | 0.0545 | 0.0747 | nan | 0.0853 | nan |

### Line 1, all arms (primary): 3 of 5 fail
| block | T(1.0) | tie set at 0.5 (best first) | best of T against the best | tie set at 1.5 | best of T against the best | verdict |
|---|---|---|---|---|---|---|
| 3 | tetra, tetrak7 | tetrak7 | in T | tetra | in T | holds |
| 9 | tetra | tetrak7, tetra | tetra +2.4% (1.5 se) | tetra | in T | holds |
| 20 | tetra | tetrak7 | tetra +8.0% (3.8 se) | tetra | in T | FAILS at 0.5 |
| 26 | tetra | tetrak7 | tetra +3.8% (2.3 se) | tetra | in T | FAILS at 0.5 |
| 27 | tetra | tetrak7, s1.6, s2x | tetra +4.4% (4.1 se) | tetra | in T | FAILS at 0.5 |

### Line 1, scalar arms: 2 of 5 fail
| block | T(1.0) | tie set at 0.5 (best first) | best of T against the best | tie set at 1.5 | best of T against the best | verdict |
|---|---|---|---|---|---|---|
| 3 | s2x | s2x, s1.6 | in T | s2x | in T | holds |
| 9 | s2x | s2x, s1.6 | in T | s2.33, s2x | s2x +2.1% (1.5 se) | holds |
| 20 | s2x | s1.6 | s2x +3.2% (2.4 se) | s2.33 | s2x +3.3% (2.3 se) | FAILS at 0.5, 1.5 |
| 26 | s2.33, s2x | s1.6 | s2x +5.8% (3.7 se) | s2x, s2.33 | in T | FAILS at 0.5 |
| 27 | s1.6, s2x | s1.6, s2x, s2.33 | in T | s2x | in T | holds |

### Line 1, lattice arms: 3 of 5 fail
| block | T(1.0) | tie set at 0.5 (best first) | best of T against the best | tie set at 1.5 | best of T against the best | verdict |
|---|---|---|---|---|---|---|
| 3 | tetra, tetrak7 | tetrak7 | in T | tetra | in T | holds |
| 9 | tetra | tetrak7, tetra | tetra +2.4% (1.5 se) | tetra | in T | holds |
| 20 | tetra | tetrak7 | tetra +8.0% (3.8 se) | tetra | in T | FAILS at 0.5 |
| 26 | tetra | tetrak7 | tetra +3.8% (2.3 se) | tetra | in T | FAILS at 0.5 |
| 27 | tetra | tetrak7 | tetra +4.4% (4.1 se) | tetra | in T | FAILS at 0.5 |

### Lines 2 and 3: KL ratios at 0.5, 1.0, 1.5
| block | s1.6/s2x | tetrak7/tetra | s2.33/s2x | s1/s2x | s3/s2x | excess of s1, 0.5 over 1.0 | excess of s3, 0.5 and 1.5 over 1.0 |
|---|---|---|---|---|---|---|---|
| 3 | 1.015, 1.087, 1.261 | 0.963, 1.012, 1.311 | 1.055, 1.043, 1.071 | 1.111, 1.525, 2.572 | 1.123, 1.211, 1.262 | 0.21 | 0.58, 1.24 |
| 9 | 1.005, 1.109, 1.277 | 0.976, 1.102, 1.386 | 1.041, 1.054, 0.979 | 1.178, 1.616, 2.471 | 1.117, 1.161, 1.072 | 0.29 | 0.73, 0.45 |
| 20 | 0.969, 1.117, 1.426 | 0.926, 1.077, 1.678 | 1.059, 1.067, 0.968 | 1.148, 1.901, 3.284 | 1.182, 1.217, 1.089 | 0.16 | 0.84, 0.41 |
| 26 | 0.945, 1.075, 1.038 | 0.964, 1.059, 1.067 | 1.005, 0.976, 1.020 | 1.078, 1.423, 2.155 | 1.087, 1.154, 1.102 | 0.19 | 0.57, 0.66 |
| 27 | 0.997, 0.994, 1.075 | 0.958, 1.051, 1.063 | 1.011, 1.028, 1.371 | 1.136, 1.247, 2.390 | 1.131, 1.154, 1.564 | 0.55 | 0.85, 3.66 |

### Paired differences
| block | b/w | tetrak7 - tetra | s1.6 - s2x | s2.33 - s2x |
|---|---|---|---|---|
| 3 | 0.5 | -3.7% (-2.2 se) | +1.5% (+0.9 se) | +5.5% (+3.7 se) |
| 3 | 1.0 | +1.2% (+0.3 se) | +8.7% (+2.6 se) | +4.3% (+1.9 se) |
| 3 | 1.5 | +31.1% (+6.5 se) | +26.1% (+6.7 se) | +7.1% (+1.9 se) |
| 9 | 0.5 | -2.4% (-1.5 se) | +0.5% (+0.4 se) | +4.1% (+6.7 se) |
| 9 | 1.0 | +10.2% (+6.2 se) | +10.9% (+5.4 se) | +5.4% (+2.8 se) |
| 9 | 1.5 | +38.6% (+16.6 se) | +27.7% (+13.0 se) | -2.1% (-1.5 se) |
| 20 | 0.5 | -7.4% (-3.8 se) | -3.1% (-2.4 se) | +5.9% (+7.5 se) |
| 20 | 1.0 | +7.7% (+3.6 se) | +11.7% (+5.5 se) | +6.7% (+5.1 se) |
| 20 | 1.5 | +67.8% (+34.1 se) | +42.6% (+17.3 se) | -3.2% (-2.3 se) |
| 26 | 0.5 | -3.6% (-2.3 se) | -5.5% (-3.7 se) | +0.5% (+0.6 se) |
| 26 | 1.0 | +5.9% (+2.3 se) | +7.5% (+5.5 se) | -2.4% (-2.0 se) |
| 26 | 1.5 | +6.7% (+1.1 se) | +3.8% (+0.8 se) | +2.0% (+1.1 se) |
| 27 | 0.5 | -4.2% (-4.1 se) | -0.3% (-0.4 se) | +1.1% (+1.1 se) |
| 27 | 1.0 | +5.1% (+2.7 se) | -0.6% (-0.4 se) | +2.8% (+2.5 se) |
| 27 | 1.5 | +6.3% (+1.1 se) | +7.5% (+2.3 se) | +37.1% (+3.9 se) |

### Deletion alone and quantization alone
| block | cut 696 | cut 1488 | cut 2280 | all neurons tetra | s2 | s3 | s1 | tetrak7 |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.0606 | 0.0273 | 0.0086 | 0.0122 | 0.0176 | 0.0053 | 0.0634 | 0.0277 |
| 9 | 0.0219 | 0.0089 | 0.0027 | 0.0048 | 0.0069 | 0.0021 | 0.0239 | 0.0105 |
| 20 | 0.0377 | 0.0110 | 0.0020 | 0.0067 | 0.0096 | 0.0027 | 0.0401 | 0.0154 |
| 26 | 0.0993 | 0.0460 | 0.0227 | 0.0172 | 0.0261 | 0.0075 | 0.0975 | 0.0408 |
| 27 | 0.1396 | 0.0826 | 0.0315 | 0.0175 | 0.0317 | 0.0073 | 0.1303 | 0.0514 |
