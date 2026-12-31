# S4 against S2: allocations

*Computed* from stored arrays (`s4.py`). Nothing was built, no model was read. S4 = S2's formula, R replaced by TRUE (`theory10/derive2/X/inplace.npz`).

S1 and S2 reproduced with the sealed solver: `alloc_S1.json` and `alloc_S2.json` byte for byte.

R comes from the 16 AutoQuant price windows (2,048 tokens); TRUE from the 16 windows of X (1,024 tokens, 256 positions). Two window sets.

## Levels by block

| block | q S2 | q S4 | channels S2 | channels S4 | neurons S2 | neurons S4 | groups with TRUE at or under 0 |
|---|---|---|---|---|---|---|---|
| 0 | 480 | 480 | 720 | 720 | 1464 | **1128** |  |
| 1 | 240 | 240 | 480 | **360** | 1128 | 1128 | vo |
| 2 | 240 | **336** | 600 | **360** | 1464 | **1128** | vo |
| 3 | 240 | 240 | 600 | **360** | 1464 | **1128** | mlp |
| 4 | 240 | 240 | 720 | 720 | 1848 | 1848 |  |
| 5 | 240 | 240 | 600 | **480** | 1464 | **2280** | qk |
| 6 | 240 | 240 | 720 | 720 | 1464 | **1128** |  |
| 7 | 240 | 240 | 720 | 720 | 1464 | 1464 | qk |
| 8 | 240 | 240 | 600 | 600 | 1128 | **1464** |  |
| 9 | 240 | 240 | 600 | **720** | 1128 | 1128 |  |
| 10 | 240 | 240 | 600 | 600 | 1128 | 1128 |  |
| 11 | 240 | 240 | 480 | 480 | 1128 | **1464** |  |
| 12 | 240 | 240 | 360 | 360 | 1128 | **1464** | qk |
| 13 | 240 | 240 | 600 | **720** | 1128 | 1128 |  |
| 14 | 240 | 240 | 480 | 480 | 1128 | 1128 |  |
| 15 | 240 | 240 | 480 | **360** | 1464 | **1848** |  |
| 16 | 240 | 240 | 360 | 360 | 1848 | **2280** |  |
| 17 | 240 | 240 | 360 | 360 | 1464 | **1848** | vo |
| 18 | 240 | 240 | 600 | **480** | 1464 | **1848** |  |
| 19 | 240 | 240 | 600 | 600 | 1848 | **1464** |  |
| 20 | 240 | 240 | 600 | **480** | 1848 | 1848 |  |
| 21 | 336 | 336 | 360 | 360 | 1464 | **1128** | vo |
| 22 | 240 | 240 | 600 | **480** | 1464 | **1128** | qk |
| 23 | 240 | 240 | 480 | 480 | 1464 | **1848** |  |
| 24 | 240 | 240 | 600 | **360** | 1464 | **1848** |  |
| 25 | 240 | 240 | 720 | 720 | 1848 | 1848 |  |
| 26 | 240 | 240 | 720 | **360** | 2280 | 2280 | qk, vo |
| 27 | 240 | 240 | 720 | **360** | 2280 | 2280 | qk |

## Differences and bits

| pair | groups that differ | q+k / v+o / MLP |
|---|---|---|
| S4, S2 | 31 | 1/13/17 |
| S4, HAND | 70 | 26/21/23 |
| S2, HAND | 65 | 27/23/15 |
| S4, S1 | 38 | 3/18/17 |
| S2 (R of the 16 price windows), S2 with the gradient of the X windows | 11 | 2/4/5 |
| S4, S2 with the gradient of the X windows | 27 | 1/12/14 |

Groups that differ by two levels or more, S4 against S2: 6. Opposite sides of HAND: 5.

| Mbit against HAND | bits | unused | builder's `--account-only` | blocks 0-6 | 7-13 | 14-20 | 21-27 | q+k | v+o | MLP |
|---|---|---|---|---|---|---|---|---|---|---|
| S2 | 427,140,608 | 57,600 | rc 0, "cap 427198208 bits, unused 57600" | +2.96 | -15.04 | -0.41 | +12.43 | -21.86 | +16.43 | +5.37 |
| S4 | 427,133,120 | 65,088 | rc 0, "cap 427198208 bits, unused 65088" | -3.91 | -7.27 | +4.81 | +6.30 | -20.97 | +4.48 | +16.42 |
| S4, floored groups pinned at HAND | 427,098,752 | 99,456 | rc 0, "cap 427198208 bits, unused 99456" | -4.52 | -4.75 | +1.08 | +8.08 | -15.63 | +8.96 | +6.57 |

Bits moved between S2 and S4 (half the sum of absolute differences): 28.4 Mbit. S2 against HAND: 42.8. S4 against HAND: 53.4.

## Summed prices

| allocation | under S1 | under S2 | under S4 |
|---|---|---|---|
| HAND | 1.2082 | 1.8142 | 0.6551 |
| S1 | 1.0009 | 1.6308 | 0.6126 |
| S2 | 1.0461 | 1.5406 | 0.5594 |
| S4 | 1.0902 | 1.5997 | 0.5309 |
| S4 pinned | 1.0873 | 1.6092 | 0.5494 |

## The floor

Rule of S2 (addendum section 4, `solve.py`): price at or under 0 replaced by 1 % of the median. For TRUE the median is 0.004630 nat, the floor 4.63e-05. At or under 0: 12 groups. Floored: 12: 1 vo (-0.00097, 480 in S2, 360 in S4), 2 vo (-0.00292, 600 in S2, 360 in S4), 3 mlp (-0.00023, 1464 in S2, 1128 in S4), 5 qk (-0.00129, 240 in S2, 240 in S4), 7 qk (-0.00392, 240 in S2, 240 in S4), 12 qk (-0.00015, 240 in S2, 240 in S4), 17 vo (-0.00197, 360 in S2, 360 in S4), 21 vo (-0.00292, 360 in S2, 360 in S4), 22 qk (-0.00612, 240 in S2, 240 in S4), 26 qk (-0.00004, 240 in S2, 240 in S4), 26 vo (-0.00071, 720 in S2, 360 in S4), 27 qk (-0.00532, 240 in S2, 240 in S4).

| floor | nat | groups floored | groups changed against S4 | against S2 |
|---|---|---|---|---|
| 1e-9 nat | 1.00e-09 | 12 | 0 | 31 |
| 1e-6 nat | 1.00e-06 | 12 | 0 | 31 |
| 1 % of the median (the rule) | 4.63e-05 | 12 | 0 | 31 |
| 1e-4 nat | 1.00e-04 | 12 | 0 | 31 |
| 10 % of the median | 4.63e-04 | 15 | 0 | 31 |
| 3e-3 nat | 3.00e-03 | 35 | 6 | 32 |
| the median | 4.63e-03 | 42 | 12 | 31 |
| floored groups pinned at HAND | | 12 | 17 (12 of them floored groups) | 35 |

Floored groups are at their lowest level in S4: 12 of 12; in S2: 8. They free 11.16 Mbit against HAND in S4, 4.60 in S2. Of the 31 differences with S2, 4 are floored groups.

## Ties and stability

Margin of a group: the rise of the summed price when its chosen level is forbidden (84 more solves). Zero would be a tie.

- S2: smallest margin 2.37e-05 nat (8 mlp), exact ties 0, groups under 1e-4 nat 4, under 1e-3 32.
- S4: smallest margin 3.18e-05 nat (8 vo), exact ties 0, groups under 1e-4 nat 10, under 1e-3 52.
- Resampling the 16 windows of TRUE 100 times (S1 fixed): 7, 16, 28 groups change in S4 (least, median, most).
- TRUE within two standard errors over windows of 0: 29 of 84 groups. Of the 12 at or under 0, below -2 standard errors: 3.
- Of the 31 groups where S4 and S2 differ, S4's level is the same in at least 95 % of the resamplings for 3.
