# Tables of the v+o pilot

*Computed* (`tables.py`). q+k and MLP at the hand level in every block. Prices are differences against 480 channels: S1 and S2 in nat, the local ones in relative squared error of the block's output (SOLO: of the state after attention).

| block | S2vo | PAIRvo | FROZENvo | ORIGvo | SOLOvo | S1vo | PAIRvo, his normalisation |
|---|---|---|---|---|---|---|---|
| 0 | 720 | 720 | 720 | 720 | 720 | 720 | 720 |
| 1 | 480 | 480 | 480 | 480 | 720 | 480 | 720 |
| 2 | 480 | 600 | 480 | 480 | 600 | 360 | 600 |
| 3 | 480 | 720 | 600 | 600 | 600 | 480 | 600 |
| 4 | 720 | 720 | 600 | 720 | 720 | 600 | 720 |
| 5 | 480 | 720 | 600 | 600 | 600 | 480 | 600 |
| 6 | 600 | 600 | 600 | 600 | 600 | 480 | 600 |
| 7 | 720 | 720 | 720 | 600 | 720 | 360 | 720 |
| 8 | 360 | 480 | 480 | 480 | 480 | 360 | 480 |
| 9 | 480 | 600 | 600 | 480 | 600 | 480 | 600 |
| 10 | 480 | 600 | 600 | 480 | 600 | 480 | 600 |
| 11 | 360 | 480 | 480 | 480 | 480 | 480 | 480 |
| 12 | 360 | 360 | 360 | 360 | 360 | 360 | 360 |
| 13 | 360 | 360 | 360 | 480 | 360 | 360 | 360 |
| 14 | 360 | 360 | 360 | 360 | 360 | 360 | 360 |
| 15 | 360 | 360 | 480 | 480 | 360 | 480 | 360 |
| 16 | 360 | 360 | 360 | 480 | 360 | 360 | 360 |
| 17 | 360 | 360 | 480 | 480 | 360 | 600 | 360 |
| 18 | 480 | 360 | 480 | 480 | 360 | 480 | 360 |
| 19 | 480 | 480 | 480 | 480 | 480 | 480 | 480 |
| 20 | 600 | 360 | 480 | 480 | 360 | 480 | 360 |
| 21 | 360 | 480 | 480 | 480 | 480 | 480 | 480 |
| 22 | 480 | 360 | 360 | 360 | 360 | 480 | 360 |
| 23 | 360 | 360 | 360 | 360 | 360 | 360 | 360 |
| 24 | 360 | 360 | 360 | 360 | 360 | 600 | 360 |
| 25 | 600 | 360 | 360 | 360 | 360 | 600 | 360 |
| 26 | 600 | 360 | 360 | 360 | 360 | 600 | 360 |
| 27 | 600 | 360 | 360 | 360 | 360 | 600 | 360 |

| table | bits | builder's `--account-only` | blocks not at 480 | blocks not as S2vo |
|---|---|---|---|---|
| S2vo | 427,194,368 | cap 427198208 bits, unused 3840 | 19 | 0 |
| PAIRvo | 427,192,448 | cap 427198208 bits, unused 5760 | 23 | 14 |
| FROZENvo | 427,194,368 | cap 427198208 bits, unused 3840 | 18 | 15 |
| ORIGvo | 427,194,368 | cap 427198208 bits, unused 3840 | 14 | 15 |
| SOLOvo | 427,188,608 | cap 427198208 bits, unused 9600 | 24 | 15 |

Summed price of each allocation (row) under each price (column):

| | S2vo | PAIRvo | FROZENvo | ORIGvo | SOLOvo | S1vo | PAIRvo, his normalisation |
|---|---|---|---|---|---|---|---|
| S2vo | -0.08440 | -0.08343 | -0.05249 | -0.06919 | -0.12625 | -0.06067 | -0.08083 |
| PAIRvo | -0.05997 | -0.08757 | -0.05562 | -0.07386 | -0.13316 | -0.05079 | -0.08518 |
| FROZENvo | -0.06060 | -0.08695 | -0.05629 | -0.07430 | -0.13199 | -0.05538 | -0.08454 |
| ORIGvo | -0.05637 | -0.08615 | -0.05604 | -0.07459 | -0.13127 | -0.05567 | -0.08372 |
| SOLOvo | -0.05965 | -0.08753 | -0.05396 | -0.07267 | -0.13903 | -0.05139 | -0.08668 |
| S1vo | -0.05850 | -0.08004 | -0.04992 | -0.06566 | -0.12066 | -0.06649 | -0.07720 |
| PAIRvo, his normalisation | -0.05965 | -0.08753 | -0.05396 | -0.07267 | -0.13903 | -0.05139 | -0.08668 |

Spearman between prices: over the 84 cells (28 blocks x 360, 600, 720), then over the 28 blocks at each level:

| | cells | 360 | 600 | 720 |
|---|---|---|---|---|
| S2vo, PAIRvo | +0.86 | +0.51 | +0.40 | +0.42 |
| S2vo, FROZENvo | +0.86 | +0.53 | +0.49 | +0.49 |
| S2vo, ORIGvo | +0.86 | +0.48 | +0.42 | +0.42 |
| S2vo, SOLOvo | +0.83 | +0.49 | +0.31 | +0.32 |
| S2vo, S1vo | +0.85 | +0.43 | +0.44 | +0.41 |
| S2vo, PAIRvo, his normalisation | +0.85 | +0.52 | +0.35 | +0.38 |
| PAIRvo, FROZENvo | +0.97 | +0.99 | +0.90 | +0.87 |
| PAIRvo, ORIGvo | +0.98 | +0.97 | +0.90 | +0.88 |
| PAIRvo, SOLOvo | +0.98 | +0.97 | +0.94 | +0.94 |
| PAIRvo, S1vo | +0.80 | +0.24 | +0.07 | +0.15 |
| PAIRvo, PAIRvo, his normalisation | +0.99 | +1.00 | +0.97 | +0.99 |
| FROZENvo, ORIGvo | +0.99 | +0.98 | +0.97 | +0.97 |
| FROZENvo, SOLOvo | +0.93 | +0.98 | +0.74 | +0.72 |
| FROZENvo, S1vo | +0.79 | +0.27 | +0.14 | +0.14 |
| FROZENvo, PAIRvo, his normalisation | +0.95 | +0.99 | +0.79 | +0.78 |
| ORIGvo, SOLOvo | +0.95 | +0.99 | +0.78 | +0.78 |
| ORIGvo, S1vo | +0.78 | +0.20 | +0.09 | +0.12 |
| ORIGvo, PAIRvo, his normalisation | +0.96 | +0.96 | +0.80 | +0.80 |
| SOLOvo, S1vo | +0.77 | +0.21 | +0.01 | +0.07 |
| SOLOvo, PAIRvo, his normalisation | +0.99 | +0.97 | +0.96 | +0.95 |
| S1vo, PAIRvo, his normalisation | +0.79 | +0.25 | +0.07 | +0.16 |

Blocks of PAIRvo changed by resampling its 16 windows, 100 draws: least 0, median 2, most 3.

**Stop rule: builds to run.** PAIRvo and S2vo differ on 14 blocks (at least 5 wanted); under S2's own price PAIRvo is 0.0244 nat above S2vo (at least 0.010 wanted).
