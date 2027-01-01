# Tetra AutoQuant, pilot on Qwen3-0.6B-Base

2026-12-30. One calibration draw, 64 pilot windows, 300 ARC questions. **Every reading is provisional.** The confirmation lot was not opened. All numbers are *measured* unless labelled.

## 1. Verdict

1. **Recovery holds on text, provisionally.** At the recipe's bytes (230.9 MB, 3.099 b/param), one-matrix prices (S1) give 27.7 % less KL than the transposed recipe with any format per matrix, and 4.8 % less with the formats kernel 4E accepts.
2. **That gain does not reach ARC.** On 1,144 questions (post hoc), S1 in free has 9 % MORE ARC KL than the recipe [+4, +15] and the same accuracy (-1.5 points [-4.7, +1.8]). Over 94 allocations, text KL and ARC KL rank with a correlation of .13. The budgeted allocations sit at 24 to 43 % on ARC, against 63.2 % for the original and 25 % by chance. **No claim of better quality can rest on text KL alone.**
3. **S2, the gradient at the all-Tetra model, is the cheap arm to keep.** Selection takes 26 s against 1,362 s for S1. In production it is non-inferior to S1 or better at all three budgets. In free it is better at low, undetermined at mid (+3.8 %) and 17.5 % worse at high on text. On ARC the order at high is reversed: S2 39.6 %, S1 29.8 %.
4. **S3, the clean-map slope, fails** with the rounded writer: 18 to 55 % worse than S1 at every budget. The post hoc check points to the first token: it overprices blocks 0 and 1 through position 0.
5. **The law's exchanges help S3, and mostly by one fix.** They lower its KL by 19 % (free) and 17 % (production). One exchange out of 24 carries most of it: taking down of block 2 out of rounded int4. On the others the law ranks changes only moderately (correlation .5 to .7). Measuring the same exchanges directly is cheaper, in both categories.
6. **In production, the allocator mostly has to avoid that same matrix.** S1 beats the mean of the random sets by 4.5 to 17.7 %, but only by 2.3 to 5.8 % those that leave down of block 2 in Tetra (post hoc).
7. **The int4 writer should be chosen per matrix.** GPTQ int4 cuts the KL by 27 % when everything is int4, and raises it by 3.5 % on the recipe. Letting the knapsack pick the writer gives 3.7 to 18.0 % less KL than S1 at the same bytes (post hoc, same pilot windows).

## 2. Seal and gates

- Sealed on **Wed Dec 30 10:38:43 CET 2026**, before any price or pilot reading. `SEAL.sha256` = 75336aa38f55d49c60677c7a3ca12db8409bce2ffec0cbcc3d26cf060784d615.
- `DECISIONS.json` = 9c7df25b..., hashed 11:41:17. The recipe was read from `HISTORICAL.md` only after that (`HAND.json` = c83cd540..., 11:41:23). The pilot lot opened after both.

| gate | outcome |
|---|---|
| accountant = `rtbits` to the byte | PASS: 143,245,312 B of projections |
| Python int4 = served record | PASS: bit for bit on 56 matrices of the sealed instruct file |
| cached options = fresh encoding | PASS: block 5, 7 matrices, 3 options, bit for bit |
| assembled allocation = transformers model | PASS: difference 0.0 in log p. One matrix with the wrong option gives 1.54 |
| blindness | PASS: both mutants killed |
| closed lots | PASS: the mutant that opens them is caught |
| singles, gradient, law on 4 train windows, CPU and GPU | PASS |

## 3. Result at the hand budget, rounded writer

| 230.9 MB, KL in nats | free | production |
|---|---|---|
| transposed recipe (v and o in int4) | .6879 | .6879 |
| 8 random allocations, mean (best) | .9381 (.8170) | .7269 (.6708) |
| S1, one-matrix prices | **.4973** | .6550 |
| S2, gradient at all Tetra | .5162 | .6429 |
| S3, clean-map slope | .7216 | .7735 |
| S5, S3 + law exchanges (rule A) | .5833 | .6425 |
| S5m, S3 + measured exchanges (rule A) | .5921 | .6411 |

For scale: all Tetra 1.143 at 207.6 MB; all int4 .307 at 321.6 MB. The free S1 allocation puts int4 on 26 k, 25 v, 7 down, 3 up, 1 gate and 1 o. **Kernel 4E does not accept k in int4**, so most of the free gain is out of production's reach.

## 4. Lines against their sealed odds

| line | odds | provisional reading |
|---|---|---|
| A1 S5 wins over S1 | .45 | **Holds, in production only**: -1.9 % [-2.7, -1.1] at .21 of the cost. Free: +17.3 %, degraded |
| A1b exchanges beat S3 | .10 | **Holds in both**: -19.2 % and -16.9 %. My odds were badly wrong. It mostly undoes one bad choice of S3. In production S5 ends level with S2 (-0.1 % [-0.7, +0.6]), in free 13.0 % behind it |
| A2 law as good as direct measure | .70 | Non-inferior in both (free -1.5 %, production +0.2 %). **KILL by its cost clause**: S5 costs 284 s, S5m 253 s, and S5m is not worse by the margin (+1.5 % [+0.7, +2.3]; -0.2 %) |
| A3 total under .8 of S1 | .75 | **Holds**: .692 |
| A3b selection under .5 | .75 | **Holds**: .209 |
| A4 S1 non-inferior to all, everywhere | .40 | **Undetermined**: degraded nowhere, but S2 is ahead by 3.2 % [2.5, 3.9] in production, low; also open against S5B at production mid and S2 at free mid with the GPTQ writer |
| A4b S3 wins by low cost | .40 | **KILL**: degraded at all six budgets with the rounded writer, at two of six with GPTQ. Cost ratio .052 |
| A5 S1 beats random by 10 %, free | .75 | **Holds**: -42 to -50 % (rounded). In production only -4.5 to -17.7 % |
| A7 recovery | .85 | **Holds in both**: -27.7 % and -4.8 %. S2 and S5 also pass (secondary). S3 fails |
| A8 3 % better than the recipe, free | .65 | **Holds**: -27.7 % [-28.9, -26.5] |
| A9 S2 ahead of S1 at the low budget | .45 | **Holds, small**: -1.8 % [-2.4, -1.1]. The draw is not sampled |
| R1 rule A contains rule B | .60 | **Holds** on S3 prices: 29 of 31. On S1 prices it is 13 of 18 |
| W1 GPTQ int4 helps the recipe | .60 | **KILL**: +3.5 % [+2.4, +4.6] |
| A6, C1, C2 | | not run |

**S2 had no line of its own.** By the sealed winning rule it wins over S1 in production, with both writers, at .019 of the cost. It does not win in the free category.

**Ambiguity, rule A against rule B** (mid, S3 prices): 29 and 31 flags in free, 23 and 24 in production, 29 and 22 in common. The hybrids built on each end within .8 % of each other. Rule B is enough here. The two rules part when the prices are precise: on S1 prices, free, A flags 41 and B 18.

**Sealed numbers against measured**: all Tetra .9 / 1.143; recipe .7 / .688; all int4 rounded .24 / .307; all int4 GPTQ .15 / .223; S1 gain in free 8 % / 28 %, in production 4 % / 4.8 %; S3 selection 3.5 min / 1.2; S1 selection 27 min / 22.7; S2 selection 2 min / .4; flags of rule A 40 / 29, of rule B 30 / 31.

## 5. Costs

| arm, rounded writer | calibration s | encoding s | selection s | over S1 | total s | over S1 | peak GPU GB, own process |
|---|---|---|---|---|---|---|---|
| S1 | 224 | 1,907 | 1,362 | 1 | 3,492 | 1 | 10.8 |
| S2 | 224 | 1,907 | 26 | .019 | 2,157 | .618 | 12.6 |
| S3 | 224 | 1,907 | 71 | .052 | 2,201 | .630 | 17.5 |
| S5, rule A | 224 | 1,907 | 284 | .209 | 2,415 | .692 | 17.5 |
| S5m, rule A | 224 | 1,907 | 253 | .186 | 2,383 | .683 | 17.5 |

- These are the sealed definitions: hybrids averaged over the two categories, shared solve time divided by three.
- **Tetra encoding dominates**: 1,905 s of CPU at 6 threads. int4 costs 1.6 s rounded, 39 s with GPTQ. CPU peak 4.9 GB.
- One more budget: under .5 s for S1, S2 or S3; 182 to 223 s for the hybrids. One more model: the total again.
- The sealed clock's peak memory is wrong for S1 (21.5 GB): it reads the allocator's pool, which keeps the largest earlier stage. The column above was measured after the pilot, each method in its own process on 4 train windows.

### Raw times by category and budget (POST HOC table, clocks already on disk)

No average over categories, no division of the shared solve. Seconds. **Pricing runs once** and serves both categories and all three budgets. The three solves were timed together, so each arm's own solve is not recorded.

| category, budget | writer | S1 pricing | S2 pricing | S3 fit + pass | solve, S1 + S2 + S3 together | own solve of S1, S2 or S3 |
|---|---|---|---|---|---|---|
| free low | r | 1361.6 | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.091 | not recorded |
| free low | g | 682.7 for GPTQ, plus the Tetra half of 1361.6 (not recorded apart) | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.092 | not recorded |
| free mid | r | 1361.6 | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.165 | not recorded |
| free mid | g | 682.7 for GPTQ, plus the Tetra half of 1361.6 (not recorded apart) | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.189 | not recorded |
| free high | r | 1361.6 | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.459 | not recorded |
| free high | g | 682.7 for GPTQ, plus the Tetra half of 1361.6 (not recorded apart) | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.382 | not recorded |
| prod low | r | 1361.6 | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.034 | not recorded |
| prod low | g | 682.7 for GPTQ, plus the Tetra half of 1361.6 (not recorded apart) | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.033 | not recorded |
| prod mid | r | 1361.6 | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.053 | not recorded |
| prod mid | g | 682.7 for GPTQ, plus the Tetra half of 1361.6 (not recorded apart) | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.058 | not recorded |
| prod high | r | 1361.6 | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.094 | not recorded |
| prod high | g | 682.7 for GPTQ, plus the Tetra half of 1361.6 (not recorded apart) | 26.2 (both writers) | 7.7 + 63.1 (both writers) | 0.095 | not recorded |

| category, mid, rounded | exchange stage, s | with S3 pricing, s | over S1 pricing | against the direct measure, same rule |
|---|---|---|---|---|
| free S5A | 212.1 | 282.8 | 0.208 | +23.0 s |
| free S5mA | 189.0 | 259.8 | 0.191 |  |
| free S5B | 219.9 | 290.6 | 0.213 | +36.6 s |
| free S5mB | 183.2 | 254.0 | 0.187 |  |
| prod S5A | 214.9 | 285.6 | 0.210 | +39.8 s |
| prod S5mA | 175.1 | 245.8 | 0.181 |  |
| prod S5B | 225.7 | 296.4 | 0.218 | +43.9 s |
| prod S5mB | 181.8 | 252.6 | 0.185 |  |

**No arm wins on cost in one category and loses in the other.** S1 is the slowest and S2 the fastest in both. S5 takes longer than S5m in both, under both rules: by 23.0 and 36.6 s in free, 39.8 and 43.9 s in production. S5 and S5m were run at mid with the rounded writer only.

## 6. Post hoc checks (not sealed, they decide nothing)

**6.1 Law against measure.** My first reading was a correlation of .999 between the law's residuals and the measured ones. It was an artefact: both contain the same additive price. On the KL changes themselves:

| | exchanges | correlation | rank | without the largest | same sign | mean gap | mean change |
|---|---|---|---|---|---|---|---|
| free, rule A | 24 | .98 | .62 | .70 | .58 | .0059 | .0104 |
| production, rule A | 23 | .96 | .66 | .59 | .70 | .0112 | .0089 |

In production the law's error is larger than the average change it predicts.

**6.2 Why S3 fails.** 8 train windows, one matrix raised from Tetra to int4:

| matrix | slope, position 0 kept | slope, position 0 removed | measured, assembled |
|---|---|---|---|
| o, block 0 | -.239 | -.045 | -.032 |
| up, block 0 | -.083 | -.038 | -.021 |
| gate, block 1 | -.081 | -.012 | -.005 |
| o, block 1 | -.041 | -.010 | -.012 |
| down, block 2 | -.038 | -.018 | **+.170** |
| v, block 4 | -.119 | -.119 | -.064 |

Removing the first token brings blocks 0 and 1 near the measure. It does not fix down of block 2, where rounding to int4 HURTS. S2 prices that one at -.009, also the wrong sign. S1 prices it right (+.048).

**6.3 Writer as a third option of the knapsack.** Pilot windows already read, so exploratory:

| | S1 prices, 3 options, KL | against S1 rounded | S2 prices, 3 options, against S1 rounded |
|---|---|---|---|
| free low | .5710 | -3.7 % [-4.2, -3.1] | +3.7 % |
| free mid | .4784 | -3.8 % [-4.8, -2.8] | +10.0 % |
| free high | .2776 | -18.0 % [-19.2, -16.7] | +23.6 % |
| production low | .6756 | -5.8 % [-6.6, -5.0] | -3.3 % |
| production mid | .6123 | -6.5 % [-7.2, -5.8] | -2.4 % |
| production high | .5385 | -9.2 % [-10.1, -8.2] | -1.4 % |

At mid this is 30.5 % (free) and 11.0 % (production) under the recipe. The gradient cannot choose the writer.

**6.4 ARC, all 1,144 four-option questions.** Against the recipe with the rounded writer (28.0 %, ARC KL .503):

| allocation | ARC KL | against the recipe, % | accuracy % | against the recipe, points |
|---|---|---|---|---|
| ref/allT | 0.5284 | +5 [-0, +10] | 25.6 | -2.4 [-5.7, +1.0] |
| ref/all4 | 0.1835 | -64 [-67, -60] | 53.7 | +25.7 [+21.9, +29.4] |
| ref/all4g | 0.1658 | -67 [-70, -64] | 53.8 | +25.8 [+22.2, +29.5] |
| hand/mid/r | 0.5033 | +0 [+0, +0] | 28.0 | +0.0 [+0.0, +0.0] |
| hand/mid/g | 0.4412 | -12 [-16, -8] | 33.2 | +5.2 [+2.0, +8.5] |
| free/mid/r/S1 | 0.5486 | +9 [+4, +15] | 26.5 | -1.5 [-4.7, +1.8] |
| free/mid/r/S2 | 0.5101 | +1 [-4, +6] | 27.4 | -0.6 [-3.7, +2.6] |
| free/high/r/S1 | 0.5091 | +1 [-5, +7] | 29.8 | +1.8 [-1.5, +5.4] |
| free/high/r/S2 | 0.3338 | -34 [-37, -31] | 39.6 | +11.6 [+8.3, +15.0] |
| prod/mid/r/S1 | 0.4685 | -7 [-11, -3] | 28.0 | +0.0 [-3.2, +3.1] |
| prod/mid/r/S2 | 0.5539 | +10 [+5, +16] | 28.9 | +1.0 [-2.3, +4.3] |
| prod/high/r/S1 | 0.4986 | -1 [-5, +4] | 30.2 | +2.3 [-1.0, +5.5] |
| prod/high/r/S2 | 0.3414 | -32 [-35, -29] | 37.6 | +9.6 [+6.1, +13.1] |
| free/mid/r/S5A | 0.7411 | +47 [+40, +55] | 23.6 | -4.4 [-7.3, -1.4] |
| prod/mid/r/S5A | 0.5190 | +3 [-2, +9] | 28.9 | +1.0 [-2.3, +4.1] |
| free/mid/3-option S1 | 0.3957 | -21 [-25, -18] | 29.6 | +1.7 [-1.5, +4.9] |
| free/mid/3-option S2 | 0.4152 | -18 [-22, -13] | 30.6 | +2.6 [-0.7, +6.0] |
| free/high/3-option S1 | 0.4260 | -15 [-20, -11] | 33.0 | +5.1 [+1.7, +8.6] |
| free/high/3-option S2 | 0.2845 | -43 [-47, -40] | 42.7 | +14.8 [+11.1, +18.4] |
| prod/mid/3-option S1 | 0.7816 | +55 [+48, +64] | 24.6 | -3.4 [-6.3, -0.3] |
| prod/mid/3-option S2 | 0.4699 | -7 [-11, -2] | 30.9 | +3.0 [-0.3, +6.4] |
| prod/high/3-option S1 | 0.4477 | -11 [-15, -7] | 31.5 | +3.5 [+0.1, +7.0] |
| prod/high/3-option S2 | 0.3881 | -23 [-27, -19] | 36.6 | +8.7 [+4.9, +12.5] |

The 3-option S1 allocation at production mid has the lowest text KL of its budget and the highest ARC KL of this table (.782). The two readings disagree there outright.

## 7. What does not hold, and limits

- The text KL gain of S1 over the recipe is not a quality gain on ARC.
- S1 against random in production is close to a single veto.
- W1, A4b and A2's cost clause meet their KILL provisionally. A4 is open.
- One calibration draw. Differences under about 2 % (A9, A1 in production, A2) are inside what a new draw could move; the draw is not sampled.
- This is the 0.6B. All Tetra loses 1.14 nat here, so most budgets sit where ARC is near chance. The transposed recipe is the pattern v + o in int4, re-encoded on Base. It is not the historical file.

## 8. Departures

1. The pilot windows were read again after the pilot, for 6.3. Any line drawn from it needs the confirmation lot.
2. ARC was extended from 300 to 1,144 questions after the pilot. All had been read by an earlier experiment.
3. Peak memory was re-measured outside the sealed clock.
4. S1's cost with the GPTQ writer counts half of the joint Tetra + rounded pass. Its own time was not recorded.
5. S2 ran first and paid the GPU warm-up.

## 9. Frozen proposal for the confirmation lot (NOT opened)

`CONFIRM-PROPOSAL.json` holds the allocations, fixed from draw 0, to be re-encoded on draws 0, 1 and 2.

- **Judged by the sealed lines**, rounded writer: recipe, S1, S2, S3 at mid; S1 and S2 at low and high; the 8 random sets; S5 and S5m (rule A) at mid; the recipe with the GPTQ writer.
- **Needs a new line before opening**: S1 with three options, at all six budgets.
- **Not proposed**: S3 at the other budgets, rule B hybrids, S2 with three options.
- Cost (*estimated* from the pilot's clocks): two more encodings at 36 min of CPU each, and about 50 min of GPU for the 74 allocations on 64 windows and 3 draws.
- **Decision to take first**: which non-text reading decides beside the KL. ARC at these budgets has little range on the 0.6B.
- The allocations fixed from draw 0 test the choice, not the selection procedure. Testing the procedure needs prices on draws 1 and 2: 23 min of GPU a draw for S1 (34 with the GPTQ option), under 1 min for S2.

## 10. Files and time

GPU lock: 7,220 s in all (115 check, 6,004 pilot, 1,101 post hoc). Cost: 0 dollar. Everything is in `/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/`: `LINES.md`, `PREDICT.md`, `DESIGN-AMENDMENT-1.md`, `SEAL.sha256`, `bench.py`, `opt.py`, `analyze.py`, `d/run0/` (decisions, readings, `table.csv` with all 147 allocations), `gpu_seconds.txt`. Post hoc scripts: `peak.py`, `posthoc.py`, `mixwriter.py`, `post2.py`, `arc_read.py`, `exchange_read.py`, `times_posthoc.py`.

## 11. Full tables, as printed by the sealed `analyze.py`

Peak GPU in these tables is the contaminated reading of section 5. "8 random" gives the mean.

original: perplexity 13.88, ARC accuracy 62.0

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref/allT | 207,552,512 | 0 | 1.1432 | 51.98 | 42.14 | 0.5370 | 24.0 | 224 / 1907 / 0 | 0.0 |  |  |
| ref/all4 | 321,609,728 | 196 | 0.3066 | 72.16 | 18.48 | 0.1839 | 49.7 | 224 / 1907 / 0 | 0.0 |  |  |
| ref/all4g | 321,609,728 | 196 | 0.2233 | 76.81 | 16.88 | 0.1852 | 50.3 | 224 / 1945 / 0 | 0.0 |  |  |

**free, low, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/low/r/S1 | 218,871,808 | 42 | 0.5926 | 64.42 | 24.41 | 0.4510 | 30.7 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/low/r/S2 | 218,918,912 | 39 | 0.5821 | 64.54 | 24.01 | 0.4672 | 24.7 | 224 / 1907 / 26 | 14.9 | -1.8 [-2.4, -1.1] | lower |
| free/low/r/S3 | 218,845,184 | 28 | 0.7133 | 60.38 | 27.47 | 0.6485 | 25.3 | 224 / 1907 / 71 | 21.5 | +20.4 [+18.9, +21.9] | degraded |
| 8 random, mean | 218,818,560 (first) | | 1.0242 (min 0.9102, max 1.1210) | 54.43 | 37.44 | 0.5501 (4 sets) | | 224 / 1907 / 0 | | +72.8 [+70.1, +75.7] | degraded |

**free, low, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/low/g/S1 | 218,871,808 | 38 | 0.6928 | 61.67 | 26.83 | 0.4069 | 28.3 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/low/g/S2 | 218,918,912 | 39 | 0.6802 | 62.19 | 26.34 | 0.3924 | 33.3 | 224 / 1945 / 26 | 14.9 | -1.8 [-2.7, -0.9] | lower |
| free/low/g/S3 | 218,939,392 | 28 | 0.7526 | 59.76 | 28.35 | 0.4727 | 22.3 | 224 / 1945 / 71 | 21.5 | +8.6 [+7.3, +10.0] | degraded |
| 8 random, mean | 218,818,560 (first) | | 1.0177 (min 0.9343, max 1.0800) | 54.86 | 37.19 | 0.5490 (4 sets) | | 224 / 1945 / 0 | | +46.9 [+44.6, +49.1] | degraded |

**free, mid, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/mid/r/S1 | 230,803,456 | 63 | 0.4973 | 66.96 | 22.30 | 0.5332 | 27.3 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/mid/r/S2 | 230,850,560 | 58 | 0.5162 | 65.80 | 22.50 | 0.5088 | 25.7 | 224 / 1907 / 26 | 14.9 | +3.8 [+2.5, +5.2] | undetermined |
| free/mid/r/S3 | 230,877,184 | 50 | 0.7216 | 60.00 | 27.65 | 1.1636 | 21.0 | 224 / 1907 / 71 | 21.5 | +45.1 [+42.9, +47.4] | degraded |
| free/mid/r/S5A | 230,850,560 | 48 | 0.5833 | 63.77 | 24.14 | 0.7265 | 20.7 | 224 / 1907 / 284 | 21.5 | +17.3 [+15.4, +19.3] | degraded |
| free/mid/r/S5mA | 230,877,184 | 48 | 0.5921 | 63.63 | 24.30 | 0.6970 | 20.7 | 224 / 1907 / 253 | 21.5 | +19.1 [+17.2, +21.0] | degraded |
| free/mid/r/S5B | 230,803,456 | 49 | 0.5880 | 63.79 | 24.26 | 0.6879 | 22.0 | 224 / 1907 / 294 | 21.5 | +18.2 [+16.3, +20.3] | degraded |
| free/mid/r/S5mB | 230,877,184 | 50 | 0.5860 | 64.00 | 24.08 | 0.6707 | 21.3 | 224 / 1907 / 253 | 21.5 | +17.8 [+15.9, +19.9] | degraded |
| hand/mid/r | 230,891,520 | 56 | 0.6879 | 61.55 | 26.60 | 0.4993 | 28.0 | 224 / 1907 / 0 | 0.0 | +38.3 [+36.0, +40.7] | degraded |
| 8 random, mean | 230,729,728 (first) | | 0.9381 (min 0.8170, max 1.1728) | 56.32 | 34.47 | 0.5356 (4 sets) | | 224 / 1907 / 0 | | +88.6 [+85.5, +92.0] | degraded |

**free, mid, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/mid/g/S1 | 230,823,936 | 54 | 0.6094 | 63.58 | 24.88 | 0.5268 | 25.0 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/mid/g/S2 | 230,877,184 | 58 | 0.5930 | 63.94 | 24.28 | 0.4213 | 33.7 | 224 / 1945 / 26 | 14.9 | -2.7 [-4.1, -1.2] | lower |
| free/mid/g/S3 | 230,877,184 | 52 | 0.6020 | 63.89 | 24.58 | 0.4381 | 30.0 | 224 / 1945 / 71 | 21.5 | -1.2 [-2.5, +0.1] | non-inferior |
| hand/mid/g | 230,891,520 | 56 | 0.7117 | 60.72 | 27.48 | 0.4466 | 31.7 | 224 / 1945 / 0 | 0.0 | +16.8 [+14.8, +18.7] | degraded |
| 8 random, mean | 230,729,728 (first) | | 0.9078 (min 0.8370, max 1.0100) | 57.01 | 33.39 | 0.5381 (4 sets) | | 224 / 1945 / 0 | | +49.0 [+46.5, +51.3] | degraded |

**free, high, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/high/r/S1 | 264,581,120 | 107 | 0.3384 | 71.64 | 19.12 | 0.5172 | 28.0 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/high/r/S2 | 264,581,120 | 111 | 0.3976 | 70.09 | 20.12 | 0.3284 | 34.7 | 224 / 1907 / 26 | 14.9 | +17.5 [+14.5, +20.6] | degraded |
| free/high/r/S3 | 264,554,496 | 98 | 0.5255 | 64.85 | 22.99 | 0.5749 | 29.3 | 224 / 1907 / 71 | 21.5 | +55.3 [+51.8, +58.7] | degraded |
| 8 random, mean | 264,413,184 (first) | | 0.6790 (min 0.5479, max 0.8818) | 62.23 | 26.67 | 0.4433 (4 sets) | | 224 / 1907 / 0 | | +100.7 [+96.6, +104.5] | degraded |

**free, high, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/high/g/S1 | 264,534,016 | 104 | 0.3878 | 69.95 | 20.06 | 0.4764 | 30.3 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/high/g/S2 | 264,581,120 | 110 | 0.4208 | 69.76 | 20.48 | 0.3347 | 40.3 | 224 / 1945 / 26 | 14.9 | +8.5 [+5.9, +11.3] | degraded |
| free/high/g/S3 | 264,554,496 | 100 | 0.4315 | 68.63 | 20.87 | 0.3599 | 30.7 | 224 / 1945 / 71 | 21.5 | +11.3 [+8.7, +14.0] | degraded |
| 8 random, mean | 264,413,184 (first) | | 0.6104 (min 0.5222, max 0.7397) | 64.13 | 24.69 | 0.4619 (4 sets) | | 224 / 1945 / 0 | | +57.4 [+54.6, +60.3] | degraded |

**prod, low, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/low/r/S1 | 220,962,816 | 37 | 0.7175 | 60.47 | 27.53 | 0.6125 | 22.0 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/low/r/S2 | 220,962,816 | 37 | 0.6950 | 61.02 | 27.00 | 0.5263 | 29.0 | 224 / 1907 / 26 | 14.9 | -3.1 [-3.8, -2.4] | lower |
| prod/low/r/S3 | 220,962,816 | 37 | 0.8437 | 57.38 | 31.29 | 0.6900 | 24.7 | 224 / 1907 / 71 | 21.5 | +17.6 [+16.6, +18.7] | degraded |
| 8 random, mean | 220,962,816 (first) | | 0.7511 (min 0.7326, max 0.7694) | 60.02 | 28.46 | 0.4754 (4 sets) | | 224 / 1907 / 0 | | +4.7 [+4.0, +5.4] | degraded |

**prod, low, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/low/g/S1 | 220,962,816 | 37 | 0.7442 | 59.89 | 28.29 | 0.4741 | 27.3 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/low/g/S2 | 220,962,816 | 37 | 0.7380 | 60.28 | 28.21 | 0.4678 | 31.3 | 224 / 1945 / 26 | 14.9 | -0.8 [-1.4, -0.3] | lower |
| prod/low/g/S3 | 220,962,816 | 37 | 0.7386 | 60.13 | 28.20 | 0.7205 | 27.0 | 224 / 1945 / 71 | 21.5 | -0.8 [-1.4, -0.1] | lower |
| 8 random, mean | 220,962,816 (first) | | 0.7663 (min 0.7560, max 0.7741) | 59.64 | 28.99 | 0.5312 (4 sets) | | 224 / 1945 / 0 | | +3.0 [+2.3, +3.7] | undetermined |

**prod, mid, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/mid/r/S1 | 230,696,960 | 47 | 0.6550 | 61.76 | 25.98 | 0.4656 | 31.3 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/mid/r/S2 | 230,817,792 | 51 | 0.6429 | 62.66 | 25.65 | 0.5462 | 33.0 | 224 / 1907 / 26 | 14.9 | -1.8 [-2.6, -1.0] | lower |
| prod/mid/r/S3 | 230,864,896 | 50 | 0.7735 | 59.06 | 29.25 | 0.6696 | 21.7 | 224 / 1907 / 71 | 21.5 | +18.1 [+16.9, +19.3] | degraded |
| prod/mid/r/S5A | 230,864,896 | 50 | 0.6425 | 62.63 | 25.72 | 0.5027 | 29.7 | 224 / 1907 / 284 | 21.5 | -1.9 [-2.7, -1.1] | lower |
| prod/mid/r/S5mA | 230,864,896 | 50 | 0.6411 | 62.23 | 25.68 | 0.5132 | 30.0 | 224 / 1907 / 253 | 21.5 | -2.1 [-2.8, -1.4] | lower |
| prod/mid/r/S5B | 230,864,896 | 50 | 0.6395 | 62.65 | 25.65 | 0.5872 | 27.0 | 224 / 1907 / 294 | 21.5 | -2.4 [-3.0, -1.7] | lower |
| prod/mid/r/S5mB | 230,864,896 | 50 | 0.6418 | 62.12 | 25.71 | 0.4099 | 32.7 | 224 / 1907 / 253 | 21.5 | -2.0 [-2.8, -1.2] | lower |
| hand/mid/r | 230,891,520 | 56 | 0.6879 | 61.55 | 26.60 | 0.4993 | 28.0 | 224 / 1907 / 0 | 0.0 | +5.0 [+3.8, +6.3] | degraded |
| 8 random, mean | 230,864,896 (first) | | 0.7269 (min 0.6708, max 0.8240) | 60.33 | 27.72 | 0.4435 (4 sets) | | 224 / 1907 / 0 | | +11.0 [+10.1, +11.9] | degraded |

**prod, mid, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/mid/g/S1 | 230,696,960 | 47 | 0.6700 | 61.13 | 26.53 | 0.6386 | 26.3 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/mid/g/S2 | 230,864,896 | 50 | 0.6691 | 62.21 | 26.35 | 0.5146 | 33.3 | 224 / 1945 / 26 | 14.9 | -0.1 [-1.0, +0.8] | non-inferior |
| prod/mid/g/S3 | 230,864,896 | 50 | 0.6714 | 61.74 | 26.51 | 0.6205 | 26.7 | 224 / 1945 / 71 | 21.5 | +0.2 [-0.6, +1.0] | non-inferior |
| hand/mid/g | 230,891,520 | 56 | 0.7117 | 60.72 | 27.48 | 0.4466 | 31.7 | 224 / 1945 / 0 | 0.0 | +6.2 [+4.8, +7.6] | degraded |
| 8 random, mean | 230,864,896 (first) | | 0.7017 (min 0.6853, max 0.7098) | 61.14 | 27.16 | 0.4736 (4 sets) | | 224 / 1945 / 0 | | +4.7 [+3.9, +5.6] | degraded |

**prod, high, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/high/r/S1 | 243,193,856 | 64 | 0.5929 | 63.43 | 24.30 | 0.4658 | 30.3 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/high/r/S2 | 243,314,688 | 68 | 0.5922 | 64.06 | 24.28 | 0.3312 | 38.7 | 224 / 1907 / 26 | 14.9 | -0.1 [-0.8, +0.6] | non-inferior |
| prod/high/r/S3 | 243,314,688 | 68 | 0.7170 | 60.42 | 27.75 | 0.4214 | 30.7 | 224 / 1907 / 71 | 21.5 | +20.9 [+19.5, +22.4] | degraded |
| 8 random, mean | 243,314,688 (first) | | 0.7199 (min 0.6047, max 0.7852) | 59.96 | 27.61 | 0.4702 (4 sets) | | 224 / 1907 / 0 | | +21.4 [+20.3, +22.6] | degraded |

**prod, high, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/high/g/S1 | 243,193,856 | 64 | 0.5973 | 64.09 | 24.54 | 0.5388 | 35.7 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/high/g/S2 | 243,314,688 | 68 | 0.6068 | 63.86 | 24.69 | 0.5157 | 33.3 | 224 / 1945 / 26 | 14.9 | +1.6 [+0.8, +2.4] | non-inferior |
| prod/high/g/S3 | 243,314,688 | 68 | 0.6115 | 63.19 | 24.91 | 0.6992 | 33.0 | 224 / 1945 / 71 | 21.5 | +2.4 [+1.7, +3.1] | undetermined |
| 8 random, mean | 243,314,688 (first) | | 0.6249 (min 0.6120, max 0.6403) | 62.95 | 25.18 | 0.5900 (4 sets) | | 224 / 1945 / 0 | | +4.6 [+3.9, +5.3] | degraded |
