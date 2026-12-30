# Tetra AutoQuant, pilot on Qwen3-0.6B-Base

2026-12-30. One calibration draw, 64 pilot windows, 300 ARC questions. **Every reading is provisional.** The confirmation lot was not opened. All numbers are *measured* unless labelled.

## 1. Verdict

1. **The automatic allocation finds the hand-made byte budget and beats the transposed recipe on text KL.** At 230.9 MB (3.099 b/param), one-matrix prices (S1) give 27.7 % less KL with any format per matrix, and 4.8 % less with the formats kernel 4E accepts. The recovery line passes in both categories.
2. **That gain does not reach ARC.** Against the recipe, S1 changes ARC KL by +7 % [-3, +18] and accuracy by -0.7 point [-7.3, +6.0] (free, rounded writer). Over 94 allocations, text KL and ARC KL rank with a correlation of .13. Every budgeted allocation sits at 20 to 41 % on ARC, against 62.0 % for the original and 25 % by chance: this instrument has little left to read there. **No claim of better quality can rest on text KL alone.**
3. **The cheapest good arm is S2, the gradient at the all-Tetra model.** It costs 26 s of selection against 1,362 s for S1. In the production category it is as good as S1 or better at all three budgets. In the free category it is better at the low budget, undetermined at mid (+3.8 %) and 17.5 % worse at the high one.
4. **S3, the clean-map slope, fails.** It is 18 to 55 % worse than S1 with the rounded writer. It overprices blocks 0 to 2.
5. **The law itself predicts exchanges well.** On 24 and 23 exchanges its misses match the assembled measurement with a correlation of .999 (free) and .996 (production). The exchanges repair S3 by 19 % and 17 %. In production the result beats S1 by 1.9 % at .21 of its selection cost. In the free category it stays 17 % behind S1.
6. **But the direct measurement of the same exchanges is cheaper here**: 253 s against 284 s, at equal quality by the 3 % margin. By its sealed clause, A2 says a direct measure replaces the law.
7. **GPTQ int4 is the wrong default in a mix.** It lowers the KL by 27 % when every matrix is int4, and raises it by 3.5 % on the hand recipe.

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
| A1b exchanges beat S3 | .10 | **Holds in both**: -19.2 % and -16.9 %. My odds were badly wrong. The gain repairs a defect of S3: in production S5 ends level with S2 (-0.1 % [-0.7, +0.6]), and in free 13.0 % behind it |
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
