# RESULTS: the token shuffle on the bench (experiment M of wgptq/LINES.md)
**M1 HOLDS on the blind second family (h2o-danube3-500m-base): on its 15 MLPs at 3 bits, shuffling takes back the whole gap or more, 1.29 to 3.67 for a line of .5. M2 is DEAD: at scale .25, I2/t differs by 48 % between coders for a line of 25 %.** All values measured on 8 WikiText-2 train windows of 1,024 tokens unless said; intervals are 95 % bootstraps over groups. Definitions, rules and forecast: PREDICT-M.md, hashed before any Danube number.

| line, Danube, MLPs, residual | numbers | verdict |
|---|---|---|
| M1 rounding 3 bits, scale .25 / 1 | 2.65 [1.84, 4.07] / 1.29 [1.15, 1.65] | above .5 with the whole interval |
| M1 GPTQ 3 bits, scale .25 / 1 | 3.67 [1.89, inf] / 1.69 [1.02, 1.94] | above .5 with the whole interval |
| M2 I2/t at .25: r3 3.13, r4 3.47, GPTQ3 4.64, 1 bit 3.60 | max/min 1.48 [1.39, 1.65] | dead. On the 0.6B 1.66 [1.53, 1.92] |

**What M1 does not say.** A share over 1 means the shuffled error forgets LESS than an isotropic one, so it is not neutral. The result depends on the sign given to it: with MINUS the other token's error the share falls to .33 and .26 at scale .25 (under the line), .69 and .55 at scale 1. This was not in the rule. Averaging the two signs ("balanced", declared in PREDICT-M.md as a second reading) gives 1.02 to 1.05 in the four cells.
**Where the overshoot comes from (extra run, post hoc, both models, 3 bits).** The inherited error has a part common to all tokens (4 to 17 % of its energy in MLPs), which a permutation keeps. With that token mean removed, the shuffled error behaves like an isotropic one for both signs: p 1.08 and 1.37 for 1.24 (Danube GPTQ, .25), .89 and 1.16 for 1.01 (rounding), 1.07 and 1.14 for 1.10 (0.6B rounding). The true d with its mean removed keeps its excess, and forgets faster still in 3 of the 4 model and coder pairs (Danube GPTQ 4.56 for 3.52).

## Medians of p in c = (1 + t)^(-p), residual
Groups behind each median: Danube 15 MLPs, 15 attention; 0.6B 27 and 27. r3, r4 grouped rounding; g3i0 grouped GPTQ 3 bits, independent; one1 the 1-bit container. t: median over tokens.
| model, coder | type | s | t | d | -d | other | -other | iso | share, other [95 %] | balanced |
|---|---|---|---|---|---|---|---|---|---|---|
| Danube r3 | MLP | 0.25 | 0.0142 | 2.71 | -0.64 | 0.19 | 1.95 | 1.01 | 2.65 [1.84, 4.07] | 1.02 |
| Danube r3 | MLP | 1 | 0.2270 | 1.75 | 0.37 | 0.83 | 1.18 | 0.99 | 1.29 [1.15, 1.65] | 1.02 |
| Danube r3 | att | 0.25 | 0.0156 | 2.99 | 0.58 | 0.26 | 2.78 | 1.44 | 3.35 [1.61, 8.96] | 0.91 |
| Danube r3 | att | 1 | 0.2495 | 1.92 | 1.23 | 1.29 | 1.85 | 1.49 | 1.56 [1.03, 2.13] | 0.87 |
| Danube g3i0 | MLP | 0.25 | 0.0075 | 3.52 | -1.06 | 0.08 | 2.69 | 1.24 | 3.67 [1.89, inf] | 1.03 |
| Danube g3i0 | MLP | 1 | 0.1201 | 1.97 | 0.53 | 0.84 | 1.49 | 1.19 | 1.69 [1.02, 1.94] | 1.05 |
| Danube g3i0 | att | 0.25 | 0.0081 | 3.35 | -0.24 | 0.28 | 3.17 | 1.45 | 2.98 [1.90, inf] | 0.96 |
| Danube g3i0 | att | 1 | 0.1298 | 1.95 | 1.02 | 1.22 | 1.78 | 1.50 | 1.79 [1.28, 2.23] | 1.01 |
| Danube r4 | MLP | 0.25 | 0.0030 | 2.46 | -0.49 | 0.46 | 1.74 | 1.04 | 1.94 [1.28, 3.83] | 1.02 |
| Danube r4 | MLP | 1 | 0.0479 | 1.41 | 0.54 | 0.88 | 1.21 | 1.03 | 1.52 [0.91, 1.93] | 1.05 |
| Danube r4 | att | 0.25 | 0.0033 | 2.83 | 0.35 | 0.91 | 2.28 | 1.46 | 1.70 [0.23, 5.01] | 0.95 |
| Danube r4 | att | 1 | 0.0525 | 1.78 | 1.28 | 1.41 | 1.74 | 1.52 | 1.46 [0.38, 2.32] | 0.86 |
| Danube one1 | MLP | 0.25 | 0.0210 | 7.54 | -4.29 | 1.46 | 0.70 | 1.12 | 0.86 [0.64, 1.19] | 1.00 |
| Danube one1 | MLP | 1 | 0.3353 | 4.17 | -0.61 | 1.17 | 0.90 | 1.04 | 0.91 [0.82, 1.05] | 1.01 |
| Danube one1 | att | 0.25 | 0.0218 | 5.66 | -2.08 | 0.71 | 2.64 | 1.36 | 1.46 [1.29, 2.08] | 0.84 |
| Danube one1 | att | 1 | 0.3484 | 3.39 | 0.27 | 1.62 | 1.52 | 1.38 | 0.82 [0.77, 0.95] | 0.87 |
| 0.6B r3 | MLP | 0.25 | 0.0145 | 5.64 | -2.63 | -0.07 | 2.51 | 1.10 | inf [2.51, inf] | 1.02 |
| 0.6B r3 | MLP | 1 | 0.2323 | 2.74 | -0.03 | 0.85 | 1.38 | 1.08 | 1.26 [1.17, 1.39] | 1.03 |
| 0.6B r3 | att | 0.25 | 0.0149 | 5.76 | -2.57 | 0.41 | 2.98 | 1.69 | 2.15 [1.37, inf] | 1.00 |
| 0.6B r3 | att | 1 | 0.2384 | 2.95 | 0.41 | 1.32 | 1.78 | 1.59 | 1.31 [1.11, 1.71] | 1.02 |
| 0.6B g3i0 | MLP | 0.25 | 0.0080 | 8.67 | -4.99 | 1.49 | 1.08 | 1.22 | 0.90 [0.68, 1.07] | 1.00 |
| 0.6B g3i0 | MLP | 1 | 0.1283 | 3.36 | 0.05 | 1.25 | 1.20 | 1.18 | 0.94 [0.79, 1.10] | 1.00 |
| 0.6B g3i0 | att | 0.25 | 0.0076 | 4.46 | 0.71 | 0.61 | 4.05 | 2.23 | 2.87 [1.40, 6.24] | 0.92 |
| 0.6B g3i0 | att | 1 | 0.1217 | 2.73 | 1.77 | 1.79 | 2.63 | 2.16 | 1.80 [0.98, 3.26] | 0.75 |
| 0.6B r4 | MLP | 0.25 | 0.0027 | 5.24 | -3.09 | -0.21 | 2.48 | 1.14 | inf [inf, inf] | 1.01 |
| 0.6B r4 | MLP | 1 | 0.0436 | 2.24 | -0.02 | 0.81 | 1.46 | 1.14 | 1.50 [1.37, 1.71] | 1.03 |
| 0.6B r4 | att | 0.25 | 0.0028 | 6.08 | -2.58 | 1.09 | 2.44 | 1.72 | 1.36 [1.06, 2.08] | 1.02 |
| 0.6B r4 | att | 1 | 0.0445 | 2.54 | 0.59 | 1.55 | 1.97 | 1.83 | 1.52 [1.07, 2.89] | 1.26 |
| 0.6B one1 | MLP | 0.25 | 0.0109 | 14.07 | -9.87 | 1.10 | 1.70 | 1.23 | 1.05 [0.83, 1.55] | 1.00 |
| 0.6B one1 | MLP | 1 | 0.1736 | 5.70 | -1.38 | 1.22 | 1.29 | 1.18 | 0.98 [0.94, 1.09] | 1.00 |
| 0.6B one1 | att | 0.25 | 0.0111 | 10.69 | -7.03 | -0.53 | 3.92 | 1.80 | inf [inf, inf] | 0.99 |
| 0.6B one1 | att | 1 | 0.1775 | 4.52 | -0.70 | 1.15 | 2.05 | 1.58 | 1.30 [1.20, 1.42] | 1.00 |
Facts beside the lines. On Danube p(d) is over p(iso) on 15 MLPs of 15 for every coder, and p(other) is under p(d) on 14 or 15. In attention the gap at 3 bits and scale 1 is smaller (.26 against .50 to .58 in ln p); shuffling takes it back too, with wide intervals. At 4 bits the MLP gap is smaller than at 3 bits (.32 at scale 1) but not gone. The 1-bit container has the largest gap (1.90 and 1.39). Raw errors give the same picture on MLPs (columns *_raw of groups.csv).

## Added by the main session after the 0.6B was read, secondary (wgptq/PREDICT-ODD.md)
Hash verified. The lines were frozen at 08:17:49; Danube's first number was computed after 08:24 (logs). Danube, 15 MLPs, scale .25, residual, medians. rho = c / sqrt(r2).
| coder | 1 - rho: d, -d, other, -other, iso | d over iso | r2 - 1: d, -d | odd part of c | even part | odd / even |
|---|---|---|---|---|---|---|
| r3 | .026 .021 .026 .026 .029 | .90 [.81, .92] | -.034, +.061 | .025 [.014, .029] | .016 [.010, .016] | 1.62 [1.14, 1.86] |
| g3i0 | .018 .016 .018 .018 .021 | .89 [.84, .92] | -.013, +.044 | .014 [.011, .019] | .009 [.007, .009] | 1.62 [1.32, 2.11] |
| one1 | .032 .019 .035 .035 .040 | .80 [.75, .84] | -.210, +.248 | .117 [.088, .131] | .023 [.020, .025] | 5.12 [4.40, 5.36] |
- **O1 holds** (.90 and .89, inside a factor 1.5). **O2 holds**, both coders. **O3 FAILS**: 1.62 on both for a line of 2 (r3's interval is under 2, GPTQ's reaches 2.11). **O4 holds** (.80, both signs right, 5.12, odd part .117 for r3's .025).
- By PREDICT-ODD's own rule, the odd energy effect at that size is the 0.6B's only for the two 3-bit coders (3.0 and 5.6 there). Its sign carries over, its weight does not.
- At scale 1 the reading weakens: r2 under d is over 1 for r3 and g3i0 on Danube (+.108, +.148), odd over even is .65 and .60, and for the 1-bit container 1 - rho under d is 1.52 times the isotropic one. All cells, attention and r4 included: odd_d.csv, odd_q.csv.

## What falls
- Kappa as a constant common to coders. On Danube the spread is GPTQ's (the other three are within 15 %); on the 0.6B it is not (4.36 to 6.48 without GPTQ). It also fails under -d, another token's error and isotropic.
- "The shuffled error is a neutral control": false as defined by the toy, because of the token mean. A clean control removes it.
- My forecast: M1 and M2 right (.92 and .85), but both GPTQ shares fall outside my 80 % ranges (1.69 for .70 to 1.30, 3.67 for .60 to 1.60). The two rounding shares and M2's spread are inside.

## Against the toy (0.6B, its own rounding, raw error, MLPs, scale 1; toy in brackets)
| bits | true d | another token | isotropic |
|---|---|---|---|
| 3 | 1.92 (2.01) | 1.10 (1.20) | 1.08 (1.07) |
| 4 | 1.43 (1.50) | .91 (1.04) | 1.16 (1.16) |
| 5 | 1.01 (1.13) | .69 (.92) | 1.20 (1.24) |
True d and isotropic within .12. Another token's error is lower here by .10, .13, .23, and at scale .25 by .48 at 3 bits (.79 for 1.27). Windows, their length (1,024 for 256) and the draws all differ; I did not test which matters. At 5 bits there is no positive gap, as in the toy.

## Deviations and choices
1. After seeing the 0.6B's first numbers: the rule for a median p(other) at or under 0 (share written inf), the balanced share, the odd over even column. After seeing Danube: the share by -other, and the runs without the token mean on Danube.
2. The explained part is fitted on 24 other train windows, not on the 8 read (laws.py fits on the law's 32).
3. GPTQ is independent, not sequential, since each group is read alone. The 1-bit weights were already on disk and were reused.
4. Danube is blind for this test, not virgin: synth/ had read 1-bit memories and joints on it.
5. The coordinator's request for the odd reading came at 08:18, before any Danube run. odd.py was written before Danube was read; facts.py and mean.py's use on Danube are post hoc.
6. Two draws of "other" and isotropic, one calibration seed, one container rate. The bootstrap is over groups only: no interval over windows.
7. Hashes are local, with no external timestamp.
Not done: second calibration seed, sequential GPTQ, a third family, a window bootstrap (per-window sums are saved in d/).
