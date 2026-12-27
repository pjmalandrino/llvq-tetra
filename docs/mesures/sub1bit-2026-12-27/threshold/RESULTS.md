# RESULTS: contraction against growth on a third family, SmolLM2-360M
**T2 and T6 hold, so the frozen "dead" clause does not fire. T5 fails by the point on one cell of eight (its rank clause holds, .83 for .7) and the bootstrap does not decide it.** Measured 2026-12-27, 12:15 to 12:32, Mac GPU, 0 dollar, on 8 WikiText-2 train windows of 1,024 tokens, 31 MLPs and 31 attentions. Frozen lines: wgptq/LINES-THRESHOLD.md and addenda 1 to 3. Pinned choices, verdict rule and my forecast: PREDICT-T.md, hashed at 12:13:46, before any number of this run on this model.

Rule: a verdict is by the point; "not decided" is added when 10 to 90 % of 10,000 bootstrap draws over blocks satisfy the line. Raw error, scale .25 unless said. L odd part, Q even part of the energy change, a_c = -.25 L/Q. Brackets: 95 % intervals.

| line | verdict | numbers | draws holding | my odds |
|---|---|---|---|---|
| T1 scaling | **holds** | 7 cells of 8 (line 6). Out: rounding 3 attention, L(1)/L(.25) 2.49 for 2.5 | 1.00 | .80 |
| T2 order of a_c | **holds** | 1 bit > rounding 3 > GPTQ 3: MLP 1.69, 1.16, .63; attention 1.30, .74, .17 | .99 | .65 |
| T3 values, MLP | **holds** | 1.69 (over 1.2), .63 (under .8), 1.16 (.5 to 1.6) | 1.00 | .70 |
| T4 rounding 4 over 3 | **fails by the point, not decided** | MLP 1.03 [.86, 1.59]; attention 2.36 [.92, 3.45] for a limit of 2 | .26 | .75 |
| T5 crossover names the regime | **fails by the point, not decided** | rank .83 [.68, .97] holds; bands fail on rounding 4 attention: a_c 1.74, 19 of 31 contract (.61 for 2/3) | .43 | .55 |
| T6 L(1) < 0, MLP | **holds** | 29, 27, 31, 31 of 31 (rounding 4, rounding 3, GPTQ 3, 1 bit) | 1.00 | .85 |
| T7 link with the assembly | **holds** | 1 bit 1.47 [1.35, 1.64] with r2 .44; GPTQ 3 .55 [.39, .63] with 1.16 | 1.00 | .85 |
| X1 nine MLP cells negative | **holds** | L/t from -10.6 to -34.3 | 1.00 | .90 |
| X2 1 bit upstream contracts most | **holds** | in the three columns | 1.00 | .85 |
| X3 near rank one | **holds** | .9997, for the weak reason of addendum 2 (the mean carries 90 %) | 1.00 | .85 |
| X3b interaction under 20 % | **holds** | .037 [.022, .073] of the centred sum of squares | 1.00 | .65 |
| X4 downstream over upstream | **fails** | upstream .546, downstream .417 | .06 | .30 |
| X5 additivity | **holds** | gap .001 to .008 on MLPs for a line of .20 | 1.00 | .90 |
| X6 own part contracts | **fails** | 7 cells of 8 at 30 or 31 of 31; GPTQ attention 16 of 31 | .05 | .50 |
| X7 order of R, gate and up | **holds** | GPTQ 3 6.94, rounding 3 2.47, 1 bit 2.24 [2.14, 2.57] | .97 | .75 |
| X8 R under 1 at 1 bit | **fails** | 2.24; the GPTQ half holds (6.94 for 1.5) | .00 | .45 |
| X9 matrix a_c against group a_c | **holds** | rank .98 [.59, .99], 20 cells | .97 | .45 |

## The eight cells, raw error
| coder | group | t | a_c | r2(d) < 1 at scale 1 | Q(1)/Q(.25) | L(1)/L(.25) | L, Q in % at .25 | at 1 | residual: a_c, r2(d) < 1 |
|---|---|---|---|---|---|---|---|---|---|
| rounding 4 | MLP | .027 | 1.19 [1.07, 1.30] | 23 | 15.9 | 3.89 | -2.1, +.4 | -8.1, +7.1 | .91, 8 |
| rounding 4 | att | .025 | 1.74 [.73, 2.04] | 19 | 16.1 | 3.94 | -1.3, +.3 | -5.1, +4.4 | 1.13, 19 |
| rounding 3 | MLP | .230 | 1.16 [.81, 1.31] | 18 | 13.4 | 3.31 | -20.6, +4.0 | -64.7, +52.8 | 1.01, 16 |
| rounding 3 | att | .217 | .74 [.52, 1.03] | 10 | 16.1 | 2.49 | -15.1, +4.8 | -32.8, +61.4 | .61, 10 |
| GPTQ 3 | MLP | .091 | .63 [.62, .68] | 5 | 16.0 | 3.79 | -10.0, +3.4 | -35.4, +49.6 | .70, 5 |
| GPTQ 3 | att | .083 | .17 [-.39, .28] | 3 | 16.1 | 3.07 | -.2, +.5 | -1.4, +8.2 | .60, 1 |
| 1 bit | MLP | .182 | 1.69 [1.50, 1.89] | 31 | 14.5 | 3.55 | -37.4, +4.9 | -130.5, +71.4 | 1.86, 31 |
| 1 bit | att | .172 | 1.30 [1.19, 1.41] | 20 | 16.7 | 3.44 | -25.1, +5.5 | -86.5, +86.6 | 1.37, 25 |

t at scale 1. Ratios are medians of per-group ratios. a_c leaves out groups with Q(.25) at or under 0: 1 on rounding 4 MLP, 6 on GPTQ attention.
On the RESIDUAL (beside, not the frozen reading): T1 holds on 8 cells, T2, T4 and T5 hold by the point but are not decided (.56, .76, .67 of draws), T3, T6, T7 hold, X5 and X6 hold.

## Common and own part of d
- L(d) = L(common) + L(own) within 2 % in every cell: at scale .25 L is linear in d.
- The part common to a window holds 12 to 28 % of the energy of d. On MLPs it adds little. In attention it EXPANDS the error in median, for the four coders (+.4 to +7.8 %), and the own part contracts it (-2.6, -21.0, -36.2 %), except under GPTQ (own -.003 %, 16 of 31).
- The cancellation seen on the 0.6B for GPTQ attention (common up, own down) is therefore not found here on the raw error: the own part itself is null. On the residual it is negative on 31 of 31.

## Cross-coder, -L(.25)/t, median over groups (rows: who made d; columns: who coded the group)
| MLP | r3 | GPTQ 3 | 1 bit | | attention | r3 | GPTQ 3 | 1 bit |
|---|---|---|---|---|---|---|---|---|
| from r3 | 14.3 | 21.7 | 23.1 | | from r3 | 12.0 | 3.4 | 20.7 |
| from GPTQ 3 | 10.6 | 17.4 | 18.3 | | from GPTQ 3 | 11.3 | .6 | 20.8 |
| from 1 bit | 19.1 | 31.0 | 34.3 | | from 1 bit | 7.8 | 5.6 | 27.3 |

| share of the centred sum of squares | upstream | downstream | interaction |
|---|---|---|---|
| MLP, matrix of medians | .546 | .417 | .037 |
| MLP, block by block, median (range) | .60 (.18 to .93) | .32 (.04 to .75) | .04 (.03 to .20) |
| attention, matrix of medians | .017 | .921 | .063 |
| attention, block by block, median (range) | .09 (0 to .71) | .81 (.03 to .97) | .07 (.02 to .31) |

The mean mu carries .90 (MLP) and .67 (attention) of the whole sum of squares. So upstream and downstream act almost additively. In MLPs both count; in attention nearly only the coder of the group does (X4's reading holds there, 1.00 of draws; X2 fails).

## One matrix alone
| median R / a_c | q | k | v | gate | up | group a_c, att / MLP |
|---|---|---|---|---|---|---|
| rounding 4 | 1.18 / 3.17 | 1.19 / 3.88 | 1.40 / 2.68 | 2.75 / 1.01 | 2.74 / 1.05 | 1.74 / 1.19 |
| rounding 3 | 1.25 / .82 | 1.27 / .88 | 1.89 / .85 | 2.46 / .98 | 2.48 / .99 | .74 / 1.16 |
| GPTQ 3 | 7.53 / .43 | 7.63 / .42 | 7.32 / .43 | 6.98 / .46 | 6.92 / .46 | .17 / .63 |
| 1 bit | 4.65 / 1.24 | 4.00 / 1.47 | 2.45 / 1.73 | 1.91 / 2.77 | 3.27 / 1.57 | 1.30 / 1.69 |

- X9's rank rests on 8 distinct group values, and the matrix a_c drops blocks with no positive even term (up to 14 of 31 for q under rounding 3).
- R alone does not give the regime: the 1-bit container contracts with R over 1. Its error reads the displacement more than the signal, and the odd term outweighs that.

## Post hoc, after reading SmolLM2 (not lines)
- Group by group, "a_c over 1 at scale .25" agrees with "r2(d) under 1 at scale 1" on 227 groups of 241 (those with Q > 0). This says that two terms extrapolate over a factor 4 in scale. It is not an independent prediction: both readings use the same group and the same d.
- Matrix a_c against group a_c across blocks, inside one coder: rank .55 to .83 on MLPs, .14 to .73 in attention. X9's .98 is mostly between coders.
- Rounding 4 attention, the cell that breaks T4 and T5, mixes two populations: blocks 2 to 19 and 21 contract, blocks 20 and 22 to 31 (and block 1) grow. A median is a poor summary there.

## What falls
- T4 as a general rule: "the crossover belongs to the coder type, not the level" stands on MLPs (1.03), not in attention.
- T5's band at 1.5. The rank carries over; that threshold on medians does not.
- "The token's own part always contracts" (X6), on the raw error of GPTQ attention.
- "A 1-bit error reads the signal more than the displacement" (X8).

## Deviations and limits
1. T7's assembled 1-bit value (.44) is a .5 b/w container; ours is 1.0 b/w (theory/untrained/smol1.0, MLP neurons, attention product, 12 calibration windows whose overlap with the 32 used here was not checked).
2. My X odds were set after exercising the code on 8 Danube groups. Main session odds: X1 .75, X2 .55, X3 .50, X3b .45, X4 .60, X5 .70, X6 .75, X7 .60, X8 .45, X9 .40.
3. T and X lines ran in the same passes, not in the order of priority; nothing was cut.
4. SmolLM2 is not virgin: the duel read its memories and joints under the law's displacement.
5. The groups of one coder share one inherited error, so the bootstrap over blocks is too optimistic. No interval over windows, one calibration seed, one draw of each container. Hashes are local.
