# Composability: what sets joint damage over the sum of the parts (2026-12-27)
Labels: measured / computed / derived / conjecture. Factor = KL of the assembly / sum of the single-group KLs. Block 0's attention is left original unless "included" is written. One coder seed everywhere.

## Verdict
1. The factor is not a property of a format. The same 4-bit rounding gives 2.4 to 2.5 on Qwen3-0.6B, .67 on Pleias-350m and .95 on a random network (measured).
2. My predictor from single-group readings held on the held-out Qwen3-1.7B (+10 %) and failed on the other held-out arm (+105 %, announced) and on the two arms run for it (+229 %, +58 %). It is REFUTED as a tool.
3. What it was built on holds as an explanation of the development arms. Damage carried forward grows with the lost response; the coded groups' answer falls with it. The two nearly cancel when each coded output is a least-squares projection of the true one.
4. Sequential calibration works through that same place, the answer to inherited error. On four pairs of arms it lowers the joint by 3 to 24 % while raising the sum of singles by 19 to 30 %.
5. So do not optimise the factor. Judge the assembled damage. The factor is a diagnosis: far above 1, something systematic is left in the errors.

## 1. The table
298 factors, calc/table.csv, built by calc/table.py from files on disk (no model run). Below: sum / joint / **factor**, in nats (measured). Not below: 80 "one block in four" sets, the MLP-only rows of the seven kinds, signs drawn, errors moved, errors confined to some positions.
| error | Qwen3-0.6B | Pleias-350m | SmolLM2-360M | Danube3-500m |
|---|---|---|---|---|
| coded neurons 1b | 1.07 / 1.17 / **1.10** | 1.17 / 1.64 / **1.40** | 1.76 / 1.94 / **1.10** | 2.14 / 1.70 / **0.80** |
| coded products 1b | 1.68 / 1.93 / **1.15** | 1.88 / 2.44 / **1.30** | - | 2.84 / 2.75 / **0.97** |
| half deleted, refit | 1.06 / 1.44 / **1.35** | 1.17 / 1.91 / **1.63** | 1.76 / 2.49 / **1.41** | 2.35 / 2.27 / **0.96** |
| weight noise, refit | 1.07 / 1.30 / **1.22** | 1.18 / 1.71 / **1.45** | 1.76 / 2.38 / **1.35** | 2.14 / 2.14 / **1.00** |
| half deleted | 1.07 / 1.59 / **1.49** | 1.18 / 2.39 / **2.04** | 1.76 / 3.60 / **2.04** | 2.14 / 2.72 / **1.27** |
| weight noise | 1.07 / 1.84 / **1.73** | 1.18 / 2.20 / **1.87** | 1.76 / 4.15 / **2.35** | 2.14 / 2.95 / **1.38** |
| mirror | 1.07 / 3.12 / **2.93** | 1.17 / 4.86 / **4.14** | 1.76 / 4.83 / **2.74** | 2.14 / 5.65 / **2.64** |

| arm | sum / joint / factor |
|---|---|
| Qwen3-0.6B, rounding 2 bits, all | 4.44 / 11.02 / **2.48** |
| Qwen3-0.6B, rounding 3 bits, all | 1.41 / 5.76 / **4.09** |
| Qwen3-0.6B, rounding 4 bits, all | 0.37 / 0.93 / **2.52** |
| Qwen3-0.6B, GPTQ 3b MLP + rounding 3b attention, all | 1.12 / 2.38 / **2.12** |
| Qwen3-0.6B, sequential refit (damaged stream), neurons, all | 1.30 / 1.14 / **0.87** |
| Qwen3-0.6B, sequential refit (damaged stream), product, all | 1.99 / 1.59 / **0.80** |
| Qwen3-0.6B, refit on the original stream, neurons, all | 1.06 / 1.16 / **1.09** |
| Qwen3-0.6B, refit on the original stream, product, all | 1.68 / 1.93 / **1.15** |
| Qwen3-0.6B, sequential refit, half the columns, product, all | 2.00 / 1.73 / **0.87** |
| Pleias-350m, sequential refit (damaged stream), neurons, all | 1.50 / 1.47 / **0.98** |
| Pleias-350m, sequential refit (damaged stream), product, all | 2.44 / 1.85 / **0.76** |
| Pleias-350m, sequential refit, half the columns, product, all | 2.49 / 2.04 / **0.82** |
| Qwen3-0.6B, coded neurons 1b, all, block 0 attention included | 1.43 / 1.77 / **1.24** |
| Qwen3-0.6B, coded neurons 1b, MLP | 0.82 / 0.77 / **0.95** |
| Qwen3-0.6B, coded neurons 1b, attention, block 0 included | 0.61 / 1.13 / **1.85** |
| SmolLM2-360M, coded neurons 1b, all, block 0 attention included | 1.67 / 1.99 / **1.20** |
| SmolLM2-360M, coded neurons 1b, MLP | 1.29 / 1.31 / **1.01** |
| SmolLM2-360M, coded neurons 1b, attention, block 0 included | 0.38 / 0.80 / **2.12** |
| Qwen3-1.7B, coded neurons 1b, all, block 0 attention included | 1.22 / 1.72 / **1.41** |
| Qwen3-1.7B, coded neurons 1b, MLP | 0.82 / 0.94 / **1.14** |
| Qwen3-1.7B, coded neurons 1b, attention, block 0 included | 0.41 / 0.82 / **2.03** |
| Pleias-350m, coded neurons 1b, all, block 0 attention included | 1.31 / 1.66 / **1.27** |
| Pleias-350m, coded neurons 1b, MLP | 0.95 / 1.06 / **1.12** |
| Pleias-350m, coded neurons 1b, attention, block 0 included | 0.36 / 0.58 / **1.62** |
| Pleias-350m, coded products 1b, all, block 0 attention included | 2.12 / 2.54 / **1.20** |
| Pleias-350m, coded products 1b, MLP | 1.76 / 2.05 / **1.16** |
| Pleias-350m, coded products 1b, attention, block 0 included | 0.36 / 0.58 / **1.62** |
| Llama-3.2-1B, coded neurons 1b, all, block 0 attention included | 1.31 / 1.74 / **1.33** |
| Llama-3.2-1B, coded neurons 1b, MLP | 1.00 / 1.08 / **1.08** |
| Llama-3.2-1B, coded neurons 1b, attention, block 0 included | 0.30 / 0.67 / **2.19** |
| 0.6B random twin G, deletion, all | 0.43 / 0.25 / **0.59** |
| 0.6B random twin G, noise, all | 0.26 / 0.18 / **0.68** |
| 0.6B random twin S, noise, all | 148.64 / 7.96 / **0.05** |
| 0.6B random twin G, rounding 2 bits, all | 0.33 / 0.22 / **0.66** |
| 0.6B random twin G, rounding 3 bits, all | 0.11 / 0.09 / **0.85** |
| 0.6B random twin G, rounding 4 bits, all | 0.03 / 0.03 / **0.95** |
| Pleias-350m, rounding 4 bits (this note, 4 train windows), all | 0.83 / 0.55 / **0.67** |
| Pleias-350m, rounding 3 bits (this note, 4 train windows), all | 2.91 / 4.41 / **1.51** |
| Qwen3-0.6B, rounding 3 bits (this note, 4 train windows), all | 1.69 / 6.93 / **4.11** |
| Qwen3-0.6B, rounding 3 bits, key of 0 exact (this note, 4 train windows), all | 1.10 / 6.51 / **5.91** |
| Qwen3-0.6B, rounding 4 bits (this note, 4 train windows), all | 0.44 / 1.05 / **2.41** |
| Qwen3-0.6B, rounding 4 bits, key of 0 exact (this note, 4 train windows), all | 0.35 / 0.77 / **2.23** |
| Qwen3-0.6B, GPTQ 3 bits everywhere (this note, 4 train windows), all | 1.44 / 2.28 / **1.58** |
| Qwen3-0.6B, GPTQ 3 bits, key of 0 exact (this note, 4 train windows), all | 0.73 / 1.06 / **1.44** |
| Qwen3-0.6B, GPTQ 3 bits, k and v weighted at 0 (this note, 4 train windows), all | 0.52 / 0.68 / **1.30** |

Damage level and format are still mixed here except in the seven kinds, whose single-group damages were matched (products excepted).
KEY OF 0 and GPTQ rows are 4 train windows; the others validation, 8 windows (4 for the "included" rows).

## 2. What sets it
Exact split (theory7b): factor = TRANSPORT (sources carried by the original network / sum of singles) x RESPONSE (assembly / that). 23 arms on three models, rtn2 left out (calc/account.log).
- LOST RESPONSE AGAINST RESIDUAL. Let q = -<e,g>/|g|^2 (response lost), e2 = |e|^2/|g|^2. Spearman of q with transport +.87, with response -.92, with the factor -.61 (computed). Losing response makes the sources add up along the stream, and makes the coded groups answer less to what they inherit. Examples: raw deletion 7.3 x .20, coded neurons 3.4 x .32, mirror 1.8 x 1.6 on the 0.6B.
- THE CENTROID CONDITION. delta = e2 - q = <e, coded output>/|g|^2 is 0 for a least-squares projection. |delta| ranks the factor at .80. This refines point 146's finding ("orthogonal to the output", .82 and .75), it is not new. Why it should be the balance point: at delta = 0 the coded group's energy falls by exactly the energy of its error (derived); that this makes the two effects cancel is a conjecture.
- LEVEL AND NUMBER OF GROUPS. With one block in four coded, the median ln(factor) is .10, against .39 for the whole: 5.4 times less in sum for 4 times fewer groups (measured). Across formats the level alone says nothing (Spearman -.07). Inside one format it is strong: scaling every error of 4-bit rounding on the 0.6B so that it loses 15 % (MLP) to 39 % (attention) of its energy takes the joint from 1.049 to .434 (measured).
- ATTENTION AGAINST MLP. Rounding, 0.6B, 4 bits: MLP alone 1.70, attention alone 1.07, all 2.41; the assembly is 1.76 times the two joints added. At 3 bits 2.17, 1.50, 4.11 and 2.35. Ordinary GPTQ: 1.25, 1.25, 1.58 and 1.27; with the corrected k and v 1.25, 1.25, 1.30 and 1.04 (measured, post.log). So much of the excess of rounding is attention AND MLP together. The 1-bit containers go the other way: MLP .93 to 1.23, attention with block 0 1.6 to 2.2.
- DEPTH (exact ledger, coded neurons and products, two models). Fresh damage is spread evenly over depth. The answer is not: it repays 5 to 32 % of the fresh damage in the first third and 45 to 72 % in the last (measured by synth, summed here). There is no ledger for ordinary quantizers, so nothing is said on their depth.
- THE CONSTANT PART OF THE ERROR (post hoc, then tested). Share of a group's error that is the same vector at every token, medians attention, MLP: rounding .39, .15; GPTQ .35, .02; corrected GPTQ .16, .02; the least-squares-fitted 1-bit MLPs .01; raw noise .14 and raw deletion .08 (MLP). Removing it from 4-bit rounding on the 0.6B: joint 1.049 to .448, sum .436 to .304, factor 2.41 to 1.47 (measured).
  Frozen test on three other models at 4 bits (PREDICT-BIAS.md), joint after / before: SmolLM2 .70, Qwen3-1.7B .70, Pleias 1.39 (one window at 2.96, the others .77 to .87); Pleias at 3 bits .50. B1 HELD (2 of 3), B3 HELD. B2 REFUTED on all: scaling the errors to lose the same energy does better (.50, .50, .53). So the constant part has no special venom per unit of energy. It is only the part one can remove for free.
- ONE GROUP CAN MAKE THE FACTOR MEANINGLESS. On Pleias the MLP of block 9 is half of the sum at 3 and 4 bits, and more costly alone than in company.
- THE KEY OF POSITION 0 raises singles, not the factor. Making it exact: 3-bit rounding 4.11 to 5.91, 4-bit 2.41 to 2.23, GPTQ 1.58 to 1.44. The joint always falls.

## 3. The predictor and its score
ln(factor) = (N/55)(.056 + 1.743 sat), sat = mean of |delta|/(|delta| + .2) weighted by single damage. Two constants, 30 development arms. The intercept is close to 0: centroid codes would add up. Left out by model: 22 % mean error, a constant factor 37 %.
| arm | predicted factor | measured | predictor's error on the joint | constant factor 1.63 |
|---|---|---|---|---|
| **H1 held out: Qwen3-1.7B, coded neurons** | 1.55 | 1.41 | **+10 %** | +16 % |
| H1b, its MLPs | 1.30 | 1.14 | +14 % | +42 % |
| **H2 held out: Pleias products, sequential refit of half** | 1.68 | .82 | **+105 %** | +99 % |
| H3 run for this: Pleias, rounding 4 bits | 2.19 | .67 | +229 % | +144 % |
| H4 run for this: Pleias, rounding 3 bits | 2.39 | 1.51 | +58 % | +8 % |
| 0.6B rounding 3 bits ; key of 0 exact | 2.94 ; 1.99 | 4.11 ; 5.91 | -28 % ; -66 % | -60 % ; -72 % |
| 0.6B rounding 4 bits ; key of 0 exact | 1.85 ; 1.32 | 2.41 ; 2.23 | -23 % ; -41 % | -32 % ; -27 % |
| 0.6B GPTQ ; key exact ; corrected k and v | 3.44 ; 1.88 ; 1.32 | 1.58 ; 1.44 ; 1.30 | +117 % ; +30 % ; +1 % | +3 % ; +13 % ; +25 % |
Lines of PREDICT-COMPOSE: C1 HELD; C2, C3 REFUTED; C4 HELD (H2 fails; the "sequential" constant .85 gives +4 %); C5 REFUTED (nearer than the constant on 1 of 4). Its own clause (two of H1, H3, H4 outside 25 %) refutes it.
Lines of PREDICT-KEY: K1 REFUTED; K2 HELD (.30 of the joint, line one third); K3 REFUTED (2 of 7); K4 REFUTED (1.58, line over 2.12).
H1 is a weak success: the same container's own factor on the four other models (1.20 to 1.33, block 0 included) would have been nearly as close, 6 to 15 % low.
Reading: the fit rested on 27 arms sharing the same attention coding. For ordinary quantizers the readings on the original stream miss what matters, among it how the error grows on a damaged stream.
This agrees with theory7b's result that singles do not determine the assembly.

## 4. Sequential calibration
In principle (derived). The sequential refit of a group fits the original output of the block from the damaged stream. Its target contains minus the inherited error, so the part of that error the group's inputs can express is repaid. This changes RESPONSE, not transport, and it needs no small-error assumption. It moves the group away from its best fit on the original stream, so the single damage rises. Both moves lower the factor, so a fall of the factor overstates the gain.
Measured (theory7a):
| | raw, joint | refit on the original stream | sequential refit | joint | sum of singles |
|---|---|---|---|---|---|
| 0.6B neurons | 1.169 | 1.158 | 1.135 | -3 % | +22 % |
| 0.6B products | 1.930 | 1.931 | 1.591 | -18 % | +19 % |
| Pleias neurons | 1.643 | not run | 1.468 | -11 % | +27 % |
| Pleias products | 2.438 | not run | 1.845 | -24 % | +30 % |
On the 0.6B the same refit on the original stream does nothing (-1 %, 0 %). The gain comes from seeing the damage.

## 5. Does "composability" say more than "calibrate sequentially and minimise output error"?
As an objective: no. Lowering the factor can go with higher damage, and making the key exact lowered the damage while raising the factor. As a diagnosis: yes, in three places. (i) It separates two arms with equal singles whose assemblies differ by about 3 times (seven kinds). (ii) It shows an objective that forgets something systematic. (iii) A sequential method can only repay what its trainable part can express; the factor before the refit says how much there is to repay (conjecture).

## 6. What a quantizer designer should do differently
Known practice, confirmed here: calibrate each layer on the damaged stream; solve the last matrix by least squares; correct the constant part of the error; judge on the assembled model.
From these measurements:
1. Weight the calibration tokens of k by the attention they receive, and calibrate v on attention-averaged inputs. On the 0.6B at 3 bits, with a crude version of the weight, joint 2.276 to .680. It costs calibration work, no bits and nothing at run time. Whether it is new was not checked.
2. Do not accept a coder on its per-matrix error: 192 matrices of 192 improved and 27 attention groups together gained nothing. Read the error of the group's output, at the heavily attended positions apart. That needs one block, not a full KL.
3. Compare formats by assembled damage. Ranking on singles prefers rounding at 4 bits to GPTQ at 3 bits with corrected k and v (.436 against .523); the assembly reverses it (1.049 against .680).
4. Ask of each coded group: is its error orthogonal to its output, and is its mean zero? Both are cheap, and a least-squares refit gives both. This is a check, not a forecast.
5. Look for one group that dominates the sum before reading any factor.
What might be new, to be checked against the literature: the size of the effect of (1) at low rate, and the split of the factor into transport and response with opposite dependence on the lost response.
