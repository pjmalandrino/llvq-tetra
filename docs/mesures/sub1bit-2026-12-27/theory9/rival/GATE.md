# GATE: what of figure 4 can be reproduced on Qwen3-0.6B
The tolerances are my judgement, fixed before any run. The paper gives no error bar.

## Targets (WikiText-2, GPTQ 3 bits, 0.6B; read in the vector paths, all in fig4_digitised.csv)
| target | their value | reproduced if |
|---|---|---|
| T1 gain curve G_l, l = 1..27 | .80, .11, then 1.00 to 1.10 up to l = 14, top 1.30 at l = 16, back under 1 by l = 24, 1.78 at l = 27 | median gap at most .06 on l = 3..26, Spearman at least .8, G_2 under .25 |
| T2 log-R2 of Rhat against R, this model alone, l = 1..27 | .977 | at least .95 |
| T3 Rhat/R | .75 (l = 3) to 1.09 (l = 27) | all in .65 to 1.20 |
| T4 I over C in energy, thirds | .25, .80, .66 | each within a factor 1.5 |
| T5 share of P, thirds | .91, .91, .82 | each within .05 |
| T6 channel median of R after block l | .13 at l = 1, .65 at l = 14, .66 at l = 27 | median ratio in .8 to 1.25 |
| T7 channel median of Q | .046 to .085 | median ratio in .75 to 1.33 |

T1 to T5 pass: the METHOD is reproduced. T6, T7 pass too: the ARM is close to theirs. T6, T7 fail alone: the quantizer differs, the method gate still stands. l = 27 of T1 is reported, not gated (final norm ambiguity).
Why .06: on this model their own gains change with the data. HellaSwag against WikiText-2 differs by .16 to .21 on l = 21..26 and by at most .05 on l = 3..13. A change of split inside WikiText-2 should move less than a change of task.
Their pooled log-R2 of 1.00 is NOT a gate: it spans three decades and five models. On this model alone it hides errors of 25 %.

## Differences with the local bench
| setting | theirs | local bench | effect expected (judgement) |
|---|---|---|---|
| first token | in all sums, not restored | restored, excluded | LARGE. Global R falls from .055 to .009 across block 2 while the channel median rises from .13 to .19: a jump of the clean energy in few channels, which I read as massive activations. Prediction: without position 0 the dip at l = 2 mostly goes |
| block 0 | attention and MLP coded | attention original | large on l = 1, 2, then fading |
| GPTQ grid | probably groups of 128, asymmetric, with zero (toolkit example) | one scale a row, 8 symmetric levels, no zero | LARGE on Q and R, less on G |
| GPTQ order | probably true sequential | Hessians on the original stream, every matrix alone | medium. Sequential calibration sees the damaged stream and may change I and the overlaps, so T4 |
| calibration | not in the paper | 32 train windows of 1,024 | medium on T6, T7 |
| evaluation text | test split, 128 blocks of 1,024 | validation, 8 windows | split: small. 8 windows: noisy |
| checkpoint | "Qwen3-0.6B" | Base | unknown |
| KL positions | none | 1::4 | none on this gate |
| context | 1,024 | 1,024 | none |

The local arms do not match. The one full GPTQ arm built here failed the local single-group test on two attention groups of three, and the scored arm is a hybrid. **Neither may serve as this gate.**

## The closest honest gate
Their test split is closed to us, and their GPTQ settings are not published. So the exact setting cannot be matched. Closest:
1. Checkpoint Qwen3-0.6B (instruct, on disk). Base as a second reading.
2. GPTQ 3 bits, groups of 128, asymmetric min-max, damping .01, columns by decreasing Hessian diagonal, true sequential, 128 train samples of 2,048 of WikiText-2; embedding and head untouched, ALL 28 blocks coded. A coder of this kind is NOT written locally; it is the missing piece. Check it first by perplexity against rounding on the same grid.
3. 128 blocks of 1,024 of the VALIDATION split, contiguous, no restoration, every token summed: Net(restore=False), block by block, without storing all states.
4. Also run it with C4 calibration if already on disk. The gap between the two calibrations is the honest width of T6 and T7.
Say in print: "reproduced on the validation split, with GPTQ settings taken from the authors' toolkit examples; the paper does not state them".
If T1 to T5 fail, first compute T1 with and without position 0, before and after the final norm. These are the two choices I made for them. If it still fails, write to the authors before any comparison is published.
The retention table (30.6 % overall at 3 bits on the 0.6B) needs nine task benchmarks. Out of reach tonight and not needed.
