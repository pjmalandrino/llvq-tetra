# GATE-RESULT: arXiv 2608.08188, figure 4, 0.6B (Sun Dec 27 02:54:55 CET 2026; 02:00 to 02:54, inside the 75 minute box)
**Verdict: the method gate (T1 to T5) FAILS. T1 and T5 pass, T2, T3 and T4 fail on the primary reading.** So no table or figure may set their published numbers beside ours. Their quantities on our arms are "our implementation, not reproduced".
All numbers measured here, one calibration seed, 128 contiguous blocks of 1,024 of the VALIDATION split (theirs: test), every token in every sum, all 28 blocks coded. Their values are read from the vector paths of figure 4.
Primary: Qwen3-0.6B instruct, our grouped GPTQ (3 bits, 128, zero point, damping .01, descending diagonal, true sequential, 128 train samples of 2,048). The paper does not state its GPTQ settings.

| target | theirs | primary | C4 calibration | Base model | rounding, same grid |
|---|---|---|---|---|---|
| T1 gain curve: median gap (max .06), Spearman (min .8), G_2 (under .25) | 0, 1, .11 | **pass** .027, .99, .08 | pass .028, .98, .21 | pass .019, .99, .06 | pass .011, .98, .09 |
| T2 log-R2 (min .95) | .977 | **FAIL** .847 | FAIL .808 | FAIL .912 | FAIL .919 |
| T3 Rhat/R (.65 to 1.20) | .75 to 1.09 | **FAIL** .63 to 1.00 | pass .66 to 1.00 | FAIL .61 to 1.05 | pass .70 to 1.00 |
| T4 I/C by thirds (factor 1.5) | .25 .80 .66 | **FAIL** .09 .62 .59 | FAIL .13 .70 .68 | FAIL .12 .53 .49 | FAIL .16 .88 .83 |
| T5 share of P (within .05) | .91 .91 .82 | **pass** .87 .93 .82 | pass .90 .94 .82 | pass .88 .90 .81 | FAIL .88 .92 .90 |
| T6 channel median of R (.8 to 1.25) | 1 | **FAIL** .70 | pass .85 | FAIL .61 | FAIL 1.57 |
| T7 channel median of Q (.75 to 1.33) | 1 | **FAIL** .71 | pass .87 | FAIL .71 | FAIL 1.35 |

## The two fallbacks of GATE.md (primary)
- Without position 0: T2 .986, T3 .78 to 1.02 and T4 .27 .62 .61 pass; T1 (.075, Spearman .45) and T5 (.74 .85 .82) fail. The dip of the gain at block 2 shrinks (.08 to .20) but does not go. T1 needs position 0 in the sums: their convention is the one with every token.
- Block 27 before the final norm 1.91, after it 1.68, theirs 1.78: does not decide which they used.
Neither fallback makes T1 to T5 pass together.

## Where the miss is (computed)
Our Rhat/R has the shape of theirs: 1.00 up to block 2, a drop, then a slow return to about 1. The drop is one step, across block 2: .63 (primary), .66 (C4), .61 (Base) against their .75. It is one overlap, 2<P,C> at block 2, 1.02 to 1.63 times Q there and at most .15 Q in absolute value on nearly every other block up to 20. It comes from position 0. Every later block inherits it, which is what fails T2 and T3. I do not know why their overlap is smaller; test split, calibration text, checkpoint and GPTQ settings all differ or are unknown.
T4: only the EARLY third misses (.09 to .16 for .25). Middle and late thirds are within the factor on all readings.

## The coder, checked on this model
Perplexity on 32 windows: original 20.9, GPTQ 43.0 (C4 calibration 50.4), rounding on the same grid 88.0. In the Hessian metric GPTQ is under rounding on 196 matrices of 196, median ratio .27.
GATE.md also asks to write to the authors before any comparison is published. Not done, not mine to do.
