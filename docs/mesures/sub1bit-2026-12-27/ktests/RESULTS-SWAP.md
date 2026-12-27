# RESULTS-SWAP: the ROT shape put into U's state, nothing recomputed (wgptq/LINES-CONTEXT.md part a), 2026-12-27

## Verdicts
- C1 D_all at most -.045: **FAILS**. D_all = **+.0677** (paired se .0073, 16 windows): the swap makes the loss WORSE.
- C2 sum of D_k within 70 to 130 % of D_all: **not decided** by my pinned rule (D_all is not negative). The arithmetic is
  89 % (sum +.0604 against +.0677): the harm adds up block by block, it is not made in the assembly.
- C3 D_k negative on at least 19 blocks: **FAILS** (10 of 28).
Reading the line's own branch for C1: "the arm's gain came mostly from what each arm recomputes (dose, neurons, refit
of down), not from the shape itself." The same shape that won .089 as an arm costs .068 when it is put into U's state.

## Gate and checks
The state's held-out KL on my CPU pass is 1.25812, against 1.25807 in the recipe's GPU log (tolerance .0001 written before
the reading). The distortion match on U's H is exact to 1e-9 for all 56 matrices. At block 0, where U's and ROT's states
are the same, my scale equals the ROT arm's own (.275046 and .267430 for gate and up, to 1e-8). The unswapped state is read
again after the 28 singles and returns the same KL to 1e-9.

## D_k by block (held-out KL, swapped minus U; + is worse)
| block | D_k | paired se |
|---|---|---|
| 0 | +0.00295 | 0.00183 |
| 1 | +0.00973 | 0.00308 |
| 2 | +0.00794 | 0.00281 |
| 3 | +0.00962 | 0.00344 |
| 4 | +0.00255 | 0.00241 |
| 5 | +0.00135 | 0.00239 |
| 6 | +0.00676 | 0.00206 |
| 7 | -0.00049 | 0.00170 |
| 8 | +0.00493 | 0.00094 |
| 9 | +0.00077 | 0.00124 |
| 10 | +0.00853 | 0.00127 |
| 11 | +0.00734 | 0.00091 |
| 12 | +0.00390 | 0.00077 |
| 13 | -0.00236 | 0.00055 |
| 14 | +0.00161 | 0.00078 |
| 15 | -0.00072 | 0.00116 |
| 16 | +0.00142 | 0.00115 |
| 17 | -0.00154 | 0.00073 |
| 18 | -0.00104 | 0.00105 |
| 19 | +0.00409 | 0.00125 |
| 20 | -0.00130 | 0.00141 |
| 21 | +0.00367 | 0.00194 |
| 22 | -0.00485 | 0.00123 |
| 23 | -0.00033 | 0.00133 |
| 24 | +0.00305 | 0.00156 |
| 25 | -0.00146 | 0.00137 |
| 26 | +0.00101 | 0.00141 |
| 27 | -0.00671 | 0.00155 |
| all 28 | +.06771 | .00729 |
| sum of D_k | +.06043 | |
Blocks 0 to 13: +.0635 in all; 8 blocks more than two se above zero (1, 2, 3, 6, 8, 10, 11, 12), 1 below (13). Blocks 14
to 27: -.0031 in all; 2 above (14, 19), 3 below (17, 22, 27). The harm is in the first half of the network.

## What the difference with the arm means (ROT arm: -.089 before the global stage)
The arm and the swap differ in four things. Here, U's down keeps its refit, made to the hidden activations that U's OWN
gate and up error produces; down's error is not reshaped; and dose and neurons stay U's. The match is also on U's stream.
The likeliest cause is the first. It is a closed-form fit on the damaged stream, and it compensates the particular error
it saw. A different gate and up error of the same distortion then loses that compensation, mostly in the early blocks,
where the stream is most damaged downstream. The swap does not separate this from down's own reshaping (the arm rotates
down too) or from the dose and neuron changes (4 to 5 blocks, about 40 neurons a block).
So the gain of the ROT arm is NOT a property of the gate and up shape alone in a fixed assembly. It belongs to the shape
together with the steps that are recomputed after it, the refit of down first. My PREDICT-SWAP.md named that refit as the
reason to expect less than the arm, but not a loss.

## Forecast against result
D_all forecast -.035 (80 %: -.075 to +.02); measured +.068, outside. Sum of D_k forecast -.040; measured +.060. Negative blocks
forecast 20; measured 10. Odds given: C1 .40, C2 .45, C3 .65.

## Deviations and not done
- Run on the CPU beside run A, not after the damping arms; that is allowed by the brief. No GPU used.
- C2 is left undecided as pinned.
- NOT done: the variant with down refitted. It needs the recipe's block solve and dose on each swapped state (sandbox
  streams, the held-out ridge choice, the dose through the original tail). That means new code inside the recipe, or a
  block-stage rerun, so it is not cheap. It is the decisive next measure: the swap at block k followed by down's refit at block k.
- Files: swap.py, swap.out, swap.json, PREDICT-SWAP.md (hashed 14:51:49). Test split not read, 0 dollar.
