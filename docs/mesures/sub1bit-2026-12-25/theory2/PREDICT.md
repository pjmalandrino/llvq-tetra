# Predictions of the second theory agent, 2026-12-25
Written with Z0_SM_b1.0 finished on disk since 19:12 but NOT opened by me (only its modification time was listed), Z0_Q06_b0.5 running, the others not
started. Read before writing: Z0_Q06_b1.0 (excess 1.105), every trained point of both models, all maps, SEQ* and E0 of both models. So the numbers for
Q06 and SmolLM2 are predictions of the ZERO-STEP reading only, helped by known trained points. Excess loss in nats, 20 validation windows.
S_m, S_a = sums of the map's single-group KL, MLP and attention, first positions restored where the maps restore them.

## Law A (source law): excess = alpha S_m + beta S_a, the same two constants for every model
Attention damage is largely repaired by the kept neurons, MLP damage hardly. The constants belong to the recipe and its budget, not to a model.
Trained block stage: alpha 1.034, beta 0.323 (FIT on 8 points, 2 models, residuals -6 to +8 %). Zero steps: alpha 1.27, beta 0.08 (set on ONE zero-step
point, Q06 1.0, plus SmolLM2 1.0 taken at 1.50 from SEQ* 1.669 x 0.91; so weakly determined).

(a) zero-step runs | law A | my best guess, which also uses the trained points
| run | law A | best guess |
|---|---|---|
| Z0_SM_b1.0 | 1.50 | 1.47 |
| Z0_Q06_b0.5 | 2.07 | 2.20 |
| Z0_Q06_b0.75 | 1.44 | 1.51 |
| Z0_Q06_b1.5 | 0.603 | 0.625 |
| Z0_SM_b0.5 | 3.14 | 2.78 |
| Z0_SM_b0.75 | 2.05 | 1.94 |
| Z0_SM_b1.5 | 0.850 | 0.850 |
Holds at a point within 10 %. Law A for zero steps is refuted if 3 of these 7 are outside 10 %.
What does not depend on the constants: at every rate Z0/S is larger on SmolLM2 than on Q06 by at least 0.12 (Q06 1.0 reads 0.73). Refuted if one
rate reads less than 0.06.

(b) Qwen3-1.7B, 1.0 b/w (S_m 0.800, S_a 0.375 from its map; no compressed whole model of it has been read)
zero steps 1.045; block stage, small budget 0.948; final (512 steps) 0.755 x 0.948^0.882 = 0.720.
Rival, one constant of the Qwen3 family (0.71 S): block stage 0.834. Rival, SmolLM2's constant (0.90 S): 1.058. Law A refuted outside 0.948 +- 10 %;
a reading of 0.834 or less refutes it in favour of the family constant.

(c) Llama-3.2-1B, 1.0 b/w. No weight and no map read. Law A needs its attention share a = S_a / S: block stage / S = 1.034 - 0.711 a.
From its shape I can only guess a = 0.20 to 0.35 (Llama-type attention without q/k norm, like SmolLM2's 0.24): ratio 0.79 to 0.89, central 0.85.
Rival theory "repair is set by kept neurons over width" (k/d = 1.97, against 1.45 on Q06 and 1.25 to 1.30 on SmolLM2): Llama would repair better than Q06, ratio 0.70
or less. The two disagree: ratio above 0.78 with a below 0.35 kills the width theory; ratio below 0.72 with a below 0.35 kills law A.
Its map (a, S) changes the numbers, not the formula.
Final / block stage: 0.755 x start^0.882, within 5 %.

## Ablation launched before this file, unread (Q06, block 0's attention left original, all else compressed, SEQ* protocol)
If the family gap is mostly the 0.6B's block-0 attention (0.32 of S 1.52; 0.001 on SmolLM2), SEQ/E0 goes from 0.62 to 0.80 or more. If the 0.6B's
neurons are better repairers everywhere it stays under 0.70.
