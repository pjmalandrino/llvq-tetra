# Second predictions file, 2026-12-25, after the block-0 ablation. PREDICT.md stands unchanged.
Opened since PREDICT.md: Z0_SM_b1.0 (excess 1.432). Z0_Q06_b0.5 finished at 19:37, NOT opened; Z0_SM_b0.5 running; the four others not started.
Measured since: the 0.6B with block 0's attention left original: E0 1.381, SEQ* 1.109, ratio 0.803 (0.624 with it compressed; SmolLM2 0.849).

## Law B: excess = a (S - A0) + b A0, A0 = the map's KL of block 0's attention alone; a and b the same for every model (recipe and budget)
Trained block stage: a 0.863, b 0.177 (fit, 8 points, rms 3.8 %; law A 3.8 %; one constant 12.0 %).
Zero steps: a 0.941, b -0.059 (solved exactly on the two 1.0 points; b is zero within the noise). Law A re-solved on the same two points: 1.177, 0.189.
| run | law B | law A |
|---|---|---|
| Z0_Q06_b0.5 | 1.947 | 2.106 |
| Z0_Q06_b0.75 | 1.408 | 1.453 |
| Z0_Q06_b1.5 | 0.654 | 0.607 |
| Z0_SM_b0.5 | 2.933 | 2.988 |
| Z0_SM_b0.75 | 1.906 | 1.951 |
| Z0_SM_b1.5 | 0.830 | 0.812 |
A law is refuted if 3 of the 6 are outside 10 %. Q06 at 0.5 and 1.5 separates them.
Qwen3-1.7B at 1.0 b/w (S 1.175, A0 0.150): zero steps 0.956 (A: 1.012); block stage 0.911 (A: 0.948); final 0.755 x 0.911^0.882 = 0.695 (A: 0.720).
Refuted for both by a block stage under 0.834. Llama-3.2-1B: block stage = 0.863 (S - A0) + 0.177 A0, that is 0.86 S if A0 is small as on SmolLM2.
Causal form, any model: leave block 0's attention original, SEQ*/E0 is 0.80 to 0.86. Refuted outside 0.75 to 0.90.
