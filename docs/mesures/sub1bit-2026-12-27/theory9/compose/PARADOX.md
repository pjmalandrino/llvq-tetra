# The GPTQ paradox: every matrix better, the attention group worse (2026-12-26)
Labels: measured / computed / derived / conjecture. Qwen3-0.6B-Base unless said, 3 bits (8 levels), one coder seed. CPU, 4 WikiText-2 TRAIN windows of 1,024 tokens held out from the 32 calibration windows; se over those 4 windows only.

## Verdict
1. The loss sits in one vector, the KEY OF POSITION 0. It receives .65, .64 and .43 of the attention mass (blocks 26, 3, 14) and counts for 1 token in 1,024 in the Hessian of k (measured).
2. On k, GPTQ halves the error at the other positions and raises it at position 0: .39 against .21 for rounding (block 26), .35 against .23 (block 3). The mass on position 0 falls to .31 on block 26, against .56 with rounding (measured).
3. Intervention: give back that key alone at run time and GPTQ beats rounding on both failing groups, .0289 against .0452 and .0150 against .0664 (measured).
4. Repair inside the coder: weight each token of k by the softmax variance of the attention it receives, feed v the attention-averaged inputs. Single KL .0915 to .0097 (block 26), .0794 to .0161 (3), .0115 to .0041 (14), that is 4.7, 4.1 and 7.9 times under rounding (measured).
5. The old account stays: GPTQ does minimise its objective, out of sample too. What was wrong is the quadratic form for k and v, which counts tokens instead of the attention they receive.

## Results (single-group KL, measured, calc/a2.log)
| attention of block | 26 | 3 | 14 |
|---|---|---|---|
| rounding | .0452 (se .003) | .0664 (.010) | .0324 (.002) |
| GPTQ, ordinary | .0915 (.011) | .0794 (.014) | .0115 (.0004) |
| GPTQ, key of 0 restored | .0289 | .0150 | .0070 |
| GPTQ, value of 0 restored | .0893 | .0768 | .0106 |
| GPTQ, key and value of 0 restored | .0083 | .0034 | .0029 |
| rounding, key of 0 restored | .0236 | .0185 | .0190 |
| GPTQ, k with position 0 out of H | .1307 | .0955 | .0209 |
| GPTQ, k with position 0 weighted 100 | .0325 | .0388 | .0077 |
| GPTQ, k with position 0 weighted 1,024 | .0298 | .0260 | .0077 |
| GPTQ, k softmax weight, head by head | .0291 | .0250 | .0073 |
| GPTQ, k and v with position 0 weighted 1,024 | .0106 | .0156 | .0047 |
| GPTQ, k softmax weight and v attention-averaged | .0097 | .0161 | .0041 |
| GPTQ, k with damping .1 ; .0001 | .0834 ; .0862 | .0733 ; .0740 | .0143 ; .0127 |
| GPTQ, o recoded after the coded q, k, v | .0866 | .0799 | .0118 |
Block 3 on rounding against ordinary GPTQ is inside its error bars here (.066 and .079, se .010 and .014); block 26 is not. The gate of synth2 had the same order on validation.
The whole model (key.py, 4 windows, blocks 1 on, every GPTQ matrix at 3 bits):
| arm | sum of singles | attention's part | joint |
|---|---|---|---|
| rounding, 3 bits | 1.688 | 1.068 | 6.933 |
| rounding, 4 bits | .436 | .230 | 1.049 |
| GPTQ, 3 bits | 1.437 | 1.098 | 2.276 |
| GPTQ, 3 bits, key of 0 exact at run time | .733 | .393 | 1.056 |
| GPTQ, 3 bits, k and v coded with position 0 weighted 1,024 | .523 | .183 | **.680** |
Over all 27 attention groups ordinary GPTQ gains nothing on rounding (1.098 against 1.068). With the weight it gains 5.8 times, and the assembly falls 3.3 times, under 4-bit rounding.

## Causes, ranked
1. TOKEN WEIGHT IN THE HESSIAN OF k, THEN v (established by intervention). Derived: at frozen values the output moves by sum_j A_ij (v_j - o_i) dl_ij, so the error on key j matters by the attention it receives, about sum_i A_ij (1 - A_ij) (diagonal of the softmax's Fisher matrix, my choice of approximation). The ordinary Hessian gives every token 1. At frozen pattern the exact input of v is sum_j A_ij x_j. Predicts: the loss follows the mass on few tokens; reweighting cures it; damping does not. All three seen.
2. WHY ROUNDING DOES LESS HARM THERE (measured, kn.log). From block 3 the input at position 0 is the same vector in every window (cosine 1.000). Its key has .07 to .26 of the mean key energy (blocks 3 to 27), so a small absolute error is a large relative one, and k_norm then brings that key back to full length. GPTQ does not aim its error at x_0: it puts 5.6 times the isotropic share there on block 26, rounding 4.5. But GPTQ spends more weight error in total (.069 against .046), and nothing in its objective protects this vector. At position 0 its key error is above rounding's on 24 blocks of 27.
3. POSITION 0 LEFT OUT OF THE HESSIANS (specific to synth2's first try): makes 1 worse, .0915 to .1307. Including it once is not enough.
4. ERRORS OF THE FOUR MATRICES INTERACT (true, secondary). Between the ten fully coded mixtures of rounding and GPTQ, the sum of the four matrix errors ranks the KL at -.02, .81, -.33 (blocks 26, 14, 3); the error of the GROUP'S OUTPUT ranks it at 1.00, .93, .83. Switching k alone to GPTQ costs +159 % and +61 % of KL on blocks 26 and 3, switching q gains 19 to 26 % on all three (a1rank.log). Recoding o after q, k, v moves the KL by -5 to +2 %: coding in sequence inside the group is not the cure.
5. OUTPUT ERROR AGAINST KL DOWNSTREAM: not the cause. The group's output error already sees the failure.
6. DAMPING, ROW SCALE, OVERFITTING: damping moves k's result by -9 to +24 % and never cures it. Overfitting is excluded on these groups: held out, GPTQ is under rounding at positions 1 on for 12 matrices of 12. The f16 row scale was not tested apart.

## This bench, or everybody?
| cause | where |
|---|---|
| reversal, GPTQ worse than rounding | Qwen3-0.6B at 3 bits on two attention groups of the three tested. NOT seen on Pleias-350m (blocks 3, 13, 23): GPTQ is 3.5 to 3.7 times under rounding there |
| wrong token weight in k and v | general in form (derived). On Pleias the repair gives .0095 to .0062 (block 13, mass .19) and .0111 to .0033 (block 23, mass .38), and nothing, or a small loss inside the error bars, .0084 to .0109, where the mass is .03 (block 3) (measured, a3.log) |
| k_norm making a short key count fully | models with q and k norms (Qwen3). Its own share was not separated |
| position 0 left out | synth2's first Hessians only |
So the size of the effect follows the attention mass held by few tokens. Conjecture: smaller at 4 bits and over, where ordinary GPTQ is used and works.

## Frozen lines (PREDICT-A2.md, hashed 23:02 before a2.py)
P1 key of 0 alone puts GPTQ under rounding on blocks 3 and 26: HELD. P2 weight 100 or more in H does it: HELD. P3 the softmax weight does it: HELD. P4 damping does not: HELD. P5 o recoded moves under 10 %: HELD. They were written after a1.log had shown the mass on position 0 collapse.

## Open
- One seed, one bit rate, 4 windows, three blocks for the fine tests; 0.6B for the assembly.
- On block 3 the repair stops at .016 where the exact key and value give .0034: a key error of .04 to .06 still costs.
- The full-model repair was run with the crude weight (1,024 on position 0), not with the softmax weight.
- Known practice: attention sinks and massive activations are known, and I recall from memory, without reading them for this note, calibration methods that build attention-aware Hessians (aespa, BoA). No novelty is claimed; that literature must be read first.
