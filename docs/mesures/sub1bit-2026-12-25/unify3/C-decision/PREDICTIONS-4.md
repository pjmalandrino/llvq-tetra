# Third addendum of lead C: the criterion in miniature (0.6B, a task readout against running text)

Written after S8 was scored (`out/s8_read.txt`). No coded model has been run by me on ARC or on any text.

Object. Original Qwen3-0.6B-Base. Coder: 3-bit grouped rounding of a matrix (the ladder's r3x1.0). Menu: each of
192 matrices (block 0's attention left original) is either rounded or left original. Budget: at most half of
the 192 matrices' weights left original. Predictor, cost 58 prompts x (1 forward + 4 backward) of the ORIGINAL
and no coded pass: the second-order price of S8, v_j, on the first 58 ARC-Challenge questions (target) and on 8
running-text windows (proxy); a choice keeps original the matrices of highest price per weight until the
budget is met. Allocations: T (target prices), W (running-text prices), R1 to R3 (random order, numpy seeds 0, 1,
2, same rule), ALL (everything rounded). Measured: K4, TV4 and flips over the four letters on HELD-OUT ARC
questions (the next four-choice questions after the 58, up to 4,096 tokens), and the vocabulary KL on 8 other
validation windows of 512 (permutation offsets 28 to 35), positions 1 to 510.

- S9a. On the target, T beats W: K4(T) < K4(W), by at least 20 % of K4(W). KILL: K4(T) >= K4(W). Odds .65.
- S9b. On running text the order is the other one: KL(W) < KL(T). KILL: KL(W) >= KL(T). Odds .80.
- S9c. Transfer of the proxy's choice to the target, [K4(R) - K4(W)] / [K4(R) - K4(T)], R the mean of the
  three random allocations, is in [-.2, .6] (additive prices say .22; r between the two price vectors is .23).
  KILL: above .85. Odds .55.
- S9d. Over the six allocations, the sum of the target prices of the rounded matrices ranks the measured K4:
  Spearman >= .80. KILL: < .50. Odds .55.
Needs: the 0.6B on CPU, seven forward passes on two texts of at most 4,096 tokens each.
