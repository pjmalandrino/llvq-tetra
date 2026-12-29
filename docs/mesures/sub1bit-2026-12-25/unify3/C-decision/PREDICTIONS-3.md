# Second addendum of lead C: what a move is worth on two texts, read on the ORIGINAL alone (0.6B)

Written after S4 and S7 were scored and after the coordinator's message of journal point 256 (give r, the
correlation between texts of what each move is worth, as something computable before any candidate is run).
Nothing below has been computed; no gradient of any model has been taken by me.

Object. Original Qwen3-0.6B-Base. Moves j: each of the 192 matrices (28 blocks, 7 types, block 0's attention
left out) replaced by its 3-bit grouped rounding (the ladder's r3x1.0 coder), dW_j. Price of a move on a text,
second order at the original (the Fisher form): v_j = (1/2) E_t Var_(p_t)(dz_(t,j)), dz the first-order change
of the readout logits. Text 1: WikiText-2 validation, the 8 windows of S4, 512 tokens, every position, readout
= vocabulary (sign and sample probes). Text 2: ARC-Challenge test, zero shot, the first questions with four
choices A to D that fit in 4,096 tokens in all, readout = the four letter tokens at the last position (exact).
Density = v_j / number of weights.

- S8a. The two texts do not price the moves alike: Spearman over the 192 moves between the two densities is
  in [.50, .95], and stays under .97 once divided by the geometric mean of the two split-half reliabilities
  (Spearman-Brown corrected). KILL: disattenuated value >= .97 (then a running-text price is as good as a
  target price for choosing, and my account of the 4B falls on this model). Odds .60.
- S8b. down_proj by depth (thirds of blocks 0-8, 9-18, 19-27): the middle third's share of the down_proj
  price is larger on ARC than on running text by a factor of at least 1.3. KILL: factor <= .9. Odds .45.
Needs: the original 0.6B on CPU, backward passes, no coded model.
