# The level rule on the second container (products in the MLP), two models: frozen before the runs (2026-12-26)

The referee's bar asks for two containers. Runs: `z0gp.sh` on the Qwen3-0.6B-Base (da87bfb6) and on Pleias-350m-Preview
(f175e52d, the unseen family), 1.0 b/w, `recipe_any.py blocks --no-neurons --bpw 1.0 --product-word 48`, zero gradient
steps, then the 512-step global stage, validation, 20 windows, seed 0. This is the present accounting (every stored value
counted, the word of the neurons), which I take to be the one of the map's `product` candidate in the MLP; the ranks the
run prints are reported beside the map's.

Read on the maps already on disk (computed by me before writing this): S_prod = summed coded KL of the PRODUCT candidate
in every MLP and in every attention, restored rows where present; A0 as before.
0.6B: S_prod = 2.1959, A0 = 0.3176. Pleias: S_prod = 1.9602, A0 = 0.0004, largest group 0.298 (inside the domain).

Known before, and against line A: `Z0P_Q06_b1.0` (the 0.6B with products, but in the EARLIER accounting, 44-bit word,
rate sizing the codes alone) read Z0 = 1.522, which is 0.86 of 0.94 (S_prod - A0) = 1.766. The accounting differs, so
this is not a test of line A; it is a reason to expect line A to come out low.

A. Same rule, no new constant: Z0 = 0.94 (S_prod - A0), REFUTED outside 0.91 to 1.09 times it.
   0.6B: 1.766 (1.607 to 1.925). Pleias: 1.842 (1.676 to 2.008).
   If A fails on both models by the same factor within 5 %, the constant is a property of the container; that factor is
   reported, and it is a fit on two points, not a line.
W. Which container wins after the global stage: E(products) - E(neurons) >= 0.03 nat on both models, where E(neurons) is
   0.853 (`Z0G_Q06_b1.0_g512`) and 0.8365 (`Z0G_Pleias-350m-Preview_b1.0_g512`). REFUTED on a model where it is under.
G. Given the measured Z0, final = Z0 / (1.12 + 0.18 Z0), REFUTED outside 6 %.

One seed. A line that holds is not a proof. The test split is not read.
