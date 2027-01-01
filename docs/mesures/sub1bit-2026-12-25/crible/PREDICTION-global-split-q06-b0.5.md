# Is the global stage selective for the rest N, where the forgetting L is large? Frozen before the run (2026-12-26)

The second referee's point: on the 1.7B the line "at least 75 % of the fall comes from N" could not fail, since N was
already 83 % of the KL. What is known: the stage lowered L by 13 % and N by 34 % on CN_s0 (0.6B, older recipe, 2,048
steps), L by 14 % and N by 26 % on the 1.7B at zero steps. Both models had little L left.
Test: the Qwen3-0.6B at 0.5 b/w, seed 0, where the damage is largest (ppl 94.31 -> 48.72 through the stage,
`CR_b0.5_s0_g512`, whose model after the stage is on disk). The model before the stage was removed; the block stage is
run again with the same command and seed and kept (`CRK_b0.5_s0`). Then theory5/recon.py and boot.py on both.

0. Gate: the rerun reads a perplexity before the stage within 0.02 nat of 94.307. If not, the pair is not a pair and
   nothing below is scored.
1. SELECTIVE: the relative fall of N through the stage is larger than the relative fall of L. REFUTED if the relative
   fall of L is equal or larger (bootstrap standard errors given; a difference under two standard errors is undecided).
2. The stronger wording, "N falls about twice as much as L in proportion": REFUTED if the relative fall of L exceeds
   0.75 of the relative fall of N.
If 1 fails, "each stage acts on one part" keeps only its first half (the closed forms take back L), and the global
stage is a general repair. I do not know which way this goes; L was never large in a model the stage was read on.
One seed, one model. The test split is not read.
