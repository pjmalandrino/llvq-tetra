# The zero-step law, frozen before anything is run on Llama-3.2-1B beyond its map

Written 2026-12-25 at 19:40 CET. On Llama-3.2-1B only the untrained container map exists (job 6b2e84c0...). No
zero-step run and no trained run of this model has been launched when this file is hashed.

## What was read on two models, at 1.0 b/w (validation, 20 windows, excess loss in nats)
Z0 = the recipe with its closed forms and zero gradient steps, no global stage (`z0.sh`, Mac GPU).
| model | Z0 | after the 56-step block stage | after the global stage |
|---|---|---|---|
| Qwen3-0.6B (trained on the Mac GPU) | 1.105 (35.67) | 1.064 (34.25) | 0.806 (26.47) |
| SmolLM2-360M (trained on one L4) | 1.432 (44.99) | 1.360 (41.85) | 0.992 (28.98) |
Ratios: block stage over Z0 0.963 and 0.950; final over Z0 0.729 and 0.693. The map's sum S, by contrast, gave 0.72
and 0.95 for the block stage: a 32 % gap between the two families, against 1.4 % here.

## The law, with every constant fixed now
(1) excess after the block stage = 0.955 Z0 (the mean of the two ratios above).
(2) excess after the global stage = 0.755 x (excess after the block stage)^0.882 (fitted on the Qwen3-0.6B alone
    by the first mathematician, before SmolLM2's points were used; it gave SmolLM2's four rates within 1.3 %).
Both constants of (1) and (2) were read on these two models: the law has predicted nothing yet.

## The test on Llama-3.2-1B at 1.0 b/w (unsloth copy, revision 9535bd9b1d1dea6acafbdc4813b728796aeb28da)
Two jobs on L4 cards, same image, same seed, same options: the recipe with zero steps (its "perplexity A -> B" line
gives Z0 from A), and the recipe with its 56 steps a block. From Llama's own Z0, call it z:
- predicted excess after the block stage: 0.955 z; confirmed within 5 %.
- predicted excess after the global stage: 0.755 (0.955 z)^0.882; confirmed within 5 %.
Refuted if either is outside 5 %. If the first holds and the second does not, the global stage's law is what does not
carry. Both Llama runs are on the same card type, so no Mac-against-CUDA gap enters this test; it does enter the two
calibration rows above (Z0 on the Mac for both, SmolLM2 trained on CUDA), and a few percent of the constant 0.955
may come from it.
