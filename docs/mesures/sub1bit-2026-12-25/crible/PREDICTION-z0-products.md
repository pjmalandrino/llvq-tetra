# Does the zero-step loss set the final loss for ANOTHER container? Frozen before the run (2026-12-25, 23:55 CET)

The referee's objection to law 6: every zero-step loss read so far used the same container (whole neurons in the MLP,
products in attention). Test on the Qwen3-0.6B at 1.0 b/w with PRODUCTS in the MLP too, where two trained runs exist:
`ideas/sink/SK_s0_g512` and `SK_s1_g512` (products everywhere, 44-bit word, stored first-token state, 56 steps a block,
512 global steps): 34.95 and 34.04 on validation, excess 1.084 and 1.058 nat, mean 1.071.
Run: `z0p.sh` (recipe_any.py blocks --no-neurons --bpw-legacy 1.0 --product-word 44, zero gradient steps, Mac GPU),
reading Z0 on the same 20 windows.
Law 6 as claimed tonight: final over Z0 between 0.67 and 0.77. So Z0 must fall between 1.391 and 1.599 nat, that is
a perplexity between 47.5 and 58.5. Outside: law 6 does not hold for this container, and "the loss before training
sets the final loss" is a property of one container at one budget.
My expectation: near the top of the band or just above it (the 56-step block stage of these runs read 52.3 and 55.3,
and zero steps is usually a little worse on this model).
