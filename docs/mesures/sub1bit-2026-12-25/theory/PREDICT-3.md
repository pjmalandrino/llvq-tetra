# Prediction written after the SmolLM2 result and after SEQ* was measured on two models (2026-12-25, 18:25 CET)
SEQ* = excess cross-entropy, on the runs' own 20 validation windows, of the model where every group is coded and `down` alone is re-solved in
closed form block after block on the compressed stream (24 fit windows, ridge on 2 held-out windows, dose 0, 1/2, 1 by tail KL), no gradient.
Measured at 1.0 b/w: Qwen3-0.6B 1.214, SmolLM2-360M 1.669. Block stage of the small budget over SEQ*, SEQ* scaled to the run's exact rate by
the map's S: 0.90 and 0.87.
Llama-3.2-1B (nothing read), and either model at 0.5 or 1.5 b/w, same recipe and budget, equal rates:
1. excess after the block stage = 0.885 x SEQ*, refuted outside 10 % (0.80 to 0.97).
2. final excess = 0.755 x (excess after the block stage)^0.882, refuted outside 5 %.
3. E0 / S (excess cross-entropy on validation over the map's KL) = 1.29, refuted outside 1.15 to 1.45.
The three numbers belong to the recipe and its budget. If 1 or 2 fails on Llama, there is no two-model-free law of the level.
