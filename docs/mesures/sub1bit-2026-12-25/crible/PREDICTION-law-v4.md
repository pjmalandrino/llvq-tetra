# Law v4, frozen before the runs it predicts (2026-12-25, 22:20 CET)

Z0 = excess loss (nats, 20 WikiText-2 validation windows) after the cut and the closed forms, zero gradient steps.
Known when this is written, final excess over Z0 (finals from runs with the 56-step block stage, then the global stage):
Qwen3-0.6B 0.693, 0.697, 0.729, 0.761 at 0.5, 0.75, 1.0, 1.5 b/w; SmolLM2-360M 0.694, 0.693, 0.725 at 0.5, 1.0, 1.5;
Llama-3.2-1B 0.760 at 1.0 (0.762 from the zero-step start). Eight points, three families, between 0.693 and 0.761.

The law: final excess = 0.72 Z0, where "final" is the zero-step model after the global stage alone (512 steps on 512
windows), with no gradient step in the block stage.

Predictions for runs not started (`z0g.sh`, Mac GPU):
1. Qwen3-1.7B at 1.0 b/w (never trained by us at this recipe): final / Z0 inside 0.68 to 0.77. Refuted outside.
2. The block stage's gradient steps do not matter: the zero-step model after the global stage reads within 2 % of
   excess of the 56-step one on the Qwen3-0.6B at 1.0 b/w (26.47, both on the Mac), and within 4 % on SmolLM2 at
   1.0 b/w (28.98, which ran on CUDA). Refuted if the zero-step route is worse by more than that.
3. SmolLM2 at 0.75 b/w, whose zero-step run is in progress: Z0 inside 1.256 / 0.76 to 1.256 / 0.68, that is 1.65 to
   1.85 nat (its final, 1.256, is known).
What this is not: a derivation. 0.72 is read on eight points; it belongs to this recipe and this global budget.
