# What the zero-step runs should read, written before any of them finishes

Written 2026-12-25 at 18:05 CET, while the first run (`Z0_Q06_b1.0`) is in its first blocks; no zero-step perplexity
has been read. Runs: `z0.sh`, the recipe with its closed forms (stored first-token state, derived metric, closed-form
`down`, dose) and ZERO gradient steps, no global stage, both models on the Mac GPU, validation, 20 windows.
E0 = excess loss of that model, in nats. S = the map's sum at that rate.

The question: where does the ratio (excess after the block stage) / S come from, 0.71 on the Qwen3-0.6B and 0.90 to
0.96 on SmolLM2-360M?

H-model: the ratio belongs to the model and to the closed forms, and is there before any gradient step.
  Prediction: E0 / S is within 0.07 of the trained ratio on each model: 0.64 to 0.78 on the 0.6B at 1.0 b/w (S 1.479,
  E0 0.95 to 1.15, perplexity 30.5 to 37.4), 0.88 to 1.02 on SmolLM2 at 1.0 b/w (S 1.432, E0 1.26 to 1.46, perplexity
  37.9 to 46.3). The two models differ before training by at least 0.15.
H-train: the 56 gradient steps create the difference.
  Prediction: E0 / S is the same on the two models to within 0.08, and E0 is above the trained value on at least one
  of them by more than 10 %.
Neither: anything else, to be said as such.
Whatever comes out, the trained SmolLM2 points ran on CUDA and these runs on the Mac GPU: a gap of a few percent
between stacks is expected and is not evidence for either hypothesis.
