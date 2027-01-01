# Predictions, part A (written 2026-12-25 before any measurement in theory5/). Confidence correction.
Setting: compressed logits lq (log-probabilities), unigram of the training text lu. Corrected logits tau*lq + beta*lu. Fit by label cross-entropy on half of the
20 WikiText-2 validation windows, read on the other half, both ways. (a) beta = 0. (b) both free. (c) reverse of the lambda model: tau = 1+s, beta = -s, s = lambda/(1-lambda).
"Share" = fall of the excess by the correction / fall of the excess by the real global stage (29.5 % for zero-step models: final/Z0 0.73, 0.69, 0.76, 0.77).

Derivation used (quadratic loss, theory4b/chan2 logs, numbers known to me): error along the unigram direction lambda with Fisher energy V, remainder R. Rescaling by g gives
1/2[(1-g(1-lambda))^2 V + g^2 R], best g* = (1-lambda)V/((1-lambda)^2 V + R). The remainder is noise to a sharpener. From the logs: g* = 0.96 (Q06 joint, no repair),
0.90 (Q06 repaired), 0.77 (SmolLM2 repaired): all BELOW 1. So re-sharpening is predicted to be the wrong sign: the best temperature softens, and wins 0 to 7 % of the excess.

| | share of the global stage's gain, best guess | band |
|---|---|---|
| (a) temperature, any model before the global stage | 4 % | 0 to 15 % |
| (b) temperature + unigram offset | 8 % | 0 to 20 % |
| (c) exact reverse of the lambda model, one parameter | 2 % | 0 to 10 % |
| sign | tau below 1 (soften); s of (c) below 0 | |
| after the global stage, all three | under 1 % of the remaining excess | under 3 % |
"The global stage is mostly a confidence correction" is REFUTED if (b) recovers under 50 % of the gain on the models read, SUPPORTED if (b) recovers over 50 % on two of them.
My own derivation is refuted if tau > 1.05 on any model before the global stage, or if (a) exceeds 20 % of the gain.
Second prediction (exact identity, excess = (C - C^) + G, with C = E KL(p||u), C^ = E KL(q||u), G the slope of the loss along (c)): |G| under 15 % of the excess on every model.
