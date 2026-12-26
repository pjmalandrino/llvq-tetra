# Amendment to PREDICT.md, written before opening any reading of a corrected model (recon_q1.log unread). PREDICT.md is not edited.
Reason: the coordinator passed a referee's note. FINDINGS point 18 (old format B4, block stage trained, logit-scale 0.7 or 0.8 best on a grid): one temperature recovered about 38 % of what 512 global steps gained.
That record agrees with my SIGN (best scale below 1: soften, i.e. the compressed model is OVER-confident) and is outside my BAND (0 to 15 %). I had not used it.
Difference I can state in advance: B4 is a far worse model (more remainder R at equal lambda, so g* lower). In my formula the gain grows like (1-g*)^2.
Revised best guesses, same definitions: (a) 10 % of the global gain on CN_s0 (0 to 25 %), 15 % on zero-step-like models (0 to 40 %), larger on the more damaged one; sign unchanged, tau < 1. (b) 20 % (0 to 45 %).
The refutation lines of PREDICT.md stay: 50 % for "mostly confidence", tau > 1.05 for my derivation. If (a) lands above 20 % my first band is counted as MISSED.
Specificity test (new), one frame (logit, original's Fisher metric, true positions), direction t = (target logits - original logits):
unigram, the model's own mean, another position's logits, zero logits (pure temperature: t = -logits), a random word permutation of the unigram offset.
My prediction: temperature takes at least 80 % of what the unigram direction takes on the unrepaired joint model, and the permuted unigram plus temperature as much as temperature. If so, "forgets its context" must be written "its logits shrink".
