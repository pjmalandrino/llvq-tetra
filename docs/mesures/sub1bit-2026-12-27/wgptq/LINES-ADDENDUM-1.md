# Addendum 1 to LINES.md, written Sun Dec 27 07:01:08 CET 2026, before any run of the campaign. LINES.md (sha256 b9559af5...) is not edited.
Why: the operator's second reader puts the aim as "the theory takes better quantization DECISIONS than existing
heuristics", rather than a raw gain. S1 covers the choice of the best arm; this adds the pairwise count.
 D1 on each test model and seed, for every pair of arms of W (a to f) whose measured joints differ by less than a
    factor 2 and by more than twice the standard error of their difference: count the pairs each predictor orders
    as the measure does. Predictors: plain sum of single-group KLs, the layer-wise reconstruction error GPTQ itself
    minimises (summed over groups), K0, v3, v4, and the direct assembly on 32 train windows. Holds for the law if v4
    orders strictly more pairs correctly than the plain sum AND than the reconstruction error, over all test models
    and seeds pooled. Reported with the counts, not a percentage, when there are fewer than 20 pairs.
 D2 perplexity on validation is reported beside every joint; a KL gain with a perplexity change under 1 % is
    written as "no practical gain at this size".
Post hoc reading that motivates D1, NOT a line (computed by the main session from duel/figure.csv, 17 arms, two
models, after the fact): on the 13 pairs of arms with joints within a factor 2, wrong orders: plain sum 2, K0 3,
F 1, v1 0, added 0, v3 0, v4 0, train assembly 0. "added" (mean error 11 %) orders all 13 right too: ordering is an
easier test than prediction, so D1 can only separate the law from the heuristics, not from its own simpler forms.
