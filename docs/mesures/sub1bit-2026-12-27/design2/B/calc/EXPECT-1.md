# Expectation before the bigram read (B, design2), written before running bigram.py
Measure on deep/autopsy/tokens.npz VALIDATION arrays only (CM_s0_g2048), WikiText-2 TRAIN counts.
E1: share of the validation excess on positions whose train bigram P(target | input) >= 0.5 (input seen >= 5 times):
    expected 0.20 (range 0.10 to 0.30).
E2: share of excess where the teacher NLL < 0.1 nat (near-certain teacher): expected 0.20 (read from analyse_tokens: Q1 0.194).
Sat Dec 26 18:17:08 CET 2026
