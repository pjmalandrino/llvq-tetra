# Expectation before the in-compressed skip read (B, design2), written before running skipc.py
Model CR_b1.0_s0_g512 (recipe, 1.0 b/w, after 512 global steps), CPU, 4 validation windows of 1,024.
D_l = KL(orig || compressed with block l skipped) - KL(orig || compressed).
E5: for the cheapest middle block (12..14), D_l is 0.3 to 0.8 times its skip cost in the original (0.069 to 0.078),
    i.e. 0.02 to 0.06 nat (central 0.04); damping of carried errors (F8) predicts below 1.
E6: deleting blocks 12, 13, 14 together in the compressed model adds 0.08 to 0.20 nat.
Break-even (ARITH): a deleted middle block must add under ~0.04 nat after training for B5 to pay at 1.0 b/w.
Sat Dec 26 18:25:15 CET 2026
