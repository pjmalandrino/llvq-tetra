# Expectation before the block-skip read (B, design2), written before running skip.py
Original Qwen3-0.6B-Base, fp32 CPU, 4 validation windows of 1,024 tokens, KL(original || original with block l skipped).
E3: the cheapest block among 3..26 costs KL >= 0.08 nat (range 0.04 to 0.20); median over blocks 3..26 about 0.25.
E4: deleting the 4 cheapest blocks together costs >= 0.5 nat.
Threshold that would keep B5 alive (computed in ARITH): a block whose skip costs under ~0.08 nat in the original.
Sat Dec 26 18:20:18 CET 2026
