# CHECKPOINT-1 (Sun Dec 27 02:54:55 CET 2026), after P1 and P2
- P1: both coders written (gq.py, gq2.py). GPTQ under rounding in the Hessian metric on every matrix (median ratio .24 to .29), perplexity 43.0 against 88.0 for rounding at 3 bits on the instruct 0.6B. Group by group on Base: comes with the arms.
- P2: the method gate FAILS. T1 (gain curve, gap .027, Spearman .99) and T5 pass; T2 .847 (min .95), T3 low end .63 (min .65), T4 early third .09 for .25.
- With C4 calibration T1 T3 T5 T6 T7 pass, T2 and T4 still fail. No reading passes T1 to T5.
- The miss is one overlap 2<P,C> at block 2, position 0.
- Consequence: their published numbers may not stand beside ours. Our reading of their quantities is "our implementation, not reproduced".
- The bench reproduces synth2 on two SEEN arms (joints .9342 and 5.7627, S', K0, train assembly).
- P3 started 02:54, eight arms on Qwen3-0.6B-Base.
