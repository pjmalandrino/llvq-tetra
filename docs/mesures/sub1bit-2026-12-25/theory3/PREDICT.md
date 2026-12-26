# Predictions frozen before measurement (theory3, 2026-12-25)
Object: attention of block 0 cut in float (q, k, v, o, ranks of the recipe at 1.0 b/w), position 0 kept, untrained, KL on the first 5
windows of 2,048 tokens of each corpus, protocol of ideas2/usable/xmodel.py, here on the CPU.
D = error energy over stream energy after the attention of block 0, computed from the token counts of the corpus only (its tokens
shuffled, block 0 only; s1.py, column "over stream shuf"). D is computed; no KL below has been read by me or, as far as I know, by anyone.
Known and used: the 10 KLs at prior 0 of x_Qwen3-0.6B-Base.log and x_Qwen3-1.7B-Base.log. One exponent fitted on them:
KL_d = KL_val (D_d / D_val)^3.34 (rms 0.19 in log). The exponent is a FIT and far from the 1 of a quadratic loss at fixed sensitivity.

## A. Corpora never read on a splice of block 0
| corpus | 0.6B | 1.7B |
|---|---|---|
| dclm | 0.654 | 0.315 |
| arc | 0.943 | 0.550 |
| docs_en | 1.743 | 0.822 |
| rust | 2.428 | 1.408 |
Holds if at least 6 of 8 are within a factor 1.5, and the order dclm < arc < docs_en < rust is right on both models.
Refuted if fewer than 4 of 8 are within 1.5.

## B. SmolLM2-360M, no corpus but WikiText read (map KL 6.4e-5)
Small errors, so exponent 1: KL_d = 6.45e-5 D_d / D_wt. val 7.0e-5, c4 4.0e-4, dclm 7.0e-4, gsm8k 6.1e-4, arc 2.6e-3, docs_en 1.0e-3,
french 7.1e-4, python 1.2e-3, rust 1.4e-3. Holds if 6 of 9 are within a factor 3.
Sharp part, opposite to Qwen: ARC is the WORST corpus on SmolLM2 (it is the fifth of nine on Qwen). Every corpus under 0.02 nat: no off-domain
collapse from this group on this model. Spearman of D against KL over the nine corpora at least 0.7.

## C. Llama-3.2-1B (map: float KL 0.0089, E 0.022; weights not on this Mac, so its table was not read)
No number from counts can be given without the table. Procedure: s1.py on it, then KL_d = KL_val (D_d/D_val)^b with b between 1 and 3.34.
Loose number: Python float KL between 0.02 and 0.15 nat (centre 0.05), under the 1.7B's 1.15 by 7 times or more. Rust or Python worst.

## D. X2, priors at equal trace, weight 0.2, 0.6B (merge and uniform were known; identity and self at block 0 alone were not)
From D: Python and French, self <= merge < uniform < identity < text only. Identity buys almost nothing: on Python at least 80 % of the text-only
KL, on C4 no gain (within 5 % or worse). Merge beats identity by at least 1.8 times on Python.
Refuted if identity reaches merge within 20 % on Python or on French.

## E. X3, noise
White noise with the cut's error energy at every token, at the output of block 0's attention: on Python under half the KL of the cut; on validation within a
factor 2. The same relative noise at the attention of blocks 3 and 9 costs at least 2 times less than at block 0.

## F. X4, vocabulary
Input tokens with id under 49,152 keep more than half of the KL on Python. In the table: restrict p and the vocabulary of the 0.6B to those ids, D on
WikiText moves by less than 15 %.

## G. X5, families at equal D
Ranks set so that D = 0.10 on validation: KLs of the three models within a factor 3 (now 3,300 apart).

## H. Amplitude
Error of block 0's group times t: at t = 1/4 the ratio KL(Python)/KL(val) is nearer to the D ratio (1.87) than the 8.9 at t = 1, but above it
(between 2 and 6): the exponent 3.34 is part nonlinearity, part sensitivity of the text.
