# The frozen lines on real models, and a universal readout (theory8toy/real, 2026-12-26)
Labels: measured / computed / fitted / theorem. Validation split only, CPU for the readings, one coder seed, 1.0 b/w, 4 windows of 1,024, 1,024 positions. No error bars on single rows.
What I had read before freezing: DISCLOSURE.md. Hashes: PREDICT.sha256; the scored file is ../amp/PREDICT-real.md (6f16320f).

## 0. Verdict
1. Line 1, Z_moved = exp(Q^) - 1 with nothing fitted: HELD by its own clause, with a real miss. Pleias 1.07, 1.07, .94 (predicted over measured; all, MLP, attention), Llama .71, .87, .98. Five of six inside 15 %; the miss is Llama's most important row. Above its domain (Pleias products, Q^ 1.4 and 1.8) it is 32 and 64 % too high.
2. The readout is universal for the TRUE assembly, in Fisher units: KL = L(lambda) + h(Q_perp), with h fitted on nine MOVED errors of three other models, reads the raw assembly within 12 % on 9 of 9 rows of Pleias (two containers) and Llama, mean error 5.0 %. It is not universal in Euclidean final-state energy.
3. This does not predict a quantization by itself: Q and lambda are read on the assembled model. It moves the open problem to one place, how Fisher costs and lambda compose.
4. That composition is NOT linear algebra on the singles' error vectors. Their sum costs 4.5 to 6.8 times the true Q. The near additivity of the Fisher costs (joint over sum .81 to .99 on six pairs) is a cancellation: MLP .76 to .84, attention 1.39 to 1.67.
5. A singles-only rule for the true assembly (PREDICT-S) is refuted, and beaten by the plain sum with one constant.


## 1. What was run
split8.py: theory6/split.py with paths, two models, the output head, saved vectors and one more joint ("src"). p = Pleias-350m, neurons in the MLP, products in the attention (theory7a/w/PLE). x = Pleias-350m with products in the MLP too. l = Llama-3.2-1B, neurons and product attention, built here by build_lla.py (theory7a's builder).
Block 0's attention is compressed like the others, as in theory6.

## 2. PREDICT-real.md, line by line (score_p.log, score_l.log, score_x.log, half.log)
| moved errors | KL | plain sum over KL | Q^ | exp(Q^)-1 over KL | energy, joint/sum | lambda, joint/sum | rest, joint/sum | factor |
|---|---|---|---|---|---|---|---|---|
| Pleias, all | 1.786 | .47 | 1.071 | 1.07 | 1.24 | 1.23 | .92 | 2.14 |
| MLP | 1.035 | .61 | .745 | 1.07 | 1.14 | 1.15 | .93 | 1.64 |
| attention | .261 | .78 | .220 | .94 | 1.06 | 1.12 | 1.05 | 1.27 |
| Llama, all | 1.727 | .37 | .802 | **.71** | 1.08 | 1.28 | 1.14 | 2.73 |
| MLP | .775 | .58 | .515 | .87 | .99 | 1.10 | 1.01 | 1.72 |
| attention | .224 | .81 | .198 | .98 | .96 | 1.02 | .96 | 1.24 |
| Pleias products, all (Q^ out of domain) | 2.910 | .43 | 1.755 | 1.64 | 1.18 | 1.13 | .82 | 2.31 |
| MLP (out of domain) | 2.191 | .48 | 1.362 | 1.32 | 1.19 | 1.15 | .83 | 2.08 |
| line | verdict |
|---|---|
| 1 | HELD by the clause (one miss of three on Llama, none on Pleias; the plain sum misses "all" by 53, 63, 57 %) |
| 2 energy .85 to 1.35 | HELD, 8 of 8 (.96 to 1.24) |
| 3 lambda 1.0 to 1.35; rest .85 to 1.05 | first half HELD 8 of 8; second REFUTED (Llama all 1.14, products .82, .83) |
| 4 factor 1.5 to 2.6; half of the 0.6B's groups 1.27 +- .12 | first half REFUTED on Llama (2.73), held on Pleias; second HELD (1.37, sd .08 over 8 halves; three single halves are above the band; full set 1.89 with new draws) |
| 5 confident against uncertain positions, at least 1.5 times | HELD: 5.78 (p_max > .9, 219 positions) against 1.35 (entropy > 3 nats, 341): 4.3 times |
| 6 Pleias, raw kappas within 10 % | HELD, read in theory7a section 6, not measured here: 1.398 and 1.297 (7.8 %), then 1.22 and .98 after the refit. DISCLOSURE.md: that section was not read before the freeze |
Why Llama misses: both ingredients add more than linearly there (rest 1.14, lambda 1.28), so Q^ is 21 % under the joint's Q (.802 for 1.018), and the exponential amplifies it. The readout is not at fault: on the joint's own Q it reads .96.
Post hoc (moved2.log): L(sum lam) + h(sum of the rests), singles only, reads the 18 moved rows of six pairs within 19 % except Llama all (.74).

## 3. The universal readout (PREDICT-U.md)
h(Q) = Q (1 + 5.0 Q / (3.439 + Q)), fitted on 9 moved rows of q, s, b. Predicted over measured KL:
| | Pleias neurons | Pleias products | Llama |
|---|---|---|---|
| true assembly: all, MLP, attention | 1.02, 1.02, 1.11 | .97, .90, 1.11 | .97, 1.01, .98 |
| sign flipped in place | 1.11, 1.04, 1.20 | 1.21, 1.13, 1.20 | 1.03, 1.06, 1.10 |
| moved | 1.07, 1.13, 1.15 | 1.07, 1.03, 1.15 | .96, 1.01, 1.04 |
| fresh errors carried by the original network (Q 1.1 to 6.4) | 1.47, 1.25, 1.46 | 1.35, 1.40, 1.46 | 1.50, 1.21, 1.22 |
| linear part removed (R) | 2.27, 1.61, 1.30 | 2.55, 1.69, 1.30 | 1.11, 1.27, 1.09 |
The two Pleias columns share their attention rows: 8 distinct true-assembly rows, not 9.
| line | verdict |
|---|---|
| U1 true assembly within 12 % on 8 of 9, none past 20 % | HELD, 9 of 9, worst 11.4 % |
| U2 flipped within 15 % on 8 of 9 | REFUTED, 6 of 9 (worst 21 %) |
| U3 moved within 10 % on 8 of 9 | REFUTED, 6 of 9 (worst 15 %) |
| U4 beats KL = c Q, c from the old moved rows | HELD, 5.0 against 14.4 % |
| U5 Euclidean version reads .60 to .90 | held on Pleias (.72, .76), REFUTED on Llama (.92, .91) |
| C1 sum of Fisher costs .80 to 1.20 for all; MLP under 1; attention over 1.3 | HELD, 9 of 9 |
| C2 sum of vectors over 1.5; equals "src" within 35 % | first half HELD (5.5, 6.8, 4.5); second REFUTED (1.46, 1.62, 1.28) |
A fairer rival, written after the fact: KL = 1.46 Q, the constant taken on the TRUE rows of the old models, has a mean error of 10 to 11 %. So the law is worth about a factor two over a constant, not more: KL over Q stays between 1.2 and 1.7 for every natural error, and much of the universality is that.
Domain: natural errors (true, flipped, moved) up to Q about 1.9. It fails, always too high, on artificial ones (R) and above Q = 2.

## 4. What is left: the composition (vecs.log, vecs_x.log, vecs_l.log; all groups)
| final state | Pleias neurons | Pleias products | Llama |
|---|---|---|---|
| energy of the sum of the singles' vectors | 3.01 | 5.27 | 4.85 |
| the same without the cross terms | .63 | .99 | 1.29 |
| fresh errors carried by the original network | 1.28 | 1.96 | 1.88 |
| true assembly | .39 | .48 | .68 |
| Q of the sum of vectors over the true Q | 5.5 | 6.8 | 4.5 |
| cosine between the sum and the true error | .63 | .62 | .61 |
Cross terms are large and positive: the singles' errors point the same way, and a linear sum would cost five times too much. Two things bring it down: the original network's own nonlinearity (3.0 to 1.3) and the response of the compressed network (1.3 to .4). Neither is in the singles. This agrees with theory7a (transport 3 to 4, response .23 to .35) and theory7b's T6.
The Fisher costs then land near their plain sum for all groups, .99, .84, .97, .92, .81, .94 on six pairs, with two opposite deviations that repeat on every model (MLP .76 .77 .81 .84 .78 .82; attention 1.61 1.61 1.66 1.39 1.39 1.67). Measured six times, not explained.

## 5. Singles-only rule for the true assembly (PREDICT-S.md)
S1 within 10 % on both: REFUTED (Llama .87, products 1.17). S2 beats the plain sum: REFUTED on both (KL = S / .785 reads .95 and 1.06). S3 the ranges of Q over sum Q: HELD.
So the plain rival, one constant from four pairs, was blind within 6 % on two new pairs: KL raw = 1.27 S (block 0 included, these 1,024 positions). It is a fit on small windows; theory7a's version with block 0's attention left original spreads from 1.10 to 1.40.

## 6. Limits
One coder seed, 1.0 b/w, 1,024 positions, one draw of the moves per joint (the 0.6B factor moved from 1.84 to 1.89 with another draw). Raw assembly only: the refit and the global stage, which make the final model, are not covered. V here comes from the saved L grid.
Two runs died on a missing token cache for Llama (split_l_failed.log) and were rerun; an interruption at about 12:05 came after the last reading. Large files that can be rebuilt: maps_*.pt, vec_*.npz, w/LLA.
