## 4. Cost model

Unit: one forward pass of the model on the calibration windows (*measured* here: 5.0 s for Qwen3-0.6B on 8 windows
of 512, CPU, 2 threads; a readout of the head .6 s, an eighth of a pass). G groups, K options a group, N = G/2
blocks. A pass that starts at group k costs (1 - k/G): a "suffix pass". A group evaluated once on a given stream
costs 1/G.

| what | table, once | one more candidate | what it reads |
|---|---|---|---|
| direct measurement | 0 | 1 (suffix: 1 - k_first/G) | the assembled candidate |
| plain sum of singles | G K / 2 (a suffix pass of the ORIGINAL a group and option) | G additions | each coded group once, on the clean stream |
| K0 (clean errors carried by the original) | K (every coded group once on the clean stream) | 1 pass of the original | no coded group on a displaced stream |
| laws F, v4 (journal 236) | 2 to 4 a coded group | 1 to 3 displaced passes | coded groups on a displaced stream |
| scalar or two-moment closure, table on the clean stream and on ONE reference stream | 1 (original, clean) + 1 (original, reference stream) + 2 K (each option once on each stream) = 2 K + 2 | about 20 G floating operations | each coded group twice |
| first-order superposition (section 1.4) | G / 2 (the transported unit write of each group: a suffix pass of the original) + K | one readout, 1/8 of a pass, or a quadratic form | the original only |
| one-group moves at an existing anchor: stream or angle target | 1 (anchor) + 1 (original along it) + K | 0 | each option once on the anchor's stream |
| the same with the real gradient | + 2 (one backward pass of the anchor) | 0 | the anchor, backward |

Break-even against direct measurement, n candidates: a table of cost C_T with a negligible cost a candidate wins on
compute when n > C_T. For the 0.6B with three options (G = 55, K = 3): plain sum 82 passes, closure 8, anchor moves 5
to 7. A greedy search by single-group moves from an anchor evaluates G (K - 1) = 110 candidates a round, 55 passes a
round by suffix passes; the anchor table costs 5 to 7 passes a round and scores all 110. So a table read at the
anchor is 8 to 11 times cheaper a round than measuring, and the plain sum's table (82 passes, once) is cheaper than
measuring from the second round on. On the 4B (G = 72, K = 2) the law's search scored 233 candidates in 1,190 s,
5.1 s each (PICKS.json): the same order as a pass. A closure there would score a candidate in microseconds; what
decides is whether its order is right, not its price.
Which is why the note scores ORDER: the cheap predictors are cheap enough; the question is their regret.
