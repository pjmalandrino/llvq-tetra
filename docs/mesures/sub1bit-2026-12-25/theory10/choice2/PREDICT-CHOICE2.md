# Forecasts for the second choice experiment (lead D), written with LINES-CHOICE2.md before any candidate is read

What I know: this anchor's joint KL (2.402 on the bench's validation windows); journal 277 (8 windows of 512, CPU): the
first-order gradient ranks the 55 restorations at Spearman .92, the single KLs at -.10, the benefits sum to 1.10 of
the anchor's KL, an attention group weighs 3.07 times its single KL in context and an MLP .53; journal 307 (3 bits,
21 classes): prices at the original overtake between 3 and 6 classes; my first pilot (pure deletion, one MLP at a
time): the gradient wins, the clean map keeps 80 %.

| line | my odds that it HOLDS | reason |
|---|---|---|
| (a) G best at 1 and 3, PS at the random level | .60 | G best at both .75; PS at the random level at both .75 |
| (b) an original price overtakes G at 6 or 12 | .20 | under 1 bit the marginals nearly add (1.10) and the gradient ranks them at .92: I expect G still ahead at 27, so the KILL at .55; "no separation either way at 27" .25 |
| (c) CM keeps half of G's gain at every size, none harmful | .45 | attention groups are low-rank products, where a linear map of the response is weakest; restoring any group rarely harms |
| (d) TC's regret under half of PS's at k = 1 | .40 | the type constant reorders across types only; within a type the singles ranked at chance |
| G's Spearman with the 55 benefits on EVALUATE at least .85 | .65 | |
| R's mean KL lower than G's at k = 27 with an interval excluding 0 | .35 | cross terms should matter for 27 groups; not separated .45 |
| O2x (second order at the original WITH cross terms) lower than O2 at k = 12 and 27 | .55 | |
| DG has the lowest or tied-lowest regret at 4 sizes of 5 | .50 | |
| the fitted constants: attention above 2, MLP under .8 | .70 | |
| the anchor's KL on EVALUATE in [2.0, 2.8] | .80 | |

What each outcome says for the compass. (b) killed: at a sub-1-bit anchor the rule "prices at the existing model for
few changes, at the original for many" does not carry over from 3 bits; the regime (additive or not) decides, not the
size alone. (b) holds: the size of the move is the variable, as journal 307 reads it. (c) fails on attention: the
propagation family has no decision use where the coder is a low-rank product.
