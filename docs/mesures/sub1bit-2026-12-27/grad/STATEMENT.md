# STATEMENT
Verdict: I would bet on a law for the SLOPE, with a constant that belongs to the clean block. One model so far, found after the fact. Sun Dec 27 09:27:41 CET 2026

> **Quantization noise makes the clean network answer less, and a coded block's error shrinks with the activity that carries it.** For upstream weight errors with no mean part, of total relative size t at group k, the energy of group k's error along the inherited error is
>     r2(s) = 1 - A_k t s + O(t s^2) + a random term of order sqrt(t) s and mean zero.
> A_k is a property of the clean block and of the shape of its own error. It does not depend on the upstream coder, on its bit rate, or on where upstream the error was made, as long as t is small.

(s = fraction of the inherited error applied; the slope of r2 is -A_k t.)

**Consequences that can be checked.** (1) One pass with random noise gives A_k; no upstream coder is needed. (2) The sign of g.d is not a law: under t of about .005 to .035 depending on the source (computed, 0.6B) chance decides it. (3) r2 < 1 at full size is not a law either: the quadratic term has the same order in the error. (4) A coder that deletes has a mean part and falls outside: larger slope. The bench's 1-bit container reads 2 to 6 times rounding's slope per t (computed from groups_q.csv: 5.8 for 1.8 on the residual, 6.7 for 1.2 raw, MLP).

**Probability.** Survives a second family as worded: .60. The weaker claim "the mean contraction is even in the upstream error and is made mostly by the clean blocks' curvature": .75. "g.d < 0 for true inherited errors" as the general law first proposed: .15, because of (2), the common part, and the last MLP, which expands.

**What would refute it.** A_k changing with the coder of d at equal t; the odd part carrying a steady sign over draws; the interaction term carrying most of the slope.

**What is known.** Only what the journal records of arXiv 2609.11716 (points 152 to 154); I did no search. It shows that in trained blocks, at 4 bits, the UPDATE opposes the error it inherits: the change G_k(d) of the clean block's answer has a negative product with d. That is about the block's response, at first order in d, and about the direction of the stream's error.
Ours is about another object: the block's OWN coding error eps_k, not its response; the energy of that error, not a product with d; and its cause is second order in the upstream weight error (it survives when the upstream error is averaged with its mirror image, where a first-order response cancels). Shared ground: both put the cause in the clean blocks' response, and both vanish or may vanish without training (not tested here). Whether their paper or another already contains the even part is NOT checked. "Noise lowers the mean answer of a nonlinear map" is textbook; the constant per block is the claim.

**What it is worth.** It explains one term of v4, the odd loss of memory. It does not make v4 cheaper or more accurate. It says why coders with no mean part share one curve and why coders that delete do not.

## The one blind experiment (not run)
Second family, h2o-danube3-500m-base, train windows of 256 tokens, 8 windows. Only the clean model and four sources of upstream error:
 1. random twin of 3-bit rounding times .3: read A_k = -slope(d_e)/t for every group, energy read = 3-bit rounding's own error at group k. Freeze and hash the table A_k.
 2. then 3-bit rounding, 3-bit GPTQ, and rounding in the first third of the blocks only: read slope(d_e) and t at every group, with the mirror run.
 Prediction: slope(d_e) = -A_k t, no constant fitted.
 **Kill line: dead if, on MLPs or on attention, two sources of the three have a Spearman correlation of A_k under .70 or a median ratio outside .67 to 1.5.** Also dead if the clean curvature carries under .5 of the even slope.
 Arms with median t over .5 are void, not passed. Cost: about 10 minutes of this Mac's CPU (estimated; the same run on the 0.6B took 6 minutes for eight sources).
 Free companion on the shuffle's own CSV, to freeze before opening it: odd part of r2 under d minus odd part under another token's d is negative on 80 % of the groups or more, residual error, each coder, MLP and attention, scale .25.
