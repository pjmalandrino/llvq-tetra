# Deleting against degrading, after training: refutation lines

Written 2026-12-25 before any run of these arms, gates included. Not to be moved. A deviation goes in another file.

What is compared: `E = ln(ppl / 11.817640)`, the excess loss in nats of `FL_<arm>_s0_g512` (REF: `CR_b1.0_s0_g512`), final
perplexity on the 20 validation windows, after the block stage and the global stage of `rcurve.sh 1.0 0`. Seed 0. Every arm
has the budget of REF, 1.0 b/w asked over the projections, every stored value counted, and the attention, the stored first
state and the training options of REF. Only the way the MLP is written differs.

Arms: REF, 1,482 neurons of 3,072 in the 2-bit Tetra word. ALL1, all 3,072 in a lattice word of about 1 bit. MID, about
2,040 in the 1.46-bit lattice word. S3, about a third in a 3-bit scalar. S2, as many as REF in a 2-bit scalar.

1. "Deleting beats degrading" is REFUTED after training if E(ALL1) - E(REF) <= 0.03.
2. "The precision optimum is near 2 bits" is REFUTED if E(S3) - E(S2) < -0.03, or if E(MID) - E(REF) < -0.03.
3. "The lattice still matters after training" is REFUTED if E(S2) - E(REF) <= 0.03.

0.03 nat is twice the seed gap taken for this budget, 0.016. One seed an arm: a difference within 0.01 of a line is reported
as undecided and asks for seed 1 of the two arms concerned, both seeds then averaged, same line.
The perplexity before the global stage is reported, never judged. A line that is not refuted is not a proof: it holds for
this model, this rate and this small budget. The test split is not read.
