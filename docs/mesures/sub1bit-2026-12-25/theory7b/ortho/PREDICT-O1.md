# Frozen before any run (theory7b/ortho), Qwen3-0.6B, 1.0 b/w. Bench of resp/blib.py; c1 = <e,f^>/(|e||f^|), output frame, relative token weight, per MLP, weighted by single KL, read AFTER the match on the single KL.
Known: joint/S' raw deletion 1.491 (c1 -.37), refit 1.355 (-.03); noise 0.3 raw 1.730 (.43), noise 0.5 + refit 1.217 (.08); neurons 1.097 (.07).
Claim (coordinator): moving c1 toward 0 lowers joint/S', moving it away raises it, whatever the kind.
D1 dose. `down` = (1-d) raw + d refit, d in 0, .25, .5, .75, 1, two kinds (deletion of a random half; noise 0.5 on the three tensors). joint/S' decreasing in d for both kinds AND Spearman(|c1|, joint/S') at least 0.9 over the ten points. Refuted otherwise.
D2 overdose d = 1.5. joint/S'(1.5) > joint/S'(1) for both kinds. A joint that keeps falling while |c1| grows kills the claim.
S1 one output scale per group (c1 = 0 before the match, fitted on 8 train windows), no refit. Share of the refit's gain: noise 50 % (25 to 75), deletion 40 % (10 to 70).
S2 one scale per output row. Share: noise 55 % (30 to 80), deletion 50 % (20 to 80).
N1 pure scale on the coded neurons, output times 0.8, 0.9, 1.1, 1.2, re-matched: joint/S' has its minimum at the factor whose |c1| is smallest (or its neighbour) and both ends (0.8 and 1.2) cost at least 5 % more than the minimum. Refuted if the joint is monotone in the factor.
   My own expectation, against the claim: shrinking and growing are not symmetric; growing the output lowers the coherent loss of signal and shrinking adds to it, so I give the claim 35 % on N1 and 50 % on D2.
C1 our containers as shipped (raw splices). |c1| before any match under 0.10 for both, weighted. A scale per group moves the raw joint by under 2 %, a scale per row lowers it by under 5 %.
C2 after the closed form (theory7a's seq splices, on the compressed stream, block after block): a scale per row fitted after the coder lowers the excess loss (20 validation windows of 2,048) by less than 3 % on both containers. "Free gain" only if over 3 %.
