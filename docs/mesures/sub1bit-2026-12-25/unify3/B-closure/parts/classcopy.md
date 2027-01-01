
### 6.10 A CPU copy of the class test: six classes of damage at equal clean error (cpu/cls1.npz, cls2.npz; after the rebuild)

My own small copy of theory10/class's design (its lines read, none of its results): Qwen3-0.6B, down_proj of the MLPs
of blocks 1..26 only, six classes tuned MLP by MLP to the sign code's clean error (median D = .428 in my clean
metric, weights 1/|h|^2, my 8 validation windows of 512, where the class test uses 32 train windows and scores on 32
validation windows of 1,024). NOT the class test: a preview with other windows and my own builder.

From the ORIGINAL alone (the clean stream and one reference stream, the network with each coded MLP scaled by 1 - D):

| class | q/D (clean) | kappa | response distortion | Y |
|---|---|---|---|---|
| N independent noise | .00 | .000 | .415 | 1.417 |
| S sign code, row scales | .82 | .354 | .422 | .730 |
| R plain SVD cut | 1.00 | .415 | .415 | .585 |
| P magnitude pruning | 1.00 | .417 | .422 | .574 |
| M neuron deletion | 1.00 | .471 | .461 | .520 |
| RA activation-aware rank cut | 1.00 | .662 | .662 | .338 |

Every class but the noise is a projection in the clean metric (q = D) and, R, P, M, RA, in the response metric too
(distortion = kappa, Y = 1 - kappa). They differ by HOW MUCH response they lose at the same clean error.

Measured, nat (PS the plain sum of the 26 singles; SUP their final gaps superposed and read at the head; K0 the
clean errors carried together by the original; J the joint; K0x: K0 with each clean error's scalar projection on its
own clean write removed; "thin": the original with each coded MLP scaled by 1 - q):

| class | PS | SUP | K0 | J | J/PS (window se) | K0/PS | SUP/PS | J/K0 | K0x | thin | thin + residuals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N | .964 | 2.631 | 1.550 | 1.303 | 1.35 (.04) | 1.61 | 2.73 | .84 | 1.546 | .000 | 1.546 |
| RA | 1.541 | 5.787 | 6.024 | 2.097 | 1.36 (.10) | 3.91 | 3.75 | .35 | 2.067 | .886 | 3.175 |
| M | 1.617 | 7.097 | 7.431 | 2.386 | 1.48 (.08) | 4.59 | 4.39 | .32 | 1.626 | .917 | 3.312 |
| P | 1.247 | 4.783 | 8.635 | 2.973 | 2.38 (.14) | 6.92 | 3.83 | .34 | 1.134 | .885 | 3.908 |
| R | 1.350 | 7.821 | 19.869 | 5.898 | 4.37 (.38) | 14.71 | 5.79 | .30 | 1.942 | .821 | 8.113 |
| S | 1.138 | 6.640 | 10.708 | 5.924 | 5.20 (.27) | 9.41 | 5.83 | .55 | 1.376 | .442 | 4.054 |

Reading. (i) The factor on the plain sum is NOT a constant across classes: 1.35 to 5.20 at equal clean error on the
same writers, in three separated groups (noise, RA, M near 1.4; pruning 2.4; SVD cut and sign code 4.4 to 5.2). The
plain sum does not order the six (Spearman with J -.03); K0 does (+.94), three to four times too high; the
superposition of the singles +.60; K0x -.31.
(ii) Among the five classes with a coherent loss the joint FALLS as the lost response rises, in exact order: kappa
.35, .42, .42, .47, .66 for J = 5.92, 5.90, 2.97, 2.39, 2.10. kappa here comes from the original alone. This is the
matching of 2.1 seen across classes: these codes thin the MLP writers by .43 while the attention groups stay whole;
the less a coded MLP answers, the less the mismatch is amplified. Post hoc: I had sealed the opposite kind of
statement (a factor near 1 for all, D1) and it failed.
(iii) Independent weight noise is not "incoherent" at the output: its singles' final gaps superpose to 2.73 times
their sum, where the same kind of gaps with random channel signs gave 1.08 (6.6). The transport aligns them.
(iv) The rule "remove the coherent scalar, let the original carry the rest" (K0x = joint on the two containers)
does NOT carry to these classes: J/K0x = .84, 1.01, 1.47, 2.62, 3.04, 4.30.
(v) My sealed numbers for the first factor (PREDICTIONS-3) fail on this copy: SUP/PS reads 2.7 to 5.8 for 1.08 to
1.50 sealed; K0/PS 1.6 to 14.7 for 1.0 to 3.3; of twelve class clauses one holds (RA's K0/PS, 3.91 in [2.4, 4.5]);
C1 holds (noise lowest by a factor 2.4); C2, the claim that the first factor depends on the class only through its
coherent share, is REFUTED (R against RA: 14.7 against 3.9 at the same q and D); C3 and C4 fail (the six plain sums
span a factor 1.68 for 1.6 allowed). PREDICTIONS-5: D1 to D4 all fail (D4 by .02). The class test's own table is the
one that counts; replication lines for it, written after this copy and flagged as such, are in PREDICTIONS-6.md
(3c40ab9a, 00:45:38).
