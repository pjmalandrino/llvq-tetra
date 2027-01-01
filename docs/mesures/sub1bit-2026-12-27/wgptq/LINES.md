# LINES: token shuffle, then weighted-Hessian GPTQ. Frozen Sun Dec 27 06:56:45 CET 2026, before any run of this campaign.
Operator's go: 2026-12-27 about 06:55 ("Option 1 : les deux"). Mac only, 0 dollar. WikiText-2 test split never read.
Source of the two experiments and of their kill lines: unify/PATH.md rows 1 and 2 (written 02:12, before the duel's results).
Known when this file was written: journal points 166 and 169 to 173. Not known: the duel's Llama arms and inclusion
test, and the literature note lit-gptq/NOTE.md (asked for, not returned).

## M. Token shuffle (PATH row 1, kill line verbatim)
Every coded group alone, residual with its explained part removed, 8 windows. Displacements d, -d, d of another
token, isotropic, at scales .25 and 1, all four with the same norm token by token. Coders: rounding 3 and 4 bits,
GPTQ 3 bits, one 1-bit container. Models: Qwen3-0.6B-Base (development), then one second family BLIND.
 M1 dead if, on the second family's MLPs at 3 bits, shuffling takes back under half of the gap in ln p between d
    and isotropic.
 M2 kappa dead if I2/t differs by over 25 % between coders at scale .25.

## W. Weighted Hessian under SEQUENTIAL grouped GPTQ (PATH row 2), with the arms asked by the operator's second reader
Coder: the duel's (groups of 128, zero point, damping .01, true sequential, duel/gq2.py), 3 bits (4 bits secondary).
Arms, same grid, same rate, same calibration windows:
 a  ordinary sequential GPTQ (reference)
 b  a PUBLISHED token weighting, chosen from lit-gptq/NOTE.md before any run and named "our implementation of"
 c  position 0 up-weighted in the Hessians of k and v (point 166)
 d  the weighting of point 166: softmax weight for k, attention-averaged inputs for v
 e  a weighting DERIVED from law v4, only if a written derivation exists before the run and states how it differs
    from b and d; if none follows from the law, the arm is left empty and said so
 f  control: the weights of the best of c, d, e permuted across tokens (same distribution, structure destroyed)
Stage 1, development: Qwen3-0.6B-Base, calibration seed 0. Its numbers choose nothing but bugs.
Stage 2, the test: Llama-3.2-1B and Qwen3-1.7B-Base, two calibration seeds, arms frozen after stage 1.
Measure: joint KL on 32 validation windows on the duel's bench, all positions and positions beyond 64; validation
perplexity beside it. Each arm's prediction file is hashed before its assembled pass.
 W1 (kill, verbatim) dead if the best non-control arm gains under 20 % on the joint over arm a at 3 bits on either
    model, either seed.
 W2 the gain must be over the published arm b too: under 10 % over b on either test model, the claim is "a known
    weighting works under sequential calibration", not a new one.
 W3 the control f must lose at least half of the gain of the arm it permutes; otherwise the structure of the
    weights is not what acts.
 W4 the reference is arm a of THIS campaign. The 3.34 of point 166 (one scale a row, independent calibration, 4
    train windows) is not a reference: tonight's grouped sequential GPTQ already reads a joint of .545 on the 0.6B.

## S. The law as a selector (reported, one line)
 S1 on each test model and seed, law v4 (frozen, duel/laws.py) predicts each arm's joint from single groups before
    the assembled pass. Holds if it names the best arm, or one within 5 % of the best, on at least 3 of the 4
    (model, seed) pairs. Wall time of the law and of a direct assembly on 32 train windows reported side by side;
    no cost claim if the law is not at least twice cheaper.
