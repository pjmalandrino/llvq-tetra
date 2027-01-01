# ARITH.md: the arithmetic of each surviving candidate (B, 2026-12-26)

Every number is labelled. Loss lines come from FINDINGS (F5, F11, F14 and the points cited) and from three CPU reads
of mine on saved arrays and stored models (calc/, expectations hashed before each run: EXPECT-1, -2, -3 with their
.sha256). Kill rule from the brief: a candidate whose ceiling is under 0.05 nat dies here.

## 0. The target, in the units every line below uses (computed)
- Recipe at 1.0 b/w, Qwen3-0.6B, validation: zero-step Z0 = 1.105 nat [113]; after 56 block steps and 512 global steps
  0.806 [107]; stacked recipe (896 steps a block, 2,048 global) 0.658 on validation, 0.727 on test [77].
- Under 20 on test = excess 0.457 nat. With the test-validation offset of the stacked run (+0.069), that is about
  0.39 on validation (computed; one seed).
- Z0 against rate, recipe, measured: 2.043 / 1.497 / 1.105 / 0.647 at 0.5 / 0.75 / 1.0 / 1.5 b/w [116, 122]. Local
  exponent d ln Z0 / d ln r: -1.06 (0.75 to 1.0), -1.32 (1.0 to 1.5). So one extra 1/28 of the budget is worth about
  0.05 nat of Z0 and 0.04 nat final at 1.0 b/w (computed with exponent -1.2 and final/Z0 = 0.73).
- What the excess is made of (validation, CM_s0_g2048 autopsy arrays; the neuron model has the same shape by [68]):
  10.6 % of positions with excess above 3 nat carry 58 % of the excess; 32 % of positions above 1 nat carry all of it
  (the rest nets to zero); 17 % of positions where the teacher is near certain (NLL < 0.1) carry 16 %; word-internal
  target pieces carry 21 % (calc/bigram*.log, *measured*). The worst misses are multi-token words and names
  ("Tecumseh" -> " Sherman", "Mocking" -> "bird", 10 to 14 nat each). The loss is lost knowledge, concentrated.
- Composition is about 10 % of the loss (F11); 90 % is each group's own deletion and code noise.

## 1. Killed by arithmetic or by a measurement made here

### B5, drop whole blocks and rebudget: ceiling 0.03 (0 to 0.07) nat. KILLED.
Measured (calc/skip.log, skipc.log; 4 validation windows of 1,024; one seed):
- Skipping one block of the ORIGINAL model costs KL 0.069 to 0.078 for the cheapest (blocks 12 to 14), 0.2 in median
  over blocks 3 to 26, 0.47 and 0.56 for blocks 26 and 27, 2.4 to 13.9 for blocks 0 to 2. Two blocks 0.129, four 0.350,
  seven 0.846 (super-additive). EXPECT-2: E3 held (0.069 inside 0.04 to 0.20), E4 refuted (0.35 for at least 0.5).
- Skipping inside the trained compressed model (CR_b1.0_s0_g512, base KL 0.907): +0.043, +0.054, +0.050 for blocks
  12, 13, 14 (0.55 to 0.78 of the original's cost: the damping of F8 is there, but partial); +0.096 for two, +0.149
  for three, +0.239 for four. EXPECT-3: E5 held (0.043 to 0.054 inside 0.02 to 0.06), E6 held (0.149 inside 0.08 to 0.20).
Arithmetic (computed): deleting k middle blocks frees k/28 of the budget; the rest goes from 1.0 to 28/(28-k) b/w.
Gain in final terms: k = 1: 0.049; k = 3: 0.141; k = 4: 0.185. Cost before retraining: 0.043, 0.149, 0.239. If the
global stage then takes back 25 % of the deletion cost (its usual share [108]) the net is -0.017, -0.03, 0.00; at 50 %
it would be -0.03, -0.07, -0.06. Realistic ceiling 0.03, optimistic 0.07, under the 0.05 bar at the realistic end.
Reason in one line: a middle block of a 0.6B costs as much to delete as the bits it frees are worth, because the rate
curve is steep only where the damage is already large.

### B9, token- or n-gram-keyed lexical memory: ceiling 0.04 nat gross, negative net. KILLED.
- The part of the loss a perfect memory keyed by the current token or the last two could fix: positions whose target
  the WikiText train bigram gives at p >= 0.5 carry 1.3 % of the excess (EXPECT-1: E1 REFUTED, I expected 0.20);
  word-internal pieces the teacher is sure of carry 10.2 %, about 0.09 nat on 0.87. That is the gross ceiling.
- Price: 0.05 b/w buys about 22 Mbit, about 460,000 entries of 48 bits, which a 1e5-type vocabulary of rare
  completions only partly covers (coverage estimate 30 to 50 % on unseen text): gross 0.03 to 0.045 nat. The same
  0.05 b/w spent on neurons is worth about 0.05 to 0.07 nat of Z0 (section 0). Net zero or negative.

### B2 (unigram de-mixing), B4, B6, B7, B8, B10, B11: killed in TRIED.md by measurements [133, 135, 75, 90, 58, 89,
72, 154, 13, 20, 93]. Ceilings there: 0 to 3 %.

### C1, train the tied token table in the global stage: NOT A DESIGN.
It adds 155.6 M free parameters only because the table is billed apart. Ceiling unknown (no cheap read). It changes
the accounting rather than the method; under "whole model accounted" the trained table must be billed at its new
values, and the published references keep it frozen as far as design2/C read. Returned to the operator as a question.

## 2. What survives: a long stage, and what it can attack

### The line attacked
The global stage today trains about 545,000 scales and 64,512 norm values, on about 1e6 tokens (2,048 steps of 512),
and is capacity-limited: train KL equals held-out KL and is flat over its last 768 steps [57]. It removes about 27 %
of Z0 (final/Z0 0.69 to 0.77, [122]), mostly the rest N, not the forgetting L [135, 138]. F4 says what it cannot do:
change structure. The 58 % of the excess on 10 % of positions is lost knowledge, which needs capacity to store again.
The capacity is there at zero bit: the 127 M kept MLP weights and the attention factors, frozen today.

### Ceiling if it worked perfectly (computed and estimated)
- Upper reference, published: long QAT reaches ratios 1.39 to 1.46 at 0.55 to 1.0 b/w on 0.6B to 1.3B models (C/LADDER).
  At 1.0 b/w on our bench a ratio 1.46 is test 18.5, excess 0.38: a ceiling of 0.35 nat below our measured 0.727,
  0.21 below the equal-steps estimate 0.59 (estimate, carried across protocols, ratio only).
- Inside our own facts: one factor of every product in floats under the global KL for 256 steps took 0.096 nat and was
  still falling [38, 58]; for neurons, all three vectors of a kept neuron move, so I take the float ceiling at 1e7
  tokens as 0.10 to 0.20 nat (estimate).

### Realistic share, with reasons
1. The projection back to the word. A Tetra move is 1.81 times the word's coding error [26], so a code changes only
   when the latent has travelled far; recoding once at the end took back most of a float gain in [47, 48]. PV-Tuning's
   answer (trust subset tau = 0.01, codes re-chosen against the linearised loss, P and V alternated) kept 23 % of the
   excess on a 1.58-bit VQ (PRIOR.md), a vector code like ours. I take 40 to 70 % of the float ceiling as kept.
2. The start. F5: the final level follows the start within 5 % after short training; our start is a repaired
   container at Z0 1.105, where binary-factor inits start at hundreds of perplexity (NanoQuant table 6, init 206 at 8B).
   This shortens the stage, it does not raise the ceiling (estimate, nothing measured for long stages).
3. Sampling. My read: 10.6 % of positions carry 58 % of the excess. Student-entropy sample selection cut a KD run's
   wall time by 69 % at equal quality (2602.01395). I take 2 to 3 times fewer tokens for the same gain (estimate).
Realistic gain: at 1e7 tokens -0.05 to -0.12 nat against the same tokens on scales only; at 1e8 tokens -0.12 to -0.25
(estimate). On the measured stacked run (test 0.727) that is 0.48 to 0.60, on the equal-steps estimate (0.59) 0.34 to
0.47: under 20 is inside the range only with 1e8 tokens and the equal-steps block stage.

### Cost (computed from measured step times)
Measured global step: 0.40 s (Mac GPU) and 0.242 s (L4) for 512 tokens, scales only [41, 104]. With the kept weights
trainable I add 40 % (estimate): about 900 tok/s on the Mac GPU, 1,500 tok/s on an L4. 1e7 tokens: 3 h Mac, 1.9 h L4
(about 1.5 $). 1e8 tokens: 31 h Mac, 19 h L4 (about 15 $), 4 to 6 h on an A100 with larger batches (8 to 12 $,
estimate). Outside "hours on a Mac", inside "a few dollars of one GPU" for 1e7, ten dollars for 1e8.

## 3. With and without the Tetra48 decoder, on equal footing (the operator's question)

| design | decoder | what leaving Tetra buys (nat) | what it costs |
|---|---|---|---|
| A, long stage on the neuron container, Tetra words re-chosen PV-style | Tetra48 as is | n/a | the projection is a lattice search, done on a trust subset every K steps, not every step |
| B, the same stage on a scalar 2-bit grid (or 1.58-bit ternary on more neurons), STE every step | int2 / ternary dense kernel | +0.00 to +0.02 from a per-step STE that tracks the latent better (estimate); offset by the lattice's own gain, +0.052 after short training [132], which I expect to shrink to +0.02 to +0.05 after a long stage because it is a packing gain of the code, not a training artefact | another kernel path (int2 GEMV, standard elsewhere: days); loss of the one-decoder property; loss of the only element of the container not found in print (whole neurons in a lattice word, design2/C WHITESPACE A1) |
| B', all 3,072 neurons in 1-bit words, long stage | sign kernel | tests whether F1 survives a long stage; after short training it costs +0.161 [132] | as B; only a falsification arm |
| B5, B9 | any | killed above whatever the decoder | |

Net: leaving Tetra buys about -0.02 to +0.05 nat, centred on a small loss; it removes the projection cost from the
loop. The two designs are within each other's uncertainty. Tetra ranks first because it costs nothing in kernel work
and keeps the one unpublished element; B is the cheaper loop to write.

## 4. What no design here does (a ceiling statement)
No post-training mechanism found here has a ceiling above 0.05 nat that is not already in the campaign's queue
(value channels, D1 allocation, more windows: design2/C estimates -0.06 to -0.17 stacked). The arithmetic reason:
90 % of the loss is each group's own deletion (F11), the code is within 1 dB of its bound [20], the precision is on a
plateau [132], the unit is the right one [72, 79-114], and the remaining loss is lost knowledge on 10 % of positions,
which needs trainable capacity and tokens. Halving Z0 (section 0) by a closed form would need a container 1.5 times
more efficient per bit than whole neurons at 2 bits; the campaign tested every one it could think of and I found none.
