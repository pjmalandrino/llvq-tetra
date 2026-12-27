# TRIED.md: ledger of every idea the campaign already tried (FINDINGS.md points 1 to 157)

Read in full on 2026-12-26 after BLIND.md was written. One line an idea: [point] idea: measured result; why it ended.
Validation split unless said. "Kept" means the idea is in the current recipe. Figures are the journal's, *measured*
unless it says computed or estimated; I did not rerun them.

## A. Containers (how a matrix is written)
- [1-6, 39] Low-rank products A B^T with 44-bit Tetra factors at 0.988 b/w, block stage then global KL: 55.97 (small budget) to 28.13 (stacked); replaced by neurons.
- [8] Factor word width at equal bits 35/41/44/48 bits: 21.00/18.51/18.05/17.96, flat from 41; closed, no lever.
- [12, 14, 80] Binary (sign) factors at equal bits: 47.71 (ADMM) / 56.88 (GPTQ) against 18.05 for Tetra on 4 blocks; the lattice wins by far.
- [13, 15] Factor entries are Gaussian to 0.04 dB; the word is 0.96 to 1.27 dB above Shannon; "the word is not where the loss is".
- [15, 28] Product coding lr2 (A first, B with feedback along the rank): -0.5 to -1.6 dB per matrix, untrained ppl too noisy to read; never trained; parked.
- [20] Per-matrix coding close to its reverse water-filling bound (about 1 dB); gains must come from elsewhere.
- [22, 90A] Equal-pivot gauge / pivoted factor removing the r^2 gauge: -4 to -16 % E at 0 bit, but coded KL +14 to +17 % (ill-conditioned metric); closed.
- [54] Rank against code cannot be separated on the trained model.
- [68, 69, 77, 84] WHOLE MLP NEURONS (1,482 of 3,072) at the 2-bit 48-bit word, no low-rank: 28.83/28.37 small budget vs 36.79; stacked 22.83/22.85 (two seeds), test 26.19; excess -21.5 to -23 %. KEPT (the container).
- [68] Random neurons instead of energy-chosen: no gain (0.0412 vs 0.0413); neuron groups with their own B: worse 7 to 43 %; half the heads at 2 bits: worse.
- [72] Why neurons win: one cut pays for gate, up and down; direction of error is not the reason.
- [74, 81, 95] Attention as whole heads: wins 5 blocks of 28 only; products kept in attention.
- [75] Linear bypass for deleted neurons: closed ("no more elegant container found"); per-neuron rates collapse to 0 or 48 bits.
- [79, 81, 83, 85, 86, 109, 114] Container map on 0.6B, 1.7B, SmolLM2, Llama, Pleias: neurons win the MLP almost everywhere; exceptions are first-token effects. Rule holds across 4 families.
- [89, 95, 97] VALUE CHANNELS (rotate each value head to principal output channels, keep 492 whole, refit o): untrained attention KL -21 to -26 % on 27 blocks of 28 and on the 1.7B; trainable code written; NEVER TRAINED. Open.
- [89] Neurons on 768 stream coordinates (+13 % KL), shared rotation, rotary-plane cut for q/k (tie), two outputs a neuron, borrowed gates (R2 0.08 to 0.27), gradient-chosen neurons (-1.4 %, 0.3 se): all rejected.
- [89] One pool of units across blocks priced by the map: -16 % summed MLP KL, computed, untrained, not spliced; became the first design pass's D1.
- [90B] Scalar leak on kept neurons ((silu+a)u): -2.8 / -2.2 / 0 / 0 % against a -10 % line; fails ("dropped neurons' work is not linear in the kept").
- [90C] One Leech word a vocabulary entry mapped per block (token container): not run, excluded by a single-primitive decoder rule.
- [90D] Decoder-computed input basis: 16.9 % of input energy outside 768 directions at best; fails.
- [98, 102, 132, 148] Precision against count: 1.46 to 2 bits is a plateau; scalar 3/4 bits, floats on 189 neurons, sign+scale on all, 1-bit lattice on all lose. Trained: ALL1 (all neurons ~1 bit) +0.161 nat, S3 +0.140, S2 (scalar 2 bits) +0.052, MID (1.46 bits, 2,040 neurons) +0.001. Deleting beats degrading.
- [100, 139] Predicting the optimal width from unit energies (P0, water-filling with energy exponent): refuted on block 27 (predicts 4 bits, measured 1.6 to 2).
- [131, 137] Products everywhere vs neurons, zero-step route, two models: products lose by 0.25 to 0.26 nat after the global stage.
- [156A] 1.46-bit lattice at 0.5 b/w on the whole model: -0.036 nat (-2.6 % of E), one seed; at 1.0 b/w level (132).

## B. Metrics and closed forms (what each matrix is fitted to)
- [21, 25, 29, 34] Derived token metric for q, k, v (position 0 weighted by attention received / backward pass): -18.7 to -20 % ppl at small budget; KEPT. Principle known (RSQ, BoA, GuidedQuant); joint version not found.
- [27, 30, 39] Closed-form ridge `down` toward (teacher output - student mid): 4 blocks 14.64 with no steps vs 14.60 with 224 steps; whole model 40.47 vs 55.97 at 56 steps; KEPT. Mechanism published (LoaQ, QEP).
- [39] Dose of the closed form chosen per block by tail KL: KEPT (combined recipe 36.79 at 56 steps).
- [35] Warning (AA-SVD): closed-form targets lead untrained, trail after training.
- [58] Exact solves of down then up for the whole MLP: -9.4 % error before coding, 1 % after; rejected.
- [60, 92c-d, 120d] Hessian on WikiText picks a WikiText subspace; merge-order / self-generated priors fix off-domain block 0 untrained (Python 2.17 -> 0.73); never trained; validation unchanged.
- [66] Finite-error metric (two passes, exponent 2.3 to 2.5): no arm lowers tail KL; closed.
- [71] Softmax Fisher through the tied table as the last blocks' metric: -1.7 % after training (one seed); weak, ShamAN-Q has it.
- [146, 149, 151] Least-squares refit at equal single damage lowers the assembled damage (noise -22 to -43 %, deletion -9 to -31 %, three models); orthogonality c1 = 0 is a correlate not a cause; uniform dose 0.5 -3.3 % untrained, but [156C] uniform dose 0.5 on the recipe: +0.0001 nat, nothing.

## C. Training (which parameters move, with which target)
- [7, 31] Upstream preparation of factors in floats before coding, proximal pull (ProxQuant/ADMM), rank annealing: no arm beats the equal-steps control; "the damage moves into the preparation"; closed.
- [9] Learning rates x3: inside seed noise.
- [16, 40, 47] Tail KL as the block-stage loss: 45.49 vs 44.42 after the global stage; closed ("the global stage is an equaliser").
- [17, 44, 45, 62] Training budget: each fourfold budget multiplies the loss by about 0.68 (block stage) or 0.82 (two blocks at 9x); not saturated; stacked recipe 896 steps + 2,048 global.
- [18, 130e] One temperature recovers ~38 % of the global gain on old models, 13 to 14 % on repaired ones; the global stage is not a confidence correction.
- [26, 32, 38, 47, 58] Code refinement: 300 lattice moves on block 27 (0.271 -> 0.199 KL) do not add to one scales step; one factor of every product in floats under global KL for 256 steps: -0.096 nat (ceiling, not tight); lattice moves are large (1.81 x coding error). Low ceiling.
- [46, 61] --firsts-vocab (first position trained on all train tokens): worse where it counts; rejected.
- [48] Prepare-then-recode after the global stage (global_float.py, recode_dump.py): written, never run end to end.
- [57, 63] Global stage capacity-limited (train KL = held-out KL, flat over last 768 steps); block stage overfits its windows (0.23 nat gap).
- [62, 64] Weight lr x4 at 896 steps: 14.70 vs 15.04 (one seed); coding down first: worse (15.98).
- [113, 116, 121, 125] Zero gradient steps in the block stage: block-stage steps bring -4 % (0.6B), 0 (0.5 b/w), +14 % (Llama); through the global stage the zero-step route ends +5.7 % on the 0.6B, equal on Llama.
- [118] Training the float model for compressibility (CrAM style): incremental in the literature; costly under 2 bits; not run.
- [156D] down x 1.10: absorbed by the global stage (+0.002).

## D. Allocation of bits across the model
- [3, 23] Hand protection of first (P3) or last (L4) blocks at 2.03 b/w: neutral or worse; hand depth allocation closed.
- [43, 48] Bits from q to v (ST_QV): 35.98 vs 36.79 at 56 steps; small.
- [56] Splice U along depth (block 0 0.209, middle 0.03, block 27 0.235); trained redistributions kept 26 to 37 % of predictions.
- [117, 153] Block 0's attention holds 1.4 % of bits and costs ~0.11 nat after repair; in-place price R ranks groups at .80 to .92, the map at -.01 to .53; reallocation by R on the refitted state: computed -0.11 before training, -0.04 after (estimate). Not run (became design pass D1).
- [153] Raw-state weights predicted -0.15 for arm B15, which measured +0.021: never allocate from the raw assembly.
- [156B] Attention bits +15 % and +31 %: +0.007 and +0.040 nat (worse, monotone).
- [55] Frequency-weighted token table (merge order, b_t = a + 1/2 log2 p_t): mean 3 bits as good as uniform 4 bits, 8 bits free; under the projection-only accounting it does not move the headline.

## E. First position and sink
- [21, 34] Position 0 carries 89 to 90 % of the key's gradient weight; weighting it in H halves q+k+v KL untrained; KEPT via the derived metric.
- [46, 61] Stray collapse of one window on seed 1 ('\n\n'); fixed by a stored constant over the first position after block 2 (46.91 -> 35.87).
- [70, 93] I2, stored first-token state from block S (found by rule): -5 % ppl for 0.0019 b/w, two seeds; KEPT in recipe.py.
- [85, 86] Restoring the first position explains every MLP container exception in blocks 0 to 2 of both Qwen models.

## F. Composition, prediction and theory (what the night measured; none is a lever by itself)
- [65] I1, best of K equivalent codings chosen by tail KL: 0.03 to 0.21 % spread; closed (ceiling ~2 %).
- [67] Coding cost by stage: gate+up costliest.
- [94, 96, 99, 101, 106, 107, 108] Untrained map S predicts the trained curve: first law refuted, fitted law excess = 0.56 S^0.86 predicted the 1.0 b/w point within 0.02 nat on the 0.6B; does not travel (111: SmolLM2 30 % worse).
- [112, 115, 122, 128, 134, 141, 142] Final / Z0 about 0.69 to 0.77 on five models; Z0 = 0.94 (S - A0) holds within 2 to 10 % in-family, 0.80 for products [137]; final = Z0 / (1.12 + 0.18 Z0) holds within 6 %.
- [124] Linear response does not deduce the assembly.
- [126, 130, 135, 138] Loss = forgetting toward the unigram L + rest N; closed forms take back L, global stage mostly N; L is 13 to 17 % of the recipe's final loss.
- [133, 135] Output correction "undo the forgetting" (unigram/temperature at the output): 0.2 to 2.7 % of the excess before, 0.0 to 0.1 % after the global stage; closed.
- [140, 147, 150] Toy model, Z = exp(Q) - 1 for moved errors, readout law KL = L + h(Q): describe, do not predict a quantization.
- [143] Impossibility: no function of the single-group map gives the assembled level.
- [144, 145, 149] The true errors sit below all 104 random-sign draws; the compressed network damps its own errors (original carries them at 3.1 to 3.6x); contraction hypothesis refuted; orthogonality a correlate.
- [146] Response probe: no cheap reading.
- [152] Sixteen mathematical languages; projections bound, adjoint budget, stability; none predicts the level.
- [154] Absorbability ceiling theorem: hesitant-position placement 0 to 2 % at most; Fisher-weighted calibration not advised.
- [155] Corrected propagation law (alignment x3, coded answer /3, confidence 1.5-1.8); rotating errors closes 79 to 84 % of the excess over singles (which is ~10 % of the loss).
- [139] An outside budget-free precision rule: classical, refuted by the logs.

## G. Generality and domain
- [59, 87, 92] The sub-1-bit model is a model of WikiText: ratio 1.93 on WikiText, 4.66 C4, 134 Python; off-domain loss sits in block 0's v and o and in `down`'s refit; refitting down on the corpus repairs (.477 -> .176).
- [91, 105, 109, 111, 114, 129, 134] Tools and maps on SmolLM2, Llama-3.2-1B, Pleias; containers carry, levels need one point per model.

## H. Design pass 1 [157]
- D1 structure priced in place (estimate -0.03 to -0.07 after training), D2 value channels trained (-0.02 to -0.07), D3 unequal neuron (0 to -0.03); P(under 20) 0.03 to 0.05. P1 shared rotation, P2 healing before coding, P5 folding: killed by [89, 90, 58].

## Three most instructive lines
1. [132] Deleting beats degrading after training: all neurons at 1 bit is +0.161 nat against half the neurons at 2 bits, and 1.46 vs 2 bits is a plateau. The format question is settled; the loss is the deletion itself.
2. [26, 38, 47] Training the codes has a low ceiling (0.096 nat with a whole factor in floats), because a lattice move is 1.8 times the coding error: the discrete part cannot be nudged, only re-chosen.
3. [133, 135] The forgetting toward the unigram is real and specific, yet an output correction recovers 0 to 3 % of it: what is forgotten is information, not calibration.

## BLIND candidates, marked
| id | candidate | status | evidence |
|---|---|---|---|
| B1 | frequency-weighted token table | ALREADY TRIED [55]; no gain under the projection-only accounting the references use | 8 bits free, merge-order 3 bits = uniform 4 |
| B2 | unigram de-mixing at the output | CONTRADICTED [133, 135] | 0.2 to 2.7 % before, 0 to 0.1 % after the global stage |
| B3 | global-objective re-encoding of the codes | PARTLY TRIED on products [26, 38, 47] (ceiling 0.096); NEW for the neuron container (prepare-then-recode never run [48]) | survives to ARITH |
| B4 | linear bypass for deleted neurons | CONTRADICTED [75, 90B, 117] | dropped work not linear; 70 % of inherited error non-linear |
| B5 | drop or merge whole blocks, rebudget | NEW (only hand protection was tried [3, 23]) | survives to ARITH; measured on CPU there |
| B6 | shared neuron dictionary across layers | CONTRADICTED [58, 89] | shared input factor -2 to -6 % KL; borrowed gates R2 .08 to .27 |
| B7 | rank-limited down for kept neurons | CONTRADICTED [72] | cutting down a second time is 70 % of the products' gap |
| B8 | hesitation-weighted calibration | CONTRADICTED [154, 66, 71] | 0 to 2 % ceiling |
| B9 | token-keyed correction (input token / bigram memory) | NEW in this form; output-side unigram part contradicted [133] | survives to ARITH (ceiling read on saved arrays) |
| B10 | seed-generated weights | NEW to the campaign; dominated in principle [13, 20] | a pseudo-random basis is worse than a lattice at equal rate; killed |
| B11 | accounting of norms and state | ALREADY in the account [93]; under 1 % of the budget | killed |
| B12 | recursive block plus low-rank deltas | NEW; needs uptraining of billions of tokens | ranked last, not designed |

Added after reading (not in BLIND, labelled as such):
| C1 | train the tied token table in the global stage | NEW; an accounting question (the table is billed apart and fixed today) | ARITH |
| C2 | STE / PV training of the neuron words in the global stage | NEW for neurons; the published pipelines do it on binary factors [19] | merged with B3 |
