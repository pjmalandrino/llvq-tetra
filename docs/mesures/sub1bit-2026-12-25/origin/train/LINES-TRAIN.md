# Origin of compressibility, training arm: four paired runs of a small model. Lines frozen before any training step

Experiment agent, 2026-12-29, Mac GPU under the shared lock `encoder-law/GPU-BUSY`, 0 dollar. Written and hashed
before any step of the four runs and before any measurement of a checkpoint. The WikiText-2 test split is never read
(`lib.ids` refuses it). Code: `lib.py`, `train.py`, `measure.py`, `report.py`, `gpu.sh` in this directory.

## What exists before this seal (declared)
- A TIMING pilot: 80 optimiser steps of the frozen architecture at seed 0 (not a seed of the runs), nothing saved, no
  loss printed, only the wall clock: 22.0 s, so 18.3 min for 4,000 steps (computed from the pilot; `log/pilot.log`).
- `DEBUG=1 measure.py`: the algebra checks on a toy of another shape (2 blocks, width 32, hidden 48, seed 0, CPU, 8
  windows); it prints "debug ok" and the keys, no number of any family. I have seen no concentration, redundancy,
  sensitivity or absorption number of any model of this shape.

## Model (lib.py)
Pre-norm transformer of the shape of the lab's bench models: 8 blocks, width 256, 4 heads (RoPE, causal), gated MLP
down(silu(gate x) * up x) with hidden 768 (ratio 3, as Qwen3), RMSNorm, no bias, tied input and output embedding,
context 256. The WRITER of a MLP is `down` (256 x 768). Initialisation: normal .02, the two residual writers (attention
`o`, MLP `down`) at .02 / sqrt(16). About 16.7 M parameters, of which 9.9 M in the embedding.
Tokenizer: Qwen3-0.6B-Base, as cached by the lab (`cache/ids_da87bfb608c1_{train,validation}.npy`).
DEVIATION, declared: the embedding table is restricted to the 38,805 token ids that occur in the TRAIN split, plus one
UNK row; .49 % of the validation tokens fall on UNK (computed). The full 151 k table would be 4 times the model.

## Data and runs (train.py)
WikiText-2 TRAIN only, 2,518,423 tokens, cut into 9,837 non-overlapping windows of 256 (+1 target). No larger corpus:
dclm-edu is on disk but the order's default is kept. Batch 32, 4,000 steps (13.0 epochs: the model WILL pass into
memorisation; the validation loss says when). AdamW, betas (.9, .95), learning rate 1e-3 after 100 warm-up steps then
cosine to 1e-4, gradient clip 1.0, float32.
Weight decay .3 (decoupled) on every matrix, embedding included, never on the RMSNorm gains; 0 in the twin. Why .3
and not .1: the summed learning rate is about 2.2, so .3 shrinks an unsupported weight by about half over the run
(computed); at .1 the shrink would be 20 % and a null would be a null of dose.
  A: seed 1, weight decay .3     B: seed 1, none     C: seed 2, weight decay .3     D: seed 2, none
Inside a pair: same initial weights (built on CPU from the seed alone) and the same order of examples (generator
1000 + seed). MPS is not bit-reproducible; checkpoint 0 of a pair is checked identical by hash.
Checkpoints at steps 0, 40, 200, 400, 1000, 2000, 3000, 4000 (0, 1, 5, 10, 25, 50, 75, 100 %), 67 MB each, 2.1 GB.
At each: TRAINING LOSS on 256 fixed train windows (rng 5) in evaluation mode, validation loss on all 1,024
validation windows, the Frobenius norm of all matrices and of the writers.
Order: A, B, C, D, each under the lock, released between runs; then the measurements, one lock stage a run.

## Measurements at every checkpoint (measure.py)
Validation windows of 256, permutation rng 11: SELECTION = the first 32 (scores of the data rules, calibration of the
equal-error level), MEASUREMENT = the next 64, disjoint. Every number below is read on the 64, all 256 positions.
Notation for MLP l: a the hidden activations (clean pass), W the writer, G = W a the response, G_i = W[:, i] a_i.
STATISTIC, named in advance: per MLP, the WINDOW MEDIAN of the per-window ratio (mean beside); a cell (run,
checkpoint) is the MEAN OVER THE 8 MLPs of those medians. For KL and top-1: window median, mean beside.
1. Concentration. Half of the 768 neurons removed (the 384 smallest by the rule); lost share = <G_removed, G> / |G|^2,
   sums over the tokens of a window. Rules: random (rng 500 + l); writer column norm; clean energy |W[:, i]|^2 sum a_i^2;
   contribution phi_i = sum_t <G_i, G> / sum_t |G|^2 (the two data rules scored on SELECTION). Gini of max(phi_i, 0)
   on measurement (the negative mass beside), and Gini of the energy shares.
2. Redundancy. Participation ratio tr(S)^2 / |S|_F^2, divided by the dimension, of: the contribution Gram
   K_ij = sum_t <G_i, G_j> (768); the activation Gram sum_t a a' (768, not centred); the response Gram (256).
   Coherence |G|^2 / sum_i |G_i|^2 beside (1 = orthogonal contributions).
3. Local sensitivity. Clean error |L a|^2 / |W a|^2 of a FIXED change L of the writer: rounding to nearest at 3 and
   4 bits (symmetric, 2^b - 1 levels, one scale an output row = its largest magnitude); magnitude pruning of half of
   the entries.
4. Absorption at EQUAL local error .15 at every MLP, every checkpoint, every run, calibrated on the SELECTION Gram
   (tr(L C L') / tr(W C W')); the error reached on MEASUREMENT is reported. Classes: N unbiased Gaussian noise (2
   draws, rng 7000 + l + 100 d, exact); P magnitude pruning, the count by bisection. Secondary, mine: M neuron
   deletion in increasing clean energy (nearest count), R plain SVD cut of W (nearest rank). All 8 writers changed
   together: joint KL(original || changed), top-1 agreement; each alone: the 8 single KLs, their plain sum per
   window; JOINT OVER PLAIN SUM per window, window median (ratio of means beside). The lost response
   -<L a, G> / |G|^2 of each class is reported.
5. The fixed coder: the rounding of point 3 on the 8 writers together: joint KL, top-1, joint over sum. Secondary:
   the same rounding on every matrix of the blocks (q, k, v, o, gate, up, down).
Every quantity is tabulated against the step AND against the training loss.

## Comparison at comparable loss (for P2 and for every weight-decay reading)
For a pair and a checkpoint of the weight-decay run, the twin's quantity is linearly interpolated in TRAINING LOSS
between the twin's two checkpoints that bracket that loss. No value if the loss is outside the twin's range. The
decision is at the 100 % checkpoint; 50 % and 75 % beside. The same-step difference is printed beside, never alone.

## What this design cannot decide (written now)
Two seeds: a pair difference that the two pairs do not share is not an effect. One architecture of 6.8 M block
parameters on 2.5 M tokens: late checkpoints memorise, which a pretrained model does not. Checkpoint 0 has almost
flat logits: its KLs are small numbers and its top-1 agreement is fragile; ratios are still defined. One level (.15).
