# DESIGN.md (B, 2026-12-26)

Two designs, ranked on equal footing with and without the Tetra48 decoder (coordinator's update). Both answer the same
question: where the method stands against long training. My answer: it does not reach under 20 without a long stage;
the campaign's facts make a long stage cheaper and say what must move in it. Gains are *estimates* unless labelled.

## Design A. Long stage on the repaired neuron container, lattice codes re-chosen in the loop (Tetra48 as is)

### Mechanism, for a non-specialist
Today the method builds a small model in two moves: it deletes half of each MLP's neurons and stores the rest in
2-bit lattice words, repairs what it can in closed form, then trains only about 600,000 dials (scales and norms) for
about a million tokens. That last training is saturated: the model is at the limit of what those dials can fix. What
it lost is knowledge (rare words and names), and knowledge needs capacity to be stored again.
Design A keeps the same container and the same file format, and lets the stored numbers themselves move during a
longer training: each kept number has a hidden float copy that learns under the teacher's distribution; every few
hundred steps, the words whose hidden copy has moved most are re-coded to their nearest lattice word, and only a small
share at a time, so that the model never jumps. Training text is chosen where the compressed model is most wrong,
because 10 % of positions carry 58 % of the loss.

### What moves, with which target, in which order
1. Start: the recipe's block stage at 1.0 b/w (closed forms, stored first-token state), as today. F5: the start sets
   the level; this one is the best start the campaign has.
2. P step (every step): Adam on scales, norms and the hidden float copies of every kept word (MLP gate, up, down rows of
   kept neurons; both factors of q, k, v, o), loss KL(teacher || student) on the logits, plus nothing else (hidden-state
   MSE helps only when weights move: OneBit -0.28 nat in full QAT; add it as a second arm, not in the first test).
   The forward uses the CODED words times the trained scales; the float copies receive the gradient by straight-through.
3. V step (every K = 100 steps): for each matrix, the words whose float copy moved most since their last coding, up to
   a relative change of 1 % of the matrix (PV-Tuning's trust ratio), are re-coded by exact nearest Tetra word (the Rust
   search the coder already uses, without GPTQ feedback). A word is kept re-coded only if its own linearised loss
   change is negative.
4. Sampling: windows are drawn from a pool of 10 to 100 times the tokens needed, scored once by the student's mean KL to
   the teacher (a cached pass), and drawn in proportion to that score with a floor (no window probability under a
   quarter of uniform), re-scored every 20 % of the stage.
5. Structure moves at zero bit (optional, second test): at each V step, a kept neuron whose in-place price (one backward
   pass on the assembly, F6) falls under the best deleted neuron's is swapped, with its `down` column refit in closed form.

### Bits, line by line (the account of recipe.py at 1.0 b/w, unchanged; computed in [93, 107])
| item | count | bits |
|---|---|---|
| MLP: 1,482 kept neurons a block x 3 vectors x 1,024 entries at 48 bits / 24 entries | 28 blocks | 2.0 b/entry on kept entries |
| kept-neuron indices | 1,482 x 28 x 12 bits | 0.0011 b/w |
| attention: q, k, v, o products at ranks 336 / 264 / 264 / 336, factors in Tetra words | 28 blocks | inside the 1.0 |
| one f16 scale a row and a column a matrix, norms | | already billed in 0.9999 |
| stored first-token state from block S = 3 | 1,024 f16 a block | 0.0019 b/w |
| total (recipe's printed account, CR_b1.0_s0) | | 0.99988 b/w of the projections |
| added by Design A | float copies are training state, discarded; the sampling pool is data | 0 |
The tied token table stays frozen and billed apart, as in every reference.

### Decoder
Tetra48 unchanged: the file is the same kind of file with other words in it.

### New and borrowed
Borrowed: PV-Tuning's alternation and trust subset (2405.14852); straight-through estimation; student-uncertainty
sample selection (2602.01395); KL distillation. New as far as read: a long stage whose start is a closed-form repaired
deletion container (F5 says that start fixes the level); a lattice word inside a PV loop; selection justified by the
measured concentration of the compression loss; and the test of "deleting beats coarse coding" after a long stage.

### Expected gain (estimate)
Against the same tokens spent on scales only: -0.05 to -0.12 nat at 1e7 tokens, -0.12 to -0.25 at 1e8. Final test,
starting from the equal-steps block stage (0.59): 0.34 to 0.47 at 1e8 tokens, that is 17.8 to 20.2. From the measured
stacked run's block stage (0.727): 0.48 to 0.60.

### How it fails
- The V step flips too few words (a move is 1.81 x the coding error [26]): the stage collapses to scales only. Signal:
  under 0.5 % of words flipped per V step after the first 20 %. Remedy inside the design: a larger trust ratio; if the
  gain still does not separate from the control, the lattice is the wrong code for a loop, and Design B is next.
- The float copies drift from their codes (STE mismatch), training loss falls while the coded loss does not.
- Sampling overfits the hard windows: the held-out KL rises; the floor is there for that.
- 1e8 tokens is 10 to 15 $ on rented cards or about 31 h on this Mac: outside "hours", inside "a few dollars" at 1e7.
- Domain: the stage trains on WikiText train like the references; off-domain it will stay a model of WikiText [59, 87].
  A mixed pool (half web text) is the generic version, to be measured, not assumed.

### The cheapest decisive experiment (spec for someone else to run)
Model Qwen3-0.6B-Base, 1.0 b/w, seed 0, validation 20 windows of 2,048, E = ln(ppl / 11.817640). Start for every arm:
the stored block stage `~/llvq-sub1bit-runs/CR_b1.0_s0` reconstruction (34.25 before the global stage; 26.47 after
512 global steps). If the reconstruction before the global stage is not on disk, rerun `rcurve.sh 1.0 0` with
`--save-recon` and gate on 34.254675.
Arms, each 1e7 tokens (19,531 steps of 512 tokens, or 2,441 steps of 8 x 512), same windows, order, seed and lr for
scales:
| arm | what moves | why |
|---|---|---|
| G | scales and norms only (global_tune.tune as is), 1e7 tokens | the control at equal tokens; kills A if A does not beat it |
| A0 | G + float copies of every kept word, V step every 100 steps, tau 0.01, uniform windows | the design without sampling |
| A1 | A0 + KL-proportional window sampling | the sampling term |
| B | A0 with a scalar 2-bit grid and per-step STE on the same neurons (Design B) | the Tetra-free arm |
Lines to freeze and hash before the first step (numbers fixed now):
- L1 (primary): E(A0) <= E(G) - 0.05. KILL A if E(A0) > E(G) - 0.03.
- L2: E(G) inside 0.78 to 0.82 (the 512-step value is 0.806 and the stage is saturated [57]); if G falls below 0.76,
  the control itself was not saturated and L1 is reread against G's slope.
- L3 (sampling): E(A1) <= E(A0) - 0.02, or the same E with half the tokens (read on the logged curve).
- L4 (decoder): |E(B) - E(A0)| reported with its sign; Tetra stays first unless E(B) <= E(A0) - 0.03.
- Prediction to score, not a kill line: E(A0) = 0.70 (0.64 to 0.76); fraction of words flipped by the end 3 to 10 %.
- Log E at 2.5e6, 5e6 and 1e7 tokens for every arm; the slope per decade decides whether 1e8 is worth paying for
  (it is if A0's slope is at least 0.10 nat per decade steeper than G's).
Files to reuse: `ops/sub1bit/global_tune.py` (windows, teacher states, kl_grad, the loop), `global_float.py` (the
pattern of a trainable float factor beside frozen codes, its RAdam warm-up and its per-matrix lr rule), `recipe.py`
and `neurons.py` (which rows are kept, the account), `recode_dump.py` (how to get the coded words back), the Rust
`matquant` nearest-word search, `sink.load_sink`. Functions to change, in NEW files (never edit a file a running job
imports): `global_tune.tune` (line 122) becomes `tune_pv`: requires_grad on the float copies, a `v_step(model, copies,
tau)` every K steps that calls the nearest-word search on the selected words and writes them back into the coded
weights; `global_tune.training_windows` gets a `weights=` argument for A1; `rates` and the account are untouched and
must print the same 0.99988 b/w (a gate: refuse to run if they differ). For B, a `scalar2(x, s)` projection with
per-row scale and the STE in place of `v_step`.
Gate before any arm: A0 with lr 0 for the float copies must reproduce G bit for bit for 100 steps.
Time: G about 2.2 h, A0, A1, B about 3 h each on the Mac GPU (11 h in all, estimate), or about 1.5 $ an arm on an L4,
four arms in parallel in about 2 h. Cost to announce: about 6 $ on L4 for the four arms.

## Design B. The same long stage, Tetra-free (scalar 2-bit, or ternary on more neurons)

Mechanism: Design A with the lattice word replaced by a scalar grid with a per-row scale, so the projection is
elementwise and the straight-through estimator runs at every step, as in every published QAT. At 1.0 b/w: 1,482
neurons at 2 bits (scalar), or about 1,970 neurons at 1.58 bits (ternary with per-row scale).
Bits: identical account to A with the scalar width; ternary packs at 1.6 bits an entry (5 trits a byte), so 1,970
neurons x 3 x 1,024 x 1.6 x 28 = 271 Mbit for the MLP, the same as 1,482 at 2.0 bits (computed).
Decoder: a new kernel path (int2 or ternary dense GEMV); standard in other stacks; days of work. Loses the one-decoder
property and the lattice, which is the container's only element not found in print.
What leaving Tetra buys: a simpler loop, no search per V step, a per-step STE. What it costs in nat: +0.052 after short
training (S2 against REF, [132]), expected +0.02 to +0.05 after a long stage (estimate). It is the right design if A's
V step flips too few words (A's first failure mode) and the arm B of the experiment comes within 0.03 of A0.
Expected gain: as A minus 0.00 to 0.05 nat.

## Ranked last, not designed
- Recursive shared blocks with per-depth deltas (B12): billions of tokens of uptraining; a decoder change.
- Engram-style n-gram memory (B9) and block deletion (B5): killed in ARITH.md by their own numbers.
- Training the token table (C1): an accounting question for the operator, not a method.
