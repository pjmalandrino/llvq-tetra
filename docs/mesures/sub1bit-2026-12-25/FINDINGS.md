# Tetra under 1 bit a weight: what is measured so far (2026-12-24, Mac M3 Max)

Shared context for the exploration agents. Every figure is *measured* on this Mac unless labelled, one seed unless
said. Mac figures compare only with Mac figures (the Linux figures of the study note do not reproduce here).

## Object and pipeline

- Model: Qwen/Qwen3-0.6B-Base, 28 blocks, hidden 1024, projections q 2048x1024, k and v 1024x1024, o 1024x2048,
  gate and up 3072x1024, down 1024x3072. 196 projections, about 440 M weights. The tied embedding stays in full
  precision and is billed apart.
- Format: each projection W (n x m) is a product A B^T. Both factors are coded with 44-bit Tetra words (`tetrak10`,
  a word covers 24 entries, 1.83 b/entry, a subset of the Leech lattice code the repository serves at 48 bits). Rank
  r is set by the budget: r (n + m) 44/24 = 1.0 n m bits, so r is about 336 for q. Total 0.988 b/w with one f16
  scale a row. Spec string `*=lr:1.0:mq:tetrak10:44`.
- Coding of one matrix (`c_lr_mq` in `ops/sub1bit/sandbox.py`, helpers in `factor_duel.py`): activation-weighted
  low-rank fit under the Hessian H = X^T X of the matrix inputs, B coded by the Rust coder `matquant` (GPTQ feedback
  under H, exact nearest Tetra word), A refit by least squares given coded B, A coded.
- Block stage (`--train comp`): block after block, the student stream comes from the coded blocks before. In a block
  the stages q+k+v, o, gate+up, down are coded in turn; after each, the still-float matrices of the block, one scale
  a row and a column of each coded matrix and the two norm weights are trained (Adam, one window of 2,048 tokens a
  step) to reproduce the ORIGINAL block's output. Loss: per-token relative squared error on positions 1 onward, plus
  a term on one-token sequences for position 0 (`--firsts`), because position 0 carries 97 to 99 % of the stream's
  energy from block 2 on.
- Global stage (`global_tune.py`): codes frozen; one scale a row and a column of every matrix and the norm weights
  (about 545,000 scale values, 64,512 norm values) trained on KL(teacher || student) on the logits, windows of 512
  tokens. Adds no bit.

## Perplexity, WikiText-2 validation, 20 windows of 2,048, original model 11.82, 0.988 b/w

| run | perplexity |
|---|---|
| A: block stage at last night's budget (56 steps a block, 32 calibration windows) | 128.66 |
| A + global 64 steps on 64 windows | 74.42 |
| A + global 512 steps on 512 windows | 55.97 |
| B4: block stage with 4 times the steps (224 a block), 64 calibration windows | 89.33 |
| B4 + global 512 steps | 44.42 |
| P3: blocks 0 to 2 as served 48-bit Tetra words at 2.03 b/w, the rest products at 0.87 (0.996 b/w), base budget | 122.60, then 71.39 after global 64 |

Published on the same checkpoint at 1 bit with binary factors (*reported*, test split): NanoQuant 27.56 for 12.66,
ShamAN-Q 22.96. Without any training the product reads about 550 and the direct narrow word 16,000 (Linux figures).

## What the measurements say

1. Training budget pays at both stages and the gains add. Neither has clearly saturated. In the global stage the
   training KL and the held-out KL stay level (1.31 against 1.41 at the end of B4 + global 512): no overfitting, and
   the held-out curve flattens in the last quarter under the cosine schedule (1.417 then 1.413).
2. The per-block output error does not track perplexity. Outside position 0 the held-out relative error of a block's
   output sits at 0.20 to 0.27 in every run (A: 0.23 to 0.27; B4: 0.19 to 0.26) while perplexity moves from 129 to 89.
   With clean first blocks (P3: 0.05 leaving block 2) it climbs back to 0.24 by block 7. The stream error reaches an
   equilibrium instead of accumulating.
3. Protecting the first blocks is neutral on the whole model, although it was large on a 4-block bench.
4. The coded model sometimes creates at position 1 the massive activation the original creates only at position 0
   (2 to 5 validation windows of 20). Those windows are not worse than the others: extra NLL 2.43 against 2.37 nats
   in run A. The loss is diffuse.
5. On the tokens with the largest error the student's state has about a third of the teacher's energy (for example
   81 against 230, 1,199 against 3,190): the student undershoots the norm. Not measured over all tokens.
6. Extra NLL against the original is close to uniform across windows (2.0 to 3.0 nats in run A, 1.3 to 1.9 after
   global 512).
7. Upstream preparation (operator's idea, 4-block bench, 8 validation windows, original 9.414, baseline 18.05 / 18.41
   / 21.65 over three seeds): factors kept in full precision and trained 64 steps a block before coding.
   - control (plain training, no penalty): 16.86 / 16.23 / 19.32. Better than the baseline by 1.9 on average, which is
     more training steps and nothing else.
   - proximal pull toward the coder's output (ProxQuant / ADMM pattern, mu up to 0.1, target refreshed every 8 steps):
     18.34 / 18.96. The final coding step then moves the product by 0.5 % under H instead of 3.6 %, but the prepared
     full-precision model is already at 18.2 (control: 14.35). The damage moves into the preparation.
   - rank annealing from 1.5 r to r in three drops: 16.25 / 16.89 / 18.45, not separable from the control.
   - both: 20.37 (one seed).
   - Going to budget-rank factors alone costs 1.41 times the original perplexity before any coding (13.28).
8. Factor word width at equal bits (4 blocks, seed 0): 35 bits 21.00, 41 bits 18.51, 44 bits 18.05, 48 bits 17.96.
   Flat from 41 to 48, inside seed noise.
9. Learning rates times 3 on the 4-block bench: 16.54 (weights), 17.30 (scales), inside seed noise.
10. Seed noise on the 4-block bench is 10 to 15 %. Do not trust a 4-block difference under that.
11. Rank truncation and coding share the error of one matrix about evenly: block 0 q at 1 b/w, rank-336 fit alone E =
    0.0135, after coding the factors 0.026 (E is the relative error under H).
12. Per matrix, last night's study (layer 13 of Qwen3-1.7B at 0.75 b/w, Tetra through a noise model) put Tetra factors
    within 0.1 to 0.6 dB of binary factors. On this bench's block 0 the binary arm is far worse (q 0.063 against
    0.037). A whole-model comparison at equal training is running.
13. Tetra-k word family on a Gaussian source: every width sits 0.96 to 1.27 dB above the Shannon bound of its rate.
    Words below 35 bits carry no gain bit; a matrix is rebuilt as constant x row scale x point.

## Where things are

- Worktree: `/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit`. Read
  `ops/sub1bit/README.md`, then `docs/mesures/recherche-tetra-sous-1-bit-2026-12-24.txt` (the study note; its section
  8 summarizes nine papers read in full), then `ops/sub1bit/sandbox.py`, `global_tune.py`, `factor_duel.py`,
  `prepare.py`, and `llvq-search/src/tetra/narrow.rs` for the word.
- Stored coded models (safetensors, one file a block): `~/llvq-sub1bit-runs/A/recon`, `B4/recon`, `G512/recon`,
  `B4_g512/recon`, with `result.json` (per-matrix error and bits) and logs beside them.
- Python: `/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python` (torch CPU, numpy, scipy).

## Added at 11:45 from the exploration agents (indicative: 2 or 3 windows of 512 tokens, one seed)

14. Binary factors on the 4-block bench at equal bits (0.987 b/w, one seed): ADMM start 47.71, GPTQ start 56.88,
    against 18.05 for Tetra factors. 400 ADMM iterations do not beat 100 on block 0 (q 0.074 against 0.065).
15. Lattice agent (`explore/lattice/`): the factor entries are Gaussian to 0.04 dB, the word is not where the loss is.
    Per-matrix E falls by 0.3 to 0.8 dB when A is coded first and B is coded with feedback along the rank under
    M = A^T A, and by 0.8 to 1.6 dB on o and down with a 35-bit word for B and the 48-bit word for A. No perplexity yet;
    being wired as a compressor (`ops/sub1bit/product2.py`).
16. Training agent (`explore/training/`): KL(teacher || student) a token is 2.69 for A, 2.23 for B4, 1.51 for B4 +
    global 512. The global stage lowers KL while RAISING the stream error at every depth. KL is created mostly at the
    end: with the student restarted from the teacher's state at depth L, B4 reads 2.02 at L=4, 1.58 at 14, 1.05 at 20,
    0.79 at 24, 0.56 at 26, 0.27 at 27 (full: 2.23). The student's error is 3 to 5 times more harmful than isotropic
    noise of the same norm, and KL is super-quadratic in it (exponent 2.4 to 2.9), so a Fisher weighting is the wrong
    tool. On block 27 with scales only, training on tail KL lowers held-out KL by 34 % and raises the block error by
    58 %; training on the block error does the opposite. The norm undershoot of finding 5 is the least-squares
    shrinkage and costs nothing (oracle rescale: 0.000 nat).

## Added at 12:00: independent review (`explore/review/`), and the operator's frame

17. First 4 blocks of stored runs spliced into the original model (8 windows, original 9.414): A 17.83, B4 14.60
    (seed 1: 14.16), B16's first four blocks 12.73. Each fourfold budget multiplies the loss (in nats) by about 0.68,
    no plateau. From A to B4 the first blocks gain 31 %, the last three only 9 %, and those three carry a third of
    B4's loss.
18. Corrections. The "equilibrium" of point 2 is an artefact: the teacher's constant mean vector holds 23 % of the
    stream energy after block 0 and 66 to 72 % at the end; around the mean, B4's error climbs from 0.29 to 0.55, so
    it accumulates. Perplexities read BEFORE the global stage are inflated by miscalibration (one temperature
    recovers about 38 % of what 512 global steps gain): compare arms after the same global stage. An affine readout
    from B4's last state to the teacher's leaves 44 to 46 % of the centred variance unexplained: the information is
    lost, not misaligned.
19. What the published binary-factor pipelines do that this one does not (*reported*): codes refined after the
    start by a straight-through estimator; a float-tuning round before each of the 7 matrices of a block; rank that
    grows with depth; 128 windows for 8 epochs a stage. Per-rank middle scales were measured worse by one of them.
20. Per-matrix coding is already close to its bound: last night's reverse water-filling bound at 0.75 b/w is .030
    for q where the product reaches .039 (about 1 dB). Gains must come from somewhere else than a better code of one
    matrix in isolation.

## The operator's frame (binding for every proposal)

- The working goal is parity or near parity with the published sub-1-bit results at laptop means. Doing BETTER needs
  something they do not have.
- Not a pale copy of a published pipeline: a mechanism lifted from NanoQuant or ShamAN-Q is not a contribution.
- No empirical tweak specific to this model (hand-picked block lists, per-type constants tuned on Qwen3-0.6B). A
  rule must be derived, or measured by a procedure that would run unchanged on another transformer.
- Everything local: one Mac, CPU, hours not days, $0.

## Added at 12:10: format agent (`explore/format/`), untrained codings, indicative

21. The Hessian H = mean x x^T gives position 0 a weight of 1/2048 while the softmax sends it a large share of the
    attention. Coded keys and values are badly wrong there (blocks 9 and 18: key error 0.44 / 0.55 and value error
    1.06 / 1.99 at position 0, against 0.07 and 0.24 elsewhere), and the trained models keep that error (A, B4, B4 +
    global 512: about 0.29 for the key, 1.0 for the value). 90 % of the KL caused by coding k alone is that one
    vector. Adding 0.3 E[x0 x0^T] to H for q, k, v halves the KL of q+k+v on untrained blocks (0.0715 to 0.0337) for
    1.3 % more plain error. The constant is a guess; the principle (weight a token in the Hessian by the attention it
    receives) is known (RSQ). Patching k0 or v0 after training makes a trained model worse.
22. An equal-pivot gauge for the factors (A^T A proportional to I, equal 24-block pivots of B H B^T, built by a
    geometric mean decomposition) lowers per-matrix E by 4 to 16 % at 0 bit and matches the uniform-word floor;
    multiplying B^T by sigma^(1/4) before the random rotation gets most of it. On the model: a few percent of KL.
    A middle diagonal gains 0.1 %. KL per unit of E is about 0.9 for k and 0.6 for gate, against 0.15 to 0.25 for q,
    v, o, down: total E is a poor guide to what matters.

## Added at 12:45

23. Protecting the LAST four blocks does not pay either. L4 (blocks 24 to 27 as served 48-bit Tetra words at 2.03
    b/w, the other 24 as products at 0.775, total 0.9535 b/w, run A's budget): 169.55 before the global stage, 80.74
    after 64 global steps, against 128.66 and 74.42 for run A at 0.9876 b/w. The rates are not equal (3.5 % fewer
    bits for L4), so the reading is "no gain large enough to pay for 0.2 b/w less on 24 blocks". With point 3 (first
    blocks, neutral) this closes hand-made depth allocation at the block level.
24. Seed noise on the whole model is small at the block stage: B4 reads 89.33 at seed 0 and 89.22 at seed 1 (20
    validation windows, before the global stage). The 10 to 15 % noise of point 10 belongs to the 4-block, 8-window
    bench.

## Added at 13:20: second wave (`explore2/`)

25. Structure agent (`explore2/structure/`, untrained codes of ONE block spliced into the original model, 3 windows):
    one backward pass through the block (white cotangent at the block output scaled by 1/rms of the target) gives
    each token's weight in each matrix's Hessian with no constant. Position 0 carries 89 to 90 % of the key's weight
    and 70 to 89 % of the value's, about 0 for q, o, gate, up, down. Coding q, k, v under that derived metric (output
    side folded in through the exact value/output gauge) cuts the KL of a whole coded block by 28 % (block 9) and 30 %
    (block 18) at 0 bit, while the plain error E gets worse. A closed-form ridge refit of `o` and `down` on the coded
    activations before coding them takes block 9 to 37 % below the baseline. Nothing trained yet; the whole-model
    trained test is running. Exact symmetries: a full invertible map per value head between v and o; a non-zero scale
    per neuron between up and down; for q and k only a positive scale per head (the key and query norms kill the rest).
26. Lattice-moves agent (`explore2/moves/`): the smallest move of a 44-bit Tetra word is 1.81 times the word's coding
    error (21 % of its energy), so a move is not a small step; the lattice's advantage over sign flips is direction
    (cosine 0.71 with a random descent direction against at most 0.63). On block 27, 300 moves of 190,464 words take
    held-out KL from 0.271 to 0.199, but one scales-only step reaches 0.205 and the two did not add. Ceiling of the
    direction estimated at 13 to 28 % of the remaining KL. A ceiling run (A in floats under the global KL) is queued.
27. Algebra agent (`explore2/algebra/`): replacing `down`, just before it is coded, by the ridge least-squares map
    from its student inputs to (teacher block output minus student mid state), with NO gradient step, reads 14.64 on
    the first 4 blocks spliced into the original model, where the B4 block stage (224 steps a block) reads 14.60 and
    run A (56 steps) 17.83. The mechanism is published (LoaQ, QEP); its use in place of the training stage under 1 bit
    was not found. It hurts at block 27 (KL 2.007 against 1.919 for the original matrix coded; B4's own trained `down`
    reads 1.999 there) and at block 2 for position 0. A second-order step on KL is unusable: the safe step is 100
    times below the Newton step. A whole-model run (`LS`, base steps plus the solve, then global 512) is running;
    reference 44.42.
28. Product coding recipe of point 15 on the whole model, no training (`lr2` specs, `ops/sub1bit/product2.py`): per-type
    mean E falls on every type and both seeds (q -0.8 dB, k -1.1, v -0.6, o -1.6, gate -0.6, up -0.5, down -1.6) at
    fewer bits (0.9818 against 0.9855 b/w untrained), but perplexity reads 704 against 598 at seed 0 and 393 against
    658 at seed 1. Untrained perplexity at 30 to 60 times the original is too noisy an instrument. Not tested under
    training. The trained whole-model pipeline is the instrument to use: B4 + global 512 reads 44.42 and 44.05 on two
    seeds (0.8 % apart).

## Added at 14:35: the derived metric holds under training

29. Run A's recipe with the derived metric for q, k, v (`ops/sub1bit/metric.py`, run `explore2/structure/runs/M1`,
    seed 0, 0.9876 b/w, validation, 20 windows, original 11.82): 104.64 before the global stage against 128.66
    (-18.7 %), and 59.53 after 64 global steps against 74.42 (-20.0 %); held-out KL 1.602 against 1.839. The metric
    costs 784 s of a 3,257 s block stage. Whole-model seed noise is 0.8 %. Stacked run at B4's budget (`MB4`, then
    `MB4_g512`) is running; reference 44.42 and 44.05.

## Added at 14:55

30. Closed-form `down` on the whole model (run `LS`: B4's arguments with 56 steps a block plus the solve): 65.84 before
    the global stage, against 89.33 for B4 (224 steps) and 128.66 for run A. Its 512-step global stage is running.
31. Preparation before coding, second round (`prep2/`): no arm beats the equal-steps control. The pull's target stops
    changing after about 16 steps, so a pull only walks the factors to a code already chosen; a dual variable never
    converges with a feedback coder. Block-level preparation is closed. What the day shows instead: the choice of the
    point matters, and it depends on the metric (point 29).
32. Ceiling run, in progress (`explore2/moves/ceiling/`): from B4 + global 512 (44.42), 256 more steps on scales only
    read 43.18 (held-out KL 1.413 to 1.386); with one factor of every product in floats the held-out KL is 1.338 at
    step 128 of 256.
33. A load governor pauses and resumes jobs on this machine (`~/llvq-sub1bit-runs/governor.sh`): a process of yours
    found in state T was paused by it and will be resumed automatically; never send SIGCONT yourself.

## Added at 15:00: literature scout (`explore3/literature/NOTES.md`) and scale agent (`explore3/scale/`)

34. Novelty, as read: both findings are KNOWN IN ANOTHER REGIME. The first-token diagnosis (position 0 weighs 1/T in
    the Hessian yet carries most of the k and v gradient energy) was posted publicly in October 2026 for low-rank
    FLOAT compression of Qwen3 models ("sinkdeflation": a mixture weight of 0.3, the constant of point 21, or factors
    exact on the sink). BoA (2406.13474) has the form of the v metric, GuidedQuant (2505.07004) the principle of the
    q and k metric with the end loss's gradient, RSQ (2503.01820) attention-received weights. The closed-form target
    of point 27 is LoaQ's (2509.06297) at 2 and 3 bits with a tuned dose. Not found: a joint gradient-derived token
    metric for q, k, v on quantized low-rank factors or under 2 bits or with a lattice word, shown to hold after
    training; a closed-form solve measured as a replacement for block training steps. Confirmed by reading the code:
    NanoQuant caps each token's input and gradient norm at the 99.9th percentile and accumulates input and gradient
    statistics separately, so a joint token weight never exists there; ShamAN-Q keeps the clip and recomputes its
    input statistic with no gradient weighting.
35. Warning from the closest ablation (AA-SVD, Table 5): a closed-form target anchored to the original output is
    ahead without block training (12.19 against 13.11) and behind after it (8.52 against 8.35).
36. "Small means" is a hardware claim only: the published methods take 1 h 12 and 1 h 59 on one A100 for this
    checkpoint (*reported*); run B16's block stage alone took over 4 hours here under load.
37. Scale (cost model fitted on today's logs): 4B is the largest model the code handles in 64 GB; 8B and 14B need the
    untied output head loaded (today `load_model` drops `lm_head.weight`: silent wrong perplexity on untied models),
    one block's weights in memory at a time, and the global stage run through the factors. The published ratios fall
    little with size (1 bit: 2.18 to 1.71 from 0.6B to 14B for one method, 1.81 to 1.71 for the other). The project's
    bar (beat the smaller sealed model at about 2.7 b/param in the same memory) needs about 1.22 at 14B, which maps
    to a perplexity of 15 to 16 on this 0.6B bench.
38. Ceiling of code refinement: from B4 + global 512, one factor of every product in floats under the global KL for
    256 steps reaches held-out KL 1.290, against 1.386 for scales only: 0.096 nat, under the 0.15 set in advance.

## Added at 16:50: state of the recipe (read this before coding anything for tonight's run)

39. After the same 512-step global stage (validation, 20 windows, original 11.82, 0.988 b/w unless said): plain pipeline
    55.97 at 56 steps a block, 44.42 / 44.05 at 224 (two seeds), 35.30 at 896 (budget curve in nats: 1.555, 1.320,
    1.094). Closed-form `down` at 56 steps: 40.47. The combined recipe (derived metric for q, k, v + closed-form `down`
    + dose chosen a block by KL through the original tail; `ops/sub1bit/metric_ls.py --metric --ls-down --dose`) at 56
    steps: 36.79 (60.49 before the global stage), run `MLSD_mps` on the Mac's GPU in 23 + 4.4 minutes.
40. Tail KL as the block-stage loss is closed: 45.49 against 44.42 after the global stage. The global stage is an
    equaliser: a brick survives it only if it changes which codes are chosen.
41. GPU: `sandbox.py`, `global_tune.py`, `metric.py`, `metric_ls.py` take `--device mps`; the CPU path is bit-identical
    to before. Global stage: 0.4 s a step on the GPU, same result as the CPU to 5 digits (44.4233 against 44.4237).
    Block stage: about 48 s a block for the combined recipe, of which 17.7 s of coding on the CPU. Launchers:
    `~/llvq-sub1bit-runs/gpu.sh <name> <script> <args>` (adds `--device mps`, logs to `<name>.log`, output in
    `<name>/`). NEVER edit a launcher or a script that has running instances: write a new file.
42. The pipeline amplifies rounding: per-matrix E moves by 1e-2 and untrained perplexity by tens of percent under a
    6e-8 perturbation. Compare runs on the same device; the trained whole model moves by 0.8 % between seeds.
43. Running at 16:50 on the GPU, all with the combined recipe: `MG4` and `MG16` (224 and 896 steps a block), `MG1_s1`
    (second seed), `ST_QV` (bits moved from q to v: `q=lr:0.57`, `v=mq:tetrak10:pad`), `ST_ALL` (the same plus the
    `lr2` product coding of `product2.py` on k, o, gate, up, down; specs in `~/llvq-sub1bit-runs/stack_specs.sh`).
    With `lr2` a block takes about 190 s instead of 48: `down` alone codes in about 35 s and the dose codes it three
    times.

## Added at 19:45: THE STACKED RUN (start here for anything that comes next)

44. Run `CM_s0` (`~/llvq-sub1bit-runs/compile.sh 0`): the combined recipe (`metric_ls.py --metric --ls-down --dose`) at
    896 steps a block on 128 calibration windows, then `global_tune.py` for 2,048 steps on 2,048 windows, on the Mac's
    GPU, seed 0, 0.9876 b/w. Validation, 20 windows: 43.46 after the block stage, 28.13 after the global stage
    (original 11.82; held-out KL 1.289 to 0.920). TEST split, all 146 windows, read once: 32.66 for an original at
    12.66, a ratio of 2.58, where the published binary-factor methods report 27.56 (2.18) and 22.96 (1.81) on the same
    checkpoint. Models: `~/llvq-sub1bit-runs/CM_s0/recon` (after the block stage, with `result.json` and the full log
    `CM_s0.log`: per-block dose, ridge, stream errors, clocks) and `~/llvq-sub1bit-runs/CM_s0_g2048/recon` (final).
    The test ratio is 8 % above the validation ratio; the cause is not established.
45. The recipe against budget, after the global stage (validation, 20 windows; 512 global steps unless said): plain
    pipeline 55.97 / 44.24 / 35.30 at 56 / 224 / 896 steps a block; recipe 36.79 / 34.92 at 56 / 224 steps and 28.13
    at 896 steps with the 2,048-step global stage. The recipe's own gain shrinks as the budget grows (derived metric
    alone: -20 % at 56 steps, -8 % at 224). The published pipelines spend about 8,200 window passes a block, nine
    times this run.
46. Seed sensitivity is one failure mode: `MG1_s1` (recipe at 56 steps, seed 1) reads 46.91 against 36.79 at seed 0,
    and the whole gap is ONE validation window (+6.57 nats, first-position energy 0.00 of the original's): its first
    token ('\n\n') occurs once in the 2.5 M tokens of the train split and never in the 2,048 one-token sequences of
    `--firsts`, which hold about 985 distinct tokens; 62 of the 146 test windows start with a token never seen there.
    `sandbox.py --firsts-vocab` trains the first position on all 38,805 distinct train tokens instead; on the stacked
    run it changed nothing (`CM_v0`: 28.66 validation, 33.00 test), that seed having no collapsed window.
47. Closed during the afternoon: tail KL as the block loss (45.49 against 44.42 after the global stage: the global
    stage is an equaliser, a brick survives it only if it changes which codes are chosen); dropping `--firsts` for
    derived stream weights (89.42 against 59.53); ADMM or a pull toward the codes before coding; code refinement has a
    low ceiling (one factor fully in floats under the global KL: 39.38 against 43.18).
48. Written and waiting, none proven on the trained model: `lr2` product coding and its fast in-process coder
    (`~/llvq-sub1bit-runs/coder/`, about 4 times faster, not installed; the equal-pivot gauge never run); prepare then
    recode (`ops/sub1bit/global_float.py`, `recode_dump.py`, chain in `~/llvq-sub1bit-runs/recode/`, never run end to
    end); bits from q to v (35.98 against 36.79 at 56 steps); the one-command runner `ops/sub1bit/stack.py`.
49. Tools: `~/llvq-sub1bit-runs/gpu.sh <name> <script> <args>` runs a script of `ops/sub1bit/` on the GPU; a global
    stage of 512 steps takes about 5 minutes, a block of the recipe 48 s at 56 steps and about 170 s at 896. Python:
    `/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python`. The load governor is OFF: check
    `sysctl -n vm.loadavg` yourself. Never edit a script or launcher that has running instances; write a new file.

## Added at 21:00: autopsy of the stacked model (`deep/autopsy/`, final model `CM_s0_g2048`, measured)

50. By depth (restart from the teacher's state at depth L, validation, 20 windows, excess 0.867 nat): 97 % of the loss
    is created after block 2, 74 % after 12, 54 % after 20, 48 % after 24, 35 % after 26, 19 % by block 27 alone (this
    morning on B4: 35 % after 24, 12 % by block 27). Restoring groups of four blocks to the original removes 0.073,
    0.024, 0.032, 0.037, 0.053, 0.044 and 0.138 nat (0.40 of 0.87 in all); restoring block 1, 2 or 3 alone makes the
    model WORSE.
51. By type: putting any single type back to the original in all 28 blocks makes the model worse (excess 0.90 for q,
    0.88 k, 1.30 v, 2.36 o, 0.93 gate, 1.33 up, 1.38 down, against 0.867; all seven: 0.000). The trained model is a
    jointly compensated system; restoration cannot give a marginal loss a bit by type, and a brick that lowers the
    error of one matrix in isolation should be expected to be absorbed.
52. By token: target tokens seen 10 to 999 times in the train split are 38 to 40 % of the tokens and 64 to 65 % of the
    excess (excess 1.3 to 1.8 nat a token there, against 0.3 for tokens seen 10,000 times or more). It is capacity,
    not coverage: at equal frequency, rare targets that appear in the global stage's training text lose as much as
    those that never do. The student is flat (entropy 3.36 against 2.46). By the teacher's own difficulty, the loss
    sits on easy to moderate tokens; the hardest fifth carries 8 %. No first-token effect is left: positions 0 to 15
    hold 0.5 % of the excess, and positions the global stage never trained (512 to 2,047) lose 0.03 nat more.
53. The 8 % gap between the validation and test ratios is mostly sampling: the first 20 test windows read 0.809 nat,
    better than validation; a 20-window mean has a bootstrap spread of 0.037 nat (about 4 % in perplexity) as an
    absolute level; the test split's larger share of rare tokens explains 0.031 nat. There is no generalisation gap:
    held-out KL of the global stage 0.920, validation KL 0.926, test KL 0.990.
54. Rank against code cannot be separated on the trained model. Untrained, every matrix at its float rank-r fit reads
    4.78 nat. The rank fit of k under the plain Hessian costs +0.65 nat, +0.02 once position 0 is weighted.

## Added at 21:10: mechanisms agent (`deep/mechanisms/`, no training run; splices of one coded block, short windows)

55. The tied token table (155.6 M entries against 440 M projection weights) is free to compress to 8 bits: 0.0000 nat
    in the coded model. Uniform 4, 3 and 2 bits cost 0.052, 0.21 and 0.68 nat. Bits given to a row by its token's
    frequency, read from the byte-pair merge order alone (no data, no side information; b_t = a + 1/2 log2 p_t),
    do at a mean of 3 bits what uniform 4 bits do, on five kinds of text (WikiText, C4, French, Python, GSM8K). At an
    equal whole-model size of 1.84 b/param, a merge-order table at 3.02 bits leaves about 1.42 b/w for the blocks
    instead of 0.988. Nothing trained yet. Under the projections-only accounting of the published methods this does
    not move the headline; under the whole-model accounting (4.91 b/param today) it is the largest lever found.
56. Splicing one stored block at a time into the original model gives a U along depth (block 0: 0.209 nat, blocks 12
    to 15: about 0.03, block 26: 0.113, block 27: 0.235), which is why both hand-made schedules failed (P3 paid for
    blocks 1 and 2, L4 for 24 and 25). Trained redistributions kept 26 to 37 % of what the splices predicted. The
    splice overstates block 0 (restoring it in the trained model removes 0.0035 nat).
57. Tokens seen under 1,000 times in the train split and new to the context are 26.5 % of the tokens and 50 % of the
    excess; tokens already in the context are not worse at equal rarity: the model loses stored vocabulary knowledge,
    not copying. The global stage is capacity-limited (train KL 0.931, held-out 0.920, flat over its last 768 steps).
58. Rejected by measurement there: exact solves of `down` then `up` for the whole MLP (9.4 % less held-out error before
    coding, 1 % of tail KL left after it); one input factor shared across blocks and types (-2 to -6 % KL for fewer
    bits, far under its noise-model prediction); value and output coded as one circuit a head (under 4 %,
    *computed*). The 0.096 nat ceiling of point 38 is not tight (one factor, 256 steps, curve still falling).

## Added at 21:25: out of domain and first position (`deep/domain/`, measured, no training, first 20 windows a corpus)

59. THE SUB-1-BIT MODEL IS A MODEL OF WIKITEXT. Ratio coded / original perplexity of the final model `CM_s0_g2048`:
    2.38 on WikiText-2 validation, 6.66 on C4, 7.04 on DCLM-edu, 13.1 on GSM8K, 16.1 on ARC-Challenge, 18.0 on English
    technical prose, 37 on French-heavy prose, 302 on Python and 328 on Rust (worse than a unigram count of the same
    code). It is not only rare tokens: on tokens seen 1,000 times or more in the block windows the KL is 0.69 on
    validation and 1.59 on C4. The day's gains do transfer, at nearly equal nats, on top of a fixed offset of about
    1.1 nat between WikiText and C4. The two published methods calibrate on 128 WikiText-2 windows too and report no
    perplexity on another corpus: their off-domain behaviour is unknown.
60. The block stage specialises, not the global stage. The global stage helps everywhere (0.43 nat on validation, 0.56
    on C4, 0.62 on GSM8K, 1.3 to 1.5 on code). The block stage (a) overfits its 128 windows: on 40 train-split windows
    it saw the final KL is 0.716 (ratio 1.92), on 40 it never saw 0.942 (2.43), a gap of 0.23 nat (896 steps on 124
    windows is about 7 epochs; held-out / train block loss climbs from 0.97 at block 0 to 1.17 at blocks 22 to 26);
    (b) picks a WikiText subspace through the Hessian: with six blocks cut to the 1-bit rank and nothing coded, a
    half WikiText, half web Hessian costs 8 % of KL on validation and recovers 85 % of what a web Hessian gains on C4.
61. First position, corrected. It is not a memorised lookup: tokens never drawn as one-token sequences almost all
    work (0.01 to 0.09 % of vocabulary types fall under 1e-3 of the original's energy), and the cost appears only
    under about 1e-3; '\n\n' in `MG1_s1` is a stray collapse. `--firsts-vocab` is WORSE where it counts (it fails on
    digits and newlines: 2 % of corpus occurrences under 1e-3, against 0.002 % for the frequency draw): do not use it.
    In the original, from block 3 on, the first position's key and value are one constant whatever the token. Writing
    one stored constant vector (1,024 f16 values, 0.00004 b/w) over the position-0 state after block 2, with no
    training, takes `MG1_s1_g512` from 46.91 to 35.87 (seed 0: 36.79) and leaves the original (11.818 to 11.826) and
    `CM_s0_g2048` (28.135 to 28.131) unchanged.

## Added at 21:50: training budget (`deep/budget/`, measured unless said)

62. Nine times the steps, measured on the first two blocks (recipe, 8,199 steps a block on 512 windows, the rest of
    the model original, 20 validation windows): perplexity 13.99 against 15.04 at 896 steps (excess loss 0.169 against
    0.241, a factor 0.73, about 0.82 for each fourfold budget, less than the 0.23 nat a fourfold assumed before). On
    these two blocks the gain comes from steps, not from windows (896 steps on 512 windows: 14.96). At that budget the
    dose rejects the closed-form `down` on both blocks, and the last training phase does harm.
63. The recipe overfits its calibration windows and the global stage does not repair it: after the global stage the
    KL is 0.755 on windows the block stage saw and 0.954 on windows it never saw (stacked run), 0.791 against 1.149
    for the recipe at 224 steps on 60 windows, 1.009 against 1.189 for the plain pipeline at 896 steps. The gap builds
    with depth (about 4 % on the first two blocks). Within a block, the held-out loss still falls at 896 steps, six
    times less in the last blocks than in the first; the phase after `down` takes 21 % of the steps and buys nothing.
64. Corrected estimate of the final run on the TEST split (original 12.66), at nine times the steps and at least 512
    calibration windows: prudent 28.5 (ratio 2.25), central 26.4 (2.09), optimistic 24.2 (1.91); published 27.56 and
    22.96. Cost on this Mac's GPU alone: about 4.5 hours plus the global stage. A weight learning rate four times
    higher reads 14.70 against 15.04 on two blocks at 896 steps (one seed). Coding `down` first is worse (15.98).

## New ideas, first returns (2026-12-24, 23:20); raw outputs in `ideas/select/` and `ideas/neurons/`

65. I1 (best of K equivalent codings, chosen by tail KL) is closed. Eight draws of the factor gauge and coder rotation
    move the tail KL by 0.03 to 0.21 % (standard deviation) at blocks 9 and 26, on the stacked run's prefix and
    budget; the gain kept on windows not used to select is -0.2 to +0.4 %. E does not predict the winner (rank
    correlations from -0.64 to +0.81). Block 1 `down` spreads by 10 % only at a dose the dose rule already rejects.
    Ceiling about 2 % of perplexity (estimated), near seed noise. Known principle at 4 bits (arXiv 2609.21450).
66. I4 (finite-error metric, two passes) is closed. The exponent is measured at 2.46 (block 9) and 2.30 (block 26),
    so the weights are mild; the matrix being recoded carries 1.4 to 9 % of the block-output error; no arm lowers
    the tail KL, and the stress arm (p = 4) flattens the tail at block 26 and raises the KL by 1 %. Close relative:
    QWER (arXiv 2612.01177).
67. Coding cost by stage, tail KL added, mean of 8 draws (nat): gate+up is the costliest stage at blocks 1, 9 and 26
    (.042, .020, .038) against q+k+v (.012, .010, .011), o (.009, .006, .021), down (.042, .009, .024). Doses 0.5 and
    1 differ by 0.3 %, inside the noise of one draw read on 4 windows; dose 0 against 1 moves 0.9 to 1.2 %.
68. I5, in its limit case, holds after training (one seed, validation, design chosen on the same 20 windows). The MLP
    keeps 1,488 of 3,072 neurons, whole, coded with the served 48-bit word (2 bits an entry), and no low-rank part;
    q, k, v, o stay 44-bit products. Same recipe and budget as `MLSD_mps` (56 steps a block, 512 global steps):
    40.08 before and 28.83 after the global stage, against 60.49 and 36.79; held-out KL 0.991 against 1.254;
    0.9834 b/w against 0.9876. Excess loss 0.892 against 1.136 nat (-21.5 %), every frequency class gains 18 to
    29 %. The neurons are the k largest |d_i|^2 C_ii (output energy); random neurons gain nothing at r336 + 360
    (0.0412 against 0.0413 pure, block 20). Untrained splice at equal bits: KL -42 %, -54 %, -45 % at blocks 9, 20,
    27. Half the attention heads at 2 bits is worse (0.0196 against 0.0155, block 20); neuron groups with their own
    B are worse by 7 to 43 %. The decoder is a dense MLP of width 1,488 in the served word, no new kernel.
    Novelty: the ingredients are published (FFSplit 2401.04044, SoLA 2604.03258, FFN pruning benchmark 2612.05711);
    not found: whole-neuron selection plus a 2-bit lattice word under 1 bit an original weight, held after
    training. Module `ops/sub1bit/neurons.py`, spec `lrn:<bpw>:<rank>`, trained at rank 0 only. Seed 1 launched at
    23:15 (`ideas/neurons/N1_s1`).
69. I5 seed 1 (`ideas/neurons/N1_s1`, 23:45): 38.43 before and 28.37 after the global stage, held-out KL 0.987,
    0.9834 b/w. Two seeds read 28.83 and 28.37. The product recipe's seed 1 (`MG1_s1`) read 75.47 and 46.91 with
    one collapsed window; no window collapses here (running perplexity 27.28 after 4 windows against 116.61).
    Estimated, not measured: if two thirds to all of the 21.5 % survives the budget, the stacked run reads 23.5 to
    25.5 on validation, and the final run at nine times the steps reads 26 / 23.5 / 21 on test (prudent, central,
    optimistic) in place of 28.5 / 26.4 / 24.2. The stacked-budget run with this container decides.
70. I2 (first-token state stored, position 0 out of the codes; `ideas/sink/`) holds on the trained model at the small
    budget, two seeds: 34.95 against 36.79 (seed 0) and 34.04 against 46.91 collapsed, or 35.87 with the post-hoc
    constant (seed 1); about -5 % of perplexity for 0.0019 b/w (0.9895 b/w, computed; the script prints 0.9876).
    Start block S = 3 by the rule "the constant's own error on k0, v0 is below the code's", read with the
    derived-metric code and passed by hand; the automatic comparator in `sink.py` uses the plain-H code and picks 2.
    Untrained, the premise passes by little (whole block -2 %). The trained arm is a bundle of four changes, not
    decomposed; the `--firsts` loss term vanishing from block 2 is the suspected source (hypothesis). Closest work:
    IntactKV (arXiv 2403.01241) stores the pivot token's KV at 3 and 4 bits, with a prepended BOS. The models load
    only through `sink.load_sink`.
71. I3 (softmax Fisher through the tied table as the metric of the last blocks) is weak. The premise "a few tens of
    directions" is false: 50 / 90 / 99 % of the trace needs 108 / 657 / 958 directions of 1,024. Block 27 alone:
    added KL -20 % untrained, -13 % trained. Blocks 24 to 27 then 192 global steps: 31.40 against 31.95 (-1.7 %,
    one seed). ShamAN-Q already uses a dense two-sided metric on sub-1-bit factors, so it is a tool and not a
    claim. `gall.py` (all 28 blocks) is written and never run.

## The geometry of the container choice (2026-12-25, 02:20); raw outputs in `ideas/geometry/why/`, `carto/`

72. Why neurons win in the MLP: one cut pays for three matrices. Cutting gate and up to rank 408 costs about the same
    block-output error as dropping half the neurons (.0162/.0157, .0088/.0089, .0295/.0290 at blocks 9, 14, 3);
    the dropped neuron has then also paid for `down`, while the product cuts `down` a second time, and that step
    is 70 % of the gap at block 20 (E after `down`: .0346 products, .0170 neurons). The direction of the error is
    not the reason (alignment with the sensitive directions 0.83 to 1.07 for both), except at block 27.
73. A closed-form error budget from second moments of the original model (loss of the cut after linear refit, plus
    word noise 1.1 dB above Shannon carried through the nonlinearity; no coding, no fitted constant, one formula
    corrected after comparison with block 20) gets the MLP winner right on 5 blocks of 5 and orders the 8 points of
    the block 20 trade curve (Spearman 1.0 with KL); it exaggerates the margin (predicted E ratio .32 to .45,
    measured KL ratio .50 to .70) and does not rank blocks by gain. Across blocks KL/E runs from 0.7 to 16.
74. Attention is not "the other way" in general: over 5 blocks heads win at 9, 14, 27 and products at 3 and 20
    (12 windows each, block 20 confirmed on 44). The attention predictor gets 4 signs of 5 and misses block 20.
    Only 8 units, and cutting q and k by rank is nearly free (1 to 4 % of the output), so sharing the cut saves less.
75. With the word width left free, the computed optimum is 2.0 b/entry at blocks 3, 9, 14, 20 and 3.0 at block 27:
    "half at 2 bits" is derived there. Per-neuron rates fall back to two levels (0 or 48 bits). No more elegant
    container found (linear bypass closed). Computed only: the one-cut argument does not depend on the lattice (2-bit
    scalar word .0168 against .0381, block 20); at 1 bit an entry sign words on all neurons are predicted at .0272
    against .0684 for sign factors, where the formula is least reliable. Side find, one reading: the ridge of the
    `down` refit moves block 27 from .1278 to .1112 at 0 bits. Closest work: MoDeGPT (2408.09632), neuron selection
    for the MLP and SVD for value/output, fixed by counting nonlinearities; no equal-bit predictor that chooses the
    container was found (four searches).
76. `ops/sub1bit/carto.py` (new file): the container map, model-agnostic, resumable; gate on block 20: products
    0.0414, neurons 0.0189 at k 1,464 and 0.0185 at 1,488, broken selection 0.0413. Qwen3-1.7B-Base fetched
    (revision ea980cb0); its heads line up one for one with the 0.6B's, so the two models are not independent.
77. The stacked budget with the neuron container (`CN_s0`, `ncompile.sh 0`: 896 steps a block on 128 windows, 2,048
    global steps, seed 0, 0.9834 b/w): 31.01 before and 22.83 after the global stage on the 20 validation windows
    (original 11.82, ratio 1.93; held-out KL 0.722), against 43.46 and 28.13 for the products (`CM_s0`). TEST split,
    146 windows, read once on this model: 26.19 for 12.66 (ratio 2.07), against 32.66 (2.58). Excess loss on test
    0.727 against 0.948 nat (-23 %): the small-budget gain (-21.5 %) did not shrink. Published on the same bench:
    NanoQuant 27.56, ShamAN-Q 22.96. One seed; not preregistered; our global stage reads 2,048 windows of 512 tokens
    where the published pipelines calibrate on 128 windows of 2,048. Estimated, not measured: at nine times the
    steps, 23.6 / 22.2 / 20.8 on test (prudent, central, optimistic), from the budget scaling read on the product
    container (two blocks). Seed 1 queued after the maps.
78. Second, independent reading of the law (`ideas/geometry/law/`): KL predicted as half the sum over matrices of
    tr(G dW A dW^T), with A and G the second moments of inputs and of output gradients on the original model, dW =
    what the container cannot hold plus the word noise; no coding, no fitted constant, but the sum form and the
    held-out split were chosen after seeing block 20. MLP: winner right on 10 blocks of 11, the block 20 trade curve
    at Spearman .965 over 12 arms, absolute products KL within a factor 1.8, the gain of neurons overstated by a
    median factor 1.4. Attention: heads predicted to win in all 28 blocks, which is wrong. The two agents agree:
    the law holds for the MLP and not for attention; reading the actual error token by token along the gradient
    ranks the containers right at blocks 9 and 20 in both groups, and the factorised form loses that.
79. The map's first rows on the 0.6B (`carto/`, train windows, coded KL): block 0 is the exception, products win in
    the MLP (0.090 against 0.208) and in attention (0.349 against 1.229); with only the first position's state
    restored, neurons win again there (.040 against .069, the law agent's splice). Block 2's MLP, where the
    first-token state is made, reads 0.996 in products against 0.265 in neurons. Attention: products win at blocks
    1 to 4 (0.011 to 0.016 against 0.021 to 0.170), tie at block 9. The trained run `CN_s0` used neurons in every
    block, block 0 included.
80. Binary word, computed by both agents: sign words on all neurons are predicted better than sign factors at
    1 b/w. This contradicts a measurement: on the 4-block bench dense binary GPTQ read 56.88 against 47.71 for binary
    factors and 18 for Tetra products. The formula is not to be trusted at that noise level.
81. The full map of the 0.6B (`carto/Qwen3-0.6B-Base@da87bfb6/map.md`, 28 blocks, coded KL on 16 train windows,
    measured, 02:21 to 03:07 on the Mac GPU). MLP: neurons win in 27 blocks, products in block 0 only; 26 margins of
    28 over 2 standard errors; the mixed point is second everywhere from block 3 on (neurons ahead by 6 to 19 %).
    Attention: products win in 23 blocks, heads in 5 (9, 11, 22, 23, 27), and only block 27 by a clear margin
    (0.0164 against 0.0223, 4.9 se); heads read at 0.934 b/w against 0.980, so their wins are understated. Sum of
    the per-block KL over the MLP: products 2.439, neurons 1.207, best of each block 1.089; all of the last step is
    block 0. So on this model the map says what the recipe already does (neurons in the MLP, products in attention)
    plus two exceptions: block 0's MLP and block 27's attention. Sums of single-group untrained splices are not a
    prediction of a trained perplexity.
82. The law against the full map (`joined.csv`): MLP, sign of the winner right in 27 blocks of 28 (it misses block
    0), predicted products KL at Spearman .984 with the measured one (median ratio 0.80), predicted
    neurons-to-products ratio at Spearman .53 only (median 0.72 of the measured ratio: the gain of neurons is
    overstated). Attention: sign right in 5 blocks of 28, since it predicts heads everywhere. The law ranks blocks
    well and containers badly outside the MLP.
83. The full map of the 1.7B (`carto/Qwen3-1.7B-Base@ea980cb0/map.md`, 03:07 to 05:11, 194 s a block, peak GPU
    14.2 GB). Body of the model, blocks 3 to 27: same rule, neurons win the MLP in 25 blocks of 25 (4 to 20 % over
    the mixed point), products win attention in 24 of 25 (heads at block 27 again). The first three blocks differ
    from the 0.6B: the mixed point wins the MLP at blocks 0, 1, 2, and block 2 in pure neurons collapses (1.033,
    float 1.021, against 0.268 in products and 0.091 mixed), where on the 0.6B it is the products that collapse at
    block 2 (0.996 against 0.265). Heads win attention at block 0 (0.077 against 0.213). Sum over the MLP: products
    1.578, mixed 0.961, neurons 1.807, best of each block 0.857. Neurons everywhere, the 0.6B's recipe, would be
    the worst uniform choice here, because of one block. Same winner in both models: 26 MLP blocks of 28 and 23
    attention blocks of 28; Spearman of the log ratio across blocks .68 and .58. The two models are not
    independent (heads line up one for one), so this is weak evidence of generality.
84. Seed 1 of the stacked run with neurons (`CN_s1`, `CN_s1_g2048`, 05:11 to 06:31, same recipe and bits as
    `CN_s0`, 0.98341 b/w): 29.95 before and 22.85 after the global stage on the 20 validation windows, held-out KL
    1.021 -> 0.751; seed 0 read 31.01 -> 22.83 and 0.950 -> 0.722. The two seeds differ by 0.02 perplexity on
    validation (0.1 %), and no window collapsed. Test not read on seed 1. Still not preregistered.
85. First-token diagnostic on the map's first blocks (`first3.sh`, `carto.py --restore-first`: after the spliced
    block the first position takes the original block's output; CPU, 16 train windows, coded, both arms on the same
    device; `carto/first3-q06*`). 0.6B, as is -> restored: block 0 MLP products 0.087 -> 0.074, mixed 0.196 ->
    0.049, neurons 0.279 -> 0.042; block 0 attention products 0.499 -> 0.318, heads 1.176 -> 0.115; block 1
    attention heads 0.232 -> 0.0091 (products 0.0114 -> 0.0102); block 2 MLP products 0.950 -> 0.083, mixed 0.240
    -> 0.062, neurons 0.259 -> 0.056. Every cell above 0.1 but one (block 0 attention in products) falls to the
    body's level, and with the first position restored neurons win the MLP in blocks 0, 1 and 2, so the MLP rule
    has no exception left on this model. Block 2's attention does not move (0.011 and 0.026 -> 0.011 and 0.022):
    products win there for another reason. The CPU arm without restore agrees with the GPU map on every winner
    (block 0 neurons 0.279 against 0.208: the first-token cells are the noisy ones, se 0.12). 1.7B: the arm without
    restore reproduces the map (block 2 neurons 1.030, mixed 0.098); restored arm pending.
86. Same diagnostic on the 1.7B (`carto/first3-q17*`, CPU, ended 07:01), as is -> first position restored: block 2
    MLP neurons 1.030 -> 0.046, mixed 0.098 -> 0.051, products 0.271 -> 0.062; block 0 MLP neurons 0.034 -> 0.023
    (mixed 0.030 -> 0.026); block 1 MLP neurons 0.023 -> 0.014 (mixed 0.017 -> 0.016); block 1 attention heads
    0.083 -> 0.0062 (products 0.0050 -> 0.0049); block 0 attention products 0.253 -> 0.150, heads 0.076 -> 0.073.
    With the first position restored, neurons win the MLP in blocks 0, 1 and 2 of both models. So, on these two
    models, the MLP map is one rule (neurons, 28 blocks of 28) and one cause of exception (the first position's
    state, in the first three blocks); which container breaks it differs by model (products at block 2 of the
    0.6B, neurons at block 2 of the 1.7B). Attention is not reduced to that: products keep block 2 in both models,
    heads keep block 0 on the 1.7B and block 27 on both. Blocks 3 to 27 were not reread with the first position
    restored. The restore is a diagnostic (it reads the original model's state), not a format; the stored
    first-token state of FINDINGS 69 (I2, +0.0019 b/w, from block 3) is the format that does it, and it has never
    been trained together with the neuron container.
87. The new format off the calibration text (`ideas2/usable/step1_new.log`, `CN_s0_g2048`, 20 windows a corpus,
    measured; old format `CM_s0_g2048` in brackets), coded / original perplexity: WikiText validation 1.93 (2.38),
    C4 4.66 (6.66), DCLM-edu 4.55 (7.04), GSM8K 7.62 (13.1), ARC-C 7.88 (16.1), repo docs 9.89 (18.0), French 21.6
    (37), Python 134 (302), Rust 117 (328). The gain of the neuron container carries to every corpus. The model is
    still unusable on code. WikiText train windows seen by the block stage 1.63, unseen 2.23.
88. Outside view (agent, reading only, `ideas2/outside/NOTES.md`; all reported, not rechecked here): best published
    on Qwen3-0.6B-Base under 1 bit is ShamAN-Q 22.96 at 0.97 b/w (2609.38521); NanoQuant 27.56 in its paper, 29.21
    as rerun by ShamAN-Q's authors; Qwen3-1.7B: ShamAN-Q 16.72 for 9.39, NanoQuant 19.21. Both report zero-shot
    means (0.427 and 0.387 at 0.6B), neither reports perplexity on another corpus. Cost on one A100: 1 h 12 and
    1 h 59. Ideas proposed, none measured: (1) a stored scalar leak on each kept neuron, (silu(g.x)+a)(u.x), 0.0015
    b/w; (2) one Leech word per vocabulary entry mapped by a 24-column matrix a block, 0.0197 b/w, aimed at
    off-domain; (3) removing the r^2 free gauge of the products (pivoted identity block), 4.6 % of the bits; (4)
    dropped neurons returning with a borrowed gate at two thirds of the price; (5) attention patterns borrowed
    from the previous block; (6) a decoder-computed input basis. The agent's estimate: 1 to 3 stacked land near
    20.1 (19.6 to 20.6) if the 21 holds.
89. Container agent (`ideas2/container/`, CPU, untrained splices on the 0.6B, 16 train windows, one coder seed; raw
    rows checked in `att/`, `att39/`, `att27/`). VALUE CHANNELS: inside each value head the basis is free (v -> Rv,
    o -> o R^-1), so rotate each head to its principal output channels, rank all channels of the block by the energy
    they write, keep the top 492 of 1,024 whole in the served 48-bit word, refit `o` in closed form; q and k stay
    products. Coded KL of the attention group, products -> channels, at 0.9796 and 0.9764 b/w: block 3 0.0116 ->
    0.0091 (-21 %, 7.7 se), block 9 0.0129 -> 0.0095 (-26 %, 17.8 se), block 20 0.0141 -> 0.0107 (-24 %, 10.2 se;
    float 0.0065 -> 0.0049), block 27 0.0222 -> 0.0167 (-25 %, 8.7 se; the map's heads read 0.0164 there). Same
    mechanism as the neurons: one cut pays for every matrix that touches the unit (a channel = one row of v and its
    columns of o). Decodes as smaller dense matrices, one multiply instead of two for v and o. Not measured: blocks
    0 to 2, the 1.7B, any trained run. The cut itself is published at 4 bits and in floats (FLAT-LLM 2505.23966,
    MoDeGPT 2408.09632, UniQL 2512.03383); not found under 1 bit against products at equal bits. Estimated by the
    agent: 21 -> about 20.5 on test. Also computed: one pool of units across blocks weighted by KL per unit of
    energy would cut the summed MLP KL of blocks 3 to 27 from 0.698 to 0.586 (-16 %, untrained, not spliced);
    per-matrix word widths inside a neuron: down makes 50 to 55 % of the word noise. Rejected with measurements:
    neurons on 768 stream coordinates (+13 % KL), a shared rotation, a rotary-plane cut for q and k (tie), two
    outputs a neuron, borrowed gates (R2 0.08 to 0.27), gradient-chosen neurons (-1.4 %, 0.3 se).
90. Premise tests of the outside view's ideas (`ideas2/premise/`, 0.6B, untrained, lines written before in NOTES.md;
    agent's figures, not rechecked on raw logs). A, free gauge of the products: the extra rank is real in floats
    (KL -22 % and -21 % at blocks 3 and 9) but the coded KL rises (+16.9 % and +14.4 %): the pivoted factor makes
    the metric of the second factor ill-conditioned (condition number 2.9e3 to 2.8e6 against 22 to 445) and the
    word noise takes back more than the rank gives; blocks 20 and 26 not read. B, leak on the kept neurons: drop
    error -2.8 % and -2.2 % at blocks 3 and 9, 0 at 20 and 26, against a line at -10 %: fails. D, input basis known
    to the decoder: 16.9 % of the input energy outside 768 directions at best, over 4 % on 28 blocks of 28: fails
    (a random basis leaves 25 %, the input's own basis 1.3 %). C, token container: not run; it costs 0.017 to
    0.021 b/w and needs a table lookup, which the single-primitive decoding rule excludes. Closed: A on q and k,
    B, D. Why they fail, in one line each: at 2 bits a number any reshaping that worsens conditioning loses to
    the code noise; what the dropped neurons carried is not linear in what the kept ones compute; the residual
    stream's directions are not written in the weights the decoder already holds.
91. Second family, tool ready (`ops/sub1bit/carto_any.py`, new file; agent's gates, logs in `ideas2/family/`, not
    rechecked here): HuggingFaceTB/SmolLM2-360M, commit f8027fd0, Apache-2.0, Llama architecture, 32 blocks, hidden
    960, MLP 2,560, 15 query heads on 5 key-value heads, no q/k norm. G1: block 20 of the 0.6B identical to
    carto.py in every column. G2: original perplexity on the 20 validation windows 10.7436 by the block-by-block
    path and by transformers; blocks 0 and 16 run, bits recomputed. G3: --restore-first runs. First rows, read
    AFTER the predictions were frozen: block 16 MLP neurons 0.0122, mixed 0.0125, products 0.0202; attention
    products 0.0107, heads 0.0128; block 0 MLP neurons 0.173 against 1.788 in products, attention products 0.0128.
    The first position's norm jumps to 208 times the median after block 3 (block 2 on the 0.6B), so S = 4 is
    expected. Predictions frozen in `carto/PREDICTIONS-SmolLM2-360M.md` (sha256 a935fed9..., 2026-12-25 08:57, not
    third-party timestamped); 30 blocks of 32 remain blind. Launcher `map_smol.sh`, 40 to 50 min on the Mac GPU
    (estimated), not run. Rank steps of 24 are coarse on this small model: 1.0 b/w asked gives 0.94 to 0.96.
92. Usable-model agent (`ideas2/usable/`, GPU, measurement only; the prior tables and the samples rechecked on
    `x_Qwen3-0.6B-Base.log`, `x_Qwen3-1.7B-Base.log`, `arc.log`). (a) New format off-domain, two seeds: the gain
    carries (excess loss -14 to -26 % against -24 % on WikiText), the model is not usable: Python 134 times the
    original perplexity, ARC-Challenge zero-shot .161 and .166 against .331 for the original (chance .25); the two
    seeds agree on validation to 0.001 nat and differ by 0.17 to 0.43 nat on French and code. (b) Location: the
    state error is set after block 0; block 0's attention alone, put in the original model, costs 2.18 nats on
    Python and 1.52 on French, any other single group of blocks 0 to 3 at most 0.31; inside it `o` 3.04 and `v`
    1.51, q and k 0.04; the untrained float cut gives the same KL as the trained matrices, so it is the container
    cut, not training nor the word; the error follows how often the input token occurs in WikiText. Target tokens
    never seen in WikiText train are 44 % of Python tokens and 69 % of its excess. (c) The neurons: choosing them
    on the corpus itself repairs nothing in the middle blocks (.477 -> .477 on Python); refitting `down` on it
    does (.477 -> .176); both .049. So the cut is mostly fine and the refit is fitted to WikiText only. (d) A 0-bit
    fix, untrained float splices: mix into every second moment a prior from i.i.d. tokens drawn by the tokenizer's
    merge order (weight a). Block 0 attention KL at a = 0.2: 0.6B Python 2.17 -> 0.73, French 1.39 -> 0.77, C4
    0.58 -> 0.40, validation 0.243 -> 0.249; 1.7B Python 1.15 -> 0.21, French 0.80 -> 0.33, validation 0.097 ->
    0.095. Not trained. (e) Block 0's relative state error, read on any text, ranks the final excess across 9
    corpora at Spearman .93, .90, .93 on three trained models: an early warning of where a model breaks. Closest
    literature: ZipCal 2603.16105, self-generated calibration 2410.17170; merge order as a compression prior not
    found. Competitors report zero-shot means only (NanoQuant's ARC-C on Qwen3-8B is 24.32, under chance too), no
    other-corpus perplexity.
93. The one-command recipe (`ops/sub1bit/recipe.py`, new file; agent's gates, logs in `recipe/`, not rechecked
    here): neurons, products and the stored first-token state in one block-stage command at any total rate, one
    48-bit word, every stored value in the account. G1: reproduces neurons.py bit for bit (0.983411 b/w). G2:
    reproduces sink.py bit for bit on 4 blocks. Rule for S, no hand value: the first block from which one
    constant vector gives the first position's key and value with less error than the coded matrices do, on the
    original model; it finds 3 on the 0.6B (block 3: constant .00005 / .0010 against code .00056 / .0064); the
    margin at block 2 is thin (1.2 times on v), and S may read 2 at low rates. Not yet run on the 1.7B. Rates on
    the 0.6B (computed): 0.5 b/w = 744 neurons, ranks 168/120; 0.75 = 1,084, 264/192; 0.973 = 1,440, 336/240; 1.0
    = 1,482, 336/264; 1.5 = 2,254, 504/384; 2.0 = 2,989 neurons and dense attention; 2.03 = everything dense.
    Launchers `rcurve.sh <bpw> <seed>` (small budget, 35 to 50 min estimated) and `rcompile.sh <seed>` (stacked,
    0.973). Nothing has run on the GPU with it yet. Left: sink.py and sink_global.py still live outside the
    repository with hard-coded paths; only Qwen3 blocks are supported by the trainer.
94. Rate sweep of the untrained map on the 0.6B (`crible/q06-bpw{0.5,0.75,1.5}`, GPU, coded only, 16 train windows,
    22 to 29 min a map; 1.0 from the night's map; 2.0 running). Summed coded KL over blocks 3 to 27 at 0.5 / 0.75
    / 1.0 / 1.5 b/w asked: MLP neurons 1.295 / 0.905 / 0.698 / 0.383 (696 / 1,128 / 1,488 / 2,280 neurons kept), MLP
    products 1.979 / 1.553 / 1.296 / 0.850, attention products 0.562 / 0.429 / 0.346 / 0.241. Neurons win the MLP in
    26, 27, 27 and 28 blocks of 28: the rule does not depend on the rate. Separability, blocks 3 to 27: log KL(block,
    rate) = a(block) + g(rate) fits with an rms residual of 0.053 for neurons, 0.052 and 0.041 for the two product
    groups (largest 0.19), which is the size of the per-cell standard error (5 to 8 %). So each block is one
    constant times a common function of the rate. That function: KL goes as rate^-1.11 for neurons (per-block
    exponents -0.85 to -1.41), rate^-0.77 for products; neurons gain faster with bits, and their lead grows with the
    rate (ratio to products 0.65 at 0.5, 0.45 at 1.5). KL goes as E^1.21 (E the relative output error of the block,
    per-block exponents 1.07 to 1.34). Blocks 0 to 2 do not follow (first-token cells: block 0 in neurons 0.965 at
    0.5 b/w, 0.026 at 1.5). One model, four rates, untrained.
95. Value channels over the whole depth (`ideas2/container/final.txt`, rechecked on the table; CPU, coded, 16 train
    windows, one coder seed; products and heads rows from the GPU map outside blocks 0 to 3, 9, 20, 27). 0.6B,
    attention group: channels win 27 blocks of 28 against products and heads (block 27 a tie with heads, which use
    fewer bits there); summed KL products 0.705, heads 1.840, channels 0.421; without block 0: 0.367, 0.661, 0.276
    (-25 % on products), smallest paired margin 6.9 se. Blocks 0 to 2 with the first position restored: block 0
    heads 0.115, channels 0.141, products 0.322; blocks 1 and 2 channels 0.0065 and 0.0067 against 0.0108 and
    0.0109 for products. Block 2, which products kept in both earlier maps, goes to channels. Block 0's attention
    is the exception left (0.14, a third of the channels' total), and it is not a first-token effect; it is also
    where the off-domain loss sits (point 92). 1.7B, blocks 3, 9, 20, 27: channels -25, -20, -22, -25 % on
    products (8 to 11 se), tie with heads at 27. Grouped queries force two query heads to share one rotation per
    value head (7 to 14 % of the attention energy dropped at 492 channels, 4 to 10 % with separate bases).
    `CHANNELS-SPEC.md` describes the trainable version (spec `v=value-channels,o=value-channels`; 0.6B at 0.973
    b/w: q rank 336, k rank 240, 480 channels, 1,464 neurons); nothing trained. With it the rule reads: cut whole
    units where one cut pays for every matrix that touches it (MLP neurons; value channels of v and o), keep
    products only where the architecture leaves no free basis (q and k, because of the rotary encoding).
96. Prediction of the trained curve, frozen before any trained point (`crible/PREDICTION-q06.md`, read-only,
    sha256 86f5f8e3fe35d98c03dbef7a945c95f437bd4e9abb239fbe73da5dab6f42a6f0, written 2026-12-25 12:23 CET although
    its header says about 12:35; not third-party timestamped). Predictor S = summed coded KL of the untrained map,
    neurons in the MLP and products in attention, blocks 0 to 2 with the first position restored: 3.140, 2.075,
    1.517, 0.858, 0.547 at 0.46, 0.74, 0.98, 1.50, 1.99 b/w. Calibration on runs that existed (1 b/w, small
    budget): S 2.195 -> excess 1.071 (products with stored state), S 1.517 -> 0.859 (neurons, state inferred).
    Laws fixed: W = 0.670 S^0.597, L = 0.385 + 0.3125 S, rival P = 0.566 S. Predicted validation perplexity at 0.5
    / 0.75 / 1.0 / 1.5 / 2.0 b/w: W 42.1 / 32.9 / 27.6 / 21.8 / 18.8, L 43.3 / 32.8 / 27.6 / 22.7 / 20.6, P 61.7 /
    37.3 / 27.3 / 19.2 / 16.1. Refuted if 2 or more of the four out-of-sample points fall outside the band W to L
    widened by 0.05 nat (2.0 only bounded from above). Trained points launched at 12:24: `crible/curve_chain.sh
    0.5 1.5 0.75 2.0 1.0`, outputs `CR_b<bpw>_s0_g512`.
97. Value channels made trainable (`ops/sub1bit/channels.py`, `recipe_ch.py`, new files; agent's gates on CPU, logs
    in `recipe_ch/`, not rechecked here): option off = recipe.py bit for bit on 2 blocks; the rotation alone moves
    the block output by 3.5e-7 to 1.3e-6; block 20 untrained reads 0.0107 (the recipe's own box 0.010774); the
    account holds at every rate (93 mutants refused); a 4-block trained smoke keeps the chosen channels through
    the block and global stages. Sizes at 1.0 b/w: q rank 336, k rank 264, 492 channels, 1,511 neurons (1,482
    without channels), equal bits to 0.0005 b/w. Launchers `rcurve_ch.sh`, `rcompile_ch.sh`; nothing run on the
    GPU. Line written BEFORE the first trained run (queued after the curve: `rcurve_ch.sh 1.0 0` against `rcurve.sh
    1.0 0`, same seed, small budget, validation): the container is kept only if the channel arm's excess loss is
    lower by more than 0.03 nat (twice the 0.016 nat seed gap of this budget); the untrained gain (-25 % of the
    attention KL without block 0, attention about a third of the summed KL) predicts about -0.04 to -0.07 nat
    if 0.6 of it survives training.
98. The floor experiment (`ideas2/floor/`, CPU, untrained splices, MLP of blocks 3, 9, 20, 26 of the 0.6B, 16 paired
    train windows, one coder seed; three refutation lines written at 11:32 before the first job; rows rechecked on
    the three map.csv). At the cap of 1.0 b/w asked, coded KL against the 2-bit Tetra reference (1,488 neurons):
    scalar 3 bits on 1,006 neurons +24 to +39 %, scalar 4 bits on 755 +46 to +86 %, floats on 189 +134 to +376 %;
    sign plus scale on 2,991 neurons +43 to +110 %, a 0.96-bit lattice word on all 3,072 +35 to +91 %; a 1.46-bit
    lattice word on 2,040 neurons +1 to +8 % (tie at blocks 3 and 26). None of the three lines is refuted. The cut
    to 1,006 neurons in floats already costs more than the complete 2-bit arm (block 20: 0.0262 against 0.0213), so
    no 3-bit code could win under this selection. The optimum is flat between about 1.5 and 2 bits a number at
    1.0 b/w; at 0.5 b/w the 1.46-bit word wins (blocks 9 and 20: -4.5 % and -8.4 %, 3.9 se); at 1.5 b/w 2 bits wins
    (1.46 bits: +31 % and +64 %). Scalar 3 and 4 bits lose at all three budgets. The lattice: a 2-bit scalar with
    error feedback on the same neurons is 9 to 17 % worse at 1.0 b/w (3.5 to 9.3 se), 4 to 6 % at 0.5, 25 to 37 %
    at 1.5; the true Leech ball (leech1c12) is 1 to 3 % better than Tetra. So: pruning to about half then coding at
    1.5 to 2 bits is the optimum of the count-against-precision trade; the principle does not depend on the
    lattice, which is a component worth roughly 0.15 b/w. Not tested: after training; another model; block 27.
    Literature to check before any claim: Kuzmin et al., "Pruning vs Quantization: Which is Better?" (2307.02973,
    recalled from memory, not reread).
99. Trained curve, two points of five (`CR_b0.5_s0_g512`, `CR_b1.5_s0_g512`, validation, small budget, S = 3 found by
    the rule in both): 0.5 b/w 94.31 -> 48.72 (excess 1.416 nat), 1.5 b/w 21.63 -> 19.33 (excess 0.492). Against
    the frozen prediction (point 96): 0.5 is above the band (W 1.271, L 1.298, widened band up to 1.348), 1.5 is
    below it (W 0.612, L 0.654, band down to 0.562). Two out-of-sample points of four are outside, so the headline
    prediction is REFUTED as written, with two points still to come. The rival P (proportional to S) gives 1.653
    and 0.487: right at 1.5 (19.2 predicted, 19.33 measured), too high at 0.5. Post hoc, between these two points
    the excess goes as S^0.86 (the calibration gave S^0.60). The map orders the rates and the separability holds,
    but the two-container calibration at one rate does not give the slope across rates.
100. Literature on the "precision dip" (agent, reading only, `ideas2/litt/NOTES.md`; reported, not rechecked here).
    THE PRINCIPLE IS NOT NEW. (a) DBW, arXiv 2610.06026 (Kang and Ryu, NeurIPS 2026 poster, read in full by the
    agent): learns a width per SVD component, 0 included, under a fixed budget; at 1.61 b/w on eight LLaMA models
    it prunes 43 to 49 % and keeps 2.82 to 3.15 bits on the rest; at 0.50 b/w on LLaMA-2-7B it prunes 82 % at 2.82
    bits; so it holds the precision and spends the budget on what to keep, on SVD components, trained, with no
    keep-everything-at-1-bit arm and no loss-against-width curve. (b) Mallat and Falzon, IEEE Trans. SP 46(4), 1998:
    below 1 bit a coefficient the optimum keeps a constant number of bits per kept coefficient and the budget buys
    the count; the constant depends on how the energies decay. (c) MoDeGPT 2408.09632 already has our partition of
    units (neurons with closed-form down; v and o in a free basis; q and k by column selection). (d) Kuzmin et al.
    2307.02973 (id confirmed) compares pruning against quantization and does not study the combination. (e) The
    lattice's share is what theory gives (1.03 dB, 0.17 bit a number). Against us: 1-Bit Wonder 2602.15563 favours
    more parameters at the lowest width in pretraining. Not found published: a loss-against-width curve at equal
    bits with a 1-bit arm; whole neurons against low-rank products at equal coded bits under 1 b/w; a measured
    collapse of block curves; a prediction of the optimal width from the spread of unit energies (which would
    explain DBW's 3 bits on SVD components against our 1.5 to 2 on neurons). Correction of point 98's wording,
    recomputed on `b1.0/map.csv`: inside the scalar family, 3 bits is +13 to +19 % against scalar 2 bits and 4
    bits +33 to +58 %; the larger figures of point 98 compare a scalar with the lattice. A reviewer will ask: the
    curve after training (two seeds), a mixed-width arm, one code family at every width, DBW on our bench.
101. Third trained point and a fitted law. `CR_b0.75_s0_g512`: 49.86 -> 33.57 on validation (excess 1.044), inside the
     first prediction's band; with 0.5 above and 1.5 below, that prediction stays refuted (2 of 3 read). The three
     points lie on excess = 0.56 S^0.86 to better than 1 % (pairwise exponents 0.84, 0.86, 0.88), S the map's
     summed untrained KL with the first position restored in blocks 0 to 2. This is a fit made after the fact, two
     parameters for three points. Its predictions for the two points not yet read are frozen in
     `crible/PREDICTION-q06-v2.md` (sha256 8eb3660b795b4e8f9e9293a125865208f2d9ca407c9d347e1da79c7645e75f8f, written
     at 14:35 although its text says about 14:55, while `CR_b2.0_s0` was in its block stage): 1.0 b/w 25.9 (24.7 to
     27.3), 2.0 b/w at most 16.4 (refuted above 17.3).
102. Predicting the best width from the unit energies: NOT YET (`ideas2/floor/`, PREDICT.md sha256 ab676f6e..., written
     before the new splices; agent's figures). The energies-only formula P0 (L(b) = T(k(b)) + D(b)(1 - T(k(b))), T
     the energy share of the dropped units, D the coder's measured error at width b) predicted 4 bits for block
     27's MLP at 1.0 b/w; the calibrated rival P1 and the earlier computed claim (point 75) predicted 3. Measured:
     the best is 1.6 to 2 bits (scalar 2 = ref.; 2.33 +1.5 %, tie; 2.67 +6.4 %; 3 +13.5 %; 4 +29.4 %; lattice 1.46
     bits ties with Tetra 2). All three predictors refuted on that block; "use 2 bits" does at least as well on the
     9 neuron cases. The 1.5 to 2 bit optimum now holds on five MLP blocks of five (3, 9, 20, 26, 27). Why the
     formulas fail (computed after, a lead): one unit of block-output error from dropping neurons costs more KL
     than one unit from code noise, by 1.06, 1.08, 1.28, 1.72, 3.83 at blocks 3, 9, 20, 26, 27. Exact wording,
     scalar against scalar at equal bits, five blocks: 3 bits costs 13 to 19 % more KL than 2 bits, 4 bits 29 to
     59 % more, 1 bit 30 to 79 % more (four blocks); 2 and 2.33 bits are tied. The SVD-component cut (which would
     test the explanation of DBW's 3 bits) was not run; commands to resume in the agent's hand-back (`floor2x.py
     svd`). Stopped on the operator's CUDA priority.
103. The trained floor test is prepared (`ops/sub1bit/recipe_floor.py`, `rfloor.sh`, new files; agent's CPU gates in
     `floor_trained/`): arms at 1.0 b/w with identical attention and stored state, MLP written as REF (1,482 neurons,
     Tetra 2 bits), ALL1 (3,072 neurons, 0.958-bit word), MID (2,025 neurons, 1.458 bits), S3 (997 neurons, scalar
     3 bits), S2 (1,482 neurons, scalar 2 bits); totals 0.9961 to 1.0000 b/w. Refutation lines frozen before any
     run in `floor_trained/LINES.md` (sha256 203dd02e...): margins of 0.03 nat, undecided within 0.01. NOT queued and
     NOT run: the operator's priority is CUDA, so these arms wait for the rented card (or for his word to use the
     Mac, about 1 h 55 there, with REF = the curve's `CR_b1.0_s0` on the same machine). Caveats: one seed; the seed gap may be 0.026 nat and not 0.016; short training may penalise ALL1.
104. First CUDA runs (Hugging Face Jobs, one L4, 8 vCPU EPYC 7R13, torch 2.16.0+cu132, image
     Pier-Jean/llvq-runner-sub1bit 85dc636b; measured). Attempt 1 (job 6b2e77b2...): stopped in 2 s by an over-strict
     card gate, 0.01 $. Attempt 2 (job 6b2e78c3..., 576 s, 0.14 $): recipe.py and sink_global.py ran end to end on
     CUDA, 4 blocks at 56 steps then 32 global steps; token ids identical to the Mac's; S = 3 found by the rule;
     0.9685 b/w on the coded blocks; perplexity on 4 windows 13.97 -> 13.73 (meaningless: 24 blocks original);
     0.036 s a training step (Mac 0.06 to 0.08), 46 s of coder a block (Mac about 51), 0.242 s a global step (Mac
     0.40 to 0.48), finding S 5 min, peak VRAM 4.5 GB. Exit code 1 from the final bucket read-back only: two stored
     first-token files keep an old date and were not copied; fixed in the staged script (full final pass). The run
     is bound by the coder on the vCPUs, not by the card. Projected on an L4 from these times: a small-budget curve
     point about 34 min and 0.45 $, the stacked run 77 min and 1.03 $, nine times the steps 198 min and 2.64 $
     (Mac: 84 min and about 6 h 30). The gain of rented cards is running many jobs at once. Paid total: 0.15 $.
105. The trained recipe on a second family (`ops/sub1bit/recipe_any.py`, new file; agent's CPU gates in `recipe_any/`,
     not rechecked here): Qwen3-0.6B through the wrapper equals recipe.py bit for bit (2 blocks, with S found and
     with S forced to 1); SmolLM2-360M's original perplexity 10.743643 by the trainer's path and by transformers;
     the rule finds S = 4 on SmolLM2 (block 4: constant .00007 / .0051 against code .0106 / .0237; block 3 the
     reverse), as the first position's norm jump predicted; a 5-block trained smoke holds its account (111 mutants
     refused) and its kept neurons through both stages. Rates on SmolLM2 (computed): 624 / 912 / 1,248 / 1,872 /
     2,520 neurons of 2,560 at 0.5 / 0.75 / 1.0 / 1.5 / 2.0 b/w, exact 0.496 to 1.996. Launcher `rcurve_any.sh`
     (21 to 55 min a point on the Mac GPU, estimated). Llama-3.2-1B (unsloth copy, revision 9535bd9b...): 16
     blocks, hidden 2,048, MLP 8,192, 32 heads on 8, tied, no bias; the existing `llama` description should cover
     it (config read, weights not tested); a point about 100 min on the Mac (estimated). Found in passing: a bias
     would have been dropped silently, module names were assumed, the global stage read the cache's `main`; all
     three now refused or fixed in the wrapper. Nothing run on mps or CUDA with it.
106. Fourth trained point of the curve: `CR_b2.0_s0_g512`, 2.0 b/w (2,989 neurons, dense attention), 15.52 -> 14.97 on
     validation (excess 0.237 nat, ratio 1.27 to the original), 73 min on the Mac. The fitted law's frozen bound
     (point 101: at most 16.4, refuted above 17.3) holds, but it was only an upper bound since the map read
     products where the recipe codes dense attention. Points so far, validation, small budget: 0.5 b/w 48.72, 0.75
     33.57, 1.5 19.33, 2.0 14.97; 1.0 running (frozen prediction 25.9, confirmed inside 24.7 to 27.3).
107. Last trained point of the curve, the test of the fitted law: `CR_b1.0_s0_g512`, 0.99988 b/w, S = 3, 34.25 ->
     26.47 on validation (excess 0.806 nat). The law frozen in `PREDICTION-q06-v2.md` before this point was read
     gave 25.9 (excess 0.786), confirmed inside 24.7 to 27.3: it holds, 0.020 nat off. The first prediction had said
     27.6 and the earlier runs at this rate, without the stored first-token state and with the 44-bit word, read
     28.4 and 28.8. Whole curve of the 0.6B, validation, small budget, seed 0: 0.5 b/w 48.72, 0.75 33.57, 1.0
     26.47, 1.5 19.33, 2.0 14.97 (ratios to the original 4.12, 2.84, 2.24, 1.64, 1.27). So excess = 0.56 S^0.86
     fits three points and predicted the fourth (the fifth only as a bound), all on the model it was fitted on. It
     has predicted nothing on another model yet.
108. Where the two constants of the fitted law come from (read on the five `CR_b*_s0` logs, measured). Each run
     prints the perplexity after the block stage, before the global stage: 94.31, 49.86, 34.25, 21.63, 15.52 at
     0.5, 0.75, 1.0, 1.5, 2.0 b/w, that is 2.077, 1.440, 1.064, 0.604, 0.273 nat of excess. Divided by the map's
     sum S (2.921, 2.030, 1.479, 0.860): 0.711, 0.709, 0.720, 0.703. So after the block stage the excess is 0.71
     times S, proportional, to within 1.2 % on the four rates whose S is comparable (at 2.0 the map read products
     where the recipe is dense, ratio 0.50, not comparable). The global stage then multiplies the excess by 0.68,
     0.73, 0.76, 0.81, 0.87: it recovers less when there is less damage. The exponent 0.86 of the fitted law is
     that second effect; the prefactor mixes the two. Both depend on the training budget (the stacked run of the
     old recipe reads a lower ratio), so they are not constants of nature: 0.71 is "what 56 steps a block leave of
     the untrained sum". Whether 0.71 is the same on another model at the same budget is what SmolLM2 will say.
109. The map of a second family: SmolLM2-360M (job 6b2e83f8..., one L4, 48 min, 0.63 $; carto_any.py at 1.0 b/w asked,
     0.9446 exact; files in `cuda_port/maps/smol/`, read on map.csv). MLP: neurons win 31 blocks of 32 coded and 32
     of 32 in floats; block 31 is a tie with the mixed point (0.1 %, 0.2 se); 30 margins of 32 over 2 standard
     errors; summed coded KL products 3.637, mixed 1.917, neurons 1.188; over blocks 4 to 31 neurons are 0.64 of
     products. No exception in the first blocks: neurons win blocks 0 to 3 with and without the first position
     restored (restoring it moves block 3 from 0.0560 to 0.0310 and nothing else). Attention: products have the
     lower sum (0.368 against 0.547) and win 23 blocks of 32; heads win 9 (1, 5, 8, 9, 10, 17, 25, 30, 31). Against
     the predictions frozen at 08:57 (sha a935fed9...): MLP body, neurons in at least 26 of 28 blocks from 4 on:
     holds (27 of 28); the plan's 27 of 29 from block 3: holds (28); exceptions only in blocks 0 to 3: holds, there
     is none; attention, products the lower sum: holds; products win at least 24 of 32: NOT reached (23), not
     refuted either (the line was 21); heads at block 31: holds. The rule carries to another family; attention is
     less clear-cut there than on Qwen3. Score for the curve: S = 1.5233 (blocks 0 to 3 restored), close to the
     0.6B's 1.5167 at this rate.
110. Predicted curve of SmolLM2-360M, frozen before any trained point (`crible/PREDICTION-SmolLM2-360M-curve.md`,
     sha256 b7628e6d2938a5f3ff25c58f18dec8197ba79fe245a6d0fdfded311b428fb1a7, 16:45): S at other rates carried from the
     0.6B's rate function (2.833, 1.963, 1.432, 0.831 at 0.5, 0.75, 1.0, 1.5); after the block stage 0.71 S gives
     80.3, 43.3, 29.7, 19.4; after the global stage 0.56 S^0.86 gives 42.3, 29.2, 23.0, 17.3 (validation, original
     10.74). Confirmed within the larger of 0.05 nat and 10 %; a column holds with 3 points of 4. Launched at 16:45:
     the four trained points (jobs 6b2e8faa, 6b2e8fab, 6b2e8fad, 6b2e8fae, at worst 2.51 $) and three more maps at
     0.5, 0.75, 1.5 (jobs 6b2e8fbc, 6b2e8fbe, 6b2e8fbf, at worst 1.20 $ each) to separate the carried rate function
     from the two constants afterwards, with the same formulas.
111. THE CONSTANTS DO NOT TRAVEL. SmolLM2-360M, four trained points on four L4 cards (jobs 6b2e8faa, 6b2e8fab, 6b2e8fad,
     6b2e8fae; small budget; S = 4 found by the rule in all four; validation, original 10.744), perplexity after the
     block stage -> after the global stage: 0.5 b/w 136.13 -> 61.15; 0.75 63.96 -> 37.74; 1.0 41.85 -> 28.98; 1.5
     23.94 -> 20.14. Against the prediction frozen before (point 110): after the block stage the measured excess is
     2.539, 1.784, 1.360, 0.801 nat for 2.012, 1.394, 1.017, 0.590 predicted, that is 1.26, 1.28, 1.34, 1.36 times;
     after the global stage 1.739, 1.256, 0.992, 0.628 for 1.371, 1.000, 0.763, 0.478, that is 1.27, 1.26, 1.30,
     1.31 times. All eight points are outside the 10 % tolerance: both columns REFUTED. The model is about 30 %
     worse, in nats, than the 0.6B's constants say; the block-stage ratio to S is 0.90 to 0.96 here against 0.71 on
     the 0.6B. What does carry: the shape (the ratio is nearly the same at the four rates), and the global stage,
     which multiplies the excess by 0.685, 0.704, 0.730, 0.784 here against 0.682, 0.725, 0.758, 0.814 on the 0.6B.
     Read after the fact, not a prediction: the frozen curve times one factor fixed on the 1.0 b/w point (1.30)
     gives the three other points to within 3.4 %. Two confounds not separated: these points ran on CUDA (L4) and
     the 0.6B's on the Mac GPU; and S at 0.5, 0.75, 1.5 was carried from the 0.6B's rate function (three maps of
     SmolLM2 at those rates are running). So today's status of the "quantization map": it chooses the containers on
     two families; it gives the shape of the curve; it does not give its level without one trained point of the
     model.
112. The mathematician's return (`theory/NOTES.md`; CPU measurements at 1.0 b/w on both models, exploratory, agent's
     figures, not rechecked here). (a) My sketch "the ratio is the cross terms between blocks" is RULED OUT: with
     every block compressed at once and no training, the excess is the same on the two models (1.945 +- 0.046 nat
     on the 0.6B, 1.965 +- 0.045 on SmolLM2) and it is ABOVE the map's sum on both (E0/S 1.31 and 1.24 in KL): errors
     compound, they do not cancel; MLP groups nearly add (0.97, 1.06), attention groups do not (1.92, 2.10). (b) The
     two models part in the block stage, in how much inherited damage the kept neurons repair. That repair is
     there with no gradient step: SEQ* (all groups coded, then only `down` re-solved in closed form on the
     compressed stream, block after block) reads 1.214 on the 0.6B and 1.669 on SmolLM2, that is 0.62 and 0.85 of
     E0. The trained block stage lands at 0.90 and 0.87 of SEQ* (0.876 and 0.815 before a rescaling to each run's
     exact rate), against 0.72 and 0.95 of S: the gap between families falls from 32 % to 3 to 7 %. (c) The global
     stage carries over: final = 0.755 start^0.882, fitted on the 0.6B alone, gives SmolLM2's four points within
     1.3 %. Candidate law: final excess = 0.755 (0.885 SEQ*)^0.882, three constants of the recipe and its budget
     (fitted, not derived), the level from one no-training pass of the model. The 0.885 was read on both models,
     so it has predicted nothing yet. (d) R1's 0.71 is a cancellation on the 0.6B (KL/S rises with the rate while
     excess/KL falls), not a law. (e) The rate function: SmolLM2's S at 0.5, 0.75, 1.5 predicted from one map and
     the energy spectra at -6, 0, -4 % of the measured 3.121, 2.029, 0.887 (file hashed before reading); carrying
     the 0.6B's rate function does as well. (f) The precision optimum: at the optimum code loss over cut loss = s /
     (2 ln2 b), s the elasticity of the float cut curve, b the bits a kept number; right or tied on 4 blocks of 5
     for the scalar width, 4 of 4 for the lattice shift with the budget; the cut-against-code asymmetry itself is
     measured, not derived. (g) S being equal on the two models at 1 bit is a coincidence (the 1.7B reads 1.175).
     Frozen: `theory/PREDICT-3.md` (sha ab91cdcf...) for Llama and the other rates: block stage = 0.885 SEQ* within
     10 %, final = 0.755 start^0.882 within 5 %, E0/S = 1.29 within 1.15 to 1.45. Limits: two models, one rate,
     one coder seed, SEQ* was a second attempt.
113. First zero-step run (`Z0_Q06_b1.0`, the recipe with its closed forms and no gradient step, Mac GPU, 36 min): the
     0.6B at 1.0 b/w reads 35.67 on validation, excess 1.105 nat, against 34.25 (1.064) after the 56 gradient steps
     a block. So on this model the gradient steps of the block stage add 3.7 % to what the closed forms already do.
     E0/S by the recipe's own path is 0.747 (S 1.479), inside the band the "H-model" prediction gave for this model
     (0.64 to 0.78, file hashed before); the SmolLM2 run, which decides between the two hypotheses, is in progress.
114. The map of a third family: Llama-3.2-1B (unsloth copy, revision 9535bd9b; job 6b2e84c0..., one L4, 187 min, 2.50 $;
     carto_any.py at 1.0 b/w; files in `cuda_port/maps/llama/`, read on map.csv). MLP: neurons win 16 blocks of 16
     against products and the mixed point; over blocks 3 to 15 the neurons' summed KL is 0.596 of the products'.
     Attention: products win 16 blocks of 16 against heads (sums 0.459 and 2.679). With the first position restored
     (blocks 0 to 4) nothing changes hands; it moves block 1's MLP in neurons from 0.168 to 0.100 and block 0's
     attention in products from 0.133 to 0.029. Against the predictions frozen before the job (sha 434fed9f...): 1,
     neurons in at least 12 of 13 body blocks: holds (13); 2, exceptions only in blocks 0 to 2: holds, there is none;
     3, products the lower attention sum and at least 11 blocks of 16: holds (16); 4, neurons under 0.75 of products
     over blocks 3 to 15: holds (0.596). The container rule (whole neurons in the MLP, products in attention) now
     holds on three families: Qwen3 (0.6B, 1.7B), SmolLM2-360M, Llama-3.2-1B, the last two predicted beforehand.
     S of Llama at 1.0 b/w, unrestored: 1.710.
115. The zero-step run separates the two families BEFORE any gradient step, and unifies them after. `Z0_SM_b1.0` (the
     recipe with its closed forms and no gradient step, Mac GPU): SmolLM2-360M at 1.0 b/w reads 44.99 on validation,
     excess 1.432 nat; the 0.6B read 35.67, 1.105 (point 113). Ratios to the map's sum S: 0.747 and 1.000. Against
     the two hypotheses frozen before (`PREDICTION-zero-steps.md`, sha dfbb50d1...): "H-model" (the ratio is there
     before training: 0.64 to 0.78 on the 0.6B, 0.88 to 1.02 on SmolLM2, the two models apart by at least 0.15) holds
     on both; "H-train" (the same ratio on both before training) is refuted. And the trained block stage over Z0 is
     0.963 on the 0.6B and 0.950 on SmolLM2: the gap between families goes from 32 % (with S) to 1.4 % (with Z0);
     final over Z0 0.729 and 0.693. So the level of the curve is set by what the closed forms repair, which one pass
     of the recipe without training measures, and the gradient stages then act alike on both models. Caveats: one
     rate, two models, one seed; Z0 ran on the Mac for both and SmolLM2's trained points on CUDA. Law frozen before
     any Llama run (`crible/PREDICTION-law-v3-llama.md`, sha d8e2b8ac...): after the block stage 0.955 Z0, after the
     global stage 0.755 (0.955 Z0)^0.882, each confirmed within 5 %. Launched at 19:38 on two L4 cards: Llama-3.2-1B
     at 1.0 b/w with zero steps (job 6b2eb820...) and with the 56 steps (job 6b2eb81e...), at worst 2.51 $ each.
116. Zero-step runs at 0.5 b/w (`Z0_Q06_b0.5`, `Z0_SM_b0.5`, Mac GPU): 91.16 and 131.64 on validation, excess 2.043 and
     2.506 nat. Trained block stage over Z0: 1.017 on the 0.6B and 1.013 on SmolLM2 (at 1.0 b/w: 0.963 and 0.949);
     final over Z0: 0.693 and 0.694 (at 1.0: 0.730 and 0.693). So at two rates the step from the zero-step loss to
     the trained block stage is the same on the two families to 1.5 %, and the 56 gradient steps a block bring
     about -4 % at 1.0 b/w and nothing (+1.5 %) at 0.5: the block stage is, in practice, its closed forms.
117. The second mathematician's return (`theory2/NOTES.md`; CPU, 1.0 b/w, one seed; agent's figures). The CAUSE of
     the gap between the two families is narrow: the 0.6B's damage sits for a large part in the attention of block
     0 (map KL 0.322 against 0.001 on SmolLM2), and that damage is the easy one to repair (0.564 before the closed
     forms, 0.106 after, 81 % taken back). With block 0's attention left original, SEQ*/E0 on the 0.6B goes from
     0.624 to 0.803, against 0.849 on SmolLM2: that one group explains 79 % of the gap; elsewhere the closed forms
     take back 20 % on the 0.6B and 15 % on SmolLM2. Refuted as causes: the ratio of kept neurons to stream width,
     the readability of the stream from the kept neurons (0.27 and 0.24), canonical correlations; about 70 % of the
     inherited error is not linear in the stream. Exact and already known (CoreQ 2602.05902): `down` removes the
     projection of the error on the kept activations and nothing else, so a block cannot repair its own cut. A
     formula from the map, block stage = 0.86 (S - 0.8 A0) with A0 the map's KL of block 0's attention, fits the 8
     trained points at 3.8 % rms (fit, the 0.8 rests on the 0.6B) and MISSED a blind point (SmolLM2 zero-step at 0.5
     b/w: 2.93 to 3.14 predicted, 2.506 measured), because block 0's MLP alone reads 0.89 there. The global stage's
     exponent 0.882 is a fit. Compounding: damage is amplified 1.6 to 2.8 times in the first half of the depth and
     saturates in the last quarter, on both models. Predictions hashed for the remaining zero-step runs and for the
     1.7B (zero steps 0.956, block stage 0.911, final 0.695 at 1.0 b/w). Practical lead: block 0's attention holds
     1.4 % of the bits and still costs 0.11 nat after repair on the 0.6B, a tenth of the total: sharing bits by
     equal marginal KL would be a rule with no hand setting. This is the third independent analysis to land on that
     same group (the map's last exception, point 95; the off-domain loss, point 92; the repair, here).
118. Literature on training for compressibility (agent, reading only, `research/training/NOTES.md`; reported, not
     rechecked; nothing read end to end). Verdict: the idea is incremental, not major. (a) Training a float model so
     that compression applied afterwards hurts less is published many times; the nearest in principle is CrAM
     (2207.14200, ICLR 2023: the gradient is taken at the compressed point, magnitude pruning, no repair in the
     loop); the nearest in practice is the Gemma 3 QAT checkpoints (about 5,000 steps on a released model, the
     original as teacher, 4 bits). (b) Using the loss after a no-gradient pass with a closed-form refit as the
     training objective, or targeting a measured repairability: not found. (c) Deleting half the neurons plus
     2-bit codes prepared by training: combination not found (DBW 2610.06026 learns delete plus bits; Star Elastic
     2605.07182 nests width then quantizes at 4 bits on 160 B tokens; Matryoshka Quantization nests bits, not
     width). (d) The weak point is the cost: cheap preparations work at 4 bits or moderate sparsity; ParetoQ
     2502.02631 reports that at 2 bits and below the representation must change a lot; methods that change what
     neurons carry cost billions of tokens. Our block-level attempt of 2026-12-24 failed for reasons the literature
     gives: at equal compute, training the compressed model beats preparing the float one; a pull of the float
     weights toward the codes moves the error into the float model. Most defensible version: a CrAM-style
     distillation fine-tune whose compressor is our whole zero-step pipeline, judged by the zero-step result, and
     only against an equal-compute control (the same steps on the global stage of the compressed original); the
     framing not found published is one checkpoint serving several sub-1-bit rates with zero steps each. Also
     reported: a community reimplementation of LittleBit reads Qwen3-0.6B at 0.55 b/w, 30.64 on WikiText-2 after
     about 1 B tokens; a benchmark (2612.05711) finds that a least-squares refit of the kept neurons halves the
     spread across 28 selection methods.
119. Literature on the first block and on predicting before training (agent, reading only,
     `research/first-block/NOTES.md`; no paper read end to end). (a) "Block 0's attention stays fragile whatever
     the container" is PUBLISHED, a week ago: 2612.30995 (2026-12-18), on Qwen3-1.7B, under SVD, ASVD, Fisher SVD
     and tensor networks; its authors leave the cause open. (b) The off-domain collapse of low-rank models is
     published as a symptom (MDPI Informatics 13(11) 201: Llama-3.2-1B, WikiText calibration, code perplexity 144
     times the dense model's; ours 134 on Python); locating it in block 0's v and o with an error following the
     rarity of the input token: not found (nearest: TASA 2607.00908). (c) "The first block is special on Qwen, less
     on others" is known in spirit and contested; one group explaining 79 % of the family gap in repair: not found.
     (d) "The loss after a no-gradient repair predicts the trained loss" is known in spirit (AMC 2018; EagleEye
     2007.02491 on CNNs with batch-norm repair; 2609.26241 "Damage Predicts Recovery"); one factor after closed-form
     repair across two LLM families and two rates: not found. Already published, not to claim: amplification early
     and absorption late through depth (2606.15161); joint loss above the sum of single losses for low rank (LEMS
     2610.32878); bits by equal marginal loss (routine). Tokenizer merge order as a calibration prior: not found
     in compression (Hayase 2407.16607 shows merge lists reveal token frequencies; uniform random tokens were the
     worst baseline in 2410.17170). Explanation best supported, and written by nobody found: at block 0 the input of
     q, k, v is the token itself, so its covariance is the frequency-weighted covariance of the normalised
     embeddings and a cut keeps what the calibration text excites (exact for v, not for o). Read on our four maps,
     float KL of block 0's attention in products: 0.212 (Qwen3-0.6B), 0.087 (Qwen3-1.7B), 0.009 (Llama-3.2-1B),
     0.00006 (SmolLM2-360M): not explained by vocabulary size, it follows the relative error of the cut, that is
     how fast that matrix pair's spectrum falls. Possible findings of ours, modestly: an answer to 2612.30995's open
     question; a zero-bit tokenizer prior; the closed-form-repair loss as the level of the trained loss across
     families (an LLM extension of EagleEye).
120. The third mathematician's return (`theory3/NOTES.md`; untrained float cuts on CPU, three models, 5 windows a
     corpus; agent's figures). (a) An elementary theorem for block 0: each token has one fixed input vector, so the
     error of any replacement of q, k or v on a text of token law q is the sum over tokens of q(t) e(t), e read once
     from the embedding table; counts are enough. Checked: the error of block 0's attention from counts alone is off
     by 4, 6 and 9 % on average on the 0.6B, the 1.7B and SmolLM2; across families it gives .140, .090, .00006 for
     the maps' .212, .087, .00006. (b) My explanation of point 119 was HALF WRONG: fitting on the wrong text
     multiplies the error by 2.55 at block 0 and by 2.53 at the median block, so the calibration mismatch is the
     same at every depth (the agent's own frozen prediction that block 0 stands out is refuted). What singles
     block 0 out is that its attention output IS almost the whole stream (99 % of its energy on both Qwen, 66 % on
     SmolLM2, under 10 % in every other block): nothing of the original is left beside it to absorb the error.
     (c) The off-domain collapse is a cliff, not a larger error: at a quarter of the error Python costs 1.61 times
     validation; at full size 9.4 times; random noise of the same energy on Python costs 0.118 nat against 2.25
     for the cut. No theory of where the cliff sits. (d) Priors at equal trace, weight 0.2, block 0 of the 0.6B, KL
     on validation / C4 / French / Python: none .243 / .583 / 1.390 / 2.168; identity .252 / .608 / 1.285 / 2.044;
     uniform tokens .235 / .447 / 1.046 / 1.020; tokenizer merge order .249 / .398 / .771 / .729; self-generated
     text .244 / .383 / .759 / .814. The merge-order prior passes its control; self-generated text ties with it;
     in later blocks real or self-generated text is needed. The weight follows from counts (three answers: 0.077
     for the same source, the counts-only minimum when the target is known, about 0.5 by an equal-regret rule
     when it is not; that last rule is the mathematics of Fair PCA, 1811.00103). (e) A COMMON UNIT, found after the
     fact and to be tested blind: the KL of one compressed group is about its relative error times its share of
     the stream, with no fitted constant; over 152 splices on three models, attention and MLP, last 4 blocks left
     out: median ratio 0.99, slope 0.97, spread a factor 1.75; it gives the level across models and ranks blocks
     poorly inside one model. Frozen for Llama in `theory3/PREDICT-4.md` (sha f4256e44...). (f) Refuted or not
     reached among its own predictions: ARC as SmolLM2's worst corpus; equal error giving equal KL on SmolLM2;
     5 corpora of 8 within a factor 1.5 where 6 were asked; the plain share of unseen tokens ranks corpora as well
     as the theorem. (g) For the MLP of blocks 3, 14, 20: refitting `down` alone closes 59 to 75 % of the off-domain
     gap, choosing the neurons alone -140 to +15 %. The agent's own verdict: not a major discovery; a short clean
     theory and a plausible answer to 2612.30995's open question.
121. THE FROZEN LAW IS REFUTED ON THE THIRD FAMILY, and what survives is simpler. Llama-3.2-1B at 0.9999 b/w, two L4
     jobs, same image, seed and options (validation, original 9.307; S = 2 found by the rule in both). Zero gradient
     steps (job 6b2eb820...): 37.40 after the closed forms, 26.85 after the global stage: Z0 = 1.391 nat. With the 56
     steps a block (job 6b2eb81e...): 45.38 after the block stage, 26.77 after the global stage: 1.584 and 1.057 nat.
     Against `PREDICTION-law-v3-llama.md` (sha d8e2b8ac..., frozen before both jobs): block stage predicted 0.955 Z0 =
     1.328, measured 1.584 (+19 %); final predicted 0.970 (24.55), measured 1.057 (26.77, +8.9 %). Both outside
     the 5 % line: REFUTED. On Llama the gradient steps of the block stage make the model WORSE than the closed
     forms alone (+14 % of excess), where they brought -4 % on the 0.6B and -5 % on SmolLM2 at this rate. And they
     do not matter in the end: the global stage brings the two starts to the same place (26.85 from zero steps,
     26.77 from 56 steps). What holds on three families at 1.0 b/w: the final excess over the zero-step excess is
     0.729 (Qwen3-0.6B), 0.693 (SmolLM2-360M), 0.760 (Llama-3.2-1B), within 5 % of 0.727. Read after the fact, not
     a prediction: final = 0.755 Z0^0.882, dropping the block-stage factor, gives the three at -2.2, -4.3, +4.6 %.
     So the block stage's gradient steps are not a stable intermediate and can be removed from the law and perhaps
     from the recipe; the level is set by the closed forms and the global stage. Cost of these two jobs: about
     3.3 $; paid total of the day about 10 $ (13 jobs, to be recounted on the billing).
122. Zero-step runs, further rates (`Z0_Q06_b0.75`, `Z0_Q06_b1.5`, `Z0_SM_b1.5`, Mac GPU, validation): the 0.6B reads
     52.83 at 0.75 b/w (1.497 nat) and 22.57 at 1.5 (0.647); SmolLM2 reads 25.56 at 1.5 (0.867). Final excess (after
     the 56-step block stage and the global stage) over Z0, all points to date: Qwen3-0.6B 0.693, 0.697, 0.729,
     0.761 at 0.5, 0.75, 1.0, 1.5 b/w; SmolLM2-360M 0.694, 0.693, 0.725 at 0.5, 1.0, 1.5; Llama-3.2-1B 0.760 at 1.0:
     eight points on three families between 0.693 and 0.761, the ratio rising a little as the damage falls. Law v4
     frozen before the runs it predicts (`crible/PREDICTION-law-v4.md`, sha 8ce1c4a6..., 22:20): final = 0.72 Z0
     for the zero-step model after the global stage alone; blind on the Qwen3-1.7B at 1.0 b/w (0.68 to 0.77); the
     zero-step route within 2 % of the 56-step one on the 0.6B and 4 % on SmolLM2; SmolLM2's Z0 at 0.75 inside
     1.65 to 1.85. Night queue on the Mac GPU (`night_chain.sh`, after the current chain): `z0g.sh` on the 0.6B,
     SmolLM2 and the 1.7B at 1.0 b/w (zero steps, then the global stage; the block reconstruction is deleted after).
123. `Z0_SM_b0.75`: SmolLM2 at 0.75 b/w, zero steps, reads 69.91 on validation, 1.873 nat. Law v4's third line (Z0 inside
     1.65 to 1.85, that is final over Z0 inside 0.68 to 0.76) is missed by a little: the ratio is 0.671. Nine points
     now span 0.671 to 0.761; the proportional form holds to about 6 % around 0.72, not better.
124. Linear response does NOT deduce the assembly and the repair (`theory4a/NOTES.md`; CPU, 4 to 6 windows of 1,024
     tokens, 1.0 b/w, one seed; agent's figures). First order (output error = sum of the transported single errors,
     E0 = half the sum of their Fisher products): E0 right to 0 to 2 % on the 0.6B and 15 to 17 % too high on
     SmolLM2; the hit on the 0.6B is a cancellation of two corrections of a factor 2 to 3 each; by mid-depth the
     predicted error points elsewhere (cosine 0.3 to 0.5). Second order is worse (11.0 nat for 2.2). No order
     reaches 10 % on both models, and it saves nothing: the true E0 is one pass of the compressed model. Saturation
     late in depth does not appear at first order, so it is nonlinear. What the derivation does give: (i) E0 = S if
     and only if the cross terms cancel, and the perturbed-input effect enters one order later and LOWERS the loss
     (8 windows of 8), so the 1.3 is not where the brief looked for it; (ii) the repaired share as a ratio of two
     quadratic forms, exactly zero on a block's own cut; the 19 % repaired outside block 0 comes out right for the
     wrong reason (the first-order error is 2 to 9 % readable, the true one 19 to 48 %: the readable part is made
     by the nonlinearity); the 81 % of block 0's attention is not derived (that loss grows as amplitude^2.7);
     (iii) under a frozen quadratic loss the global stage ends at the residual of a projection on the scales' span,
     and the block-stage steps move only inside that span: this is why Llama ends at 1.060 and 1.057 from the two
     starts. A fitted rule on the map, not a derivation: Z0 = 0.94 (S - A0), A0 the map's loss of block 0's
     attention, constant read on SmolLM2 at 1.0 b/w; the three runs unopened when it was hashed (sha 28bf73f5...)
     came within 5 % (weak tests); known miss SmolLM2 at 0.5 b/w (+17 %); clean test to come: Qwen3-1.7B at 1.0
     b/w, Z0 predicted 0.964 (0.88 to 1.05). The agent's advice for the article: present laws 4 and 5 as measured in
     one pass without training, not as deduced. The missing piece: a law for how a random error becomes a
     systematic one.
125. The block-stage steps DO matter on the 0.6B: `Z0G_Q06_b1.0` (zero gradient steps, then the global stage alone, Mac
     GPU) reads 35.67 -> 27.72 on validation, excess 0.853 nat, against 26.47 (0.806) for the route with the 56 steps a
     block: +5.7 % of excess. Law v4's second line (within 2 %) is REFUTED on this model, where Llama gave +0.3 %. So
     "the global stage erases what the block stage does" is true on Llama and false on the 0.6B. By the zero-step
     route, final over Z0 is 0.771 on the 0.6B and 0.762 on Llama.
126. The stream accounting (`theory4b/NOTES.md`; CPU, 1.0 b/w, untrained, one seed; agent's figures). (a) Law 3
     sharpened: KL_l = c k_l E_l s_l, where k_l is read on the ORIGINAL model in 2 to 8 minutes with 1 % random noise
     (kappa, nats per unit of relative error at the end, derived and measured: 3.10 / 3.14 on the 0.6B, 4.29 / 4.58 on
     SmolLM2, 2.65 / 2.64 on the 1.7B, times how much of a relative error survives to the end); k_l is flat through
     the body of the depth and the last quarter absorbs errors 3 to 10 times, which is why the last blocks cost
     more; c about 1.65 on three models (1.53, 1.76, 1.63), measured, not derived; the earlier "constant 1" was an
     average of 0.87, 1.40 and 0.60. (b) Law 4: a recursion with amplitude-independent gains gives E0 = S exactly
     (theorem), so amplification cannot make the 1.3; E0/S is not a constant (1.31, 1.25, 1.50 on three models, about
     0.89 on float cuts). The joint loss sits for 64 to 68 % along ONE direction per token, from the model's logits
     towards the unigram distribution (25 % of the singles' loss): the compressed model forgets its context. The
     context lost composes by products, 1 - lambda_joint = prod(1 - lambda_k): 0.554 predicted for 0.553 measured on
     the 0.6B, 0.311 / 0.349 on SmolLM2, 0.535 / 0.567 on the 1.7B (blind). It explains E0/S within 10 % after the
     fact, with the single splices in hand, and saves no work. Attention cuts remove the same context (their joint
     lambda exceeds the product), MLP cuts stay close to it. (c) Law 5 not derived: the readable share predicts the
     0.6B (0.643 for 0.624) and misses SmolLM2 (0.685 for 0.849). (d) Refuted among its own frozen lines: E0/S of the
     1.7B (1.29 predicted, 1.50 measured). (e) A model's quantizability in three numbers: how much its stream is
     disturbed (1.20, 0.80, 1.24 on the 0.6B, SmolLM2, the 1.7B), the nats per unit of disturbance (0.49, 0.78, 0.34),
     the readable share. The two mathematicians of the evening meet: one asked how a random error becomes a
     systematic one, the other found the systematic part, a loss of context that composes.
127. The referee's report (agent, `referee/`, reading and recomputation on existing files only; 23:40). Verdict: not a
     major finding; material for a good modest empirical paper after about five experiments; "six laws" would be
     rejected. CORRECTIONS TO THIS RECORD: (a) point 109 scored the SmolLM2 map's third prediction as holding; by its
     own line it is REFUTED (the best candidate at block 3, products, reads 0.1173 against 0.0504 restored, 2.3
     times, where the line asked for more than 0.1 nat and more than 3 times); (b) three frozen lines fail on Llama
     and had no verdict here: theory2's law A for the block stage (1.337 predicted, 1.584 measured), its law B
     (1.306), and theory/PREDICT-3's final from the block stage (1.133 predicted, 1.057 measured, line at 5 %);
     (c) the random-direction control of the "forgetting" claim is NaN in the main logs of the three models. ITS
     COUNT, its own split: about 44 frozen lines held, about 26 failed or missed; predictions about WHICH container
     wins hold, predictions about HOW LARGE the loss is mostly fail when they leave the model they were fitted on;
     the one sharp success on level is H-model against H-train (point 115). STRONGER THAN THE NOTES SAID: k E s
     ranks the groups within a model (Spearman 0.93 to 0.95 on coded rows, MLP 0.94 to 0.97; E alone 0.00). WEAKER:
     claim 4 joins two quantities (the "two thirds" is in the logit frame, the product rule was checked on a hidden-
     state coefficient; in the logit frame the product predicts 0.357, 0.426, 0.346 against 0.556, 0.499, 0.559);
     the direction is not specific (another token's logits take 50 % of the joint loss against 67 %); its
     interpretation is largely published (2609.02959, "The Direction of Ignorance"; TempQuant 2611.22128; Norm
     Tweaking 2309.02784). Claim 2's value channels were never trained nor tested outside Qwen. Claim 1 faces the
     published ranking (trained binary factors ahead of us at about the same rate). Claim 6: Z0 is 91 % of the
     pipeline's time and already holds 74 % (0.6B) and 55 % (SmolLM2) of the recovery, so it reads "a short fixed
     tuning removes 23 to 33 % of what is left"; the headline run gives about 0.60, outside 0.67 to 0.77. The
     headline in excess loss: 0.727 nat against 0.595 for ShamAN-Q and 0.778 for NanoQuant. What would make it
     major: a blind level law within 5 % on three unseen models, two containers and two budgets, at a real saving;
     or a demonstrated mechanism (loss of context) whose correction closes a large part of the gap where a
     temperature does not; or a result clearly under 22.96 at equal bits and calibration with a usable model. Its
     ranked experiments: 1, the trained floor test (ready); 2, Z0 with another container (36 min, kills claim 6 if
     outside the band); 3, claim 4 with proper nulls; 4, trained containers on a second family; 5, a preregistered
     headline rerun. Queued on the Mac after the 1.7B: experiment 2 (`z0p.sh`, prediction frozen in
     `crible/PREDICTION-z0-products.md`, sha c050e50d...) then experiment 1 (`rfloor.sh` ALL1, S3, MID, S2).
128. BLIND TEST ON THE QWEN3-1.7B, HELD (Mac GPU, 1.0000 b/w, zero gradient steps then the global stage, 512 steps;
     validation, 20 windows, FP 8.9339; one seed). Zero-step perplexity 23.72, excess Z0 = 0.976 nat; after the global
     stage 18.55, excess 0.730 nat; final over Z0 = 0.748. Against the lines frozen before the run: law v4 line 1
     (final over Z0 inside 0.68 to 0.77): HELD. theory4a's Z0 = 0.94 (S - A0) = 0.964, range 0.88 to 1.05: HELD,
     +1.3 %. theory2's 0.956: +2.1 %. theory4b's fork (under 1.02 favours 0.93 (S - A0), above favours the rival at
     1.09 to 1.23): the rival is REFUTED. This is the first level prediction that held on a model it was not fitted
     on; the model is of the same family as the 0.6B, so it does not answer the referee's "three unseen models", and
     the rule uses the first block's attention loss A0 as a special term. final over Z0 by the zero-step route, three
     models: 0.771 (0.6B), 0.748 (1.7B), 0.762 (Llama).
129. A fourth family, blind, in progress. Rule frozen in `crible/PREDICTION-fourth-family.md` (sha e9859816...) before
     any download: Z0 = 0.94 (S - A0) within 9 %, final over Z0 inside 0.68 to 0.77, final = 0.72 x 0.94 (S - A0) within
     12 %, the container lines, and a domain clause (no single group over 0.4 nat). The first model chosen,
     h2oai/h2o-danube3-500m-base, was refused by the map tool in 11 s, before any splice (output head not tied);
     replaced on its config alone by PleIAs/Pleias-350m-Preview, revision f175e52d (26 blocks, hidden 1,024; another
     lab, another corpus), in `PREDICTION-fourth-family-deviation.md` (sha 3aba17ae...). The clock times written inside
     the two files are about a quarter of an hour late; the files' own dates (01:21 and 01:25 CET) are the record.
     Map on the CPU from 01:26; numbers hashed by `predict4.py` before the zero-step run, which waits for the GPU.
130. One variable or two (`theory5/NOTES.md`; CPU, WikiText-2 validation, one coder seed; agent's figures; five
     prediction files hashed in `theory5/PREDICT.sha256`). VERDICT: forgetting of the context is real and specific,
     and it does NOT carry the theory. (a) Exact split (elementary): KL(p||q) = L(lambda) + N, with L(lambda) the cost of
     moving the original's predictions a fraction lambda towards the unigram, computable from the original alone, and
     the same curve on three models within 5 % (L(0.5) = 0.83, 0.81, 0.82 nat). (b) Measured: all compressed, no repair,
     0.6B KL 1.971 = L 1.102 + N 0.869 (lambda 0.557); with closed-form `down` 1.241 = 0.324 + 0.917; SmolLM2 1.985 =
     1.050 + 0.936 then 1.694 = 0.541 + 1.152; the older-recipe model CN_s0 before its global stage 1.016 = 0.136 +
     0.879, after it 0.701 = 0.118 + 0.583; the 1.7B at zero steps 1.026 = 0.165 + 0.860. So forgetting is 53 to 56 %
     of the loss before repair, 26 to 32 % after it, 13 to 17 % on the recipe's models. (c) THE TWO STAGES ACT ON
     DIFFERENT PARTS: the closed-form repair takes back forgetting only (L falls 0.79 and 0.52, N rises 0.06 and
     0.23, two models); the global stage takes back the rest only (of 0.315 nat, 0.293 from N and 0.022 from L; ONE
     model). (d) The referee's objections: the direction IS specific (share of the error along the unigram 0.56,
     along another token's logits 0.37, which is the mean prediction in disguise, temperature alone 0.12 to 0.17,
     permuted unigram 0.07 to 0.11, random 0.00); the product rule FAILS for the whole model in the loss frame
     (0.371 -> 0.511, 0.457 -> 0.523, 0.307 -> 0.477), holds for MLP cuts (0.154 -> 0.152, 0.290 -> 0.307, 0.140 ->
     0.146) and fails for attention cuts, which remove the same context (0.256 -> 0.386 ...); the same attention
     errors moved to other positions obey it. (e) The global stage is NOT a confidence correction: one temperature
     recovers 14 % and 13 % of its gain (frozen line: 50 %), and the sign is opposite, repaired models want
     softening; the best temperature per token caps at 55 %. (f) Law 3's constant located: a real cut costs 1.70,
     1.78, 1.86 times the same error moved to another position; c is the price of an error tied to its own token.
     (g) Its blind prediction of the 1.7B by the forgetting route MISSED (1.19 for 0.976); the map rule won (0.96).
     Published already: the unigram direction and the default to the prior (2609.02959, 2406.16254), quantized models
     running warm (2611.22128), norm retuning (2309.02784), miscalibration against information lost (2603.15232). Not
     found: the split for compressed models, which stage acts on which part, the noise control on attention cuts.

131. LAW 6 ON A SECOND CONTAINER: HELD (2026-12-26, 02:19; frozen line crible/PREDICTION-z0-products.md, c050e50d).
     Qwen3-0.6B, 1.0 b/w, PRODUCTS in the MLP too (44-bit word), zero gradient steps: `Z0P_Q06_b1.0` reads 54.136
     on validation, Z0 = 1.522 nat (*measured*, one seed). The band asked was 1.391 to 1.599. With the two trained
     runs of this container (SK_s0_g512, SK_s1_g512, mean excess 1.071) final / Z0 = 0.704, inside 0.67 to 0.77.
     This was the referee's experiment 2. Limit: one model, one budget, and the trained runs had 56 steps a block,
     not zero.

132. DELETING AGAINST DEGRADING, AFTER TRAINING: THE THREE LINES HOLD (2026-12-26, 04:03; floor_trained/LINES.md,
     203dd02e). Qwen3-0.6B, 1.0 b/w, seed 0, block stage then 512 global steps, validation, E = ln(ppl / 11.817640),
     all *measured*, ONE seed an arm:
     | arm | MLP written as | before global | final ppl | E |
     | REF | 1,482 of 3,072 neurons, 2-bit Tetra word | 34.25 | 26.47 | 0.806 |
     | MID | about 2,040 neurons, 1.46-bit lattice word | 35.42 | 26.50 | 0.808 |
     | S2  | 1,482 neurons, 2-bit scalar | 37.48 | 27.88 | 0.858 |
     | S3  | about a third of the neurons, 3-bit scalar | 42.00 | 30.43 | 0.946 |
     | ALL1 | all 3,072 neurons, about 1-bit lattice word | 46.87 | 31.09 | 0.967 |
     Line 1, E(ALL1) - E(REF) = +0.161 (refuted at <= 0.03): deleting beats degrading after training too.
     Line 2, E(S3) - E(S2) = +0.087 and E(MID) - E(REF) = +0.001 (refuted under -0.03): the optimum is not above
     2 bits, and 1.46 and 2 bits are level, so the claim is a PLATEAU from about 1.5 to 2 bits, not a point.
     Line 3, E(S2) - E(REF) = +0.052 (refuted at <= 0.03, not within 0.01 of the line): the lattice still pays
     after training, about 5 % in perplexity. This was the referee's experiment 1. Limit: one model, one budget,
     one seed, seed gap taken at 0.016.

133. SIXTH MATHEMATICIAN, "TIED ERROR AND FREE ERROR": THE UNIFICATION IS REFUTED (2026-12-26, 04:05; theory6/,
     PREDICT.md 719cbd5b, PREDICT-2 eedfa7ea, PREDICT-3 58e02772, PREDICT-4 16ebedee). CPU, 1.0 b/w, untrained
     splices, one coder seed, 1,024 positions, no error bars. My conjecture (one tied fraction per group carries
     the price c, the L/N split and the repair) fails three of its four tests: sum of moved losses over N of the
     joint .73, .83, .56 (asked 1 within 15 %); c of the part a refit sees against the rest 1.68 / 1.58, 1.61 /
     1.70, 1.72 / 1.78 (asked 1 for the rest); Spearman(c, tied share) -.07, -.30, .00. It holds for ONE group,
     block 0's attention (token share .74, .40, .66 against .14, .11, .11 for the other attentions; c 4.3 and 6.9),
     which is why A0 drops out of the level rule. What it found instead: (a) c = 1 + alpha + beta (derived, second
     order), alpha the covariance of the error with its own token's sensitivity, beta coherence between positions,
     about .4 and .3 to .4 in median on three models; (b) one group alone hardly forgets, the singles' L sums to 2
     to 3 % of S and is 48 to 52 % of the joint: forgetting is made by the assembly; (c) it is mostly EVEN in the
     error (73, 97, 72 %): an error of the opposite sign also makes the model forget; (d) N does not add (.59 to
     .75 of the singles' sum); (e) the 0.94 of the level rule does not come out: after the closed forms N / (S - A0)
     is .77, .76, .84 and what is left of L makes up the rest, so the rule is a fit whose two terms compensate;
     (f) the global stage returns less when the damage is smaller: share left .682, .725, .758, .814, .868 at 0.5
     to 2.0 b/w on the 0.6B (runs on disk), fitted final = Z / (1.12 + 0.18 Z); it trains 609,280 numbers on the
     0.6B, is not shrinkage and is not a linear map of the final state (19 % and 2 %). Its hashed line for the
     fourth family: final = Z0 / (1.12 + 0.18 Z0) within 6 %. Published already: the affine-predictable part of
     an error (CORP 2602.05243), ridge compensation (GRAIL 2602.23795), CoPE 2612.14972. Not found: the alpha/beta
     split of c, the equal price of both parts, forgetting being even in the error. Thirteen of its own lines
     missed, eight held. The output correction "undo the forgetting" was already tested by theory5 (0.2 to 2.7 % of
     the excess): closed.

134. FOURTH FAMILY, BLIND, 1.0 b/w: THE FOUR LINES HOLD (2026-12-26, 04:38; crible/PREDICTION-fourth-family.md
     e9859816, deviation 3aba17ae, numbers frozen 04:09:35 from the map, 3b49d19a, before the run started).
     PleIAs/Pleias-350m-Preview @ f175e52d, never seen by any fit. FP perplexity 17.425 (validation, 20 windows).
     Map: S = 1.1441 nat (MLP 0.8366, attention 0.3074), A0 = 0.0004, largest group 0.103 (inside the domain).
     | line | predicted | band | measured | verdict |
     | 1, Z0 = 0.94 (S - A0) | 1.0750 | 0.978 to 1.172 | 1.1494 (ppl 55.00) | HELD, +6.9 % |
     | 2, final / Z0 | | 0.68 to 0.77 | 0.728 | HELD |
     | 3, final from the map | 0.7740 | 0.681 to 0.867 | 0.8365 (ppl 40.22) | HELD, +8.1 % |
     | 4, containers | neurons >= 21 of 23, products >= 18 of 26 | | 23 of 23, 25 of 26 | HELD |
     | theory6 N, final = Z0 / (1.12 + 0.18 Z0) | 0.8662 | 6 % | 0.8365 | HELD, -3.4 % |
     All *measured*, one seed, zero block-stage steps then 512 global steps. Limits: the error on the level is 7 to
     8 %, inside my bands and OUTSIDE the 5 % the referee set for a major claim; it is the largest miss of the rule
     inside its domain so far (the eight earlier points were within 4 %), and its sign is under-prediction. One
     budget. The model is small (350M) and its FP perplexity on WikiText-2 is high (17.4): it is a different
     training corpus, which is the point of the test and also a reason to add a family of another size.

135. "THE GLOBAL STAGE TAKES BACK THE REST, NOT THE FORGETTING", SECOND MODEL: HELD (2026-12-26, 05:04;
     crible/PREDICTION-global-split-q17.md 14d60e63). Qwen3-1.7B, 1.0 b/w, zero block-stage steps, global stage
     rerun with its model saved (`Z0G_Q17_b1.0_g512k`: 23.718 -> 18.545, identical to the first run, line 2 held).
     theory5/boot.py, true KL in nats (*measured*, standard errors by bootstrap over positions):
     before the stage 1.026 = L 0.174 + N 0.852; after 0.783 = L 0.150 + N 0.634; fall 0.242 (0.013) = L 0.024
     (0.005) + N 0.218 (0.010). N carries 90 % of the fall; the line asked at least 75 %, refuted under 50 %.
     With CN_s0 on the 0.6B (93 %), two models of one family. After the stage a temperature or a unigram offset
     recovers 0.0 to 0.1 % of the excess: nothing is left for an output correction.

136. SECOND REFEREE ON THE NIGHT (2026-12-26, 05:09; referee2/REPORT.md). Verdict: "still a modest empirical
     paper, though a better one than yesterday"; the level rule is "a useful fit for one container near 1 b/w, not a
     law". The arithmetic of 131, 132, 134, 135 and the order prediction-then-run are confirmed (file dates,
     lanes.log, hashes; local dates, no external timestamp). CORRECTIONS TO MY POINTS, accepted:
     (131) what held is final / Z0 ONLY, and weakly (the 56-step values 1.49 and 1.54 were known). The LEVEL rule
     on that run fails: 0.94 (S_prod - A0) = 1.76 for 1.522 measured, -13.5 %, outside the 9 % band and inside the
     domain; I had not written it there (I had it in crible/PREDICTION-second-container.md, with the accounting
     caveat). (134) no power against a trivial rival: the mean of the four earlier models misses Pleias by -6.3 %
     and -8.0 %, the rule by +6.9 % and +8.1 %, both inside the bands; Pleias is a new lab and corpus but the Llama
     architecture, and its A0 is about 0, so the A0 term was not tested; "eight points within 4 %" is up to 4.4 %;
     the domain clause is contradicted by the 0.6B maps at 0.5 and 0.75 b/w, which hold a group above 0.4 nat.
     (135) the 75 % line could not refute: N was already 83 % of the KL. Measured: L falls 14 %, N 26 %. Reword to
     "the global stage lowers N about twice as much as L, in proportion"; the 0.6B comparison used an older recipe
     and 2,048 steps. (132) one seed; the seed gap may be 0.026, so the lattice gain 0.052 is about two gaps; the
     +0.161 is safe. Also: 0.72 is too low for the zero-step route (four ratios average 0.752; the 0.6B's 0.772 is
     outside 0.68 to 0.77); map-only finals are under-predicted on all four models by 4 to 8 %. Count of the
     night's frozen lines by the referee: 38 held, 22 failed (mine 11 to 2, the mathematicians' 27 to 20): container
     choices, orderings and wide bands around fitted constants hold; "a mechanism produces this number" fails.
     No saving either: the Pleias map took 2 h 43 on a busy CPU, the runs it predicts 29 min on the GPU.
     To withdraw or reword: "six laws", "assembly = 1.3 S" (1.25 to 1.50), "optimum at 2 bits" (plateau 1.5 to 2),
     "law 6 on a second container" without "final / Z0 only". Its strongest honest sentence: "Below one bit per
     weight, on five small models from four families, deleting whole MLP neurons and storing the rest at about 2
     bits costs less than low-rank products; on the one model where we trained both, it also beats keeping every
     neuron at 1 bit." Its three experiments: (1) Pleias with products everywhere, blind (already running:
     Z0GP_PLE_b1.0); (2) an unseen model chosen to be HARD by a frozen criterion (map prediction at least 25 % from
     the five-model mean 1.21 nat), refuted outside 5 % or if the mean is closer; (3) the L/N split on the 0.6B at
     0.5 b/w, where L is large.

137. SECOND CONTAINER, PRESENT ACCOUNTING, TWO MODELS (2026-12-26, 06:22; prediction frozen before the runs,
     crible/PREDICTION-second-container.md, sha256 e5819a83...). Products in every MLP and every attention, 1.0 b/w,
     48-bit word, zero gradient steps, then the 512-step global stage, validation, 20 windows, seed 0. Measured:
     Pleias-350m (unseen family) `Z0GP_PLE_b1.0`: ppl 81.996 -> 51.859 (FP 17.425246), Z0 = 1.5488, final 1.0906.
     Qwen3-0.6B `Z0GP_Q06_b1.0`: ppl 54.047 -> 36.086 (FP 11.817640), Z0 = 1.5203, final 1.1163.
     Line A (Z0 = 0.94 (S_prod - A0), band 0.91 to 1.09): REFUTED on both. Pleias 1.5488 for 1.842 (ratio 0.841);
     0.6B 1.5203 for 1.766 (ratio 0.861). The two ratios agree within 2.4 %, so by the clause written before the
     runs the constant is a property of the container: Z0 / (S - A0) = 0.790 and 0.809 on products, against 0.94 on
     neurons. That 0.80 is a fit on two points, not a line. The earlier accounting gave the same number on the 0.6B
     (54.136 against 54.047), so the accounting caveat of 131 and 136 is closed: the miss is the container.
     Line W (products lose to neurons by at least 0.03 nat after the global stage): HELD on both, by 0.254 nat on
     Pleias (1.0906 against 0.8365) and 0.263 on the 0.6B (1.1163 against 0.853).
     Line G (final = Z0 / (1.12 + 0.18 Z0), 6 %): HELD on both, -1.5 % and +2.3 %; final / Z0 = 0.704 and 0.734.
     Reading, measured only: the summed map ranks the two containers correctly on both models and the gap is ten
     seed gaps wide, but it overstates the products' damage (S ratio 1.57 on the 0.6B, Z0 ratio 1.38). The step from
     Z0 to the final is the part that carries across containers (four points, two containers, two families). The
     step from the map to Z0 needs one constant per container. Ranks the runs printed: Pleias MLP 336, attention
     q 264, k 168, v 168, o 264; 0.6B MLP 360, attention q 336, k 264, v 264, o 336. One seed each.

138. IS THE GLOBAL STAGE SELECTIVE WHERE THE FORGETTING IS LARGE? (2026-12-26, 07:05; frozen before the run,
     crible/PREDICTION-global-split-q06-b0.5.md, sha256 a321c4cf...). Qwen3-0.6B at 0.5 b/w, seed 0, block stage
     rerun and kept (`CRK_b0.5_s0`), model after the stage `CR_b0.5_s0_g512`; theory5/recon_q05.log, boot_q05.log.
     Gate: the rerun reads 94.307032 before the stage, the earlier run 94.307: PASSED.
     Measured (true KL, bootstrap se): before 2.147 = L 0.701 + N 1.446; after 1.481 = L 0.523 + N 0.958.
     Fall 0.665 (se 0.030) = L 0.178 (se 0.014) + N 0.487 (se 0.023). Relative falls: L 25.4 %, N 33.7 %.
     Line 1 (the relative fall of N is larger than that of L): HELD, by 8.3 points, about 3.2 standard
     errors (se of the difference 2.6 points, numerators only).
     Line 2 (refuted if L's relative fall exceeds 0.75 of N's): REFUTED by the letter, at the edge: the ratio is
     0.754. "N falls about twice as much as L in proportion" does not hold where L is large; here it is 1.33 times.
     With the two earlier readings (0.6B at 1.0 b/w: 13 % and 34 %; 1.7B: 14 % and 26 %) the ratio of the two relative
     falls goes 0.38, 0.54, 0.75 as the damage grows: the stage is less selective when the forgetting is larger.
     Wording to keep: "the global stage lowers both parts, the rest N somewhat more than the forgetting L, and the
     difference shrinks as the damage grows". Three readings, two models, one family, one seed each.

139. AN OUTSIDE IDEA JUDGED AGAINST THE LOGS (2026-12-26, 07:13; computed from logs on disk, no run, not frozen
     beforehand, so a reading and not a test). The idea, from another assistant the operator consulted: budget
     B = p q (p the share of values kept, q their precision), kept "information" E(p) = p^alpha, quantizer distortion
     delta(q); maximizing E(B/q)(1 - delta(q)) gives -q delta'(q) / (1 - delta(q)) = alpha, free of B, so the best
     precision would not depend on the budget. This is the fixed-rate form of reverse water-filling on a scale-free
     spectrum (classical), and its energy version is our predictor P0 of point 102, already refuted.
     What the logs say on the 0.6B (`CRK_b0.5_s0.log`, `CR_b0.75_s0.log`, `CR_b1.0_s0.log`, `CR_b1.5_s0.log`,
     `CR_b2.0_s0.log`, lines "N neurons kept, x of the output energy", width 3,072):
     (a) the power law itself is good: alpha = ln(energy kept) / ln(share kept) is nearly constant per block over
     0.5, 0.75 and 1.0 b/w (block 5: 0.500, 0.507, 0.505; block 0: 0.358, 0.370, 0.386; block 20: 0.191, 0.172,
     0.146), and bends as the share goes to 1.
     (b) alpha differs much between blocks: about 0.5 in blocks 5 to 8, 0.15 to 0.22 in blocks 16 to 23, 0.015 in
     block 27. With the Gaussian bound delta = 4^-q the condition gives q* from 0.9 to 4.3 bits (median 1.69).
     (c) against point 102's measured optimum, 1.5 to 2 bits on blocks 3, 9, 20, 26, 27: the energy condition
     gives 1.27, 1.24, 2.24, 1.92, 4.32. The measured optimum is flat where the energy exponent moves by a factor
     25; block 27 is wrong by two bits, as P0 was. So the output energy is not the quantity that sets the optimum.
     What is left to test, and was never measured: whether the best precision is the same at other budgets than
     1.0 b/w, and whether the KL damage of deletion (not the energy) is scale-free in the share kept.

140. THE TOY MODEL (theory8toy/NOTES.md; agent's figures, read by me in its report and its frozen file, not rerun;
     2026-12-26, returned 08:05 after a network stop at 07:35 and a resume). Proved in an exact toy (normalised state,
     random Gaussian readout, groups acting as random rotations): for independent errors, on average,
     1 - Z/J = prod_i (1 - s_i/J), J the KL between two unrelated contexts of the original model; the additive unit is
     -ln(1 - KL/J), not KL, not Bhattacharyya, not the angle; many small groups give kappa = (J/S)(1 - exp(-S/J));
     the forgetting is lambda = Z/J exactly, even in the error, L quadratic in the damage (why a single forgets
     almost nothing and the assembly much); random signs remove all first-order coherence; with equal singles the
     joint ranges from 0 to J(1 - cos Gt), set by coherence alone (non-identifiability in the toy).
     Computed on a trained 6-block transformer, 12 groups, two seeds: true joint / S from 0.91 to 2.67 with block 0
     left out, the same rows with random signs 0.98 (sd 0.07, 16 rows); random signs with all groups and S above
     1 nat 0.85 for 0.84 by the law. Bhattacharyya shows the same excess as KL within 11 %: the unit was not the
     problem. Reading: kappa = saturation (a few %) x coherence (above 1) x what the closed-form repair takes back
     (below 1); with J about 11 saturation alone gives 0.95 and 0.92, so 0.94 against 0.80 is NOT saturation.
     Failed, by its own table: the container order (the toy puts low rank above deletion, the reverse of real
     models); moved errors never compound in the toy (0.86 to 1.01) where real models read 1.84 to 2.50; the sign
     law within 8 % on 9 rows of 16 only; its per-position version, a participation idea and a refit explanation.
     Not derived: 0.94, 0.80. A fit on journal numbers: KL / lambda = 3.7 on 12 compressed states, 11 within 15 %.
     Ten lines for real models frozen at 08:02 (PREDICT-real.md, sha256 bde00f7e...), to score on theory7a's
     sign-randomised assemblies: line 3 (decisive) the two containers differ by less than 0.10 in sat / S_even;
     line 2 that ratio is in 0.80 to 1.15; line 7 Bhattacharyya does not restore additivity; line 9 the sum of the
     singles' log-probability shifts beats S and does not reach the joint within 10 %.
141. PLEIAS AT 0.75 b/w (2026-12-26, 08:06; numbers frozen from the map before the run,
     crible/PREDICTION-fourth-family-numbers-b0.75.md; budgets file sha256 fe6095f5...). Map: S = 1.5158, A0 = 0.0006,
     largest group 0.184. Measured `Z0G_Pleias-350m-Preview_b0.75`: ppl 83.918 -> 52.251 (FP 17.425246), Z0 = 1.5719,
     final 1.0981. Line 1 (Z0 = 0.94 (S - A0) = 1.4242, band 1.2961 to 1.5524): REFUTED, +10.4 %, just above the band;
     Z0 / (S - A0) = 1.037 here against 1.005 at 1.0 b/w on the same model. Line 2 (final = Z0 / (1.12 + 0.18 Z0),
     6 %): HELD, -2.0 %; the rival 0.72 Z0 also inside its band (ratio 0.699). Line 3 (final from the map, 1.0348,
     band 0.9106 to 1.1590): HELD, +6.1 %. The referee's rival for Z0 (the model's own 1.0 b/w point rescaled, 1.47)
     misses by -6.5 %, less than the rule's -9.4 %. On this model the level constant RISES with the damage (1.005
     then 1.037), the opposite of a saturation, and in line with the toy's reading that coherence above 1 is in it.

142. PLEIAS AT 1.5 b/w (2026-12-26, 08:53; numbers frozen from the map before the run,
     crible/PREDICTION-fourth-family-numbers-b1.5.md). Map: S = 0.6992, A0 = 0.0003, largest group 0.050. Measured
     `Z0G_Pleias-350m-Preview_b1.5`: ppl 34.069 -> 29.117 (FP 17.425246), Z0 = 0.6705, final 0.5134.
     Line 1 (Z0 = 0.94 (S - A0) = 0.6570, band 0.5978 to 0.7161): HELD, +2.1 %. Line 2 (final = Z0 / (1.12 + 0.18 Z0),
     6 %): HELD at the edge, -5.0 %; the rival 0.72 Z0, which I expected to fail here, is inside its band too
     (ratio 0.766 for 0.68 to 0.77). Line 3 (final from the map 0.5306, band 0.4669 to 0.5942): HELD, -3.2 %.
     The referee's rival for Z0 (this model's 1.0 b/w point rescaled, 0.68) is as close as the rule (+1.4 % against
     -2.0 %). Three budgets on this unseen family, level rule: +2.1 % (1.5), +6.9 % (1.0), +10.4 % (0.75, outside
     the band). Z0 / (S - A0) = 0.959, 1.005, 1.037: it rises with the damage on this model. Final from the measured
     Z0: -5.0 %, -3.4 %, -2.0 %. One seed each.

143. THE IMPOSSIBILITY MATHEMATICIAN (theory7b/NOTES.md, verdict.md; agent's figures, read in its report, not rerun;
     2026-12-26, returned about 08:56). Verdict: no function of the single-group map gives the level of the assembled
     model. Proved (its section 1): T1 at second order, a nonzero cross term gives two error families with the same
     singles and different joints; T2 at any damage, worst case, the same map allows joints a factor G apart (affine
     readout, one common direction); T3 the sharp quadratic range [max(0, 2 max sqrt s - sum sqrt s)^2,
     (sum sqrt s)^2]; T4 random signs give back S at second order; T5 the floor: a map allowing joints in ratio r
     forces a miss of (r-1)/(r+1) on one of them; T6 even the full outputs of every single-group model do not fix
     the joint; T7 at second order the only single measurement that gives the joint is the assembly itself.
     Witness on Qwen3-0.6B, 1.0 b/w, RAW splices (no repair), 8 windows of 1,024 tokens, one coder seed, singles
     matched within 0.1 % (signed arms) or 1 % (natural arms): joint KL 1.79 for the true compression errors; 2.42 to
     5.57 (mean 3.39) over 12 random sign draws of the OUTPUT error; 6.28 all signs reversed; 4.63 when the groups do
     not respond to the inherited error; 1.78 for another calibration draw of the same container (0.7 %); 1.91 with
     products in the MLP (+7 %, +15 % on the matching windows); 2.47 for random deletion of half the neurons; 2.61
     for Gaussian weight noise. So: typical spread inside a container 0.7 %, between containers 7 to 15 %, between
     kinds of error up to 50 %. A constant per container can work; it cannot be read from the map nor carried to
     another container. Underneath: errors only carried give 3.3 S, with the compressed groups' response 1.24 S; two
     large factors cancel and the map sees neither. After a closed-form repair without the coder three arms with one
     map still span 1.43, a floor of 18 % for a map-only rule on the repaired level.
     Second formula: not identified. Eight two-parameter forms fit 24 pairs with 2.2 to 3.0 % residual; replicates
     with the same Z0 differ by 3.2 % (sd); not a function of Z0 alone (Llama starts at 1.391 and 1.584, ends at
     1.060 and 1.057). What survives: the share left falls as the damage grows, final = 0.754 Z0^0.88. Its line P1,
     final = Z0 (0.755 - 0.094 ln Z0), frozen at 06:50, held on Pleias at 0.75 and 1.5 b/w (-1.9 %, -3.4 %); the six
     forms differ by at most 2.6 % there, so those runs cannot choose. Its split on the 0.6B at 0.5 b/w agrees with
     point 138 (L falls 24 %, N 34 %).
     Its frozen lines: held P1 to P4, M, M2, W3, W6, W7, W10, F1, F3; refuted W1, W2 (scatter and mean of random
     signs far above its bands), W4, W5 (raw products cost MORE than neurons at equal map), W8 (noise costs more);
     missed not refuted P5, W9. Deviation written before reading: the weight-space sign flip of my brief destroys
     the model in our files (v and o stored in another basis), so it flipped the output error.
     Leads: (1) predict the RESPONSE, how much a compressed group damps an inherited error, group by group; (2)
     choose containers on damping as well as on their own damage (noise and coded neurons of equal single damage
     end 46 % apart); (3) products cost more raw and have the smaller constant after the recipe, so the closed
     forms must repair them better (inferred, one bench run would settle it).

144. WHAT IS UNDER THE LEVEL CONSTANT (theory7a/NOTES.md; agent's figures, read in its report and its sections 2 and
     6, not rerun; 2026-12-26, returned 09:14). Raw assemblies (map splices, no refit on the compressed stream),
     block 0's attention original, output-frame sign flips (a weight-space flip is meaningless in our files, its
     DEVIATION-1), 8 windows of 1,024 tokens, one coder seed, 1.0 b/w. KL in nats:
       Qwen3-0.6B neurons: singles (+, -) 1.075, 0.943; true joint 1.185; mirror joint (every error reversed) 3.815;
         32 random sign draws mean 1.812 (min 1.304, max 2.867).
       Qwen3-0.6B products: singles 1.677, 1.404; true 1.930; mirror 5.450; 24 draws mean 4.016 (2.690 to 8.093).
       Pleias neurons (blind): singles 1.175, 1.017; true 1.643; mirror 10.69; 24 draws mean 2.509 (1.753 to 3.660).
       Pleias products (blind): singles 1.879, 1.433; true 2.438; mirror 11.23; 24 draws mean 5.130 (3.482 to 10.45).
     (i) The true assembly lies below every one of the 104 random-sign draws. A single group barely tells +e from
     -e (12 to 24 %); the assembly does by a factor 2.8 to 6.5. The protection is a joint effect, odd in the error.
     (ii) Random-sign errors are super-additive (1.8 to 3.1 times the mean single sum): the saturation reading of
     my brief is wrong as posed. Near additivity of the true joint (kappa raw 1.10, 1.15, 1.40, 1.30) is a
     cancellation of terms each as large as the sum.
     (iii) The same errors carried through the ORIGINAL network cost 3.1 to 3.6 times the true joint (5.80 and 8.68
     on Pleias): the compressed network has a lower gain on its own errors (factor b: 0.74, 0.75, 0.51, 0.45). Held
     blind on Pleias.
     (iv) The container constant of the recipe is made by the closed-form refit of `down`, not by the assembly:
     the refit takes back 3 % (neurons) and 18 % (products) on the 0.6B, 11 % and 24 % on Pleias; it lowers L and
     raises N in all four cases; the number of free `down` columns explains 61 % and 96 % (blind) of the container
     gap in the forgetting kept. Block 0's attention drops out because of the refit (0.4 nat before, 0.03 after).
     (v) The error dial on the 0.6B (every output error scaled by t): kappa = 1.36, 1.28, 1.21, 1.09, 1.03
     (neurons) and 1.50, 1.45, 1.29, 1.12, 1.08 (products) at t = 1/8, 1/4, 1/2, 3/4, 1. The containers differ by
     10 % at the perturbative end and converge; they do not collapse onto one curve of S (7 to 11 % apart at equal
     S). S(t) is quadratic within 4 % up to t = 1/2. The constants of the journal are values at one damage size.
     (vi) No distance adds: with random signs the mean -ln BC is 2.11 and 3.06 times the sum (my frozen line
     REFUTED); for the true joint it came within 5 % on the 0.6B and failed blind on Pleias (1.29, 1.12).
     Failed, its own table: "the refit removes coherence only"; a scalar shrink as the protection (e = -alpha g + r:
     alpha alone costs 0.13, r alone 0.92, r mirrored 5.59; neurons on the 0.6B only); "random errors in the
     compressed network add exactly" (0.955, 0.994 on the 0.6B, then 0.897, 0.810 blind on Pleias); two scalings of
     L. Score: 18 held, 15 refuted, 1 undecided. Cheapest reading found: one raw forward pass plus one closed-form
     refit, about 4 minutes a model, within 5 % of Z0 on the 0.6B and 15 to 18 % too high on Pleias, unexplained.
     The toy's frozen lines (point 140) scored on these numbers: line 2 (sign mean / mean single in 0.80 to 1.15)
     REFUTED on four of four (1.80, 2.61, 2.29, 3.10): the toy's product law does not hold on real models, as it
     warned; line 3 (containers within 0.10) REFUTED; line 4 (coherence positive) REFUTED, it is strongly negative;
     line 10 (KL / lambda = 3.7 within 20 %) held on three of four Pleias states (3.4, 4.1, 3.9, 4.5).
     My reading, a HYPOTHESIS not tested: a compressed group whose error is orthogonal to its own output (least
     squares refit, centroid coding, a projection in function space) is a contraction, and its mirror 2 f - f_hat
     is an expansion on exactly the deleted directions; contractions would self-limit through depth and expansions
     compound. It orders mirror above noise above coded neurons as measured; it does not yet explain random
     deletion at 2.47 (point 143).

145. MY CONTRACTION HYPOTHESIS: REFUTED AS STATED (2026-12-26, 10:08; theory7b/resp/NOTES.md section 2, agent's
     interim message, its figures, not rerun; lines frozen in resp/PREDICT-R1.md before the measurement).
     Hypothesis (point 144, mine): a kind of error that contracts composes well, one that adds composes badly.
     Statistics per MLP, weighted by single damage: c1 = <e, f_hat> / (|e| |f_hat|), the energy ratio
     |f_hat|^2 / |f|^2, the Jacobian gain on an inherited error. Spearman with joint / S' over seven kinds of error:
     0.39, 0.39, 0.57 on the 0.6B (line asked 0.85, refuted under 0.70); 0.25, 0.36, 0.54 on Pleias.
     Measured joint / S' on the 0.6B, best to worst: coded neurons 1.10, products 1.15, noise with refit 1.22,
     random deletion with refit 1.35, raw random deletion 1.49, raw noise 1.73, mirror 2.93. Order by contraction:
     raw deletion, deletion with refit, products, neurons, noise with refit, raw noise, mirror. The expanding end
     is right (mirror and raw noise are the two worst), the contracting end is wrong.
     Why: raw random deletion had no refit; it contracts the most (energy 0.56) and damps inherited error the most
     (K1/K0 = 0.20), but its errors all remove signal and add coherently: carried by the original network they cost
     7.3 S' against 3.1 to 4.2 for the other non-mirror kinds. So two things act, damping and coherence, and
     contraction buys the first while paying the second.
     What survives: closeness to a projection, |c1| near 0 (error orthogonal to the compressed output): Spearman
     0.82 on the 0.6B (seen after the fact), 0.75 on Pleias (frozen, held at the edge of its band).
     The agent's own probe: Jacobian line refuted; the two-factor formula (transport x response) refuted on
     Pleias, order wrong and two of four blind arms outside 10 %; mean error 16.5 % against 16.9 % for the rival
     "same ratio per kind as on the 0.6B", a tie. Only the deletion and noise arms count as blind there, since my
     09:18 message gave it the Pleias joints of neurons and products.
     Seen after the fact, frozen now for a third model (SmolLM2-360M, running): the response factor K1/K0 is tied to
     the kind of error and hardly to the model (deletion 0.204 / 0.195, noise 0.559 / 0.559, deletion with refit
     0.326 / 0.303, noise with refit 0.317 / 0.314 on the 0.6B / Pleias). It is not a cheap probe: it needs every
     splice, after which the assembly is one pass.

146. THE RESPONSE PROBE: NO CHEAP READING (2026-12-26, 10:15; theory7b/resp/NOTES.md, agent's figures, not rerun; its
     hashes verify by its report). Exact identity: joint = S' x (K0 / S') x (joint / K0), S' the singles' sum without
     block 0's attention, K0 the KL when the map's own errors are carried by the ORIGINAL network (transport, reads
     the coherence of the errors), joint / K0 the response of the compressed groups to inherited error. It explains
     the joints and does not predict them: a group-by-group reading drops the cross terms between carried and fresh
     error, the direction dependence of the damping, and curvature.
     Joint / S' for seven kinds of MLP error matched on every single KL (products excepted), 1.0 b/w, 8 windows:
       coded neurons 1.10 / 1.40 / 1.10 (0.6B / Pleias / SmolLM2-360M); products 1.15 / 1.30 / not on disk;
       noise with refit 1.22 / 1.45 / 1.35; deletion with refit 1.35 / 1.63 / 1.41; raw deletion 1.49 / 2.04 / 2.04;
       raw noise 1.73 / 1.87 / 2.35; mirror 2.93 / 4.14 / 2.74.
     Frozen lines: the probe on Pleias, four blind arms: REFUTED (order wrong, two of four outside 10 %; mean error
     16.5 % against 16.9 % for the rival "ratio of the 0.6B per kind"). "The response factor is a constant per kind
     of error", frozen after Pleias and tested on SmolLM2: REFUTED (order wrong, four of four outside 10 %, mean
     error 23.5 %; the plain rival, the average joint / S' per kind, 11.2 % with the right order and two of four
     outside 10 %). The agreement between the 0.6B and Pleias reported in point 145 was luck.
     What holds on three models: at equal single-group damage a least-squares refit lowers the assembled damage,
     noise by 30, 22 and 43 %, deletion by 9, 20 and 31 % (its frozen 0.6B line asked 10 % for both: deletion
     missed it by a hair). And the ends of the order are the same on three models: coded neurons lowest, mirror
     highest, raw kinds above their refitted versions.
     Cost: the probe needs every splice, after which the assembly is one pass: it saves nothing.
     The agent's answer to the central question: rank containers by single damage, make each group's error a
     least-squares residual, assemble once and read. No shortcut past the last step was found.
     Limits: one seed per kind, one rate, the same attention errors in every arm, matching rescales the errors.

147. THE TOY WITH INGREDIENTS (2026-12-26, 10:16; theory8toy/amp/NOTES.md, agent's figures, not rerun). Correction to
     point 140: the toy does NOT order the containers backwards once its low-rank singles get the closed-form refit
     the real map gives to both, and once moved errors follow theory6's protocol.
     Read from theory6's saved files, no model run: on the three real models moved errors ADD in final-state error
     energy (joint / sum 0.99, 1.29, 0.98); what doubles is the KL per unit of energy (1.86, 1.94, 1.91). There is
     no per-block gain. Two causes multiply: the softmax excess (1.44 to 1.65) and the forgetting, every group
     pushing toward the unigram so that the pushes add before being squared (1.21 to 1.52).
     A law with nothing fitted, FOUND AFTER THE FACT: Z = exp(Q) - 1, Q rebuilt from the singles alone; within 15 %
     on 9 of 9 real readings from 0.19 to 1.98 nat, where the plain sum misses by 15 to 60 %. It covers MOVED errors
     only; for errors that keep their place it is 17 to 87 % too high once Q exceeds 0.7.
     Proved: under isotropic noise a soft prediction cannot compound (factor at most 1 / mean impurity); a confident
     one has a cost growing exponentially with the noise. Q in the exponent for a whole text is not derived.
     Ingredients over 20 small nets: pre-norm switches on the real container order (low rank below deletion after
     repair in 14 of 15 pre-norm nets, 0 of 4 without); confident positions with depth 12 switch on compounding,
     weakly (1.31 to 1.34 against 1.84 to 2.50 real); depth alone, copying alone, tied embedding, superposition do
     not. Smallest toy with both facts: 12 blocks, width 64, 256 words, 4 minutes of training.
     Frozen for real models (amp/PREDICT-real.md, sha256 6f16320f...): on a model not used, Z = exp(Q) - 1 within
     15 % for all groups, MLP alone, attention alone, Q under 1.2, refuted if two of three miss; a random half of
     the groups on the 0.6B gives a factor 1.27 +- 0.12; the excess sits on confident positions, at least 1.5 times.

148. IS THE BEST PRECISION FREE OF THE BUDGET? NO (2026-12-26, 10:29; qstar/NOTES.md, table.md, grid/map.csv; agent's
     figures, not rerun; lines frozen 09:19 in qstar/PREDICT.md, sha256 1fc2a331...). Single-block MLP splices of
     the Qwen3-0.6B without training, blocks 3, 9, 20, 26, 27, budgets 0.5, 1.0, 1.5 b/w, KL on 16 validation
     windows, one seed. Gate at 1.0 b/w against point 102: 35 arms within -1.19 % and +1.61 %, PASSED. Two
     corrections to the journal: point 102 read its KL on 16 TRAIN windows, not on validation; blocks 9 and 20 at
     0.5 and 1.5 b/w were already on disk (`ideas2/floor/b0.5.log`, `b1.5.log`), so they are a retrodiction.
     Best arm per block: at 0.5 b/w the 1.46-bit lattice on five blocks of five; at 1.0 and 1.5 b/w Tetra 2 bits on
     five of five. Line 1 (invariance): REFUTED on blocks 20, 27, 26 at 0.5 b/w, where the best precision of
     1.0 b/w loses to 1.46 bits by 8.0 %, 4.4 %, 3.8 % (3.8, 4.1, 2.3 standard errors); blocks 3 and 9 hold; nothing
     fails at 1.5. Line 2 (direction, the agent's: fewer bits when the budget shrinks): HELD. Line 3 (shape):
     REFUTED on block 20 (the cost of 1 bit against 2 goes from 1.90 to 1.15, a factor 1.66 for 1.5 allowed).
     Across blocks the extra cost of 1 bit falls from 25 to 90 % at 1.0 b/w to 8 to 18 % at 0.5; 3 bits costs 8 to
     18 % more at 0.5, 15 to 22 % at 1.0. So the outside idea of point 139 fails in its strict form too: the
     optimum drifts with the budget, by about half a bit over a factor 3 of budget. What stays true on these five
     blocks: at every budget the best precision lies between 1.46 and 2 bits; 1 bit and 3 bits never win.
     Limits: one seed; block 26's failure is at 3.1 % once corrected to equal bits; at 1.5 b/w the low precisions
     cannot spend the budget; 2.67 and 4 bits dropped at 0.5 and 1.5.

149. ORTHOGONALITY (c1 = 0) IS A CORRELATE, NOT A CAUSE (2026-12-26, 11:55; theory7b/ortho/NOTES.md, agent's figures,
     not rerun; lines frozen before each run, hashes verified by its report). Qwen3-0.6B, 1.0 b/w, joint / S' (c1):
       refit dose 0, 0.25, 0.5, 0.75, 1, 1.5 on random deletion: 1.49 (-.37), 1.38 (-.37), 1.34 (-.32), 1.33 (-.21),
       1.36 (-.03), 1.49 (+.30); on noise: 1.79 (+.43), 1.71 (+.39), 1.58 (+.33), 1.36 (+.21), 1.22 (+.08), 1.42 (+.17).
     Dose line (monotone, following |c1| at rank correlation 0.9): REFUTED (0.83; a quarter dose takes 80 % of the
     deletion gain while c1 has not moved; deletion bottoms out at doses 0.5 to 0.75). Overdose line: held on the
     0.6B (+10 %, +16 %), FAILED blind for deletion on Pleias (-3.5 %) and SmolLM2 (-0.2 %) with c1 at +.34, +.39.
     Scale only, no refit: one scale per group gets 19 % (deletion) and 16 % (noise) of the refit's gain, one per
     row 41 % and 23 %; c1 set exactly to 0 leaves deletion at 1.45 (refit 1.36) and noise at 1.86, worse than raw.
     Decisive: coded neurons with their output multiplied by 1.2 have c1 = +.47, above raw noise, and cost 1.09
     against 1.79 for noise: the line "a minimum near c1 = 0" is REFUTED.
     Our containers as shipped: c1 = +.07 (neurons), +.03 (products); the orthogonalising scale moves the raw joint
     by under 1 % and RAISES the excess loss after the closed forms by 3 to 9 % (0.6B) and 1 to 3 % (Pleias). No
     free gain there. Growing the MLP outputs by 1.05 to 1.10 lowers the excess loss by 1 to 3 % on the four pairs,
     before the global stage (which trains the scales), best factor read on the windows it is quoted on.
     Blind replication: 13 of 20 lines in band (5 of 10 Pleias, 8 of 10 SmolLM2), asked 16, refuted under 13.
     Containers before and after either refit, from theory7a's per-block numbers: neurons beat products on 28 MLP
     of 28, no winner changes.
     Correction to point 145: raw deletion "contracts the most" was partly made by the bench (matching single
     damage rescaled its output from c1 = -.09 to -.37); its ranking stands, the explanation through c1 does not.
     Still standing on three models: the least-squares refit itself lowers the joint at equal single damage.

150. THE TOY'S LAW ON UNSEEN REAL MODELS, AND THE READOUT (2026-12-26, 12:17; theory8toy/real/NOTES.md, DISCLOSURE.md;
     agent's figures, not rerun; its frozen file of point 147 unchanged). Pleias-350m (neurons, then products, with
     theory7a's splices) and Llama-3.2-1B (neurons, splices built with theory7a's builder), 1.0 b/w, raw assemblies,
     1,024 positions, one coder seed.
     Line 1 (moved errors, Z = exp(Q) - 1 within 15 %, nothing fitted), predicted / measured for all groups, MLP,
     attention: Pleias 1.07, 1.07, 0.94; Llama 0.71, 0.87, 0.98. Held by its own clause (two of three), with a real
     miss on Llama's main row; outside its domain (Pleias products) 32 to 64 % too high. The plain sum misses by 53
     to 63 %. Line 2 (final-state energies add): held 8 of 8 (0.96 to 1.24). Line 3: forgetting coefficients add,
     held; the rest adds, REFUTED (1.14 Llama; 0.82, 0.83 Pleias products). Line 4: factor in 1.5 to 2.6 REFUTED
     on Llama (2.73); a random half gives 1.37 over 8 draws for 1.27 +- 0.12, held. Line 5: the excess sits on
     confident positions, 5.78 against 1.35, held. Line 6: raw container gap on Pleias under 10 %, held.
     The readout: KL = L(lambda) + h(Q), L the forgetting cost and Q the remaining Fisher cost, h fitted on nine
     moved-error rows of the three older models, frozen, then tested on the TRUE assembly: Pleias neurons 1.02,
     1.02, 1.11; Pleias products 0.97, 0.90, 1.11; Llama 0.97, 1.01, 0.98 (all, MLP, attention). Nine rows within
     12 %, mean error 5.0 %: HELD. Its tighter bands failed for sign-flipped and moved errors (6 of 9 each). Raw
     final-state energy fails on Pleias (0.72, 0.76). A single constant, KL = 1.46 Q, already gives 11 %: the law is
     twice as good, not more. Its two inputs are read on the ASSEMBLED model, so it does not predict a quantization.
     Composition, measured and not explained: the sum of the singles' error VECTORS costs 4.5 to 6.8 times the true
     Fisher cost; the plain sum of Fisher costs is close for all groups (0.81 to 0.99 on six pairs), and that is a
     cancellation that repeats on six pairs of six: MLP errors combine to 0.76 to 0.84 of their sum, attention
     errors to 1.39 to 1.67. A singles-only rule frozen for the true assembly: REFUTED (13 % low on Llama, 17 %
     high on Pleias products); the plain sum with one constant (raw KL = 1.27 S) does better, within 6 % on both.

151. WHAT THE REFIT IMPOSES: NOT THE ORTHOGONALITY CONDITIONS AS STATED (2026-12-26, 12:50; theory7b/cond/NOTES.md,
     agent's figures, not rerun; lines frozen before the runs; the run cut by the session's interruption had
     produced nothing and was relaunched under the same frozen file). Qwen3-0.6B, 1.0 b/w, joint / S'.
     Refit against a subset of the kept activations, share of the full refit's gain at 1/4, 1/2, 3/4: deletion
     -0.08, 0.44, 0.77; noise 0.33, 0.61, 0.92 ("saturates early" REFUTED; noise nearly linear in the share,
     deletion gains nothing at a quarter). Gain follows the L2 error returned: REFUTED across the eight arms (rank
     correlation 0.62), perfect within a kind. Refit against shuffled activations: "no gain" REFUTED, and the
     control was flawed (shuffling keeps the means): deletion worsens from 1.49 to 1.85, noise gains 21 %. The same
     correction with its columns permuted: no gain, held (size and spectrum alone do nothing). Refit on the
     compressed stream against the original stream: -3.9 % deletion, +1.9 % noise ("at least 5 % lower" REFUTED).
     For orthogonality: unrelated corrections fail and within a kind the gain grows with the share of conditions.
     Against: a quarter DOSE on all activations gave 80 % of the deletion gain where a full fit on a quarter of
     them gave none, and half dose beats full.
     The recipe's dose: chosen block by block on the compressed blocks so far followed by the original tail (neither
     single groups nor the assembled model); on the 0.6B it took 1 on 13 blocks, 0.5 on 11, 0 on 4.
     Dose on OUR coded neurons, excess loss after the closed form, against a UNIFORM full dose: 0.6B 1.106 full,
     1.075 at 0.75, 1.069 at 0.5 (-3.3 %; "no gain over 1 %" REFUTED in our favour); Pleias blind 1.257 full, 1.194
     at 0.5 (-5.1 %, sign held, size just above its band). The gain over the recipe's own mixed choice is unknown
     and may be zero; `down` not recoded, no global stage, one seed.
