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
