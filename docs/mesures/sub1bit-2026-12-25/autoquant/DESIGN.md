# DESIGN: Tetra AutoQuant, version 0

Draft of 2026-12-30, amended by `DESIGN-AMENDMENT-1.md` and `LINES.md`, which win on lots, budgets, ambiguity and tests. Nothing here has been run. Path short names are those of `INVENTORY.md`.

## 1. The problem

Matrices m = 1..M. Options o = 1..O. One option per matrix.

    minimise  D(x) = KL(original || coded model), mean over a selection lot
    subject to  fixed + sum_m bytes(m, x_m) <= B

This is a multiple-choice knapsack when D is replaced by a sum of prices v(m, o).
- M = 196 on the 0.6B, 196 on the 1.7B, 252 on the 4B.
- `bytes(m, o)` is served bytes, tails, row scales and centroids included. `fixed` holds the embedding and the norms.
- The solver is an exact dynamic program over bytes in units of 1 KB. It takes seconds. With two options it differs from the greedy rule by at most one matrix.
- B is met from below, and two arms are compared only when their bytes agree within .1 %. Journal 322 shows what counting groups instead of bytes does to a verdict.

**Menu of version 0**: Tetra and int4 g128, the two servable formats. The int4 WRITER is a separate switch (plain rounding or GPTQ), since it changes the value and not the bytes. f16 and 3 bits enter only in a "what would a third format be worth" run, never in a headline.

**Budgets.** Three fractions of the range from all Tetra to all int4. Two are fixed here, 10 % and 50 %: 218.4 and 264.3 MB (*computed*). The third is the byte count of a reference file, given by the operator's harness as a plain number (230.9 MB, 21 % of the range).

**Two worlds.**
- INDEPENDENT: every matrix is coded once per option with the original stream's Hessians. Any allocation is then assembled for free, so M x O encodings serve every arm. All choices are made here.
- SEQUENTIAL: the product's way. Each block is coded against the already coded prefix. An allocation costs one full encoding. Only finalists go here.
The design rests on the ranking surviving the change of world. Line A6 of `LINES-DRAFT.md` tests it.

## 2. The arms

W = windows of the selection lot. f = mean share of the network after the changed matrix, about one half. One "pass" = one full forward over one window.
"Anchor" = the model with every matrix in Tetra.

| arm | input | passes | cannot see |
|---|---|---|---|
| **S0** uniform | sizes only: spends the budget by a seeded random order; 8 draws | 0 | everything; it is the floor |
| **S1** isolated sensitivities | KL of the original with one matrix in option o | M x O x W x f | how damages combine; the state of the coded model |
| **S1a** same, at the anchor | KL gain of moving one matrix from Tetra to o in the coded model | M x (O-1) x W x f, + W | overlaps between gains; needs all matrices encoded |
| **S2** gradient at the anchor | inner product of the gradient with (W_o - W_Tetra) | about 3 W for all M and O at once | curvature: right for few moves, wrong for many |
| **S2f** Fisher at the original | squared perturbation through sampled gradients | about 3 W a sampled target | cross terms; saturation |
| **S3** clean map | each option's output error on the clean stream, carried by a linear map fitted on one calibration pass | one fit (W_fit) + M x O group forwards x W | nonlinearity of the coded state |
| **S4** pairs | S1 prices plus a pairwise Gram of the logit perturbations | S1 + one stored sketch each; no extra pass if kept during S1 | third order; read at the original its sign is wrong at a damaged anchor (journal 324) |
| **S5** hybrid | cheap ranking, then the law on the ambiguous matrices only | S3 (or S1 on 8 windows) + A x W propagations | anything outside the ambiguous set |
| **S5m** hybrid, measured | same first stage, the ambiguous exchanges are measured by assembling the model | same + A x W assembled passes | same |

S5m is the mandatory rival of S5. A propagation costs .20 s a window and an assembled measure .18 s (*measured*, journal 324). If S5 does not beat S5m, the law has no role in this step.

**The rule that defines "ambiguous".**
1. Solve the knapsack with the cheap prices. It yields a multiplier lambda, in nat per byte.
2. For each matrix, take the gap g = |[v(o1) + lambda bytes(o1)] - [v(o2) + lambda bytes(o2)]| between its two best options.
3. Take se(g) by a bootstrap over the windows, lambda held.
4. The matrix is ambiguous if g < 2 se(g). Keep at most M/4, smallest g/se first.
5. Candidates are byte-balanced exchanges between ambiguous matrices. Accept the best while its predicted gain exceeds 2 se.
The constants 2 and 1/4 are sealed before the run. The number of ambiguous matrices is itself a result.

## 3. Levers, each a switch

| switch | values | separate measurement |
|---|---|---|
| `alloc` | S0 to S5m, or a list from a file | yes |
| `keep` | sensitive matrices preserved | the same knapsack with a floor option; not a separate mechanism |
| `writer4` | `round`, `round+mean`, `gptq` | yes, bytes equal for `round` and `gptq` |
| `inherit` | `C0` to `C4`, section 4 | yes |
| `scales` | `encoder`, `closed` | yes |
| `depth` | bits a block as a result of `alloc` | reported, never imposed |

**Closed-form scales.** For row i, a_i = (w_i H q_i') / (q_i H q_i'), with q_i the coded row and H the Hessian. No gradient, no added byte.
It should bring little on GPTQ-like coders, which already fit the Hessian. An earlier analytic scale map gained perplexity and lost 3.06 MMLU points at 4B. So it is off by default, and is reported with a task reading.

**Training of the scales** is a different category. It is never mixed into a "no training" number.

## 4. Inherited error, defined

A matrix W receives x in the original model and x' = x + d in the coded one.

| code | target of the encoder | who does it |
|---|---|---|
| C0 | min over Q of E\|(Q - W) x\|^2 | independent encoding |
| C1 | min E\|(Q - W) x'\|^2 | **the product's loop today**; across blocks by default, inside a block with `LLVQ_SEQ_BLOCK=1` |
| C2 | min E\|Q x' - W x\|^2 | local correction (GPTAQ, QEP) |
| C3 | output of `o` and `down` moved so that the residual STREAM returns to the original's | stream target (LoaQ) |
| C4 | C3 with a dose per group predicted by the law | the law's only addition |

The key point: C1 reweights the error by the damaged inputs, but its target is still the original W. It never tries to cancel d. C2 and C3 do, by encoding W* = W - H^-1 b in place of W. That needs one more matrix per layer, b, read in the same capture passes, and the clean stream kept beside the coded one.
The encoder is not modified: Tetra is given another target. Tetra's nearest-point search is Euclidean in its rotated basis, so the shift is not exactly optimal for it. Both mathematicians' computations put 92 to 95 % of the value through (*computed*, `L/encoder-law/NOTE.md`).

What the law adds. It predicts, before any assembled pass, the share of the inherited error a group can remove (median gap .005 to .007 on GPTQ and rounding, *measured*, journal 231). No winner was found between doses. So C4 is run last, and only if C3 at full dose hurts some group.

Sizes already seen, 0.6B-Base, 3 bits, one calibration draw (*measured*, journal 230): KL with no, local and stream correction is 1.67, .70, .48 on rounding; .70, not run, .31 on independent GPTQ; .45, .29, .27 on true sequential GPTQ. **Tetra has never been tried.**

## 5. The blindness rule

1. The optimizer is one module. Its input is a table: opaque id, bytes per option, and arrays of measured numbers. It receives no projection name, no block index, no shape, no model name.
2. Ids are drawn from a seeded shuffle by the harness. The map from id to name stays in the harness.
3. The harness knows the graph order, since encoding and propagation need it. It takes no decision.
4. No numeric constant in the optimizer comes from a historical recipe. Every constant is listed in the sealed lines with its reason.
5. The optimizer writes and hashes its allocation before the comparison script opens `HISTORICAL.md`.

How a reviewer checks:
- a text scan of the module for `proj`, `attn`, `mlp`, `q_`, `down`, `layer`, `block`, and for the paths of the sealed files, must return nothing;
- a test reshuffles the ids and requires the same allocation, matrix by matrix;
- a test runs it in a directory with no other file and with file access refused;
- a mutant that adds a bonus to one projection type must fail the shuffle test or the scan.

**What the rule cannot remove.** The menu itself, Tetra and int4 g128, is a product of the lab's history. So are the encoder's settings and the calibration size. The people and agents writing the code know the recipes. The claim allowed is "no recipe in the optimizer", not "discovered from nothing".

## 6. What our own results predict

**The law should change few decisions here, and I expect no resolved KL gain from it over S1.** The reasons, all *measured* on the lab's benches:

- Interactions are about ten times smaller than individual effects. They reversed no choice in 32 panels on the .5 b/w container (journal 324).
- On the 4B, choosing int4 matrices, the law's pick beat the plain sum's by 1.8 % of KL. One constant times the plain sum fits all seven allocations to .0050 nat (journals 222, 254).
- From an all-3-bit model with half the menu to restore, the singles at the original made the best choice measured, on a task and on running text (journals 299, 307).
- The law costs as much as assembling the candidate. There is no saving to offer.

**Allocation itself is not negligible, though.** On that 3-bit test the best choice read .207 nat and eight random sets .387 on average (four-letter KL on ARC questions). On the 4B four random sets beat the hand-made one by 5 to 12 %. Good choosers are close to each other and far from chance.

**Where a chooser could still differ from S1.** At a few moves, prices at the anchor beat prices at the original; above 6 classes of 21 the order reverses (journal 307). That crossover was not reproduced on the .5 b/w container (journal 317). The 21 % budget sits near it. So the live question is WHERE the price is read, S1 against S1a or S2, not whether pairs are included.

**The larger levers are in the encoder, not in the chooser** (relative KL cuts, *computed* from measured values):

| lever | seen on | cut |
|---|---|---|
| int4 written by GPTQ and not by rounding | whole 0.6B at 4 bits | 39 % of that arm's KL; only its int4 part in a mix |
| inherited-error target | sequential GPTQ, 3 bits | 36 to 40 % |
| good chooser against random | 3 bits, half the menu, four-letter KL on a task | 47 % |
| good chooser against good chooser | containers and GPTQ 3 bits | 1.7 to 4 % |
| law against plain sum | 4B, Tetra and int4 | 1.8 % |

**The experiment that shows it quickly** is in `COST.md`, section 3: one encoding of the 0.6B-Base, then S1, S2, S3 and random sets at three budgets. If S1 is within 3 % of the best allocation found by any arm, the law stays out of the allocator and the effort goes to section 4.

**KL is not the product's score.** On the 4B, a 15.5 % lower KL gave no MMLU gain (journal 223). An optimizer that wins every line on WikiText may leave 63.37 where it is. The selection text is therefore an input to study before the 4B, not after.
