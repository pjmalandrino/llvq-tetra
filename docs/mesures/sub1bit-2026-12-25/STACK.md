# The stack: optimisations to keep and inject (2026-12-24)

Kept at the operator's request: small gains, stacked, are how a large one is made. Every line is 0 bit unless said.
"Status" says how far each has been measured. Reference: B4 + global 512 = 44.42 and 44.05 on two seeds (validation,
20 windows, original 11.82, 0.988 b/w). Estimates are the coordinator's unless a source is named; gains overlap and
do not multiply cleanly.

## In the reference already (measured on the whole model)

| item | measured |
|---|---|
| global stage 512 steps on 512 windows instead of 64 on 64 | 74.42 to 55.97 |
| block stage 224 steps a block on 64 windows instead of 56 on 32 | 55.97 to 44.42 |

## To inject, in the order I would test them

| # | item | where it comes from | status | estimated effect on perplexity |
|---|---|---|---|---|
| 1 | block budget x16 (896 steps, 128 windows) | budget curve | running (`B16`) | -15 to -20 % |
| 2 | derived metric for q, k, v (one backward pass a block, no constant) | `explore2/structure`, `ops/sub1bit/metric.py` | -28 to -30 % KL a block untrained; trained run `M1` running | -5 to -20 % |
| 3 | closed-form `down` before coding | `explore2/algebra/sandbox_ls.py` | equals budget x4 with 0 steps on 4 blocks; run `LS` running | saves compute; 0 to -5 % at equal steps |
| 4 | dose of that correction chosen a block by KL on held-out windows | `explore2/algebra`, proposal 2 | 0.09 nat on block 27 before the global stage | -2 to -5 % |
| 5 | block loss on the model's output (tail KL), every block | `ops/sub1bit/tailkl.py` | -34 % KL on one block with scales only; run in `tailkl/` | -5 to -10 % |
| 6 | product coding: A first, feedback along the rank, 35/48-bit widths on o and down | `ops/sub1bit/product2.py`, spec `lr2:` | E -0.5 to -1.6 dB on every type; perplexity untested under training | 0 to -5 % |
| 7 | equal-pivot gauge of the factors (or B^T times sigma^(1/4)) | `explore/format/gmd.py` | E -4 to -16 %, KL a few percent untrained | -1 to -3 % |
| 8 | closed-form refit of `o` on coded activations | `explore2/structure`, proposal 2 | -26 % KL of `o` on one block untrained; the algebra agent saw no gain beyond `down` | 0 to -3 % |
| 9 | longer global stage (2,048 steps on 2,048 windows; teacher states cached) | budget curve | stopped at step 0 for machine room | -3 to -8 % |
| 10 | ranks set by predicted KL from the same backward pass as item 2 | `explore2/structure`, proposal 3 | -8 % KL on the best pair tried; hand-made depth allocations failed (P3, L4) | 0 to -5 % |
| 11 | code refinement under the global KL (lattice moves, or one recoding toward a float target) | `explore2/moves` | ceiling run in progress; ceiling estimated at 13 to 28 % of the remaining KL | -5 to -14 %, large engineering |
| 12 | bias vectors on o and down, one bias after the final norm | `explore/training`, proposal 2 | not run; costs 0.0021 b/w | -1 to -3 % |
| 13 | drop the `--firsts` patch if item 2 or 5 covers position 0 | `explore2/structure` | not run | simplification, effect unknown |

## Measured and closed (do not inject)

Proximal pull and rank annealing before coding (first round), protected first blocks (P3), protected last blocks (L4),
one common word width other than 44 bits, learning rates x3, norm or cosine loss, temperature after the global stage,
second-order steps on KL, a middle diagonal a rank, a Fisher estimate for q alone, 400 ADMM iterations for the binary arm.

## Leads that emerged from the negative results (2026-12-24, 14:15)

One cause runs through four failures: the quantity being optimised (error under the plain input Hessian H, or the
block-output error) is not the quantity that matters. Measured five ways (findings 2, 16, 18, 22, 25, 28).

| # | lead | which failure it comes from | what would test it | falsified if |
|---|---|---|---|---|
| E1 | pull toward codes chosen under the DERIVED metric, stage by stage | preparation: the pull's target is the coder's output under plain H, which is wrong for q, k, v; pulling all 7 matrices at once left nothing free to compensate (staged pull: 16.49 against 16.86 for the control, seed 0, first sign that the order matters) | `prepare2.py` staged pull with `metric.py`'s Hessians, 4 blocks, 3 seeds, against the equal-steps control under the same metric | not below the control on the 3 seeds |
| E2 | preparation at the level of the whole model: train one factor in floats under the global KL, then recode ONCE with the real coder | preparation (the loss was the block error) and lattice moves (a move is 1.8 times a word's error; one recoding toward a float target captures 74 to 80 % on a quadratic model) | the ceiling run in `explore2/moves/ceiling/` and its recoding follow-up | the float arm is not 0.15 nat below the scales-only arm, or the recoding keeps under half of it |
| E3 | bits across matrix TYPES by predicted KL, computed AFTER the metric fix | depth allocation failed twice; KL per unit of E is 0.9 for k and 0.6 for gate against 0.15 to 0.25 for q, v, o, down, and last night's run B moved bits the opposite way (toward v, up, down) and was neutral | item 10 of the stack restricted to types, one whole-model run at equal bits | under 5 % after the global stage |
| E4 | the untrained-perplexity lottery is the position-0 error | product coding: E fell on every type, perplexity went both ways with seeds a factor 1.8 apart | code the same two seeds under the derived metric and read the seed spread; then the product recipe under that metric | the spread stays a factor 1.5 or more under the derived metric |
| E5 | never use ADMM with a dual on this coder | preparation, ADMM arm: 24.0 prepared and 21.0 quantized against 14.4 and 16.9; one development arm diverged to 4e8 | closed, recorded so that it is not retried | - |

## Update at 14:50: preparation, second round (`prep2/`, 4-block bench, 472 steps a run)

No arm beats the equal-steps control (16.86 / 16.23 on seeds 0 / 1): staged pull 16.48 / 16.42, joint pull then
scales only 18.60, forward through the codes ("mix") 18.00, ADMM 21.04. Mechanism, measured: the pull's target stops
changing after about 16 steps (last change 0.0000 on all four blocks), so the pull only walks the factors to a code
already chosen; staging removes the damage of pulling 7 matrices at once and ends level with ordinary stage-by-stage
coding; the dual never reaches a fixed point because the feedback coder redraws 0.38 to 0.83 of the target's energy at
each refresh, where one coding error is 0.15 to 0.18.
- E1 is withdrawn: since the pull does not search for codes, "pull toward codes chosen under the derived metric" is
  the same thing as coding under the derived metric, which is item 2 and is measured (-20 %).
- Block-level preparation is closed after two rounds and nine arms. What stays open from the idea is E2 (prepare at
  the level of the whole model under the global KL, then recode once) and the question the agent could not reach:
  whether codes that keep training stably ("mix": loss .56 to .36 on a block, no perplexity gain at 112 steps) pay
  at a larger budget.

## Update at 15:20

- Measured: B16 block stage 62.33 (B4 89.33, A 128.66); its global stage is running. LS (56 steps a block plus the
  closed-form `down`) 65.84 before the global stage; at step 320 of its global stage its held-out KL is 1.350 where
  B4's was 1.423. Derived metric at run A's budget: 59.53 against 74.42 after 64 global steps.
- Ceiling of code refinement (item 11): 39.38 against 43.18 with one factor entirely in floats, 0.096 nat. Downgraded.
  Cheapest form if ever wanted: train a factor in floats under the global KL, recode once (`global_float.py --mode recode`).
- E3 sharpened by `explore3/spectral`: under the derived metric the marginal KL a bit of k falls to par (it was 6 to 7
  times the rest under the plain metric, which is why last night's run B was neutral), v alone stays 2 to 3 times the
  rest and q is the cheapest donor. Hand-set probe at equal bits (0.9868 b/w): `metric.py` with M1's arguments and
  `--spec "*=lr:1.0:mq:tetrak10:44,q=lr:0.57:mq:tetrak10:44,v=mq:tetrak10:pad"`, then 64 global steps; M1 reads 59.53;
  falsified above 58.3. If it holds, the method is the rule (equal marginal KL a bit in each block, from the same
  backward pass plus two coded rates), not the swap.
- New, from the same agent: the full output-side metric as row feedback while coding A (extends `metric.py`, which
  uses the diagonal only; reaches gate and up). Untested; test arms in `explore3/spectral/go.sh` (never executed).
- Spectral side channel for the dominant directions: expected under 3 % of block KL, because the feedback coder already
  spends what the right metric asks; a perfect key would remove only 6 to 8 % of a coded block's KL. Low priority.
- From the literature scout: closed-form dose of the `down` correction (CoreQ's s^2/(s^2+eta^2)), a second sweep
  (recompute metric and solve on the compressed model), a sink-exact rank-one term on k and v (0.004 b/w). Published
  1.0-bit runs realise 0.973 b/w on this checkpoint: match that total in the final recipe.
- Final-run plan (operator, 15:05): the local campaign produces ONE recipe; the final figure is read on a rented card
  (L40S or A100) with a timestamped prereg, the cost announced and the operator's go, at the competition's training
  budget, with the public NanoQuant code rerun on the same protocol as the baseline.

## Update at 15:35: tail KL as the block loss is closed (item 5)

Measured (`tailkl/`, seed 0, blocks 20 to 27 retrained from B4's prefix; the mse arm reproduces B4 byte for byte):
before the global stage 61.08 against 89.33, after 512 global steps 45.49 against 44.42 (held-out KL 1.4225 against
1.4128). The two global curves meet by step 128. One temperature recovers about two thirds of the early lead (mse arm
2.036 to 1.794 at 0.8; tail-KL arm 1.680 to 1.676), and the tail-KL arm's stream error is higher at every block (0.20
to 0.31 against 0.13 to 0.19).
- Cause: the block loss on the logits buys calibration and readout, which the global stage buys anyway with the same
  objective, and pays for it with a worse stream for the blocks behind.
- What it says about the stack: the global stage is an equaliser. A brick survives it only if it changes WHICH codes
  are chosen in a way scales cannot undo (the derived metric: -20 % after the global stage; the closed-form target:
  ahead at step 384 of its global stage; budget). Bricks that only move calibration will be absorbed: bias vectors
  (item 12), temperature. Rank the remaining items by that test.
- What survives of the idea: tail KL as a SELECTION criterion between coded candidates (the dose of item 4, wired in
  `metric_ls.py --dose`: it rejects the closed-form `down` on blocks 26 and 27), not as a training loss.
- Screening instrument: in every pair run so far the order of two arms is settled by step 128 to 192 of the global
  stage and does not change after. A 192-step global stage is enough to screen; keep 512 for the figures.

## Update at 15:40

- B16 + global 512 (global stage on the Mac's GPU): 35.30, held-out KL 1.170. Budget curve after the global stage, in
  nats of excess loss: 1.555 (A), 1.320 (B4), 1.094 (B16): a fourfold budget removes 0.235 then 0.226 nat. No plateau.
- GPU port installed at 15:33 (`--device mps` in `sandbox.py` and `global_tune.py`; CPU path bit-identical). The
  reference global stage reads 44.4233 on the GPU against 44.4237 on the CPU, at 0.4 s a step against 3 to 6.
  `lane.sh` sends every global stage to the GPU. The pipeline amplifies rounding: a 6e-8 relative perturbation of the
  embeddings on the CPU alone moves per-matrix E by 1e-2 and untrained perplexity from 34 to 40 or 57, which is the
  cause of this morning's Mac against Linux gap.

## Update at 16:20

- Closed-form `down` on the whole model after the global stage: LS + global 512 = 40.47 (held-out KL 1.3407), against
  44.42 / 44.05 for B4, with 56 block steps instead of 224. It survives the global stage: -8.5 %.
- Trap, cost me 40 minutes: I edited `lane.sh` while instances of it were waiting on their jobs. Bash reads a script
  from the file as it goes, so each running instance re-ran its job when the first one ended (duplicate CPU global
  stages of B16 and LS). NEVER edit a launcher that has running instances; write a new file.
- GPU acceptance: B4's global stage on the GPU reads 44.4233 (CPU 44.4237). The combined recipe runs on the GPU as
  `MLSD_mps` at about 57 s a block. The CPU run of the same recipe was stopped to free the machine.

## Update at 17:20

- Derived metric at B4's budget (run `MB4`, CPU block stage, GPU global stage): 80.80 before, 40.81 after 512 global
  steps, against 44.42 / 44.05. The gain is -8 % here against -20 % at 56 steps (ratio on the loss 0.939 against
  0.879): about half of it survives a fourfold budget.
- The first-token patch stays. Run `M2` (derived metric, `--firsts` replaced by the derived stream weights): 154.25
  before and 89.42 after 64 global steps, against 104.64 and 59.53 for `M1` with the patch, and worse than run A
  without the metric (74.42). Item 13 is closed.
- Final-target estimate no. 5 (`target.py`): prudent 25.4, central 23.2, optimistic 21.4 (the two bricks shrink with budget).

## Final state of the local campaign (2026-12-24, 19:40): the stacked run

Run `CM_s0` (`compile.sh 0`): derived metric for q, k, v + closed-form `down` + dose a block, 896 steps a block on 128
calibration windows, then 2,048 global steps on 2,048 windows; Mac GPU; seed 0; 0.9876 b/w over the 196 projections
(4.91 b/param for the whole model with the table in f16). Block stage 79 minutes, global stage 22 minutes.

| reading | original | coded | ratio |
|---|---|---|---|
| validation, 20 windows (the split every choice of the day was made on) | 11.82 | 28.13 (43.46 before the global stage) | 2.38 |
| TEST split, all 146 windows, read once | 12.66 | 32.66 | 2.58 |
| same run with the first position trained on all 38,805 distinct train tokens (`CM_v0`): validation / test | | 28.66 / 33.00 | 2.43 / 2.61 |
| published, test split (*reported*): NanoQuant / ShamAN-Q | 12.66 | 27.56 / 22.96 | 2.18 / 1.81 |

- The original model reads 12.660 on the test split here, the figure the published tables give: the evaluation
  protocols agree on the uncoded model.
- The test ratio is 8 % above the validation ratio (2.58 against 2.38). Every "on our scale" comparison made during
  the day (25.8 for one published method, 21.4 for the other) used the validation ratio and flattered us by that
  much. On the test split the bar is 27.56 and 22.96 as published.
- The vocabulary-wide first position did not help this run (33.00 against 32.66 on test): seed 0 at this budget had
  no collapsed window. It stays an option against the failure seen on `MG1_s1` (one validation window at +6.6 nats
  because its first token occurs once in the train split), not a measured gain.
- Day's path on validation, 20 windows: 74.42 (last night's recipe) -> 44.42 (budget) -> 36.79 (recipe at 56 steps)
  -> 34.92 (recipe at 224 steps) -> 28.13 (recipe at 896 steps, long global stage).
- Budget: this run is at 896 steps a block; the published pipelines use about 8,200 window passes a block.
- Not in the run, code written and waiting: product coding `lr2` (fast version in `coder/`, uninstalled; gauge never
  run), prepare-then-recode (`global_float.py`, `recode_dump.py`, chain in `recode/`, never run end to end), bits from
  q to v (35.98 against 36.79 at 56 steps), one-command runner `ops/sub1bit/stack.py` with recipes (tested on 2 blocks).

## Leads after the deep search on the stacked run (2026-12-24, 21:50), ranked; details in FINDINGS 50 to 64

| # | lead | measured so far | expected, on the test split | bits | frame |
|---|---|---|---|---|---|
| 1 | nine times the steps | 2 blocks: loss x0.73 | 32.7 to about 26 to 28 with lead 2 | 0 | budget, general, one night on the Mac |
| 2 | 512 calibration windows or more, set by the seen/unseen gap | gap 0.20 to 0.24 nat after the global stage | -5 to -10 % of the loss, up to half the gap | 0 | measured rule; known hygiene |
| 3 | mixed calibration text + readings on several corpora | ratio 2.4 on WikiText, 7 on web text, 300 on code; mixed Hessian costs 8 % in domain, recovers 85 % of the web gain (truncation only) | large off domain, small loss on WikiText; untrained | 0 | mixture from the stated use, not tuned |
| 4 | constant first-position state after the block where it becomes constant | 46.91 to 35.87 on the collapsed seed, no training | removes the seed failure; gain on k's codes unknown | 0.00004 b/w | threshold measured on the model; not found in the literature |
| 5 | token table by merge-order frequency, savings spent on the blocks | 8 bits free; 3 bits by merge order = 4 uniform on five corpora | 10 to 40 % less loss at equal WHOLE-model size; leaves the projections-only headline | fewer in all | derived, no data; changes the accounting |
| 6 | bits along depth from a measured loss curve (U shape) | last four blocks create 48 % of the loss; trained moves kept 26 to 37 % of splice predictions | 4 to 9 % | 0 | measured rule; depth-growing rank is published |
| 7 | stop a training phase when its held-out loss stops falling (the phase after `down`) | 21 % of the steps buy nothing | 15 to 20 % of the time, or 1 to 3 % | 0 | rule |
| 8 | weight learning rate chosen on block 0 by held-out loss | x4: 14.70 against 15.04 on two blocks | 3 to 8 % at 896 steps, less at the final budget | 0 | only as a selection procedure |
| 9 | global stage also trains the (already billed) table; vocabulary bias; second sweep of the late blocks; both factors in floats then one recoding | one-step probes small; ceiling of point 38 not tight | each under 0.05 nat, unproven | 0 to 0.006 b/w | general |

Closed by the deep search: `lr2` product coding, the equal-pivot gauge and code refinement as stand-alone bricks (the
trained model is a jointly compensated system: restoring any one type exactly makes it worse); `--firsts-vocab` (fails
on digits and newlines); coding `down` first; exact solves for the whole MLP; factors shared across blocks; value and
output coded as one circuit.

## New ideas asked by the operator at 22:00 ("new ideas, not brute force"), all UNTESTED, novelty unchecked

Levers taken for granted, not ideas: more steps, more or mixed calibration text, learning rate, stopping a phase.
Ideas, each drawn from a measured fact of the day:
- I1. Best-of-K coding. Fact: the pipeline amplifies rounding (finding 42), and a choice between coded candidates by
  the model's output survives the global stage (the dose, finding 40). Idea: code each stage K times under different
  random gauges and keep the candidate with the lowest KL through the original tail on held-out windows. 0 bit.
- I2. Sink taken out of the codes. Fact: from block 3 on the first position's state, key and value are one constant
  (finding 61), and that position carries about 90 % of the key's metric weight (finding 25). Idea: store that state
  and the constant key and value exactly (0.002 b/w), then code q, k, v under a metric with that position removed.
- I3. Readout metric for the last blocks. Fact: the last four blocks create 48 % of the loss and the closed-form
  target is rejected there (findings 50, 62). Idea: their outputs meet the tied table directly, so the output-side
  metric is the softmax Fisher through the table, E^T (diag p - p p^T) E averaged over positions: exact, no sampling.
- I4. Finite-error metric. Fact: KL grows as the error to the power 2.4 to 2.9 (finding 16). Idea: code twice; the
  second pass weights each token by its measured error to the power p - 2 (reweighted least squares).
- I5. Low rank plus a few exact neurons. Fact: the loss is stored vocabulary knowledge on mid-frequency tokens, a
  capacity limit (findings 52, 57). Idea: a low-rank product cannot hold sparse per-token memories; keep the few MLP
  neurons whose removal costs most as whole 2-bit rows and columns, paid by a slightly lower rank.
- I6. Token table by merge-order frequency (finding 55): derived, data-free; counts only under whole-model accounting.

## New ideas, first returns (2026-12-24, 23:20); FINDINGS 65 to 68

| idea | premise | trained reading | status |
|---|---|---|---|
| I1 best of K codings | fails: draws differ by 0.03 to 0.21 % of tail KL | not run | closed |
| I4 finite-error metric | fails: nothing to flatten at block 9, no KL gain at block 26 | not run | closed |
| I5 low rank + exact neurons | holds, and its limit case (no low rank, half the neurons at 2 bits) is better | 36.79 -> 28.83 at the small budget, one seed | to confirm: seed 1 running, then the stacked budget |
| I2, I3 | agent still running | | |

Emerged: gate+up is the costliest stage to code (finding 67), which is the same fact I5 exploits; the dose should be
read on 10 to 16 windows and dose 0.5 dropped; block 1 `down` under the closed-form target is unstable.
Next for I5: the stacked budget with `neurons.py` in place of `metric_ls.py` (about 2 hours, Mac GPU, estimated);
falsified if validation stays above 27 (`CM_s0_g2048` reads 28.13).

## New ideas, all returns (2026-12-25, 00:10); FINDINGS 65 to 71

| idea | premise | trained, small budget, validation | bits | novelty | status |
|---|---|---|---|---|---|
| I5 half the MLP neurons at 2 bits | holds (-42 to -54 % KL a block, untrained) | 36.79 -> 28.83 and 28.37 (two seeds) | -0.004 b/w | ingredients known, combination not found | confirm at the stacked budget |
| I2 first-token state stored | passes by little untrained | 36.79 -> 34.95; seed 1 35.87 -> 34.04 | +0.0019 b/w | IntactKV is close, to cite | keep; removes the seed collapse |
| I3 readout metric, last blocks | false as worded | 31.95 -> 31.40 on 4 blocks, one seed | 0 | weak (ShamAN-Q) | tool only |
| I1 best of K | fails | not run | 0 | known at 4 bits | closed |
| I4 finite-error metric | fails | not run | 0 | QWER is close | closed |

Not measured: I5 and I2 together (two separate modules, `neurons.py` and `sink.py`), and either at the stacked budget.

## The night of 2026-12-25 (05:20): the stacked run with neurons, and the two maps; FINDINGS 72 to 83

| object | result (measured) | status |
|---|---|---|
| `CN_s0`, neurons in every MLP, stacked budget, seed 0 | validation 22.83 (products 28.13), test 26.19 (products 32.66), 0.9834 b/w | one seed, not preregistered; seed 1 running since 05:11 |
| map of the 0.6B, 28 blocks | MLP: neurons 27, products 1 (block 0); attention: products 23, heads 5 (clear at block 27 only) | confirms the recipe, two exceptions |
| map of the 1.7B, 28 blocks | blocks 3 to 27: same rule (25 of 25, 24 of 25); blocks 0 to 2: mixed point wins the MLP, pure neurons collapse at block 2 (1.033 against 0.091) | the uniform recipe of the 0.6B would not transfer as is |
| law (second moments of the original model) against the 0.6B map | MLP winner 27 of 28, attention 5 of 28 | a ranking of blocks, not a selector of containers |

What the map changes in the recipe, not yet trained: block 0's MLP in products on the 0.6B (9.8 % of the summed
untrained MLP KL); on a new model, the first blocks are chosen by the map and not by the rule. Open: whether the
first token is the single cause of the exceptions (`first3.sh`, running).
