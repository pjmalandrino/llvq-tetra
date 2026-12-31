# Preregistration: step 2 of AutoQuant under 1 bit, the hand recipe against S2 with the same training, on one L4

Written 2026-12-31 before any step of the two jobs. After the stamp this file is not edited; a deviation goes beside it, in
`preregistration-sub1bit-step2-2026-12-31-ECARTS.md`.

- Operator's go: 2026-12-31, about 07:40, "1. Go" in answer to the option "on the L4: commit of the six files, rebuild of the image, prereg, smoke,
  then the two arms, about 2.4 dollars expected and 5.40 at worst; on the Mac, the amended theory plan". Earlier the same morning: "Go l4".
- sha256 of this file and OpenTimestamps: in the journal, not here.
- STATUS: EXPLORATORY. One seed, one allocation. This run comes before the sealed criterion C1 of `PREREG-SUB1.md` is stated (section 6).

## 1. Question

At .970 b/w on Qwen3-0.6B-Base, the allocation S2 starts .090 nat of KL under the hand recipe with zero gradient steps (journal point 359, one seed).
Does that advantage survive the recipe's training, and which share of it?

## 2. Object

- Model: `Qwen/Qwen3-0.6B-Base`, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. Rate asked .973 b/w.
- Arm HAND: the historical recipe, `recipe_ch.py --channels`, uniform levels. Billed 427,198,208 bits on the Mac.
- Arm S2: `recipe_alloc.py --channels --alloc ops/sub1bit/tables/alloc_S2.json`, sha256 of the table
  `9308fc69...` as pinned by the launcher and equal to `prices/ALLOCATIONS.sha256`. Billed 427,140,608 bits on the Mac. `recipe_alloc.py` fed the
  uniform table reproduces `recipe_ch.py` bit for bit on 28 blocks at zero steps on the Mac (journal point 375); it was not gated with training steps.
- Training, the same for both arms: MODE=stacked of `ops/jobs/sub1bit-cuda.sh`, the Mac's budget. Block stage 128 + 4 x 192 = 896 steps a block on
  128 calibration windows of 2,048 tokens of the WikiText-2 train split, 4 held out. Global stage 2,048 steps on 2,048 train windows of 512 tokens,
  16 held out. Seed 0.
- Card: l4x1 for BOTH arms, the same image, submitted side by side. If no L4 starts, both wait. One arm on another card type voids the comparison.
- Code: commit `741e776f`. Image `Pier-Jean/llvq-runner-sub1bit@aa88cf1769b569055f05ca1f577b55412b12ef4c`.
- Before the arms: one smoke of the ALLOC path (4 blocks). The arms go only if its log shows the two pin lines, `S = 3`, the printed table, the
  first position stored in block 3 and `job rc 0`.

## 3. Reading

Both arms are fetched and read on the Mac by `train/eval_l4.sh` (`build/eval_lots.py`, float32), after each stage: after the block stage and after
the global stage. Lots, sealed in `PREREG-SUB1.md`: F (validation chunks 20 to 63, 44 windows of 2,048 tokens, primary), V20 (chunks 0 to 19,
historical), C4 (44 windows), ARC-Challenge (300 questions). Gate: the Mac's V20 perplexity equals the card's log within .1 %.
The WikiText-2 test split is not read. Validation chunks 64 to 127 are not read.

The target, at stage s, on the same tokens: g_s = NLL(HAND, s) - NLL(S2, s), mean over the windows of F of the per-window mean loss. Brackets: windows
resampled in pairs, 5,000 draws, 95 %. Perplexities are not averaged.

The state before training is NOT measured on the card. g_0 = .0945 nat on F is the Mac's zero-step reading of the same two allocations (points
350 and 359). It is another device and is named so wherever the fraction below is given.

## 4. Lines

- **T1, primary.** g_final, after the global stage. SURVIVES if g_final is at least .010 nat AND its bracket excludes 0. LOST if g_final is at or under 0.
  Between: not separated. Reason for .010: one seed an arm, and the two seeds of the nine-times run differed by .0045 nat on V20 (point 201); the
  window bracket does not see the training noise, so a gain under about twice that gap is not given to the allocation.
- **T2.** g_block, after the block stage, same rule.
- **T3, the fraction kept.** f = g_final / g_0, given only if T1 survives. Two forecasts written here:
  the main session's, from past runs where 26 to 37 % of a start gain was kept: f in [.26, .37], that is g_final in [.025, .035];
  the law "final = a x zero-step" of `PREREG-SUB1.md` taken across allocations: f equal to HAND's own ratio of excess loss, final over zero-step,
  on the same lot (about .62 on the Mac's V20). f is reported with the bracket of g_final divided by the fixed g_0, and the forecast it falls in, or
  neither.
- **T4, fidelity and transfer, reported with the same pairing.** KL and top-1 on F; V20 perplexity; KL on C4; ARC letter KL and accuracy.
  S2 worse than HAND on C4's KL with a bracket excluding 0: the arm is labelled specialised whatever T1 says.
- **Reported either way**: the per-window values, both stages, the bits billed by each job, the GPU seconds of each phase, the cost.

## 5. What this run cannot say

- It does not confirm the selector. S2's table was computed once, on seed 0's price windows. Confirming the algorithm asks the prices and the
  selection redone on a second draw, then both seeds trained.
- It is the Mac's budget, one ninth of the block steps of the final run. Nothing here is a statement about the nine-times recipe nor about the test
  split, and no figure here is set against a published one.
- One permuted control was read at zero steps (point 374). It is not trained here.

## 6. Departures from PREREG-SUB1.md, written before the run

- "Step 2: the same training as the final run": the final run was nine times the block steps. This step uses the stacked budget. Operator's choice
  of 2026-12-31 (cost: about 1.15 dollars an arm against about 2.8).
- "on the arm that passes C1 and C3": C1 asks two seeds and is not stated (`ADDENDUM-1.md`, one seed). S2 is taken because on seed 0 it has the
  lowest KL on F at zero steps (.8538 against .8775 for S3 and .9439 for HAND), it is better than HAND on C4 (C3 passes on one seed), and it is the
  only automatic arm not worse than HAND on the ARC letter KL.
- HAND is rerun on the card. The Mac's trained HAND (23.786767 then 20.277031 on V20, point 194) is a historical mark, not the paired arm.

## 7. Cost

l4x1 at .80 dollar an hour. Smoke: about .13 dollar, .60 at its 45 min timeout. Each arm: about 1.15 dollars, 80 to 100 min (*estimated* from the L4
products smoke; no stacked channels job has run on an L4), 2.40 at its 3 h timeout. In all: about 2.4 dollars expected, 5.40 at worst.
