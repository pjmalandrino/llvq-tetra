# PREDICT.md: the lines of the duel, frozen before the first joint of any new arm
Law v4 is frozen in v4/V4.md, sha256 aa771a3efb2842f4494ad9ecb4f0b798a24ba6193ed60477dc78262b112e1fe9 (checked).

## Lines, verbatim from V4.md
 V1 v4 within 15 % of the measured joint KL on each unseen arm whose damage lies between .1 and 4 nat. Refuted over
    25 % on two arms or more.
 V2 v4's mean absolute error over the unseen arms at most that of v3 on the same arms plus one point (reading the
    energy must not make the law worse).
 V3 v4 nearer to the joint than K0 on the arms under 2 bits; no claim above 3 bits calibrated.
 V4 the direct assembly on 32 train windows is reported beside every arm; v4 is an explanation unless it beats it.
Added by the main session on 2026-12-27 01:52, after v4 was frozen, changes nothing in V1 to V4:
 V5 on the arms scored, v4's predicted energy of I by block, summed over blocks from one third of depth on, is within a factor 1.5 of the measured one on at least two thirds of the arms; K0 predicts 0 there by construction.
 V6 the sign of (joint minus plain sum) is predicted right by v4 on every scored arm.
 D1 (damage level against format, REPLICATION.md section 2): at a plain sum of .1 nat, joint over sum lies in 1.0 +- .15 for every coder; a coder that departs by more than .3 at equal sum speaks for "format".

## How I read them (fixed now, by the measuring agent)
- Error = mean over 32 validation windows of the law, over the mean joint, minus 1. Standard error: jackknife over windows of that paired ratio. A line is "not decided" when the 95 % interval straddles its threshold.
- Scored: joint at most half the ceiling J (J: KL between unrelated contexts). Above: plotted only. V1 counts the scored unseen arms with a joint in [.1, 4]. V2, V4, V6: all scored unseen arms.
- V5 is read at the grain where v4 is written, the group: for each group (attention or MLP) energy of I over energy of the clean state after the group, position 0 out, summed over all groups of blocks from floor(n/3) on. Predicted energy = mean part squared plus the expected energy of the fresh part, on v4's OWN stream, frozen in the pred file before the joint. The block grain of 2608.08188 is reported beside it, and is not the line.
- D1: joint over sum interpolated linearly in log(sum) between the two arms of a coder that bracket .1 nat; if none bracket it, the nearest arm within a factor 2 is quoted and called so.
- Stochastic laws: mean of 2 draws, the same normal draws for all laws. K0 and S' have none.
- v4's open choices are in the header of laws.py (probe scales .5, 1, 2 of the law's own displacement; interpolation in t; clamp above 2).
- Bench: synth's, with 32 validation windows of 1,024 instead of 8, KL on positions 1::4, position 0 restored after every group, block 0's attention left original, 32 train windows for every reading. No calibration window of a GPTQ arm is one of these 32.

## (model, coder) pairs whose joint has been read before tonight (from the notes of theory7b, synth, synth2, FINDINGS 162 to 168)
- Qwen3-0.6B-Base: rounding with ONE step a row at 2, 3, 4 bits; the hybrid gptqh8; full GPTQ and weighted GPTQ with one scale a row (point 166); 1.0 b/w containers neurons, product, rdel, gaus, rdelr, gausr, mirror; and trained sub-1-bit runs of other notes.
- Pleias-350m, Danube3-500m: the same seven containers. SmolLM2-360M: neurons, rdel, gaus, rdelr, gausr, mirror (product: weights never built). Random twins of the 0.6B: rounding 2, 3, 4, neurons.
- Qwen3-1.7B-Base, Pleias: rounding and GPTQ with one step a row where point 166 read them. Llama-3.2-1B: nothing in this lab's laws.
None of these pairs is taken as a test. Grouped rounding (128, zero point) and grouped GPTQ have never been built here before tonight.

## Arms, chosen from singles only (Sun Dec 27 02:41:00 CET 2026)
Qwen3-0.6B-Base (q): rounding r6x1.29, r5x1.42, r4x1.53, r3x1.5 (bits x step multiplier; expected plain sums about .02, .1, .5, 2 nat); GPTQ g4i0, g3i0 (independent), g4s0, g3s0 (true sequential), calibration seed 0 (64 train windows of 2,048). Second calibration seed (g3i1, g3s1) if time allows.
SmolLM2-360M (s): the same coders, steps chosen from its own singles. Then Llama-3.2-1B (l) if time allows. At most 1 bit: containers of build_sub1.py on (model, rate) pairs without a joint, if time allows.
A sign for the reader: under this rule each arm has its own PREDICT-<arm>.md, hashed by arm2.py before the train assembly, then TRAIN-<arm>.md, then the joint.
