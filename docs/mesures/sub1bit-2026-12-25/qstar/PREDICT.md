# Does the best precision depend on the budget? Frozen 2026-12-26 09:19:45 CET, before any run of this folder

## What is already known, so not a prediction
The claim was said to be never measured. It was, in part: `ideas2/floor/b0.5.log` and `b1.5.log` (2026-12-25) hold blocks 9 and 20 at 0.5
and 1.5 b/w for tetra, tetrak7, s2, s2.67, s3, s4. I read them before writing this. They show, on the 16 train windows: at 0.5, tetrak7
(1.46 bits) beats tetra (2 bits) by 4.5 % (block 9) and 8.4 % (block 20); at 1.0 it was behind by 7.0 and 7.9 %; at 1.5 behind by 31 and 64 %.
So for blocks 9 and 20 this run is a RETRODICTION on other windows, and line 1 read on the lattice arms is expected to fail there. Blocks 3, 26
and 27 at 0.5 and 1.5, and the scalar arms s1, s1.6, s2.33 at 0.5 and 1.5 on every block, are unseen.

## Design
Qwen3-0.6B-Base, one block's MLP replaced, no training, one seed. `qstar.py` imports floor.py: same coder, energy choice of neurons, closed-form
`down`, 32 train windows for the moments. Changes: forward passes on the GPU (float32), budgets share one set of moments.
Windows for the KL. The journal's point 102 used 16 TRAIN windows, not validation as the order says. Every splice is read on both sets:
the journal's 16 train windows serve the gate, the first 16 windows of the validation split serve the lines. The train reading is reported too.
Arms: scalar s1, s1.6, s2, s2.33, s2.67, s3, s4; lattice tetrak3 (0.958), tetrak7 (1.458), tetra (2). Plus cuts (deletion alone) and all
neurons kept (quantization alone).
Unequal bits, found in the counts before the run: s2 uses tetra's count and leaves bits unused, 0.4581 b/w against 0.4718 for its scalar neighbours at
0.5 (3 % fewer). s2x is s2 with the largest count that fits. The lines use s2x; the gate uses s2; a verdict that changes with s2 is reported.
tetra and tetrak7 differ by 0.8 % at 0.5 and 0.2 % at 1.0: not corrected.
At 1.5 b/w, s1, tetrak3 and tetrak7 keep every neuron and cannot spend the budget (1.01, 0.98, 1.48 b/w).

## Gate
At 1.0 b/w, every arm of the journal (blocks 3, 9, 20, 26: table.md; block 27: n27.log) within 3 % on the train windows. Else stop.

## Line 1, invariance
T(1.0) = every arm within 3 % of the lowest KL at 1.0. A block fails at another budget if its best arm is outside T(1.0) and beats every arm of
T(1.0) by more than 3 % of the best KL. The claim is refuted if two blocks of five or more fail (at 0.5 or at 1.5).
Primary reading: all arms together, as the order words it. Second reading: scalar arms alone (one coder family, equal bits). Arms at 2 bits
(tetra, s2x) count as different arms, but as the same precision: a switch between them is not a failure.
My prediction. All arms: 9 and 20 fail at 0.5, 3, 26 and 27 hold, none fails at 1.5; so refuted, 2 of 5. Scalar arms: at 0.5 s1.6 becomes the
best and 9 and 20 fail, 3 and 26 probably too, 27 holds; none fails at 1.5.

## Line 2, direction
When the budget shrinks q* moves toward FEWER bits, and toward more bits when it grows. Reason: the value of the neurons kept bends as the share
goes to 1 (point 139 (a)): the marginal neuron is worth much at a small share and little near the full width, so the exponent alpha(p) falls with p,
and a high alpha pays for more neurons. Held if, over blocks x {0.5, 1.5}, every move of the best precision larger than the 3 % tie goes that way.
Also read without ties: KL(1.6)/KL(2x) should rise with the budget, on 5 blocks of 5.

## Line 3, shape
r1 = KL(s1)/KL(s2x), r3 = KL(s3)/KL(s2x). Literal line: r at 0.5 and at 1.5 within a factor 1.5 of r at 1.0, on every block. This is loose. Strict
line, on the excess: (r - 1) within a factor 1.5 of its value at 1.0. r1 at 1.5 is not at equal bits (all neurons kept, 1.01 b/w): reported, not judged.
My prediction: literal line held everywhere; strict line refuted, the excess of s1 shrinking at 0.5 and the excess of s3 shrinking at 1.5.
