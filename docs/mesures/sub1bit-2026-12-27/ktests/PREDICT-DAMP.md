# PREDICT-DAMP: lines B1 to B5 of wgptq/LINES-STACK-DAMP.md, pinned choices and my forecast. Written before any step of
# part B, before run A's result, and before SIGc's result and the geometry control readings were known.

Forecast first: B1 holds by construction; B2 near even (.55), B3 (.60); B4 likely (.85, it holds by default if .01
stays best); B5's generalisation reading unlikely (.25).

## Lines, verbatim (wgptq/LINES-STACK-DAMP.md, section B, hash checked at 14:15)
## B. Damping of the real coder, at the real rate (K0's recipe and budget, U on disk: damping .01 of the mean
## diagonal, factor_duel.DAMP). Arms: damping .1 and .3, set by a wrapper, no existing file edited; gate: the
## wrapper at .01 reproduces U (35.667167 then 27.717936).
 Second reader's formula: for an isotropic inherited error not correlated with the input, the second moment on the
 damaged stream is H + (E|d|^2 / D) I, that is a damping equal to t = E|d|^2 / E|x|^2. Checked by the main session.
 Why it does not transfer as such: this recipe already takes H on the student's own damaged stream, so that term is
 counted once. Two readings of ROT's gain are open and predict differently:
   (P) propagation: the error's shape matters downstream beyond what H sees;
   (G) generalisation: H is estimated on few windows and a lightly damped coder overfits them.
 B1 by construction: the local distortion on the calibration H rises with the damping (reported, not a test).
 B2 held-out KL before the global stage is lower at .1 than at .01. My odds: .60.
 B3 the best of {.01, .1, .3} before the global stage is .1 or .3. My odds: .65.
 B4 the best level's gain over .01 is at most half of ROT's (ROT: .089 nat before, .076 after), since a real coder
    pays for roundness with distortion. My odds: .60.
 B5 deciding between (P) and (G), on the saved weights of U and ROT, no training: the distortion of the coding
    error on HELD-OUT windows of the same stream, tr(e H_heldout e^T) over tr(e H_calib e^T). If that ratio is over
    1.15 for U and under 1.05 for ROT (median over gate and up), ROT's gain is mostly generalisation. My odds that
    it is so: .45.
 Reported beside every arm: t by group (energy of the inherited error over that of the input), as the level the
 second reader's formula would name.

## Pinned choices
1. Which damping. The coder (the Rust binary matquant) damps the H it is handed by damping x mean(diag H), with
   damping = 1e-2 fixed in its settings (llvq-llm/src/extq.rs, Settings::sealed_recipe; llvq-quant/src/linalg.rs
   `damped`); the binary reads no option for it. THAT is what part B sets. factor_duel.DAMP = .01 is a different
   Python constant: in this recipe it only enters the solve of the second factor of q, k, v, o against the coded
   first (sandbox.c_lr_mq) and down's compensation of the deleted neurons (neurons.py). Those are solves, not the
   coder's metric; they stay at .01. channels.py and carto.py read DAMP too; neither is in this recipe.
2. How. ktests/recipe_damp.py (new file): each coder call, every matrix (q, k, v, o, gate, up, down), is handed
   H + delta I on its real inputs, delta = (L - .01) mu / (1 + .01 m / n), so that after the binary's own .01 each
   real input carries exactly L mu (checked on the CPU: .100000 and .300000 to six digits, check_damp.out). The H the
   rest of the recipe uses is unchanged. Switched on after S is found (S keeps the plain coder), as in K0.
3. Gate. At .01 delta is 0 and the wrapper returns the plain call: the coder's output is bit for bit the plain one
   (checked on 2 gate matrices, check_damp.out). No GPU gate run: K0's U and the geometry ID arm already reproduced
   U through the same _settle mechanism. This is the short form the main session allowed.
4. Arms: k_damp.sh .1, then .3 (runs DAMP0.1_Q06_b1.0 and DAMP0.3_Q06_b1.0, each then 512 global steps), one GPU job at
   a time, after run A. U = .01: the geometry ID arm (GEO2ID, 35.667167 then 27.717936, held-out KL 1.25807 then .98858).
5. B5 (b5.py): saved block-stage weights of ID (U) and ROT; each on its own student stream; H_calib on the 64
   calibration windows the recipe drew (result.json), H_held on the next 8 train windows of the same permutation,
   which the coder never saw; position 0 out from block 2 on, as the recipe does; gate and up, kept rows; the ratio is
   of distortion RELATIVE to the signal, [tr(e Hh e^T)/tr(W Hh W^T)] / [tr(e Hc e^T)/tr(W Hc W^T)], median over the
   56 cells; the raw ratio is reported beside it. The same reading is given for the .1 and .3 arms.
6. t by group: E|x_run - x_orig|^2 / E|x_orig|^2 at the input of each attention and MLP, on the 8 held-out train windows.
7. Held-out KL = the "held-out KL a -> b" of the global log, as in the geometry test.

## Forecast (*estimated*)
Local distortion on the calibration H, against .01 (measured on 2 gate matrices of the original model): .1 +2 to +4 %,
.3 +11 to +13 %; Frobenius norm squared of the error .82 to .83 and .74 to .76.
Held-out KL before the global stage, against .01 (1.25807): .1 -.015 (80 %: -.05 to +.02); .3 -.01 (-.06 to +.05).
After: .1 -.008, .3 -.005, each within one seed gap.
Odds: B2 .55, B3 .60, B4 .85, B5 (U over 1.15 and ROT under 1.05) .25. My expected U ratio: 1.03 to 1.10; the coder's
H is built on 64 x 2,047 = 131,008 tokens for 1,024 inputs.
GPU time: about 40 min an arm, 80 min in all (estimated from K0). b5.py on the CPU: about 10 min for two runs.
