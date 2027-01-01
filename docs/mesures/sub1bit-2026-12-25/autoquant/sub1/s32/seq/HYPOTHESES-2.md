# Departure from HYPOTHESES.md, written before the second version is run (train windows only, CPU, block 27 of S3ROB)

## What the first version showed (probe/, 12 to 24 step windows, 3 to 6 held-out train windows)
- v1 (float step on the whole writers, Kronecker curvature, coded again) kept nothing at block 27: every damping of the
  grid raised the KL. The gradient is right (small steps give half to three quarters of the predicted fall), the
  curvature model is wrong by about ten, and the best line-searched step gives -.033 (`o`) or -.020 to -.029 (`down`) on .784.
- Coding the SAME writer again, with no step at all, costs +.015 (`down`) and +.006 (`o`). So the noise of a new code is
  as large as the step. The codes cannot be revisited this way. P1 and P3 are refuted for v1.
- A step on the numbers already billed at 16 bits beside the codes (row scales of `o` and `down`, input scales of `o`,
  and the column scales of `down`, stored in the row scales of `up`) needs no new code. About 5,000 parameters a block,
  so its Gauss-Newton matrix is computed whole. At block 27: predicted -.046, read -.035 at damping 1, full step.

## Version 2
Same second visit, same look-ahead (downstream as built, upstream readjusted), same rules of choice. Only the unknowns
change: the stored scales, in relative units. Codes stay bit-identical. This is the parameter set the training stage
moves; the difference is one closed-form step a block, no learning rate. It will overlap with the global training stage.

## Predictions
- Q1 (CPU, block 27, 24 step windows, 6 audit windows never used for step or choice): KL of the assembled model down by
  at least 3 %; centre 5 %. Refuted under 1 %.
- Q2. The local squared error of the block output goes up.
- Q3 (GPU, lot F). KL under S3ROB's .847, paired bracket under zero: 88 %. Centre .74, range .66 to .81. Under .80: 78 %.
- Q4. Top-1 on F up by at least .8 point: 70 %. C4 KL lower than 1.536: 65 %.
- Q5. As F4: `--tail original` worse on F by at least .01 nat: 65 %.
- Q6. After the 2,048-step global stage the gain over S3ROB trained the same way is under .02 nat: 70 %.
