# LINES-STACK-DAMP: the stacked run, then the damping of the real coder. Frozen Sun Dec 27 14:15:41 CET 2026, before either runs.
Operator's go: 2026-12-27 about 14:10 ("Option 1 : run empile, puis amortissement"). Mac, 0 dollar, after the
geometry arms free the GPU. Validation only, 20 windows; WikiText-2 test never read. One seed each: no claim under
the seed gap (.016 to .026 nat).
Known when written: points 169 to 186; ROT's log line (32.911696 then 25.879664, held-out KL 1.16901 then .91268,
for U 35.667167 then 27.717936, 1.25807 then .98858). NOT known: SIGc, the agent's control readings.

## A. Stacked run (KILLS.md, branch of K1): ~/llvq-sub1bit-runs/rcompile_ch.sh 0, unchanged, against the base of
## point 169 (rcompile.sh 0: 27.687292 then 22.106464, held-out KL .90759 then .70078, .9699 b/w printed)
 A0 gate: the printed rate is at most .975 b/w and the log names value channels in v and o.
 A1 E(stacked) at most E(base) - .03 after the global stage (perplexity at most 21.45). My odds: .75.
 A2 perplexity after the global stage at most 21.0. My odds: .50.
 A3 perplexity after the global stage under 20.0. My odds: .12.
 My central forecast: 20.9 (80 %: 20.1 to 21.8); before the global stage 24.5 (23.0 to 26.3). Reason: K1 carried
 .575 of its gain through 512 steps; the stacked budget trains four times longer and the base already takes part of
 what the channels take.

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
