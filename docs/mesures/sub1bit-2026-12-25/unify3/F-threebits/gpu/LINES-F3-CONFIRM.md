# LINES-F3-CONFIRM: the pre-designated test of v4b and K0s (F-threebits, 2026-12-29; asked by the main session, journal 297)

## What is tested
THE candidates: v4b (probe law: v4 plus the regression of the blind draw on the carried part and on the explained
clean error, two coefficients a group read on v4's own three probe passes) and K0s (no probe: K0 with the group's
clean error scaled by sqrt(s_k), s_k the energy of the stored weight error on the ORIGINAL group's matrix inputs at
the two streams, and the weight-space bias as kappa). References: v4 and K0. Code: f3.py UNCHANGED (hash in
LINES-F3.sha256), launched by confirm.sh, judged by judge_confirm.py; bench, windows and hashing of every prediction
before the arm's joint as in LINES-F3.md. Interpreter: unify3/F-threebits/venv/bin/python (the offline rebuild).
Why a confirmation: on the first fourteen arms v4b was NOT my sealed candidate (I had sealed v4c and written that
v4b would fail); its lead (nearer than v4 on 11 arms of 12, window medians) was read after the fact.

## Statistic, fixed in advance
PRIMARY: for each arm, the MEDIAN over the 32 validation windows of the window's relative error
(law - joint)/joint. Beside it: the plain mean over windows (sum of the law's KL over sum of the joint) with its
standard error. "Farther" and "nearer" compare absolute values of the primary statistic.
SET-ASIDE RULE, applied blindly from the prediction file that the script hashes BEFORE the joint: an arm is set
aside when the median over groups of the probe's t at scale 1 (the law's own gap energy over the stream's, pooled
over tokens) exceeds 1. Reason: massive positions then rule every pooled energy. On the fourteen arms already run
this rule sets aside s_r3x1.14 (9.4) and s_r4x1.9 (11.1) and no other (all others at most .6). It does NOT set aside
Llama's arms, whose single outlier window the median handles. An arm set aside is shown and not judged.

## Arms
BLIND, never assembled on this bench as far as the journal says, run first: s_g3i6 (SmolLM2, independent GPTQ 3 bits,
calibration seed 6), q_g3s5 (0.6B, SEQUENTIAL GPTQ 3 bits, seed 5: the cell where K0s was worse than K0), l_g3i2
(Llama, independent, seed 2), s_g3s5 (SmolLM2, sequential, seed 5). Then the 4-bit tranche, KNOWN arms of
duel/windows: q_r4x1.53, s_r4x1.46, s_g4i0, q_g4i0, l_r4x1.5 (I have seen their joint, K0 and v4: K0 +1.3, +4.8,
-1.5, -14.1, +7.6; v4 +0.2, +1.8, +0.1, -4.2, +4.6, plain means). No fourth family.

## Kill lines (the main session's, verbatim in substance), judged on the BLIND arms; reported also on the 4-bit arms and on all
KILL 1: v4b is farther than v4 on more than a third of the judged arms, OR its mean absolute window-median error is
        above v4's.
KILL 2: K0s is farther than K0 on more than half of the judged arms.
Beside, not a line: the same counts with a tie band of 1 point, because at 4 bits v4 is already within 2 %.

## My expectations, with odds (not lines)
- Blind set: neither kill line fires (odds .6 for v4b, .55 for K0s). q_g3s5: v4 in [-10, -4], v4b in [-6, +1]; K0 in
  [-24, -14] and K0s FARTHER than K0 there (in [-36, -22]): said beforehand, it is the attention's share along the gap
  that the transport lacks on this model, and K0s has it not. s_g3i6: K0 in [-19, -10], K0s within 6; v4 in [0, +8],
  v4b within 5. s_g3s5: K0 in [+22, +36], K0s within 6; v4 in [+6, +15], v4b within 5. l_g3i2 (window medians): K0
  within 10, K0s in [0, +12] and possibly farther than K0; v4 in [+4, +16], v4b nearer than v4.
- 4 bits: v4b within 3 points of v4 on every arm and farther than v4 on two or three of the five by less than 2
  points (so KILL 1 may fire on that set alone, odds .5); K0s nearer than K0 on q_g4i0 and l_r4x1.5, farther on
  q_r4x1.53.

## Cost and conduct
One arm at a time under encoder-law/GPU-BUSY, the lock released between arms (lock, arm with its build, unlock,
sleep 15). 5,400 s allowed under the lock; no arm starts that could not end by 06:15, and a running arm is stopped
at 06:15. Every built coder is removed after its arm. Order: the four blind arms, then the five 4-bit arms (Llama's
last). What is cut is named in CUT-CONFIRM.
