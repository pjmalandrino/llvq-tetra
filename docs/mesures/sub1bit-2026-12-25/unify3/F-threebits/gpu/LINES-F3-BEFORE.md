# LINES-F3-BEFORE: a level BEFORE the encoder is run (F-threebits, 2026-12-29; asked by the main session, journal 306, synthesis 2 rank 3)

## The formula, exactly
K0h is K0s (f3.py; LINES-F3.md) run on a SYNTHETIC coder drawn from theorem F3, with nothing of the real coder read.
For independent GPTQ at b bits with calibration seed c, for every matrix W (rows = outputs):
  H = the Hessian of the matrix's inputs over the coder's own 64 calibration windows of 2,048, from ONE pass of the
      ORIGINAL model (gq2.py's loop and hooks, unchanged: same damping .01, same column order, same factor
      inverse(H) = U'U);
  the grid of the ORIGINAL weights (gq2.grid: asymmetric min-max by groups of 128, b bits);
  Delta = -U'(r / diag U) in gq2's orientation (columns as rows, permuted), r independent uniform on one step of the
      grid, one draw (seed 7001). No column loop, no rounding, no clamp. Columns the calibration never excites are
      zeroed as gq2 does.
For rounding at b bits with multiplier m: Delta = r, independent uniform on one step of the grid (no Hessian).
Then  x+ = x + (1 - kappa_k) G + sqrt(s_k) e_k  at the group grain on the duel's bench, with e_k the clean error of the
SYNTHETIC group, s_k = sum_m |Delta_m in_m(H + x)|^2 / sum_m |Delta_m in_m(H)|^2 on the inputs the ORIGINAL group gives
its matrices, kappa_k = the synthetic weights' own bias -<Delta, W>/|W|^2 on the group's path (zero in the mean)
plus, for roundings only, .8 delta (attention) and .15 delta (MLP).
What it reads: the original's weights, the Hessians of one pass of the original over the calibration windows, the
grid. What it does not read: any coded weight, any coded group, any joint.
What is LEFT OUT, said in advance: (1) the clipping of GPTQ on its fixed grid, whose weight-space bias (.004 a matrix
on the lab's coder, measured) does not follow from the Hessian; (2) SEQUENTIAL GPTQ: its Hessians are those of the
stream damaged by the coded prefix, which do not exist before the encoder has run; a synthetic prefix would be an
approximation of another kind and is not attempted. Sequential arms are not scored.
Code: k0h.py, before.sh, judge_before.py (hashes in LINES-F3-BEFORE.sha256). Interpreter: unify3/F-threebits/venv.

## Statistic and set-aside rule (as in LINES-F3-CONFIRM.md)
PRIMARY: by arm, the median over the 32 validation windows of (K0h - joint)/joint. Beside: the plain mean. An arm is
set aside when the median over groups of v4's probe t at scale 1 exceeds 1 (read from windows/pred_<arm>.npz; on
the arms already run: s_r3x1.14 and s_r4x1.9).

## Arms, and what is blind
NOT BLIND (I know their joints, K0 and K0s; the main session has the tables): independent GPTQ q_g3i0, q_g3i5, q_g4i0,
s_g3i0, s_g3i5, s_g3i6, s_g4i0, l_g3i0, l_g3i1, l_g3i2; roundings q_r3x1.0, q_r3x1.5, q_r4x1.53, q_r4x1.9, s_r4x1.46,
l_r4x1.5 (and s_r3x1.14, s_r4x1.9, set aside by the rule). K0h itself has never been computed on any arm when this
file is hashed: its value is unknown to me everywhere; the targets are known.
BLIND: s_g3i7 (SmolLM2, independent GPTQ 3 bits, calibration seed 7) and l_g3i3 (Llama, seed 3), never built. For
each, before.sh runs k0h.py first (its output hashed with the date in before/BEFORE.sha256), THEN builds the coder
with gq2.py and runs f3.py (joint, K0, K0s, v4, v4b), then removes the coder.

## The lines, with my odds
(a) K0h is nearer than K0 (absolute window-median error) on more than half of the judged arms.
    KILL: farther on more than half. Odds that it holds: .65 (K0s, with the real weights, is nearer on 14 of these
    16 judged arms; the synthetic draw has no clipping bias and another rounding realisation).
(b) K0h is within 5 points of K0s (window medians) on at least two thirds of the judged arms. Odds: .5. Where I
    expect it to miss: Llama (outlier windows) and the 0.6B's 3-bit GPTQ if the clipping bias matters.
(c) K0h orders the coder options of one model (independent GPTQ 3 bits, 4 bits, rounding 3 and 4 bits; pairs of arms
    of different options, by the mean KL over windows) as the measured joints do.
    KILL: a pair that K0h inverts and that K0s with the real weights orders right. Odds of no kill: .6. Known
    beforehand: on the 0.6B, K0 inverts q_g3i against q_r4x1.53 (.49 against .59 for joints .75 and .58) and K0s is
    nearly tied there (.564 against .570).
(d) The cost, counted honestly: seconds of K0h (Hessian passes, factorisations, draw, clean pass, recursion; printed
    by k0h.py) against the encoder's whole time (gq2.py, from the logs: 98 s SmolLM2, 133 to 211 s the 0.6B, 288 s
    Llama, measured tonight) plus one assembled pass. My expectation, odds .7: for THIS encoder K0h is NOT cheaper,
    because the Hessian passes are most of gq2's time and K0h then needs a clean pass and a recursion where the
    direct measure needs one assembled pass; the saving is the column loop only. Whether it is cheaper for a dear
    encoder (a lattice search) is not measured here.
Blind part: lines (a) and (b) on the two new arms alone are reported first; two arms cannot decide a line of
"more than half" with any strength, and I say so before seeing them.

## Conduct
GPU under encoder-law/GPU-BUSY, taken for one arm (or one build with its joint) and released between arms; 5,400 s
allowed under the lock; nothing starts that could not end by 08:50. Order: one rounding arm as the smoke of k0h.py,
the two blind arms, then the known arms (GPTQ first, Llama's last), then the two set-aside arms. Cuts in CUT-BEFORE.
