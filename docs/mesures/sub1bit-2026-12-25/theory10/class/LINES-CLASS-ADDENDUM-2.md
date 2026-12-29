# Addendum 2 to LINES-CLASS.md: a second level, clean error .15, declared PRIMARY for the point of the test

Experiment agent, 2026-12-28, on the coordinator's order received at about 23:28. LINES-CLASS.md (e3ad432d) and
its addendum 1 (9e1bc7d4) are not edited. When this is written NOTHING of this run has been measured or
computed on any model: the pass of the original that collects the statistics has not started (the GPU is not
free), no candidate matrix exists, no prediction of mine exists.

## Why
Relayed by the coordinator: the recipe's author has computed on the original alone (8 windows) that at the sign
code's clean error (about .43 a MLP) the six arms are predicted at 1.3 to 6.1 nat of joint KL and that two of
them (rank cut, sign code) no longer predict text (top-1 agreement .02 and .15). That is far beyond anything
law V1 was scored on, and a choice between destroyed models is not what the compass asks. I have seen those
four numbers through his message and nothing else of that file (`unify3/A-weights/PREDICTIONS-KL.md`, a8e04ff1,
not opened; it will be scored after my measurements: its six level-1 numbers and its lines K1 to K5).

## Level 2
- Clean error tr(L C L') / tr(W C W') = .15 at every MLP of blocks 1 to 26, for the FIVE tunable candidates:
  N noise, P pruning, R SVD rank cut, RA activation-aware rank cut, M neuron deletion, built by the same
  build.py with the fixed target. The sign code has no free level, cannot reach .15, and is absent.
- Same blocks, same windows, same clean Grams (the statistics pass is run once for both levels), same
  predictors (LW, K0, LS beside), same rivals (PS, C-best, C-ext 1.135 and .623), same readouts, SUP and SUPpre.
- Its own prediction file, PREDICT-CLASS_e0.15.md, hashed with `date` before any model containing a perturbed
  matrix of level 2 is run; its measurements refuse to start otherwise.
- Kill lines L1 to L6, and L5b, L5c, L6d, apply to level 2 SEPARATELY, with five candidates:
  L1 at least 4 of 5; L2 Spearman over five at least .8; L3 at least 4 of 5; L4 on 5 of 5 (4 of 5 would be a
  weaker share than the 5 of 6 of the order); L5 over the 10 pairs at the level 1 - .05/10; L6 unchanged.
  With five points a Spearman of .8 allows one adjacent swap (.9) and no more.

## Which level carries the point
Level 2 is the PRIMARY level for L5 and L6 (does the factor joint / plain sum vary across classes beyond the
window noise; does the law from the weights beat the best constant times the plain sum). Level 1 (the sign
code's own error, six candidates) is the STRESS level: its six lines are scored and reported as sealed, and the
first line of RESULTS.md gives the verdict of level 2 first, then level 1's.
This primacy was decided AFTER seeing the author's from-the-weights predictions of level 1 as quoted above,
and BEFORE any measurement or any prediction of mine at either level. It is a choice made with that knowledge
and is to be read so.

## Order of work
One statistics pass; the two candidate sets built on CPU; predictions of level 2 then of level 1 computed on
the original alone; each sealed; measurements of level 2 first, then level 1. Phase 2 of LINES-CLASS.md
(equalised plain sums), if the time allows, is run at level 2, where all five candidates have a free level.
