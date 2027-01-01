# PREDICT-S: stage 1 of wgptq/LINES-SCHUR.md and its addendum 1. Written before any number of the comparison exists.
Seen so far: the gate (held-out KL 1.25812 against 1.25807, PASS), algebra.py on a random case, and for selection A alone the recipe's own solve
at blocks 0, 1 (0, 1 and 3 in a first try with a wrong ridge unit): equal to the recipe's log at five decimals. No S, D1, D10, P or R number.

## Lines, verbatim
 S1 the two selections differ on at least 10 % of the kept neurons, in median over blocks. My odds: .60.
 S2 on held-out windows the block loss after the refit is lower with S than with A by at least 5 % (relative), in
    median over the 28 blocks. My odds: .45.
 S3 (the second reader's line) on the neurons where they differ, switching that one neuron from A's to S's candidate
    lowers the held-out loss after refit in at least 60 % of the cases. My odds: .50.
 DEAD: S3 under 50 % and no mean gain in S2. Then the selector is dropped.
 Control, reported beside: selection D = damping 1 everywhere and damping 10 everywhere (no per-neuron choice), same
    reading: if D does as well as S, the gain is the damping's, not the criterion's.
 S4 selection S (with M) beats selection P on the held-out block loss after refit, by at least 2 % relative in median
    over blocks. My odds: .35. If it does not, whatever gain there is comes from judging after the activation, not
    from anticipating the refit, and the idea reduces to a known heuristic.
 S5 selections S and P both beat R. My odds: .85 (a sanity line).
("My odds" in the lines are the main session's.)

## Pinned choices
- State: GEO2ID_Q06_b1.0 (block stage, before the global stage). Kept neurons: the 1,482 nonzero rows of each block. All 28 blocks.
- Windows of 2,048 tokens of the WikiText-2 TRAIN split, the recipe's permutation (seed 0). Fit: windows 0 to 59 (its 60 fitting windows, 122,820
  tokens; 83 a neuron). 60 to 63: the recipe's holdout, used only to choose ITS ridge. Judged on windows 64 to 79 (16, 32,752 tokens), which no
  step of the recipe has read. Why: the same fitting data as the recipe, and a held-out set four times its own.
- Streams: student = the saved state, teacher = the original model with the stored first position, both as in the recipe.
- Y = the target of the recipe's own refit of down: the ORIGINAL block's output on the teacher stream minus the student's stream after attention
  (so the inherited error is in it). Z and Y of a token are divided by the norm of the original block's output there, mean over tokens. The block
  loss is |Y - Z W|^2 under that weight: the relative error of the block's output, 1 = the output's own energy.
- Position 0: out everywhere in the token term. Blocks 0 and 1 have the recipe's second term, 2,048 one-token sequences at weight 1 (1,844 fit,
  204 held out), in the fit and in the held-out loss; reported also without it. From block 2 on, none (the state is stored).
- Candidates: 0 = the saved code; 1 and 2 = the pinned coder binary (same sha256) on the original rows, H of the 64 calibration windows as the
  recipe takes it, total damping 1 and 10 of the mean diagonal by the wrapper of ktests/recipe_damp.py. A candidate is the (gate, up) pair at one damping.
- Refit: plain least squares, diagonal 1e-9 of the mean for the arithmetic only. The criterion uses the same Gram. The lines are read on it.
  Beside it: the recipe's refit (ridge around the original down, chosen on its four windows), without its dose and without coding down.
- Sweep: one, from A, neurons by ascending index, M updated after each change, inverse recomputed every 200 changes. Ties: the lower damping.
  z^T M z at or under 1e-10 z^T z: G = 0.
- S3: from state A, one neuron switched, down refitted, all others at A. Pooled over blocks, Wilson interval; neurons of one block share the data, so
  the block-by-block rates are given too. The verdict is on the pooled rate.
- P: cos^2(z, z0) with the token weights of the refit (and the one-token term in blocks 0 and 1), z0 = the original gate and up rows on the student's
  stream. R: uniform among the three, numpy default_rng([0, block, 5]). S5 holds if the median relative gain over R is positive for S and for P.
- S over P against damage: Spearman over blocks between (P - S)/P held out and the held-out loss of A with the ORIGINAL down, no refit.
- Extra, not in the lines, no verdict: Sr = S with a ridge of .1 of the recipe's mean diagonal (its usual choice) inside the criterion.
- "Before refit" = the state's own coded down, fitted for A: it favours A by construction.

## My forecast (agent)
| quantity | central | 80 % band | odds of the line |
|---|---|---|---|
| S1, share that differs, median | .45 | .25 to .62 | .97 |
| S2, S against A held out, median | -2.0 % | -4.5 to 0 % | .09 |
| S3, pooled | .80 | .62 to .92 | .92 |
| DEAD | | | .02 |
| D1 against A | +1 % | -2 to +4 % | |
| D10 against A | +5 % | 0 to +12 % | |
| S4, S against P | -1.0 % | -2.5 to 0 % | .15 |
| S5 | | | .90 |
| Spearman, S over P against damage | +.2 | -.3 to +.6 | |
Reason: the block loss is mostly inherited error and deleted neurons, which no choice of code removes; the damped codes cost 30 to 120 % more
distortion, so they win on a minority of neurons and by little each.
