# A-weights: predictions sealed before any deciding array is read (unify3, 2026-12-28)

Author: the mathematician of lead A (the lost response from the weights). Written from the theory alone.

## What I had seen when this file was hashed
- The texts: `unify3/COMMON.md`, `unify2/SYNTHESIS.md`, `unify2/DOSSIER.md`, `unify2/M1/NOTE.md`, `unify2/M3/NOTE.md`,
  journal points 210 to 212 and 249 to 253, the scripts `theory10/direction/{kder,dread,ank,gq2,jet,ids}.py`.
- Numbers: the MEDIANS over MLPs quoted in those texts (containers: kappa .321, .500, .330; mask part .266, .502,
  .279; lambda_kept .063, .053, .070; delta_down -.002, -.027, -.005; rounding and GPTQ kappa .002 to .011).
- By accident, seven rows of `theory10/direction/by_block_k.csv` printed by `head` and `grep`: rounding 3 bits,
  blocks 1 to 4, and the 1.0 b/w container, blocks 1 to 3 (kap .359, .417, .412; kp .299, .376, .365; kg .358,
  .427, .419; k2 .270, .325, .334). No other row, no array of `theory10/direction/d/`, no weight file, no Gram.
- No model had been loaded by me. Nothing below had been computed.

## Notation
MLP of block l: F(x) = W_d a(x), a(x) = silu(W_g n(x)) * (W_u n(x)), n the RMS norm with its gain. N hidden, D stream.
Da = a(h + d) - a(h). Sigma = <<Da, Da>> (N x N). C = <<a(h), a(h)>> (N x N, not centred). Token weights 1/|h|^2,
position 0 out. For a coder of the writer, Fhat = (W_d + L) a(x):
  kappa_M = -tr(L M W_d') / tr(W_d M W_d'),  D_M = tr(L M L') / tr(W_d M W_d'),  chi_M = kappa_M / D_M,
with M the metric: F (identity), C (clean Gram), iso (Gram of the first-order change of a along a tangent drawn
uniformly in the complement of h, one draw a token, by a Jacobian-vector product in the ORIGINAL model), real (the
Gram of the first-order change of a along the real inherited gap of an assembled coded model).
"Truth" for a container, 0.6B: the columns of `by_block_k.csv` (32 validation windows of 1,024, real gap, first
order): kp = mask part, kg = with the coded gate and up of the kept neurons, kap = the coded MLP.
My pass: the ORIGINAL Qwen3-0.6B-Base on 8 validation windows of 512, CPU. Blocks 1 to 27.

## Group 1: the predictor against what is on disk (decided tonight)
A1. Deletion, no real gap. kappa_mask in the metric iso against kp, per MLP:
    1.0 b/w: median |error| at most .05 and Spearman rank at least .80.
    .5 b/w: median |error| at most .06 and rank at least .80.
    KILL: median |error| above .08 on either container, or rank under .60 on either. My odds: .55.
A1b. Selection. In the clean metric C the mask part is BELOW kp on at least 20 MLPs of 27, on both containers (the
    mask was chosen on the clean output, so it is smallest in that metric).
    KILL: fewer than 14 of 27 on either. Odds .70.
A2. Readers at first order. lambda_kept computed from the container's coded gate and up weights on the kept
    neurons and the gradient of the original's response energy at the iso reference gap,
    lambda_kept = -[<dW_u, B_u> + <dW_g, B_g>]_kept / <f, f_k>: its median over MLPs is in [.035, .10] on both 0.6B
    containers, and the median |error| against (kg - kp)/(1 - kp) is at most .03.
    KILL: a median outside [.02, .15], or a median |error| above .05. Odds .50.
A3. The three terms assembled with no pass of the coded MLP at a displaced stream,
    kappa_pred = kappa_mask + (1 - kappa_mask) lambda_kept + delta_down (delta_down by the writer formula on the
    shipped down), against kap: median |error| at most .06 (1.0 b/w) and .07 (.5 b/w), rank at least .75.
    KILL: median |error| above .10 on either, or rank under .50. Odds .45.

## Group 2: four perturbations of the writer (down_proj of each MLP), a priori
Design assumed: the sign code fixes the level, eps2_l = D_C of the sign code at MLP l (its relative clean output
error); the three others are tuned at each MLP to the same D_C. Sign code: one least-squares scale for each row of
the stored matrix (each output channel), What = s_c sign(W). Pruning: the smallest entries of the matrix set to
zero. Rank: the plain singular value decomposition of W_d, smallest singular values removed. Noise: independent
Gaussian entries.
B1. Noise. |kappa| at most .01 at every MLP and in every metric. Tomorrow's probe: median |kappa| at most .02.
    KILL: a median |kappa| above .02. Odds .85.
B2. Sign code. kappa_F, median over MLPs, in [.36, .48]. In the metric iso it stays within .08 of kappa_F on at least
    20 MLPs of 27. chi_iso in [.75, 1.15] (median).
    KILL: median kappa_iso outside [.28, .56]. Odds .60.
B3. Pruning. chi_iso at least .90 on 20 MLPs of 27, median in [.95, 1.40].
    KILL: median chi_iso under .80. Odds .60.
B4. Rank truncation. Identities to check the code: chi = 1 and the share of |I|^2 a matrix map of G carries = 1, in
    every response metric (the coded MLP is the original followed by a fixed projector of the stream).
    Prediction: kappa_iso at least 1.2 times D_C on at least 18 MLPs of 27.
    KILL: median kappa_iso / D_C under 1.0. Odds .60.
B5. Order at matched clean error, medians over MLPs in a response metric: kappa_rank above kappa_prune and above
    kappa_sign; the smaller of kappa_prune and kappa_sign above 20 times |kappa_noise|.
    KILL: kappa_rank under both. Odds .50.
B6. One reference Gram is enough. For each of the three structured perturbations, the median over MLPs of
    (largest minus smallest kappa over the response metrics iso, real gap of the 1.0 b/w container, real gap of
    the 3-bit GPTQ arm) is at most .08.
    KILL: above .15 for any of the three. Odds .50.

## What each line needs
A1 to A3: one pass of the original model on CPU, the container weights on disk, `by_block_k.csv`.
B1 to B6 as statements on the PREDICTOR: the same pass; B6 also a walk of two assembled coded models on disk.
B1 to B5 as statements on the PROBE: tomorrow's experiment 2 (the four coded models built and assembled). The
numbers the predictor gives tonight will be sealed in a second file, `PREDICTIONS-EXP2.md`, before any probe.
