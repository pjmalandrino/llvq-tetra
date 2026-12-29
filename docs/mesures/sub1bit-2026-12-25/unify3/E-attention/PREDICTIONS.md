# Lead E (attention): sealed predictions

Written before any array that could decide them was opened. What I had seen when writing: the texts of COMMON.md,
unify2/SYNTHESIS.md, DOSSIER.md, M1/NOTE.md sections 1, 2.1, 3, 4, 5 (so: attention containers kappa .42 to .59, chi .84, .90,
.78; mean of the stored attention maps' spectra .700 and .746, their quantiles; "GPTQ's attention has kappa of both signs
-.028 to +.033"), journal points 208 to 212, 226, 227, the code of `rot/fit.py`, `rot/base.py`, `carto.py` (the builder),
the first five lines of `theory10/v5/d_cvr.csv`, and the NAMES AND SHAPES (no values) of the arrays in
`duel/windows/pred_q_n0.5.npz`, `truth_q_n0.5.npz`, `theory10/swap/windows/q_n0.5_Q.npz`. No stored map, no coded
weight, no per-group value of an attention group had been opened.

Notation. D: width of the stream. Ohat: the coded output matrix of an attention group, r its rank, U its column space,
Pi the orthogonal projector on U. G, I, Ghat = G + I, kappa, D_k = |I|^2/|G|^2, Y as in the synthesis (token weights
1/|h|^2, position 0 out). a = |(1 - Pi) G|^2 / |G|^2: the RANGE DEFICIT, the share of the original response outside U.
u_ts = lhat_ts - l_ts: the coder's error on the attention logits of a row t; osc_t(u) = max_s u_ts - min_s u_ts.

## E1. The range theorem on the stored maps (needs: arrays on disk only)
Theorem behind it (proved in the note): a coded group always writes in U, so (1 - Pi) I = -(1 - Pi) G exactly, and
the ridge map of `rot/fit.py` (scalar ridge) satisfies (1 - Pi) P = (1 - Pi) S (S + lam)^-1, S the Gram of G.
Objects: `rot/fit/one1.pt` (Zp of the attention groups k = 2, 4, .., 54, P = -Zp) and the coded `o` of
`theory7a/w/Q06/<block>.attn.product.safetensors` (the weights that fit used).
- E1a. rank of the coded o = 372 in every block (computed from the budget: 1.0 x 1024 x 2048 x 24 / (44 x 3072)),
  within 2. Kill: a rank of 1,000 or more (then the theorem has no object and E1b to E1d are void, said so).
- E1b. With W an orthonormal basis of the orthogonal complement of U (652 columns), C = W' P W is SYMMETRIC:
  |C - C'|_F / |C + C'|_F <= .01 in every attention group. Kill: above .05 in more than 2 groups of 27.
- E1c. Control, same index for the compression of P to U itself: at least 10 times larger (median over groups); and
  for the MLP map of the same block compressed on the same complement: above .05 (median). Kill: either control
  as symmetric as E1b (then E1b tests nothing).
- E1d. Eigenvalues of the symmetric C are in [-.01, 1.01] and their mean is at least .85 (median over groups); the
  mean eigenvalue of the compression to U is at most .40. Kill: mean on the complement under .75.
  (Constrained in part by the known mean .700 of the whole spectrum: said.)

## E2. Sign of the lost response of attention under rounding (needs: arrays on disk, `theory10/direction/d/`)
Derived (note, section on the pattern): an unbiased error on q and k moves the pattern through two mechanisms of
OPPOSITE signs (a flatter pattern averages the gap more: lost response; a flatter saturated row is more susceptible:
gained response), where the MLP has one sign. Lines, on the rounding arms stored there with attention groups
(0.6B rounding 3 bits, 1.7B rounding 4 bits):
- E2a. kappa of attention is negative in 20 to 80 % of the attention groups of each arm, while it is positive in at
  least 90 % of the MLP groups. Kill: attention positive in more than 90 % of its groups on both arms.
- E2b. the median |kappa| of attention is under .03 on both arms (no class effect: not a projection). Kill: above .06.
If the arrays hold no attention kappa for these arms: void, said so.

## E3. The range deficit is the larger part of an attention container's lost response (needs: a pass of the original
## 0.6B and of the coded groups on disk, CPU, 8 train windows of 512; the 1.0 b/w container of `theory7a/w/Q06`,
## assembled as in `rot/fit.py`: block 0's attention original, position 0 restored)
- E3a (gate, exact). |(1 - Pi) Ghat|^2 / |G|^2 < 1e-6 in every attention group.
- E3b. median over the 27 attention groups of a / kappa is in [.70, 1.15]; a >= .6 kappa in at least 22 groups.
  Kill: median under .50 or above 1.19.
- E3c (from the ORIGINAL alone). With U* the span of the top r eigenvectors of the Gram of the ORIGINAL attention's
  clean output (builder's token weights), a* = |(1 - Pi*) G|^2/|G|^2: a >= a* in at least 22 groups of 27 (the coded
  factors add noise directions), Spearman rank of a* against a over groups at least .70, median of a - a* in
  [0, .15]. Kill: rank under .50, or a < a* in more than 9 groups.
- E3d (can it be tabulated without the true gap). Same a with G computed for a SYNTHETIC gap (each token's true gap
  replaced by a random vector of the same norm, orthogonal to the stream, redrawn at each group): I predict it does
  NOT tabulate: median |a_synth - a| > .10, with a_synth > a in at least 20 groups of 27 (odds .6). Kill of my line:
  median |a_synth - a| <= .05 (then the attention's range deficit IS a table of the original and the rank).

## E4. Regime of the pattern part (same pass)
- E4a (gate, theorem). On every row, TV(Ahat_t, A_t) <= tanh(osc_t(u)/4). One violation above 1e-5 kills the proof.
- E4b. For the 1.0 b/w container at the clean stream, rows t >= 16 of every head of blocks 1 to 27: the share of rows
  whose logit error has an oscillation above pi on the row's effective support (positions holding at least .01 of
  A or of Ahat) is at least 30 %. Kill: under 10 % (then "outside the radius of convergence" is not the regime of
  the coder's pattern error and the note says so). Odds .6.
- E4c (the head-level rotation). Qwen3 normalises q and k per head, so a coder acts on their DIRECTIONS only. For each
  head, the least-squares slope of lhat on l (centred on each row, all s <= t) equals cq x ck within .07 (median over
  the 16 heads x 27 blocks), cq and ck the mean cosines between coded and original normalised queries and keys.
  Kill: median gap above .15.
- E4d (the sink). With position 0 restored, the value path of the original response carries only the mass off the
  sink: over rows, |G^V_t|^2 regressed on (1 - A_t0)^2 has a positive rank correlation, at least .30 pooled over
  heads in at least 20 blocks of 27. Kill: under .10 in more than half the blocks.

## E5. What the split says about a law built on G (same pass)
The exact split I = I_o + I_v + I_pat (writer error on the original hidden field, value error on the original context
means, pattern error; note, result 1). Lines:
- E5a. the pattern part is not a gain deficit along G: its projection index chi_pat = kappa_pat / D_pat is under .5
  in at least 20 attention groups of 27 (the whole group reads .84). Kill: above .7 in more than half.
- E5b. the two writer parts together (exact linear readouts of ORIGINAL fields, no coded pattern) carry at least half
  of kappa in at least 20 groups of 27. Kill: under a quarter of kappa in more than half the groups.
