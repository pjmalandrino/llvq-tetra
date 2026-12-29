# H-curve: sealed predictions (written before any deciding array is read)

Author: the mathematician of lead H-curve, unify3. Written 2026-12-28, hashed with `shasum -a 256`, date from `date`.

## What I had seen when this file was hashed
- COMMON.md; unify2/SYNTHESIS.md lines 1 to 360 and 431 to 783; unify2/DOSSIER.md; CRIT/NOTE.md 1.3 to 1.6, 3.0, 3.1 and
  the toy's listing; journal points 240 to 252 only (NOT 226 to 239).
- Medians over MLPs from those texts: 0.6B containers remove .516 (1.0 b/w) and .773 (.5 b/w) of the neurons, the mask's
  lost response is .266 and .502, the container's .321 and .500; 1.7B at 1.0 b/w: .279 and .330. P above Q by .025 to .044.
- Ratios, never a level: transport over joint 2.7 to 3.0; joint = 1.135 x plain sum on the containers (errors of that
  rule at .6 to .9 b/w: -4.2, +2.5, -.3, -12.3, -4.3, -4.7 %); "8 nat per unit of final relative gap" for containers;
  amplitude kept .663 and .443 on the 0.6B's two containers (1.0 and .5 b/w); Pleias 1.0 b/w joint 1.643 nat.
- I have NOT seen any joint KL of a Qwen3-0.6B or SmolLM2 container, in nat, at any rate. Not opened: journal 226 to 239,
  `theory10/ladder/table.csv`, `theory10/ladder/RESULTS.md`, `theory10/mask/*.out`, `theory10/sat/table.csv`,
  `duel/figure.csv`, the `kl` and `last` fields of `theory10/direction/d/*.npz`, any `windows/*.npz`.
- Of `theory10/direction/by_block_k.csv` I saw the header and its first four data rows (arm q/r3, a rounding arm, columns
  kp = 0, share = 1). I saw no per-block value of a container arm.
- Kept neurons of the 0.6B containers, read in the build logs (description of the containers, no KL): 696, 888, 1128,
  1320 of 3,072 at .5, .6, .75, .9 b/w; 1,488 at 1.0 (from .484). Attention ranks q/k/v/o at .5 b/w: 168/120/120/168.

## Notation
MLP of block k: g = D a(x), a the 3,072 hidden activations, d_i the columns of down. Neuron i's clean write g_i = d_i a_i,
its part of the response to a gap G_i = d_i (a_i(x') - a_i(x)). Removed share p, kept share s = 1 - p.
phi_i = <G_i, G>/|G|^2 (response share, sums to 1), psi_i = <g_i, g>/|g|^2 (clean share, sums to 1), all sums over
tokens of positions 1 onward weighted by 1/|h|^2. THEOREM used: for a pure deletion kappa = sum of phi_i over removed i.

## P1 (arrays on disk only: `theory10/direction/by_block_k.csv`, arms q/c1.0 and q/c0.5, columns kp and share, blocks 1 to 27)
The concentration curve of a block is one curve, so its point at one rate fixes its point at another. One-parameter
form (lognormal Lorenz curve): kappa_mask(p) = Phi(Phi^-1(p) - sigma_k).
Line: sigma_k := Phi^-1(share_k) - Phi^-1(kp_k) read at 1.0 b/w; predicted kp_k(.5 b/w) := Phi(Phi^-1(share_k(.5)) - sigma_k).
- Expected: median signed error (predicted minus read) in [.00, +.06] (the medians of medians give +.031: the true curve
  has a heavier top than a lognormal); median absolute error at most .045; Spearman rank of predicted against read at
  least .85 over the 27 blocks.
- KILL: median absolute error above .060, or rank under .70.
- P1b (same file, arm b/one1, 1.7B at 1.0 b/w), weak: the median of sigma_k over the 27 blocks lies in [.50, .85]
  (0.6B: .665 from the medians). KILL: outside [.40, 1.00].

## P2 (needs ONE pass of the original 0.6B; decided by `by_block_k.csv`, columns kp, arms q/c1.0 and q/c0.5)
The response concentration is a property of the ORIGINAL model: it does not need the assembled model's gap.
Pass: 8 validation windows of 512 tokens (first 8 windows of the bench, cut to 512), CPU. Masks: my own copy of the
builder's rule on those windows (the k neurons of largest |d_i|^2 mean (a_i/|y|)^2, y the stream after the MLP,
positions 1 onward), k = 696 and 1,488. No container file is read. Gap: the first-order gap of the thinned network
itself, carried in forward mode along the pass (v+ = v + J_attn v + D_kept da_kept(v) - g_removed; attention's own
truncation error added as a source, see P3). kappa_pred,k := <G_removed, G>/|G|^2 along that tangent at block k.
- Expected: median over blocks 1 to 27 of |kappa_pred - kp| at most .03 at each of the two rates; Spearman at least .85.
- KILL: median absolute error above .05 at either rate, or rank under .70 at either rate.
- Beside (not a line, known from M1's unweighted means): the clean share removed, sum of psi_i over removed i, is lower
  than kp by .01 to .06 in median.

## P3 (needs the same pass; decided by the measured joint KL of the 0.6B containers at .5, .6, .75, .9, 1.0 b/w)
Procedure frozen here; its numbers will be written in `PREDICTIONS-KL.md` and hashed BEFORE `theory10/ladder/table.csv`
or any file holding a joint KL is opened.
Float twins read on the original alone, block by block, on the clean stream of the pass:
- MLP at rate b: the mask above with k(b) = 696, 888, 1128, 1320, 1488 kept neurons; error e = -(removed neurons' clean
  write). No refit of down, no coding of the kept neurons (both left out, said here).
- Attention at rate b (blocks 1 to 27; block 0's attention stays original, as in the bench): q, k, v each replaced by
  its best rank-r approximation in the metric of its input second moment on the pass's tokens, then o by its best
  rank-r approximation in the metric of its new input's second moment; ranks q and o 168, 216, 264, 312, 360, k and v
  120, 144, 192, 240, 264. No refit of o, no derived metric, no coding of the factors (left out, said here).
- Position 0 carries no error and no gap, as in the bench.
Predictor B (primary), "the plain sum read on the original": S(b) := sum over groups of the second-order KL of that
group's error carried by the ORIGINAL network at first order, (1/2) E_t Var_{p_t}(dz_t), estimated by tangents with
independent random signs a group (2 draws a rate, averaged). KL_B(b) := 1.135 S(b) (the referee's constant, read by
him on the two .5 b/w arms; borrowed, not mine).
Predictor A (secondary), "the first-order thinned network": the tangent of P2 at rate b, added to the final clean
stream, read through the true head: KL_A(b) := E_t KL(p_t || softmax(E N(h_N + v_N(b)))).
Lines, on the five rates, against the measured joint on validation (32 windows of 1,024; mine are 8 of 512, a
subset of positions: a few per cent of sampling difference is expected and is inside the lines):
- SHAPE (the claim of the lead): the four ratios KL_B(b)/KL_B(1.0), b = .5, .6, .75, .9, are each within 15 % of the
  measured ratios. KILL: any of the four off by more than 25 %, or the mean absolute error of the four above 15 %.
- LEVEL: mean absolute error of KL_B on the five rates at most 30 %. KILL (as a level predictor): above 50 %.
- A against B: I expect A to be worse on the level (first order at a gap this large) and to drift with the rate; no line.
My odds: SHAPE holds .55; LEVEL within 30 % .30 (the attention twin is crude and has no refit; second order at this size).

## P4 (needs a model NEVER downloaded and its neurons containers at two rates; not runnable tonight)
On a family never opened, the curve read in one pass of the original (P2's procedure) gives the mask's lost response
of each MLP at both rates with a median absolute error at most .04, and the ratio of the two joint KLs by predictor B
within 20 %. KILL: median absolute error above .07, or the ratio off by more than 35 %.
