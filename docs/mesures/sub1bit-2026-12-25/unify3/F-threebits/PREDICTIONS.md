# F-threebits: sealed predictions (written before any array is opened)

Lead F of unify3: the 2 to 3 bit regime with additive coders. This file is hashed with `shasum -a 256` and dated
with `date` before I open any array under `theory10/`, `duel/`, `tetra4b/` or any model. Notation: unify2/SYNTHESIS.md
part A.1, plus beta_k below.

## What I had seen when this was written (so that "blind" means something)
Text only, no array: unify3/COMMON.md; unify2/SYNTHESIS.md in full; unify2/DOSSIER.md; unify2/M1/NOTE.md in full;
unify2/M2/NOTE.md sections 2 to 5; unify2/CRIT/NOTE.md section 3; journal points 210 to 215, 222, 223, 226, 227, 239,
240, 252; theory10/direction/RESULTS.md, LINES.md, PREDICT-D.md (first 40 lines), dread.py, dres.py, anres.py, an.py
(first 60 lines); theory10/swap/gq2.py (header), a grep of "diag" in swap/*.py; the fiche of the 4B (row scale line),
the paper notes' table 3 and table 8 (Leech at 2 bits/dim: MSE .084 and .078).
Numbers already known to me that touch the lines below, and that the lines therefore do NOT claim as blind:
- direction/RESULTS.md: on q_g3i0 the cross term gap(1) = 2 <d + G, I> is negative on 27 MLPs of 27 and POSITIVE on
  24 attention groups of 27 (20 of 27 on the 1.7B); the first derivative 2 <v, j> does no better than zero there.
- M1 4.2: kappa of MLPs .009 (0.6B rounding 3), .011 (0.6B GPTQ 3), .002 (1.7B rounding 4), .010 (1.7B GPTQ 3);
  "GPTQ's attention has kappa of both signs (-.028 to +.033)".
- M2 section 4: the interaction's net rate A a block is +.015 (independent GPTQ, 0.6B) and -.028 (rounding 3 bits,
  0.6B), pooled energies, another run of the same arms (duel/).
- journal 215: v4 at .88 and v5 at .81 of the true energy after the last group, "no jump", "to block 7".
Not seen: any npz, tables.txt, by_block.csv, by_block_k.csv, tetra4b/*, duel/windows/*, the laws' code.

## Definitions used by the lines
Group k, pooled over the 32 windows with the token weight 1/|h|^2 (dread.py's weight 0, mask 0), blocks 1 to 27.
I_s = e_s - e, u_s = s d + G_s, gap(s) = 2 <u_s, I_s>, ali(s) = 2 <s d, I_s>, gal(s) = 2 <G_s, I_s>.
beta_k: the coefficient of d in the two-regressor least squares of I_1 on (G_1, d), one pair of numbers a group
(I_1 = -kappa'_k G_1 + beta_k d + rest). This is the referee's conjecture C3 at the SCALAR grain (his is with the
D x D map; the Grams on disk do not allow that).
O_k = [gap(1) - gap(-1)]/2 (odd part in the scale of the gap), Ev_k = [gap(1) + gap(-1)]/2.
a_k = <d, G_1>/|d|^2.

## The derivation the lines come from (short; the note has it in full)
T-F1 (THEOREM, first order in a group's weight error, exact in d): for a coder whose weight error is zero-mean and
independent of the inherited gap (rounding to nearest on an unclipped grid, independent GPTQ),
E[2 <d + G, I>] = 0, so E|d+|^2 = |d + G|^2 + E|E(h + d)|^2: the interaction enters the mean energy step ONLY through
the diagonal of the tangent kernel at the displaced stream, s = K(h+d, h+d)/K(h, h). Neither the map P nor the memory
enters. So every systematic sign of gap(1) is SECOND order in the weight error: the mean field
Ebar(x) = (1/2) v(x) m(x), v the variance of the pre-activation (MLP gate) or logit (attention) noise the coder
makes at input x, m a field of the ORIGINAL group (gate curvature write; softmax flattening write).
T-F2 (THEOREM): GPTQ's weight error of a row is delta = -(r/diag U) U, r the rounding errors of the updated weights,
inverse(H) = U'U; so its energy read at an input x is sigma_r^2 |Utilde x|^2, Utilde = diag(U)^-1 U the unit
triangular factor: the squared norm of the INNOVATIONS of x under the calibration's own regression of each
coordinate on the later ones. On the calibration set it is sigma_r^2 sum h_i (h_i the innovation variances), for a
white input sigma_r^2 omega |x|^2 with omega = |Utilde|_F^2/n >= 1. Hence v(x) is constant for rounding and MINIMAL on
the calibration manifold for GPTQ: for GPTQ the mean field has a part EVEN in the scale s of the gap,
(1/2) [v(h + s d) - v(h)] m, which rounding has not; in gap(s) it is ODD (s^3).
Consequences: (i) a coherent share along the gap exists at second order for every additive coder, of relative size
the relative weight error; (ii) for an independently calibrated coder it has an extra part that grows as the stream
leaves the calibration set, odd in s; (iii) M1's conjecture (a shadow of the upstream lost response) is excluded as
the cause of the 3-bit leak: the upstream lost response is .01 and a uniform attenuation of the writers is radial,
which a pre-norm group does not see.

## Lines decided on arrays on disk (theory10/direction/d/*.npz; theory10/swap/windows/q_g3i0_{none,Qcf}.npz)
P1 (3 bits, independent GPTQ, the 0.6B, q_g3i0). C3 at the scalar grain lives in ATTENTION, along d, and is odd in s.
  L1 beta_k > 0 on at least 18 of the 27 attention groups, median in [+.002, +.04].
     KILL: fewer than 14 positive, or median <= 0.
  L2 the positive cross term of attention is along the gap, not a gained response: sum over attention groups of
     ali(1) is positive and at least as large as the sum of gal(1). KILL: sum of ali(1) <= 0.
  L3 parity: sum over attention groups of O_k > 0, and O_k > 0 on at least 16 of 27. KILL: the sum <= 0.
     Contrast: on q_r3 (rounding, v constant) the ratio (sum of O_k)/(sum of |gap(1)_k|) over attention groups is
     under half of q_g3i0's. KILL: rounding's ratio is at least GPTQ's.
  L4 MLPs: the median of beta_k over the 27 MLPs of q_g3i0 is at most +.002 (their coherent term is a lost response,
     which a map on G carries). KILL: median above +.005.
  L5 size against the need: mean over blocks 8 to 27 of the attention's coherent gain shift 2 beta_k (1 + a_k) is in
     [+.004, +.04] a block; the leak of v4 needs .007 to .018 a block (synthesis D2). KILL: under +.003 (then C3 is
     too small even before any map takes its share), or negative.
  L6 the second model: on b_g3i0 (1.7B, same coder) beta_k > 0 on at least 16 of 27 attention groups.
     KILL: fewer than 12.
  L7 rounding has the other sign: on q_r3 the median of beta_k over all 54 groups is in [-.05, -.003].
     KILL: median >= 0. (Expectation from M2's pooled A = -.028, not derived: the sign of the second-order mean
     field is a fact about the model.)
P2 (3 bits, the depth diagnostic of journal 215, key `diag` of q_g3i0_Qcf.npz and q_g3i0_none.npz). If the missing
  term is the off-calibration part, its gain shift goes as the amplitude of the gap, so the leak a block is larger
  where t is larger: Spearman rank correlation between the per-block loss of the law, ln(ratio_k) - ln(ratio_(k+1))
  (sum ratio), and the true t of that block, over blocks 2 to 26, is at least +.30 for v4. KILL: under 0.
  Weak line (both grow with depth); it is here to be written before the array is read.

## Lines that need a run (not decided tonight unless the lock is free)
P3 (GPTQ's error field, 3 bits; needs the ORIGINAL 0.6B on CPU, 8 windows of 512, and my own GPTQ of one matrix).
  For a GPTQ built with gq2.py's rules on the gate matrix of one mid block from the clean inputs of 6 windows:
  on the 2 held-out windows the realised |Delta x|^2 summed over tokens is within [.80, 1.50] of
  sum over rows and columns of (step^2/12) (Utilde x)_i^2 (above 1 = clipping on the fixed grid), and for a white
  input the realised energy over the rounding's is omega = |Utilde|_F^2/n within 15 %.
  KILL: outside [.80, 1.50], or omega off by more than 15 %.
P4 (2 bits and 3 bits, unbiased min-max rounding, MLPs, Qwen3 family; needs a probe pass, any small model).
  kappa = c2 delta with c2 = .18 (from .009 at delta .050 and .002 at delta .011, post hoc), delta = 2.43/(2^b - 1)^2
  times the squared step multiplier. So: 3 bits x1.5: kappa .020, window [.014, .028]; 2 bits: kappa .049, window
  [.035, .080]; and iota at 2 bits in [.60, .95] (the squared-step rule gives .92, saturation lowers it); chi under
  .12: at 2 bits an unbiased coder is still NOT in the lost-response class. KILL: any window missed.
P5 (2 bits, the lattice; needs the sealed 4B's per-group probe readings if tetra4b/ holds them, else the weights).
  A Leech code at 2 bits/dim has a relative weight error .078 to .084 on Gaussian rows. With a least-squares gain
  (centroid class) each matrix shrinks by that share and an MLP loses kappa = lambda_down + lambda_up +
  theta_gate lambda_gate, about .24; with a gain that keeps the norm, half of it, .12; with a row scale trained on
  the KL, between the two. Sealed: the median kappa of the Tetra-coded MLP groups of the 4B is in [.08, .20], and at
  least 8 times the median kappa of its int4 groups. KILL: median under .05 (Tetra is then an unbiased additive
  coder and has no lost response) or above .30.
  In these terms the 4B's bias: K0 at +44 to +54 % is what a lost response near .10 a group gives on the lever of
  the two small models (M2: +21 to +35 % at .01, +185 % at .3 to .5); and v4's own +9 to +14 % has the sign that a
  SEQUENTIALLY calibrated coder forces on every law that reads its error field off the true trajectory (the field
  is at its minimum on the stream it was calibrated on). No number derived for that part.
P6 (3 bits, sequential against independent GPTQ; needs coded weights on disk and a pass). For reader matrices
  (gate, up, q, k, v) the energy ratio s = |E(h + d)|^2/|E(h)|^2 is above 1 under independent calibration and below 1
  under sequential calibration of the same matrix, and the two are tied: s_ind - 1 and 1 - 1/s_seq agree within a
  factor 2 at equal t. KILL: s_seq >= 1 on the reader matrices of the 0.6B. (M2 read block-level e = 1.05 on the
  0.6B and .87 to .90 on SmolLM2: this line is on the reader matrices alone and is not blind for SmolLM2.)
