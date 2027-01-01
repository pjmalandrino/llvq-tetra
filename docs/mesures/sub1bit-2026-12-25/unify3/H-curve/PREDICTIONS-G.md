# H-curve: which half of the plain sum carries the wrong shape, and the single-block damage from the curve (sealed before `hc3.py run q`)

Why: P3's SHAPE line was killed. Against the measured plain sum (not the joint), my S(b) reads 1.21, 1.20, 1.08, .94, .89
at .5, .6, .75, .9, 1.0 b/w (*computed* from `ladder/table.csv` rows "plain sum" at .6, .75, .9 and from C1's errors at
.5 and 1.0). The measured joint over sum is 1.11 to 1.20 on the 0.6B, so the shape error is in the SUM I read on the
original, that is, in my sources.
What I have seen: the totals above; MA's and F's shares; the build logs. NOT seen: any single-group KL
(`ladder/windows/pred_q_n0.6.npz` and `pred_q_n0.9.npz`, field `singles`; `sat/windows/pred_q_n0.75.npz`, field `s`),
any float-twin row of a container map.
Sweep: `hc3.py run q` (sha256 below), the original 0.6B, the same 8 windows, masks, twins and readout as `hc.py`.
S_M(b), S_A(b): the plain sum of the MLP twins alone and of the attention twins alone (2 sign draws each).
g_k: the second-order damage of the pure mask of MLP k alone at .75 b/w, carried by the original at first order.

- G1 (the curve gives the single-block damage, 28 MLPs, .75 b/w): Spearman rank of g_k against the measured single
  KL of the real container's MLP k at least .80; median of g_k over measured in [.5, 1.3]. KILL: rank under .60, or
  the median ratio outside [.33, 2]. Odds .55.
- G2 (the MLP half has the right shape): S_M(b) over the measured sum of the MLP singles, at .6, .75, .9 b/w: largest
  over smallest of the three at most 1.10. KILL: above 1.25. Odds .35, because the pure mask leaves out the coding
  of the kept neurons, whose share of the error should grow with the rate.
- G2' (direction, odds .70): that ratio DEcreases from .6 to .9 b/w (the pure mask is too steep), and it is below 1
  at .9 b/w.
- G3 (the attention twin is the main fault): S_A(b) over the measured sum of the attention singles: largest over
  smallest of the three above 1.25, decreasing with the rate, and above 1.3 at .6 b/w. Odds .70. If it is within
  1.10 the attention twin is NOT the cause and the fault is the MLP curve's.
