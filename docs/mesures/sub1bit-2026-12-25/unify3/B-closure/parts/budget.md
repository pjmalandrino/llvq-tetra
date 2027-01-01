## 3. Error budget

Setting for the four statements: a closure of the form x_(l+1) = g_l x_l + S_l, x_0 = 0, K = lam x_N (x is R or T; one
option a block, g_l and S_l depend on the option of block l only). Then x_N = sum_l c_l, c_l = S_l prod_(j>l) g_j.
v_l = c_l / x_N: the share of the final gap BORN at block l (sum 1). w_j = sum_(l<j) v_l: the share that CROSSED block j.
Lbar = sum_j w_j: the mean number of blocks crossed (M2's path length).

(E1) THEOREM (level; elementary, M2's T4 completed with the sources).
    d ln K = d ln lam + sum_j w_j d ln g_j + sum_l v_l d ln S_l.
  A common relative error delta on the gains moves the level by Lbar delta; independent errors of standard deviation
  s_g by s_g sqrt(sum w_j^2); a common error on the sources by itself; independent errors s_S by s_S sqrt(sum v_l^2).
  Proof: differentiate the product. Hypothesis: the closure's form (gains and sources not functions of the state).

(E2) THEOREM (ranking, one group changed). For two candidates c, c' equal outside block m,
    K(c') - K(c) = lam prod_(j>m) g_j x [ dS_m + dg_m x_m ],      x_m the state ENTERING block m.
  So the ORDER of c and c' is the sign of the local number D_m = dS_m + dg_m x_m. Every gain after m, the readout
  constant, every source after m drop out of the order, whatever their error. The gains before m enter through x_m
  only, with the weight beta_m = dg_m x_m / D_m (the transmission share of the difference); if x_m is read on the
  existing compressed model (one pass of the anchor), they drop out too.
  Proof: x_N is affine in (S_m, g_m) with the common positive factor prod_(j>m) g_j.
  Corollary (when the plain sum's order is right): the plain sum orders by dS_m alone; it agrees with the closure
  iff dg_m x_m does not outweigh dS_m with the opposite sign, that is iff beta_m is outside (1, infinity) U
  (-infinity, 0) ... in one line: iff |dg_m| x_m < |dS_m| or the two have the same sign.

(E3) THEOREM (tolerance). With relative errors e_S on dS_m, e_g on dg_m, e_x on x_m, the predicted order is right iff
    (1 - beta_m) e_S + beta_m (e_g + e_x + e_g e_x) > -1,   in particular whenever that sum is under 1 in size.
  A relative error of 100 % on the local difference is tolerated, where the LEVEL at 15 % needs the common gain error
  under 15 % / Lbar. The ratio of the two tolerances is Lbar / .15 for the gains: 35 to 80.
  What does NOT cancel: an error that differs between the two terms of D_m (e_S against e_g), and the one thing the
  scalar form assumes away, that the new source and the inherited gap are carried to the output by the SAME factor.

(E4) STATEMENT OF WHAT IS NOT A THEOREM. Past block m the fresh source dS_m and the transmitted gap dg_m x_m are two
  different vectors; their downstream factors differ by the direction. Measured size: M2's spread of single KL over
  q x Gamma (interquartile ratio 2.2 to 2.7), and section 5 here. The order of a one-group difference is safe against
  common errors of any size and exposed to this ratio.
