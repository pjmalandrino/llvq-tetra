# Frozen before any reading of Pleias by this bench (fit.py sha256 b1e9300e..., constants a = -0.8295, b = 0.2793 fitted on seven Q06 kinds)
Formula: K1 = K0 exp(a + b x). K0: the map's sources carried by the original network (one pass). x: sum over groups of ln(|U|^2/|V|^2), what each compressed group makes of the typical inherited error against the original group (same pass, local).
The numbers for Pleias are written by `fit.py p` into numbers_p.txt from singles and probe only, and hashed BEFORE jt.py p is started.
Two sets of four:
  brief set  neurons, product, rdel, gaus: neurons and product are NOT blind (CONTAMINATION.md);   blind set  rdel, gaus, rdelr, gausr.
R2a (the line). On each set: refuted if the order of the four joints is wrong or two of four fall outside 10 % of the frozen number.
R2b. Mean absolute error of the probe on the blind set is under the rival's (joint/S' of Q06 for the same kind). Otherwise the probe is worth nothing.
R2c (contraction as given): c1 or rho orders the seven joint/S' of Pleias with Spearman at least 0.85. Already refuted on Q06 (0.39); I expect it to fail again.
R2d (found after the fact on Q06, 0.82): |c1|, the distance from an orthogonal projection, orders them with Spearman at least 0.75; refuted under 0.6.
R2e. K0/S' is largest for rdel among the six non-mirror kinds, and smallest or second smallest for gaus. (Lost signal is coherent, noise is not.)
R2f. Refit lowers the joint at equal map for noise by 10 % or more, and for deletion by 5 % or more.
My expectation, stated: the probe reads low on Pleias, because the known joints of that model are 1.40 and 1.30 S' where the 0.6B has 1.10 and 1.15 and its K0/S' is larger too.
