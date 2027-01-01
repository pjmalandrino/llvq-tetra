# Addendum 1 to LINES-CLASS.md. Frozen before any single-block pass and before any assembled model

Experiment agent, 2026-12-28. LINES-CLASS.md (e3ad432d, hashed 22:39:33) is not edited. When this is written
the pass of the original that collects the statistics has not started (the GPU is not free yet): no number of
this run exists.

1. SUPpre, at the request of the author of SUP relayed by the coordinator. While the single-block passes run,
   a second running tensor a candidate: S_pre = sum over the 26 single runs of (hN_l - hN), hN the final stream
   BEFORE the last norm at the scored positions. SUPpre = mean KL(p || softmax(unembed(norm(hN + S_pre)))),
   per window, stored beside SUP in table.csv. Reason given by its author: on noise (his CPU check, 4 windows)
   the after-norm SUP reads 25 % above K0 because each single's change carries its own renormalisation. The
   after-norm SUP stays; his sealed line on SUP stands as written. SUPpre is an UNSEALED proposal and is
   labelled so wherever it appears.
2. LS, beside LW and computed with it before the seal (declared here because LINES-CLASS.md does not name it):
   the same recursion with the three SCALARS from the weights in place of the map,
   d+ = d + G + f - kappa G + sqrt(D - kappa^2) |G| u, kappa and D of the metric iso, u a unit Gaussian
   direction a token, 2 draws. It asks whether the matrix Q is needed or kappa and D are enough. No line is
   scored on it; its numbers are sealed in PREDICT-CLASS.md with LW's.
