"""Main session's recount of the level decomposition (theory10/derive2/L), own code. UNSEALED reading: the sealed C0 failed on its halving control."""
import numpy as np
L = "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/L/"
so, di, st = (np.load(L + f, allow_pickle=True) for f in ("solo.npz", "diag.npz", "step.npz"))
cols = [str(c) for c in di["cols"]]; I = di["I"]; L1 = so["L1"]; S = so["Ls"][:, 1:].sum(1); gap = L1 - S; g = abs(gap.mean()); D = I[:, 1]
print("cols", cols, "| windows", len(L1), "| level %.4f sum solo %.4f gap %+.4f | gap positive on %d of %d" % (L1.mean(), S.mean(), gap.mean(), (gap > 0).sum(), len(gap)))
d = st["I"][:, :7] - I[:4]
print("halving control, 4 windows, change a window (nat):"); [print("  %-7s" % c, np.round(d[:, j], 4), "mean %+.4f = %.3f of |gap|" % (d[:, j].mean(), abs(d[:, j].mean()) / g)) for j, c in enumerate(cols)]
qa = d[:, cols.index("K_qk")] + d[:, cols.index("K_att")]; print("  K_qk + K_att", np.round(qa, 4), "mean %+.4f = %.3f of |gap|" % (qa.mean(), abs(qa.mean()) / g)); print("  sum of all 7", np.round(d.sum(1), 4), "= %.3f of |gap|" % (abs(d.sum(1).mean()) / g))
rng = np.random.default_rng(20261231); bs = lambda f: np.percentile([f(rng.integers(0, 16, 16)) for _ in range(4000)], [2.5, 97.5])
print("I_D mean %.4f %s ; negative on %d of 16 ; I_D / level %.3f ; I_D / gap %.2f %s" % (D.mean(), np.round(bs(lambda i: D[i].mean()), 3), (D < 0).sum(), D.mean() / L1.mean(), D.mean() / gap.mean(), np.round(bs(lambda i: D[i].mean() / gap[i].mean()), 2)))
print("windows where |gap - I_D| < |gap|: %d of 16" % (np.abs(gap - D) < np.abs(gap)).sum())
G = I[:, 0]; K = I[:, 2:].sum(1); print("level = G %+.3f + D %+.3f + K %+.3f ; I_G / sum solo %.2f ; -I_D / I_G %.3f %s" % (G.mean(), D.mean(), K.mean(), G.mean() / S.mean(), -D.mean() / G.mean(), np.round(bs(lambda i: -D[i].mean() / G[i].mean()), 3)))
print("gap - I_D (= gap_G + gap_K) %.3f ; solo losses: largest five groups" % (gap - D).mean(), np.round(np.sort(so["Ls"][:, 1:].mean(0))[-5:], 3), "at", np.argsort(so["Ls"][:, 1:].mean(0))[-5:] + 1)
J = di["J"][..., 0].mean(0); k = np.arange(len(J)); print("I_D by source group, shape", J.shape, "sum %.3f" % J.sum()); b = lambda m: J[m].sum()
print("  depth: groups 0-7 (blocks 0-3) %.3f | 8-27 %.3f | 28-55 %.3f ; attention (even) %.3f | MLP (odd) %.3f ; negative groups %d of %d" % (b(k < 8), b((k >= 8) & (k < 28)), b(k >= 28), b(k % 2 == 0), b(k % 2 == 1), (J < 0).sum(), (np.abs(J) > 0).sum()))
