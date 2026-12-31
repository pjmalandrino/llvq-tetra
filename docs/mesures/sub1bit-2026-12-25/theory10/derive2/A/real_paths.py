"""Task 4, COMPUTED, POST HOC, from arrays on disk: curv/rw-A.npz (weights) against curv/ra12-A.npz (gate), same 8 panels, same 8 windows, .5 b/w container. Units 1e-3 nat."""
import numpy as np
T = "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/curv/"; w, o = np.load(T + "rw-A.npz"), np.load(T + "ra12-A.npz"); ids = [str(x) for x in w["ids"]]; j = [[str(x) for x in o["ids"]].index(i) for i in ids]
W = 1e3 * w["O"].mean(1)[..., :2]; O = 1e3 * o["O"].mean(1)[j][:, :8, :2]; sg = np.array([1, -1, -1, 1]); Cw = 1e3 * np.tensordot(sg, w["K"][..., 0], (0, 1)); Co = 1e3 * np.tensordot(sg, o["K"][j][:, :, :8, 0], (0, 1))
print("largest |C_w - C_o| a window:", f"{np.abs(Cw - Co).max():.1e}"); rm = lambda x: float(np.sqrt((x ** 2).mean())); n = 8; se = lambda x: x.std(1, ddof=1) / n ** .5
print("panel    C      GN gate/weight      NL gate/weight     NL gap (paired SE)   closure gate/weight")
g = W - O
for i, p in enumerate(ids): print(f"{p}  {Co[i].mean():+6.2f}   {O[i, :, 0].mean():+6.2f} {W[i, :, 0].mean():+6.2f}     {O[i, :, 1].mean():+6.2f} {W[i, :, 1].mean():+6.2f}     {g[i, :, 1].mean():+6.2f} ({se(g[..., 1])[i]:.2f})     {(O[i].sum(-1) - Co[i]).mean():+.2f} {(W[i].sum(-1) - Cw[i]).mean():+.2f}")
def st(O, W): a, b = O.mean(1), W.mean(1); return [f(k) for k in (0, 1) for f in (lambda k: rm(b[:, k] - a[:, k]) / rm(a[:, k]), lambda k: float(np.corrcoef(a[:, k], b[:, k])[0, 1]), lambda k: float(a[:, k] @ b[:, k] / (a[:, k] @ a[:, k])))]
r = np.random.default_rng(0); B = np.array([st(O[:, i], W[:, i]) for i in r.integers(0, n, (4000, n))]); lo, hi = np.percentile(B, [2.5, 97.5], 0)
for n_, v, l, h in zip(("GN rms gap / rms gate", "GN r", "GN slope weight on gate", "NL rms gap / rms gate", "NL r", "NL slope weight on gate"), st(O, W), lo, hi): print(f"{n_:26s} {v:.2f} [{l:.2f}, {h:.2f}]")
a, b = O.mean(1)[:, 1], W.mean(1)[:, 1]; print("rms NL gate", round(rm(a), 2), "weight", round(rm(b), 2), "gap", round(rm(b - a), 2), "| same sign", int((a * b > 0).sum()), "of 8 | rms closure gap gate", round(rm((O.sum(-1) - Co).mean(1)), 2), "weight", round(rm((W.sum(-1) - Cw).mean(1)), 2))
print("panels with |NL gap| > 2 paired SE:", int((np.abs(g[..., 1].mean(1)) > 2 * se(g[..., 1])).sum()), "of 8; identity: NL gap = -(GN gap) + closure difference, rms residual", f"{rm((g.sum(-1) - (W.sum(-1) - Cw) + (O.sum(-1) - Co)).mean(1)):.1e}")
k = [i for i, p in enumerate(ids) if p != "q07h"]; print("without q07h (its closure gap is about as large as its NL gap): NL rms gap / rms gate", round(rm((b - a)[k]) / rm(a[k]), 2), "| GN", round(rm((W - O).mean(1)[k, 0]) / rm(O.mean(1)[k, 0]), 2))
