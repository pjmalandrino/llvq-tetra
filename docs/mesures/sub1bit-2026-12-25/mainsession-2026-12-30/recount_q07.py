import numpy as np, json, sys
T = sys.argv[1]; WQ = np.full(4, .25); sg = np.array([1, -1, -1, 1.])
L = lambda s: np.load(f"{T}/{s}.npz")
def terms(z, n=None):
    O = z["O"][:, :, :n]; K = z["K"][:, :, :n]; o = np.tensordot(WQ, O, (0, 1)); C = np.tensordot(sg, K, (0, 1))[..., 0]
    return dict(C=C, GN=o[..., 0], NL=o[..., 1], A0=z["A"][:, :n])
R = L("ra12-A"); ids = [str(x) for x in R["ids"]]; r = terms(R)
m = {k: v.mean(1) for k, v in r.items()}; se = {k: v.std(1, ddof=1) / np.sqrt(v.shape[1]) for k, v in r.items()}
gap = (r["GN"] + r["NL"] - r["C"]); gm = gap.mean(1); gse = gap.std(1, ddof=1) / np.sqrt(32)
r1 = lambda p, x: 1 - ((p - x) ** 2).sum() / (x ** 2).sum()
print("panel      C      GN      NL      A0     gap  (1e-3 nat)   C-NL   seC")
for i, d in enumerate(ids): print(f"{d:6s} " + " ".join(f"{1e3*v:7.2f}" for v in (m['C'][i], m['GN'][i], m['NL'][i], m['A0'][i], gm[i])) + f"   {1e3*(m['C'][i]-m['NL'][i]):7.2f} {1e3*se['C'][i]:6.2f}")
def scores(keep, tag):
    x = m["C"][keep]; print(f"{tag:22s} GN {r1(m['GN'][keep], x):+.3f}  NL {r1(m['NL'][keep], x):+.3f}  A0+NL {r1((m['A0']+m['NL'])[keep], x):+.3f}  A0 {r1(m['A0'][keep], x):+.3f}  n={keep.sum()}")
al = np.ones(12, bool); q07 = np.array([d.startswith("q07") for d in ids]); q07h = np.array([d == "q07h" for d in ids])
scores(al, "12 panels"); scores(~q07h, "without q07h"); scores(~q07, "without both q07")
e = (m["C"] - m["NL"]) ** 2; print("share of NL-alone squared error in q07 panels: %.3f" % (e[q07].sum() / e.sum()), "| share of sum C^2 in q07: %.3f" % ((m["C"][q07] ** 2).sum() / (m["C"] ** 2).sum()))
e2 = (m["C"] - m["A0"] - m["NL"]) ** 2; print("share of A0+NL squared error in q07: %.3f" % (e2[q07].sum() / e2.sum()))
print("q07: C - NL =", (1e3 * (m["C"] - m["NL"])[q07]).round(2), " GN =", (1e3 * m["GN"][q07]).round(2), " closure gap =", (1e3 * gm[q07]).round(2), "+-", (1e3 * gse[q07]).round(2))
# leave one quadruplet out, for every quadruplet
qs = sorted({d[:3] for d in ids})
print("leave one quadruplet out, NL-alone R1:", {q: round(float(r1(m['NL'][[not d.startswith(q) for d in ids]], m['C'][[not d.startswith(q) for d in ids]])), 2) for q in qs})
# K0 rescale on 8 windows
M, K = L("rm-A"), L("rk-A"); r8, m8, k8 = terms(R, 8), terms(M, 8), terms(K, 8)
cos2 = lambda p, x: (p @ x) ** 2 / ((p @ p) * (x @ x)) * np.sign(p @ x)
x = r8["NL"].mean(1); print("NL best-scale R1: K0 %.3f  map %.3f" % (cos2(k8["NL"].mean(1), x), cos2(m8["NL"].mean(1), x)))
g = np.random.default_rng(20261230); d = []
for i in g.integers(0, 8, (4000, 8)):
    x = r8["NL"][:, i].mean(1); d.append(cos2(m8["NL"][:, i].mean(1), x) - cos2(k8["NL"][:, i].mean(1), x))
print("bootstrap, map minus K0 after best scale:", np.percentile(d, [2.5, 97.5]).round(2), "share > 0: %.2f" % (np.array(d) > 0).mean())
kq = np.array([d_.startswith("q07") for d_ in ids]); xk = r8["NL"].mean(1)
print("same without q07: K0 %.3f map %.3f" % (cos2(k8["NL"].mean(1)[~kq], xk[~kq]), cos2(m8["NL"].mean(1)[~kq], xk[~kq])))
S = json.load(open(f"{T}/sets.json")); print(type(S), list(S)[:8] if isinstance(S, dict) else len(S))
