import numpy as np, sys
T = sys.argv[1]
WQ = np.array(eval(sys.argv[2])); sg = np.array(eval(sys.argv[3]))
L = lambda s: np.load(f"{T}/{s}.npz")
R, M, K = L("ra12-A"), L("rm-A"), L("rk-A")
assert [str(x) for x in R["ids"]] == [str(x) for x in M["ids"]] == [str(x) for x in K["ids"]]
def terms(z, n=8):
    o = np.tensordot(WQ, z["O"][:, :, :n], (0, 1)); C = np.tensordot(sg, z["K"][:, :, :n], (0, 1))[..., 0]
    return dict(C=C, GN=o[..., 0], NL=o[..., 1], D=z["K"][:, :, :n, 0].mean(1))
r, m, k = terms(R), terms(M), terms(K)
rr = lambda p, x: np.corrcoef(p, x)[0, 1]; r1 = lambda p, x: 1 - ((p - x) ** 2).sum() / (x ** 2).sum()
for t in ("NL", "GN", "C"):
    x = r[t].mean(1)
    for n, y in (("map", m), ("K0", k)):
        p = y[t].mean(1); print(t, n, "r %.2f R1 %.2f sign %d/12 scale %.2f" % (rr(p, x), r1(p, x), (np.sign(p) == np.sign(x)).sum(), (p * x).sum() / (p * p).sum()))
print("mean D real/map/K0", [round(float(y["D"].mean()), 3) for y in (r, m, k)])
gap = (k["GN"] + k["NL"] - k["C"]).mean(1); print("K0 closure rms gap / rms C", round(float(np.sqrt((gap ** 2).mean() / (k["C"].mean(1) ** 2).mean())), 3))
gr = (r["GN"] + r["NL"] - r["C"]).mean(1); print("real (8 win) closure", round(float(np.sqrt((gr ** 2).mean() / (r["C"].mean(1) ** 2).mean())), 3))
# own bootstrap, another seed
g = np.random.default_rng(20261230); B = 4000; ix = g.integers(0, 8, (B, 8))
d1 = []; dr = []; rk = []
for i in ix:
    x = r["NL"][:, i].mean(1); a = m["NL"][:, i].mean(1); b = k["NL"][:, i].mean(1)
    d1.append(r1(a, x) - r1(b, x)); dr.append(rr(a, x) - rr(b, x)); rk.append(rr(b, x))
pc = lambda v: np.percentile(v, [2.5, 97.5]).round(2)
print("boot NL: R1 diff", pc(d1), "r diff", pc(dr), "K0 r", pc(rk), "share of draws K0 r < .50:", round(float((np.array(rk) < .5).mean()), 2))
# is the K0 size excess a level effect? normalise each by its own mean D
print("rms NL real/map/K0", [round(float(np.sqrt((y['NL'].mean(1) ** 2).mean())), 4) for y in (r, m, k)], "rms C", [round(float(np.sqrt((y['C'].mean(1) ** 2).mean())), 4) for y in (r, m, k)])
print("K0 NL panels beyond 2 SE of zero:", int((np.abs(k["NL"].mean(1)) > 2 * k["NL"].std(1, ddof=1) / np.sqrt(8)).sum()), "| real:", int((np.abs(r["NL"].mean(1)) > 2 * r["NL"].std(1, ddof=1) / np.sqrt(8)).sum()))
