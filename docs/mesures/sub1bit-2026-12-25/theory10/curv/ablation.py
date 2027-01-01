"""readout of ADDENDUM-2, written before rk-A.npz exists"""
from analyze_b import *
g = lambda s: np.load(TOP / f"{s}.npz"); R_, M_, K_ = (parts(z["K"], z["O"], z["A"]) for z in map(g, ("ra12-A", "rm-A", "rk-A"))); assert [str(x) for x in g("rk-A")["ids"]] == [str(x) for x in g("ra12-A")["ids"]]
mean8 = lambda P, t: P[t][:, :8].mean(1)
for t in ("C", "GN", "NL", "met", "jac"):
    x = mean8(R_, t); print(f"{t:3s}", " | ".join(f"{n}: r {rr(mean8(y, t), x):+.2f} {ci(rr, y[t][:, :8], R_[t][:, :8]).round(2)} scale {lsq(mean8(y, t), x):+.2f} R1 {r1(mean8(y, t), x):+.2f} {ci(r1, y[t][:, :8], R_[t][:, :8]).round(2)} sign {int((np.sign(mean8(y, t)) == np.sign(x)).sum())} of 12" for n, y in (("map", M_), ("A = 0", K_))))
for t in ("NL", "GN"):
    print(f"map minus K0 on {t}: R1 interval", ci(lambda a, b, c: r1(a, c) - r1(b, c), M_[t][:, :8], K_[t][:, :8], R_[t][:, :8]).round(2), "r interval", ci(lambda a, b, c: rr(a, c) - rr(b, c), M_[t][:, :8], K_[t][:, :8], R_[t][:, :8]).round(2))
print("real NL on all 32 windows as reference: map", round(float(rr(mean8(M_, "NL"), R_["NL"].mean(1))), 2), round(float(r1(mean8(M_, "NL"), R_["NL"].mean(1))), 2), "K0", round(float(rr(mean8(K_, "NL"), R_["NL"].mean(1))), 2), round(float(r1(mean8(K_, "NL"), R_["NL"].mean(1))), 2))
print("mean D real, map, K0", [round(float(y["D"][:, :8].mean()), 3) for y in (R_, M_, K_)], "| K0 closure rms gap / rms C", round(float(np.sqrt((mean8(K_, "gap") ** 2).mean() / (mean8(K_, "C") ** 2).mean())), 3))
print("NL by panel 1e-3: real", (1e3 * mean8(R_, "NL")).round(2).tolist(), "map", (1e3 * mean8(M_, "NL")).round(2).tolist(), "K0", (1e3 * mean8(K_, "NL")).round(2).tolist(), "SE K0", (1e3 * se(K_["NL"])).round(2).tolist())
