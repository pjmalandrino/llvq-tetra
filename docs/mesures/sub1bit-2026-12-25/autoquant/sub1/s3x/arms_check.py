"""Do the summed prices order the three arms already built? Appended to SCOPE. Stored arrays only."""
import s4, json, numpy as np
r, P = s4.r_, s4.P; E = s4.SUB / "build/eval"; F = {n: np.load(E / f"{n}_s0.npz")["F_kl"].reshape(44, -1).mean(1) for n in ("HAND", "S2", "S3", "X")}
idx = {}
for n in ("S2", "S3", "X"):
    t = json.loads((s4.PR / f"alloc_{n}.json").read_text()); x = []
    for row in t:
        for g, k in (("qk", "q"), ("vo", "c"), ("mlp", "n")): x.append([(c["level"][0] if g == "qk" else c["level"]) for c in s4.S.O["levels"][g]].index(row[k]))
    idx[n] = np.array(x)
print("groups S2/S3", (idx["S2"] != idx["S3"]).sum(), "S2/X", (idx["S2"] != idx["X"]).sum())
f = lambda p, x: s4.n0(p)[r, x].sum()
for n, x in idx.items(): print(n, "F minus HAND %+.4f" % (F[n] - F["HAND"]).mean(), "| predicted change", {k: round(float(f(P[k], x) - f(P[k], s4.H)), 4) for k in P})
print("S4 table predicted change", {k: round(float(f(P[k], s4.A["S4"]) - f(P[k], s4.H)), 4) for k in P})
for a, b in (("S2", "HAND"), ("S3", "HAND"), ("X", "HAND"), ("S3", "S2"), ("X", "S2")):
    d = F[a] - F[b]; print(a, b, "%+.4f half-width %.4f" % (d.mean(), 1.96 * d.std(ddof=1) / 44 ** .5))
