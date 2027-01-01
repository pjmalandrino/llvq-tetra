"""Main session's independent recount of the sealed cut24 lines (point values only, own code, no import of read_p)."""
import numpy as np, json
P = "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P/"
r, m = np.load(P + "real.npz"), np.load(P + "map.npz"); quads = json.load(open(P + "quads.json"))
quads = quads["quads"] if isinstance(quads, dict) else quads
first = np.array([q["first"] for q in quads]); pr = first > 1
def parts(z):
    O = z["O"].mean(axis=(1, 2, 3))            # panels x 3: GN, NL, FIXED
    K = z["K"]; C = (K[:, 0] - K[:, 1] - K[:, 2] + K[:, 3]).mean(1)
    return O[:, 0], O[:, 1], O[:, 2], O[:, 1] - O[:, 2], C
G, NL, F, D, C = parts(r); g, nl, f, d, c = parts(m)
R1 = lambda p, x: 1 - ((x - p) ** 2).sum() / (x ** 2).sum()
for lab, s in (("18 without group 1", pr), ("6 with group 1", ~pr), ("all 24", np.ones(24, bool))):
    print(lab, "| P1 R1(DIRECT, NL) %.3f  R1(FIXED, NL) %.3f | P2 R1(map D, real D) %.3f signs %d/%d | P3 R1(map GN+D, C) %.3f  R1(map GN, C) %.3f | R1(map GN, real GN) %.3f | rms 1e-3: C %.2f GN %.2f NL %.2f FIXED %.2f DIRECT %.2f"
          % (R1(D[s], NL[s]), R1(F[s], NL[s]), R1(d[s], D[s]), (d[s] * D[s] > 0).sum(), s.sum(), R1((g + d)[s], C[s]), R1(g[s], C[s]), R1(g[s], G[s]),
             *(1e3 * np.sqrt((x[s] ** 2).mean()) for x in (C, G, NL, F, D))))
print("real: R1(GN + NL, C) primary %.3f ; R1(GN, C) %.3f ; R1(NL, C) %.3f ; R1(DIRECT, C) %.3f" % (R1((G + NL)[pr], C[pr]), R1(G[pr], C[pr]), R1(NL[pr], C[pr]), R1(D[pr], C[pr])))
W = r["K"].shape[2]; Cw = r["K"][:, 0] - r["K"][:, 1] - r["K"][:, 2] + r["K"][:, 3]; se = Cw.std(1, ddof=1) / W ** .5
print("primary: |C| over its window SE, sorted:", np.round(np.sort(np.abs(C[pr]) / se[pr]), 1))
print("primary: DIRECT negative in %d of %d ; sum DIRECT %.2f, sum FIXED %.2f, sum GN %.2f, sum C %.2f (1e-3)" % ((D[pr] < 0).sum(), pr.sum(), 1e3 * D[pr].sum(), 1e3 * F[pr].sum(), 1e3 * G[pr].sum(), 1e3 * C[pr].sum()))
