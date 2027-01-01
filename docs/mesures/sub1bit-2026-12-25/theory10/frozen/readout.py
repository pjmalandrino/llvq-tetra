"""sealed readout. Window bootstrap 4,000 draws, seed 7, panels fixed. Units 1e-3 nat in tables."""
import json, numpy as np
from pathlib import Path
F = Path(__file__).parent; CV = F.parent / "curv"; NB = 4000; Z1, Z2 = np.load(F / "s1.npz"), np.load(F / "s2.npz"); Z3 = np.load(F / "s3.npz") if (F / "s3.npz").exists() else None; ids = [str(x) for x in Z1["ids"]]; sg = np.array([1, -1, -1, 1.])
W = min(Z1["O"].shape[2], Z2["O"].shape[2]); PARTS = ("NL", "orig", "transport", "direct", "resp")
def terms(z, rich=False): x = z["O"][:, :, :W].mean(3).mean(1); GN, NL, T, O = (x[..., j] for j in ((0, 1, 2, 4) if rich else range(4))); return dict(GN=GN, NL=NL, orig=O, transport=T - O, direct=NL - T, resp=NL - O)      # panel x window
R_, M_ = terms(Z1), terms(Z2); idx = np.random.default_rng(7).integers(0, W, (NB, W)); mn = lambda x: x.mean(1); bt = lambda x: x[:, idx].mean(-1)       # panel x draws
no7 = np.array([not i.startswith("q07") for i in ids]); allp = np.ones(12, bool); small = np.array([i.endswith("s") for i in ids])
r1 = lambda p, x: 1 - ((p - x) ** 2).sum(0) / (x ** 2).sum(0); sgn = lambda p, x: (np.sign(p) == np.sign(x)).sum(0); rms = lambda x: np.sqrt((x ** 2).mean(0))
def rr(p, x): p = p - p.mean(0); x = x - x.mean(0); return (p * x).sum(0) / np.sqrt((p ** 2).sum(0) * (x ** 2).sum(0))
lsq = lambda p, x: (p * x).sum(0) / (p ** 2).sum(0)
def stat(f, *xs, sel=allp, thr=None):
    v = f(*[mn(x)[sel] for x in xs]); lo, hi = np.percentile(f(*[bt(x)[sel] for x in xs]), [2.5, 97.5]); s = "" if thr is None else f" {'HOLDS' if v > thr else 'FAILS'}{', separated' if (lo > thr or hi < thr) else ', not separated'}"; return f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]{s}"
def both(f, *xs, thr=None): return f"12 panels {stat(f, *xs, thr=thr)} | without q07 (10) {stat(f, *xs, sel=no7)}"
def table(name, t, sel=allp):
    print(f"\n== {name}: panel, C, GN, then NL and its parts (window SE), shares |part| / (|orig| + |transport| + |direct|)"); K = np.load(CV / ("ra12-A.npz" if t is R_ else "rm-A.npz"))["K"][:, :, :W, 0]; C = np.tensordot(sg, K, (0, 1)); gap = t["GN"] + t["NL"] - C
    for i in np.where(sel)[0]:
        a = {k: mn(t[k])[i] for k in PARTS}; s = {k: bt(t[k])[i].std() for k in PARTS}; tot = sum(abs(a[k]) for k in ("orig", "transport", "direct")); print(f"  {ids[i]} C {1e3 * C[i].mean():+7.2f} GN {1e3 * mn(t['GN'])[i]:+6.2f} | " + " ".join(f"{k} {1e3 * a[k]:+7.2f}({1e3 * s[k]:.2f})" for k in PARTS) + " | " + " / ".join(f"{abs(a[k]) / tot:.2f}" for k in ("orig", "transport", "direct")) + f" | closure {1e3 * gap[i].mean():+.3f}")
    print(f"  closure GN + NL - C: mean |gap| {1e3 * np.abs(mn(gap)).mean():.3f}, rms gap / rms C {rms(mn(gap)) / rms(mn(C)):.3f}")
print("windows used", W); table("REAL model", R_); table("MAP model", M_)
def lines(R_, M_, tag):
    print(f"\n== LINES, {tag} (point value decides; separated = the window bracket excludes the threshold)")
    print("b1  panels with |resp| > |orig|, real (needs more than 6 of 12):", both(lambda a, b: (np.abs(a) > np.abs(b)).sum(0), R_["resp"], R_["orig"], thr=6))
    print("b2  R1 map resp against real resp > 0:", both(r1, M_["resp"], R_["resp"], thr=0)); print("b3  same sign, resp (needs 9, threshold 8.5):", both(sgn, M_["resp"], R_["resp"], thr=8.5))
    print("b4  R1 of real orig against real NL >= .8:", both(r1, R_["orig"], R_["NL"], thr=.8))
    for n, s in (("small", small), ("half", ~small)): print(f"m5  rms direct - rms transport (1e-3), {n}-context panels ({int(s.sum())}) > 0:", stat(lambda a, b: 1e3 * (rms(a) - rms(b)), R_["direct"], R_["transport"], sel=s, thr=0), "| without q07", stat(lambda a, b: 1e3 * (rms(a) - rms(b)), R_["direct"], R_["transport"], sel=s & no7), "| rms direct, transport", (1e3 * rms(mn(R_["direct"])[s])).round(2), (1e3 * rms(mn(R_["transport"])[s])).round(2))
    print("m6  R1 map orig against real orig > .5:", both(r1, M_["orig"], R_["orig"], thr=.5))
    print("m7  CENTRAL R1 map direct against real direct > 0:", both(r1, M_["direct"], R_["direct"], thr=0)); print("m7  same sign, direct (needs 8, threshold 7.5):", both(sgn, M_["direct"], R_["direct"], thr=7.5))
    print("m9  R1 map transport against real transport > 0:", both(r1, M_["transport"], R_["transport"], thr=0))
    print("x1  R1 of real direct alone against real NL > .3:", both(r1, R_["direct"], R_["NL"], thr=.3)); print("x2  r of real orig with real transport over panels < -.7:", both(rr, R_["orig"], R_["transport"]), "| map", both(rr, M_["orig"], M_["transport"]))
    print("\n== beside: map part against real part: r, scale, R1, sign")
    for k in PARTS: print(f"  {k:9s}", "r", both(rr, M_[k], R_[k]), "\n             scale", both(lsq, M_[k], R_[k]), "\n             R1", both(r1, M_[k], R_[k]), "\n             sign", both(sgn, M_[k], R_[k]))
    print("== beside: each real part alone against real NL: r, R1, sign")
    for k in ("orig", "transport", "direct", "resp"): print(f"  {k:9s}", "r", both(rr, R_[k], R_["NL"]), "R1", both(r1, R_[k], R_["NL"]), "sign", both(sgn, R_[k], R_["NL"]))
    print("   orig + transport:", both(r1, R_["orig"] + R_["transport"], R_["NL"])); print("== rms over panels (1e-3) real | map:", {k: (round(1e3 * float(rms(mn(R_[k]))), 2), round(1e3 * float(rms(mn(M_[k]))), 2)) for k in PARTS})
lines(R_, M_, "PRIMARY, step h = .2 for every part")
R2, M2 = terms(Z1, True), terms(Z2, True); lines(R2, M2, "BESIDE, NL_orig by Richardson from h = .2 and .1 (transport = T minus it); not the verdict")
print("\n== NL_orig by panel (1e-3): h .2 | Richardson, real:", (1e3 * mn(R_["orig"])).round(2).tolist(), (1e3 * mn(R2["orig"])).round(2).tolist(), "map:", (1e3 * mn(M_["orig"])).round(2).tolist(), (1e3 * mn(M2["orig"])).round(2).tolist())
table("q07, REAL", R_, ~no7); table("q07, MAP", M_, ~no7); print("g5 on the sealed windows, largest relative gap real, map:", Z1["g5"].max().round(4), Z2["g5"].max().round(4))
for n, z, o in (("real", Z1, "ra12-A"), ("map", Z2, "rm-A")): old = np.load(CV / f"{o}.npz")["O"][:, :, :W]; print(f"g1 on the sealed windows, {n}: largest node-window gap GN, NL", *(np.abs(z["O"][:, :, :W].mean(3)[..., j] - old[..., j]).max() for j in (0, 1)))
if Z3 is not None:
    x = Z3["O"].mean(3).mean(1); w8 = x.shape[1]; idx = np.random.default_rng(7).integers(0, w8, (NB, w8)); AA, A0, OA, OO = (x[..., j] for j in range(4)); out = (AA + A0 - OA - OO) / 2; cur = (AA - A0 + OA - OO) / 2; dif = AA - OO; real = R_["NL"][:, :w8]
    print("\n== CROSS, first 8 windows (1e-3). <q_A - p, Z_0> and <q_0 - p, Z_A> are diagnostics, not realisable networks; K0 closes poorly (35 %)"); print("panel  N_A  <q_A-p,Z_0>  <q_0-p,Z_A>  N_0  | N_A - N_0 = output + curvature | real NL")
    for i, p in enumerate(ids): print(f"  {p}", " ".join(f"{1e3 * mn(v)[i]:+7.2f}" for v in (AA, A0, OA, OO)), "|", " ".join(f"{1e3 * mn(v)[i]:+7.2f}" for v in (dif, out, cur)), "|", f"{1e3 * mn(real)[i]:+.2f}")
    print("m8  rms curvature term / rms (N_A - N_0) > .5:", both(lambda a, d: rms(a) / rms(d), cur, dif, thr=.5), "| output term:", both(lambda a, d: rms(a) / rms(d), out, dif))
    for n, v in (("N_A", AA), ("<q_A-p,Z_0>", A0), ("<q_0-p,Z_A>", OA), ("N_0", OO)): print(f"  {n:12s} against the real NL: r", both(rr, v, real), "R1", both(r1, v, real), "sign", both(sgn, v, real))
