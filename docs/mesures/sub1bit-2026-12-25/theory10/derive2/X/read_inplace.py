"""Reader of inplace.npz. usage: read_inplace.py          needs the seal and inplace.npz
                              read_inplace.py synth    planted truths, no real array is opened
Statistics over the 84 groups, on window means. Brackets: 2.5 and 97.5 %, 4,000 resamplings, of the GROUPS (windows fixed), then of the 16 WINDOWS (groups fixed), the same draws for every price. Verdicts follow LINES.md and read the first bracket."""
import sys, hashlib; from pathlib import Path
import numpy as np; from scipy.stats import rankdata
XD = Path(__file__).resolve().parent; NB = 4000; TOL = 1e-5; KINDS = ("qk", "vo", "mlp"); NAME = dict(qk="q+k", vo="v+o", mlp="MLP"); GROUPS = [(l, q) for l in range(28) for q in KINDS]; KIND = np.array([q for _, q in GROUPS]); NETS = ["REAL", "CUT", "FS", "OWN", "SOLO"]; PR = ("SOLO", "GRAD", "CUTW", "FSW")
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (NB, n))
def rho(x, y):
    """Spearman along the last axis, ties at their mean rank"""
    a, b = (rankdata(v, axis=-1) for v in (x, y)); a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True); return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
def r1(p, t): return 1 - ((t - p) ** 2).sum(-1) / (t ** 2).sum(-1)
def bra(f, *arr):
    """f of the 84 window means -> value, bracket over groups, bracket over windows. arr: windows x groups"""
    m = [a.mean(0) for a in arr]; g, w = draws(arr[0].shape[1]), draws(len(arr[0])); q = lambda x: tuple(float(v) for v in np.percentile(x, [2.5, 97.5])); return float(f(*m)), q(f(*[a[g] for a in m])), q(f(*[a[w].mean(1) for a in arr]))
def fm(b, s="+"): return f"{b[0]:{s}.3f} [{b[1][0]:{s}.3f}, {b[1][1]:{s}.3f}] windows [{b[2][0]:{s}.3f}, {b[2][1]:{s}.3f}]"
def side(b): return "HOLDS" if b[1][0] > 0 else "KILLED" if b[1][1] < 0 else "UNDECIDED"
def read(z, old, out=print):
    """old: AutoQuant's S1 at the hand level, R, L on its own windows, 84 numbers each"""
    V = {}; assert [str(x) for x in z["nets"]] == NETS and [str(x) for x in z["groups"]] == [f"{l} {q}" for l, q in GROUPS]; chk = np.abs(z["chk"]); fin = all(np.isfinite(z[k]).all() for k in ("base", "kl", "grad")); V["X0"] = "HOLDS" if fin and (chk < TOL).all() else "FAILS"; out(f"X0 windows {len(z['kl'])}, arrays finite {fin}. Identities, worst window, nat:"); [out(f"   {n}: {x:.1e}") for n, x in zip(z["chk_names"], chk.max(0))]; out(f"X0 {V['X0']}")
    if V["X0"] == "FAILS": out("nothing below is read"); return V
    B, K = z["base"].mean(-1), z["kl"].astype(np.float64).mean(-1); fall = lambda n: B[:, [NETS.index(n)]] - K[:, NETS.index(n)]; T = fall("REAL"); own = fall("OWN"); Q = dict(SOLO=K[:, 4], GRAD=z["grad"], CUTW=fall("CUT"), FSW=fall("FS")); Q["GRAD - SOLO"] = Q["GRAD"] - Q["SOLO"]
    out("every group coded, loss, nat: " + ", ".join(f"{n} {b:.3f}" for n, b in zip(NETS, B.mean(0))) + f"\nsum over the 84 groups, nat: TRUE {T.sum(1).mean():.3f}, " + ", ".join(f"{n} {q.sum(1).mean():.3f}" for n, q in Q.items()) + f"\ngroups with TRUE at or under 0: {int((T.mean(0) <= 0).sum())} of 84 (" + ", ".join(f"{NAME[k]} {int((T.mean(0)[KIND == k] <= 0).sum())}" for k in KINDS) + ")")
    out("Every bracket: 84 groups resampled, then `windows`: 16 windows resampled\nSpearman with TRUE, and R1 = 1 - sum (TRUE - P)^2 / sum TRUE^2, no fitted scale")
    for n in Q: out(f"  {n:11s} Spearman {fm(bra(rho, Q[n], T), '')}   R1 {fm(bra(r1, Q[n], T))}")
    D = lambda f, a, b: bra(lambda x, y, t: f(x, t) - f(y, t), Q[a], Q[b], T); out("VERDICTS\n  X1  the bar: the lines SOLO and GRAD above. No verdict")
    for x, b, w in (("X2", "SOLO", "the structure-only price ranks better than the isolated one"), ("X3", "GRAD", "better than AutoQuant's gradient"), ("X4", "FSW", "better than the fixed sources")): d = D(rho, "CUTW", b); V[x] = side(d); out(f"  {x}  {w}: Spearman(CUTW) - Spearman({b}) {fm(d)}: {V[x]}")
    out("REPORTED, no verdict\n  the same differences in R1: " + "; ".join(f"CUTW - {b} {fm(D(r1, 'CUTW', b))}" for b in ("SOLO", "GRAD", "FSW")) + f"\n  GRAD - SOLO is the second-order value of TRUE when L is quadratic in the errors. Its Spearman minus that of GRAD {fm(D(rho, 'GRAD - SOLO', 'GRAD'))}, of SOLO {fm(D(rho, 'GRAD - SOLO', 'SOLO'))}, of CUTW {fm(D(rho, 'GRAD - SOLO', 'CUTW'))}")
    out("  by kind, 28 groups each: Spearman with TRUE, then R1")
    for k in KINDS: m = KIND == k; out(f"    {NAME[k]:4s} sum TRUE {T[:, m].sum(1).mean():+.3f} | " + " | ".join(f"{n} {fm(bra(rho, q[:, m], T[:, m]))} R1 {r1(q[:, m].mean(0), T[:, m].mean(0)):+.2f}" for n, q in Q.items()))
    s = Q["SOLO"].mean(0); r = T.mean(0) / s; out(f"  rho = TRUE / SOLO, range {r.min():+.2f} (block {GROUPS[r.argmin()][0]} {NAME[KIND[r.argmin()]]}) to {r.max():+.2f} (block {GROUPS[r.argmax()][0]} {NAME[KIND[r.argmax()]]}); " + ", ".join(f"{NAME[k]} median {np.median(r[KIND == k]):+.2f}, {r[KIND == k].min():+.2f} to {r[KIND == k].max():+.2f}" for k in KINDS))
    F = lambda p, s_, t: rho(p / s_, t / s_)
    for n in ("CUTW", "FSW", "GRAD"): out(f"    Spearman of rho with {n} / SOLO {fm(bra(F, Q[n], Q['SOLO'], T))}; inside kinds " + ", ".join(f"{NAME[k]} {F(Q[n].mean(0)[KIND == k], s[KIND == k], T.mean(0)[KIND == k]):+.2f}" for k in KINDS))
    e = np.abs(Q["GRAD"].mean(0) - T.mean(0)); out("  the 10 groups where GRAD is furthest from TRUE, nat\n    group        TRUE     GRAD     SOLO     CUTW      FSW  GRAD-SOLO"); [out(f"    {GROUPS[i][0]:2d} {NAME[KIND[i]]:4s} " + " ".join(f"{x[i]:+8.4f}" for x in [T.mean(0)] + [Q[n].mean(0) for n in Q])) for i in np.argsort(-e)[:10]]
    out(f"  TRUE under the container's own first position against TRUE: Spearman {rho(own.mean(0), T.mean(0)):.4f}, largest gap {np.abs(own - T).mean(0).max():.1e} nat, sum {own.sum(1).mean():.3f}")
    out("  AutoQuant's stored prices, OTHER windows (16 of 2,048 tokens), against TRUE and against the same price here: " + "; ".join(f"{n} {rho(old[n], T.mean(0)):.3f}" + (f" and {rho(old[n], Q[m].mean(0)):.3f}" if m else "") for n, m in (("S1", "SOLO"), ("R", "GRAD"), ("L", None)))); return V
def synth():
    good = True
    def make(cutw=.1, fsw=.6, solo=.6, grad=.3, W=16, chk=0., nan=False, quad=False):
        """TRUE is drawn; a price is TRUE times exp(noise x N): the number is the noise"""
        g = np.random.default_rng(4); t = np.exp(g.standard_normal(84)) * .01; p = lambda s: t * np.exp(s * g.standard_normal(84)); s = p(solo); q = dict(CUT=p(cutw), FS=p(fsw)); r = p(grad) if not quad else t + s; w = 1 + .05 * g.standard_normal((W, 1)); B = np.array([1., 1.2, 3., 1.])[None] * w; K = np.stack([B[:, [i]] - x * w for i, x in enumerate((t, q["CUT"], q["FS"], t))] + [s * w], 1); e = lambda x: np.repeat(x[..., None], 4, -1); z = dict(nets=NETS, groups=[f"{l} {q}" for l, q in GROUPS], base=e(B), kl=e(K), grad=r * w, chk=np.full((W, 3), chk), chk_names=["a", "b", "c"])
        if nan: z["kl"][2, 1, 5, 0] = np.nan
        return z, dict(S1=s, R=r, L=q["FS"])
    ok_ = {"X0": "HOLDS", "X2": "HOLDS", "X3": "HOLDS", "X4": "HOLDS"}
    for nm, kw, want in (("CUTW the best price", {}, ok_), ("SOLO as good as CUTW", dict(solo=.1), ok_ | {"X2": "UNDECIDED"}), ("GRAD better than CUTW", dict(cutw=.8, grad=.05), {"X3": "KILLED"}), ("SOLO and FS better than CUTW", dict(cutw=1.5, solo=.05, fsw=.05), {"X2": "KILLED", "X4": "KILLED"}), ("L quadratic: GRAD = TRUE + SOLO", dict(quad=True), {"X0": "HOLDS"}), ("planted fault: an identity at 1e-4", dict(chk=1e-4), {"X0": "FAILS"}), ("planted fault: a value not finite", dict(nan=True), {"X0": "FAILS"})):
        t = []; z, old = make(**kw); V = read(z, old, t.append); ok = all(V.get(k) == v for k, v in want.items()) and (V["X0"] == "HOLDS" or len(V) == 1)
        if kw.get("quad"): l = [x for x in t if x.startswith("  GRAD - SOLO")][0]; ok &= "Spearman 1.000" in l and "R1 +1.000" in l
        good &= ok; print("ok  " if ok else "FAIL", nm, "|", V)
        if not kw: print("  full print of this case:"); [print("   ", y) for x in t for y in x.split("\n")]
    x = np.array([[1., 2, 2, 5]]); ok = abs(rho(x, np.array([[1., 3, 2, 4]]))[0] - .9486832980505138) < 1e-12 and r1(np.zeros(3), np.ones(3)) == 0 and r1(np.ones(3), np.ones(3)) == 1; good &= ok; print("ok  " if ok else "FAIL", "Spearman with a tie, R1 of the zero price and of the exact one"); print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    sys.dont_write_bytecode = True; import inplace as ip; ip.check_seal(); z = dict(np.load(XD / "inplace.npz")); assert str(z["code"]) == ip.CODE() and str(z["lot_sha"]) == ip.sha(ip.VD / "lot2.json"), "the arrays do not belong together"; s = np.load(ip.AQ / "s1.npz"); read(z, dict(S1=s["kl"][np.arange(84), s["hand"]].mean(-1), R=np.load(ip.AQ / "R.npz")["R"].mean(2).ravel(), L=np.load(ip.AQ / "L.npz")["L"].mean(2).ravel()))
