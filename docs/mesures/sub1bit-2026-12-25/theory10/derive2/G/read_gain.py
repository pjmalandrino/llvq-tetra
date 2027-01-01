"""Reader of gain.npz and fit.npz (numpy only for the numbers). usage: read_gain.py          needs the seal, fit.npz, gain.npz and ../F/fixed.npz
                                                                 read_gain.py synth    planted truths, no real array is opened
A window first, then means over the 16 windows. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows; a ratio is a ratio of means. Verdicts follow LINES.md."""
import sys, hashlib; from pathlib import Path
import numpy as np
GD = Path(__file__).resolve().parent; FNPZ = GD.parent / "F/fixed.npz"; NB = 4000; TOL = 1e-5; N = 56
NETS = ["REAL", "FS", "G_one", "G_kind", "G_scalar", "G_chan", "LIN", "G_scalar_shuf"]; GAINS = ["G_one", "G_kind", "G_scalar", "G_chan"]; VERD = ("G_scalar", "LIN")
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (NB, n))
def bra(f, *arr):
    """point, low, high of f(mean over windows of each array)"""
    J = draws(len(arr[0])); return float(f(*[a.mean(0) for a in arr])), *(float(x) for x in np.percentile(f(*[a[J].mean(1) for a in arr]), [2.5, 97.5]))
I_ = lambda x: x; PHI = lambda f, x, r: (f - x) / (f - r); RAT = lambda a, b: a / b
def fm(b, s="+"): return f"{b[0]:{s}.4f} [{b[1]:{s}.4f}, {b[2]:{s}.4f}]"
def level(b): return "HOLDS" if b[1] >= .7 and b[2] <= 1.3 else "KILLED" if b[2] < .3 or b[1] > 1.7 else "PARTIAL"
def output(b): return "REPRODUCES" if b[2] < .10 else "DOES NOT" if b[1] > .50 else "PARTIAL"
def read(z, fx, ft, out=print):
    V = {}; assert [str(v) for v in z["nets"]] == NETS and [str(v) for v in z["models"]] == GAINS; kl = z["kl"]; L = kl.mean(-1); D = z["klR"].mean(-1); W = len(L); fv = [str(v) for v in fx["var"]]
    d = [np.abs(L[:, j] - fx["kl"][:, fv.index(v)].mean(-1)).max() for j, v in enumerate(NETS[:2])]; chk = np.abs(z["chk"]).max(0); fin = all(np.isfinite(z[k]).all() for k in ("kl", "top1", "ce", "klR", "top1R", "chk", "S")) and all(np.isfinite(ft[m]).all() for m in GAINS + ["G_scalar_shuf"])
    V["V0"] = "HOLDS" if fin and max(d) < TOL and (chk < TOL).all() else "FAILS"
    out(f"V0 windows {W}. REAL and FS against F/fixed.npz, worst window {d[0]:.1e} and {d[1]:.1e} nat; " + "; ".join(f"{n}: {x:.1e}" for n, x in zip(z["chk_names"], chk)) + f"; arrays finite: {bool(fin)}: {V['V0']}")
    if V["V0"] == "FAILS": out("nothing below is read"); return V
    out("window | " + " ".join(f"{v:>13s}" for v in NETS) + "   (loss, nat)")
    for w in range(W): out(f"{w:6d} | " + " ".join(f"{x:13.4f}" for x in L[w]))
    R, F = L[:, 0], L[:, 1]; b0 = bra(I_, F - R); out(f"L_FS - L_REAL {fm(b0)} nat"); out("means over windows. L, D = mean KL(REAL || X): nat. phi = (L_FS - L_X) / (L_FS - L_REAL). near: windows where |L_X - L_REAL| < |L_FS - L_REAL| / 4")
    for j, v in enumerate(NETS):
        s = f"  {v:14s} L {fm(bra(I_, L[:, j]), '')}  top-1 with the original {z['top1'][:, j].mean():.4f}  cross-entropy {z['ce'][:, j].mean():.4f}"
        if j: p, q = bra(PHI, F, L[:, j], R), bra(RAT, D[:, j], D[:, 1]); s += f"\n{'':17s}D {fm(bra(I_, D[:, j]), '')}  D / D_FS {fm(q, '')}  top-1 with REAL {z['top1R'][:, j].mean():.4f}"
        if j > 1: near = int((np.abs(L[:, j] - R) < np.abs(F - R) / 4).sum()); s += f"\n{'':17s}phi {fm(p)}  near {near} of {W}"
        out(s)
        if v in VERD: V[v, "loss"], V[v, "output"] = level(p), output(q)
    out("VERDICTS")
    for v in VERD: out(f"  {v:9s} at the level of the loss: {V[v, 'loss']}; outputs of REAL: {V[v, 'output']}")
    c = bra(I_, L[:, 7] - L[:, 4]); V["place"] = "MATTERS" if c[1] > 0 or c[2] < 0 else "NOT SEPARATED"; out(f"  control, L of G_scalar_shuf minus L of G_scalar {fm(c)} nat, positive on {(L[:, 7] > L[:, 4]).sum()} of {W}: placement {V['place']}")
    table(z, ft, out); return V
def table(z, ft, out):
    a = ft["G_scalar"]; ri, ro = ft["r2"], z["r2"]; g = np.arange(N); live = g >= 2; att, early = g % 2 == 0, g // 2 < 14; s = GAINS.index("G_scalar"); c = GAINS.index("G_chan")
    out("GAINS, reported, no verdict. R2: share of the sum of squares of dE, not centred; in = the 8 fit windows, out = the lot, both along the real trajectory. Group 1 reads the clean stream: no gain\ngroup block kind |     a_k  shuffled | R2 in  R2 out | channel in  out | one out  kind out | cos(dE, dF) in  out")
    for k in g[live]: out(f"{k:5d} {k // 2:5d} {'att' if att[k] else 'mlp'}  | {a[k]:+7.4f}  {ft['G_scalar_shuf'][k]:+8.4f} | {ri[s, k]:5.3f}  {ro[s, k]:+6.3f} | {ri[c, k]:10.3f}  {ro[c, k]:+5.3f} | {ro[0, k]:+7.3f}  {ro[1, k]:+7.3f} | {ft['cos'][k]:+14.3f}  {z['cos'][k]:+.3f}")
    out("means over groups | groups |  mean a_k  smallest  largest | R2 in  R2 out  channel in  out")
    for n, m in (("attention, blocks 1-13", att & early), ("attention, blocks 14-27", att & ~early), ("MLP, blocks 1-13", ~att & early), ("MLP, blocks 14-27", ~att & ~early), ("attention", att), ("MLP", ~att), ("blocks 1-13", early), ("blocks 14-27", ~early), ("all", att | ~att)):
        m = m & live; out(f"  {n:24s} {m.sum():3d} | {a[m].mean():+8.4f} {a[m].min():+8.4f} {a[m].max():+8.4f} | {ri[s, m].mean():.3f}  {ro[s, m].mean():+.3f}  {ri[c, m].mean():.3f}  {ro[c, m].mean():+.3f}")
    out(f"  one gain {ft['G_one'][2]:+.4f}; attention {ft['G_kind'][2]:+.4f}, MLP {ft['G_kind'][3]:+.4f}; gains in [-1, 0]: {((a[live] >= -1) & (a[live] <= 0)).sum()} of {live.sum()}")
    T, S = ft["S"].sum(0)[2:], z["S"].sum(0)[2:]
    for n, Q in (("in", T), ("out", S)): out(f"  R2 pooled over groups, sums of squares added, {n}: " + ", ".join(f"{m} {1 - ((Q[..., 2] - 2 * A * Q[..., 1] + A * A * Q[..., 0]).sum() / Q[..., 2].sum()):+.3f}" for m in GAINS for A in [ft[m][2:].reshape(N - 2, -1)]))
def synth():
    good = True; rng = np.random.default_rng(5); C = 8
    def make(phi, dq, W=16, off=0., zero=0., nan=False, shuf=.5, one=False):
        """phi, dq = D / D_FS: planted for G_scalar and LIN"""
        R = 2.5 + .4 * rng.standard_normal(W); gap = 4.7 + .7 * rng.standard_normal(W); p = dict(REAL=1., FS=0., G_one=.4, G_kind=.5, G_scalar=phi[0], G_chan=.9, LIN=phi[1], G_scalar_shuf=phi[0] - shuf); L = np.stack([R + (1 - p[v]) * gap for v in NETS], 1); L[:, 2:] += .1 * rng.standard_normal((W, 6))
        if one: L[:, 4] = R + gap; L[3, 4] -= 16 * .5 * 4.7
        q = dict(REAL=0., FS=1., G_one=.6, G_kind=.5, G_scalar=dq[0], G_chan=.2, LIN=dq[1], G_scalar_shuf=.8); D = np.stack([q[v] * (6 + .5 * rng.standard_normal(W)) for v in NETS], 1); u = rng.gamma(.3, 1, (W, 8, 256)); u /= u.mean(-1, keepdims=True); a = np.r_[0, 0, rng.uniform(-.8, 0, N - 2)]
        f = rng.gamma(1, 1, (W, N, C)); e2 = rng.gamma(1, .05, (W, N, C)); S = np.stack([f, a[None, :, None] * f, a[None, :, None] ** 2 * f + e2], -1); S[:, 1] = 0; S[:, 0] = 0; r = np.full((4, N), np.nan); r[:, 2:] = .8; kind = np.where(np.arange(N) % 2 == 0, -.3, -.5); kind[:2] = 0
        z = dict(nets=np.array(NETS), models=np.array(GAINS), kl=L[..., None] * u, klR=D[..., None] * u, top1=np.full((W, 8, 256), .5), top1R=np.full((W, 8, 256), .5), ce=np.full((W, 8, 256), 4.), chk=np.full((W, 4), zero), chk_names=list("abcd"), S=S, r2=r, cos=np.where(np.arange(N) < 2, np.nan, -.8))
        if nan: z["kl"][2, 6, 7] = np.nan
        return z, dict(var=np.array(["REAL", "FS"]), kl=(L[:, :2] + off)[..., None] * u[:, :2]), dict(G_one=np.r_[0, 0, np.full(N - 2, -.4)], G_kind=kind, G_scalar=a, G_chan=np.repeat(a[:, None], C, 1), G_scalar_shuf=a[::-1].copy(), S=S[:8], r2=r, cos=z["cos"])
    k = lambda *v: dict(zip(((m, t) for m in VERD for t in ("loss", "output")), v))
    for nm, kw, want in (("both models are the real network", dict(phi=(1., 1.), dq=(.03, .04)), dict(V0="HOLDS", place="MATTERS") | k("HOLDS", "REPRODUCES", "HOLDS", "REPRODUCES")), ("right loss, other outputs", dict(phi=(1., 1.), dq=(.7, .3)), k("HOLDS", "DOES NOT", "HOLDS", "PARTIAL")), ("no recovery; first order overshoots", dict(phi=(.1, 2.2), dq=(.9, 1.4), shuf=0.), dict(place="NOT SEPARATED") | k("KILLED", "DOES NOT", "KILLED", "DOES NOT")),
                         ("half recovered; first order loses more than FS", dict(phi=(.5, -.6), dq=(.4, 1.3)), k("PARTIAL", "PARTIAL", "KILLED", "DOES NOT")), ("overshoot to 1.5", dict(phi=(1.5, 1.), dq=(.05, .05)), k("PARTIAL", "REPRODUCES", "HOLDS", "REPRODUCES")), ("the recovery rests on one window", dict(phi=(.5, 1.), dq=(.3, .05), one=True), k("PARTIAL", "PARTIAL", "HOLDS", "REPRODUCES")), ("shuffled gains do better", dict(phi=(.5, 1.), dq=(.3, .05), shuf=-.3), dict(place="MATTERS")),
                         ("planted fault: REAL and FS .001 nat off F", dict(phi=(1., 1.), dq=(.03, .04), off=.001), dict(V0="FAILS")), ("planted fault: gains 0 is not FS", dict(phi=(1., 1.), dq=(.03, .04), zero=1e-3), dict(V0="FAILS")), ("planted fault: one value is not finite", dict(phi=(1., 1.), dq=(.03, .04), nan=True), dict(V0="FAILS"))):
        lines = []; V = read(*make(**kw), lines.append); miss = {x: (V.get(x), v) for x, v in want.items() if V.get(x) != v}; good &= not miss and (V["V0"] == "HOLDS" or len(V) == 1); print("ok  " if not miss else "FAIL", nm, "|", {(" ".join(x) if isinstance(x, tuple) else x): v for x, v in V.items()}, miss or "")
        if nm.startswith("both"): print("  full print of this case:"); [print("   ", y) for x in lines for y in x.split("\n")]
    edge = [level((1, .7, 1.3)) == "HOLDS", level((1, .69, 1.2)) == "PARTIAL", level((.2, .1, .3)) == "PARTIAL", level((.2, .1, .299)) == "KILLED", level((1.8, 1.7, 2)) == "PARTIAL", level((1.8, 1.71, 2)) == "KILLED", output((.05, .01, .1)) == "PARTIAL", output((.05, .01, .099)) == "REPRODUCES", output((.6, .5, .7)) == "PARTIAL", output((.6, .51, .7)) == "DOES NOT"]; good &= all(edge); print("ok  " if all(edge) else "FAIL", "the ten edges of the thresholds")
    print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    sys.dont_write_bytecode = True; import gain; gain.check_seal(); h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); z, ft = dict(np.load(GD / "gain.npz")), dict(np.load(GD / "fit.npz"))
    assert str(z["fixed_sha"]) == h(FNPZ) and str(z["fit_sha"]) == h(GD / "fit.npz") and str(ft["code"]) == gain.CODE(), "gain.npz, fit.npz and fixed.npz do not belong together"; read(z, dict(np.load(FNPZ)), ft)
