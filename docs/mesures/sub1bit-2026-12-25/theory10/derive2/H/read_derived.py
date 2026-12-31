"""Reader of derived.npz and fit.npz (numpy only for the numbers). usage: read_derived.py          needs the seal, fit.npz, derived.npz, ../F/fixed.npz, ../G/gain.npz and ../G/fit.npz
                                                                      read_derived.py synth    planted truths, no real array is opened
A window first, then means over the 16 windows. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows; a ratio is a ratio of means. Verdicts follow LINES.md."""
import sys, hashlib; from pathlib import Path
import numpy as np
HD = Path(__file__).resolve().parent; NB = 4000; TOL = 1e-5; N = 56
CONF = ["full", "attn", "mlp", "early", "late"]; PROBES = [f"{d}_{e}" for d in ("ISO", "NAT") for e in ("0.25", "0.5", "1")]; SETS = ["SHR"] + PROBES; NETS = ["REAL", "FS", "TRAJ"] + SETS
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (NB, n))
def bra(f, *arr):
    """point, low, high of f(mean over windows of each array)"""
    J = draws(len(arr[0])); return float(f(*[a.mean(0) for a in arr])), *(float(x) for x in np.percentile(f(*[a[J].mean(1) for a in arr]), [2.5, 97.5]))
I_ = lambda x: x; REL = lambda x, r: (x - r) / r; PHI = lambda f, x, r: (f - x) / (f - r); RAT = lambda a, b: a / b
def fm(b, s="+"): return f"{b[0]:{s}.3f} [{b[1]:{s}.3f}, {b[2]:{s}.3f}]"
def predicts(b): return "PREDICTS" if b[1] >= -.15 and b[2] <= .15 else "FAILS" if b[1] > .30 or b[2] < -.30 else "PARTIAL"
def read(z, fx, gz, ft, out=print):
    V = {}; assert [str(v) for v in z["nets"]] == NETS and [str(v) for v in z["conf"]] == CONF and [str(v) for v in ft["sets"]] == SETS; L = z["kl"].mean(-1); D = z["klR"].mean(-1); W = len(L); fv, gv = [str(v) for v in fx["var"]], [str(v) for v in gz["nets"]]
    d = [np.abs(L[:, 0, j] - r).max() for j, r in enumerate((fx["kl"][:, fv.index("REAL")].mean(-1), fx["kl"][:, fv.index("FS")].mean(-1), gz["kl"][:, gv.index("G_scalar")].mean(-1)))]; chk = np.abs(z["chk"]).max(0)
    fin = all(np.isfinite(z[k]).all() for k in ("kl", "top1", "ce", "klR", "top1R", "chk", "traj")) and np.isfinite(ft["a"]).all() and np.isfinite(ft["measured"][:, 1:]).all(); V["V0"] = "HOLDS" if fin and max(d) < TOL and (chk < TOL).all() else "FAILS"
    out(f"V0 windows {W}. full: REAL and FS against F/fixed.npz, TRAJ against G/gain.npz, worst window {d[0]:.1e}, {d[1]:.1e}, {d[2]:.1e} nat; " + "; ".join(f"{n}: {x:.1e}" for n, x in zip(z["chk_names"], chk)) + f"; arrays finite: {bool(fin)}: {V['V0']}")
    if V["V0"] == "FAILS": out("nothing below is read"); return V
    out("H0, reported, no verdict. L = mean KL(original || network), nat\n  set   |              L_REAL |                L_FS |           L_FS - L_REAL |     L_FS / L_REAL")
    gap = {}
    for i, c in enumerate(CONF): R, F = L[:, i, 0], L[:, i, 1]; gap[c] = bra(I_, F - R); out(f"  {c:5s} | {fm(bra(I_, R), ''):>19s} | {fm(bra(I_, F), ''):>19s} | {fm(gap[c]):>23s} | {fm(bra(RAT, F, R), ''):>19s}")
    out("rel = (L_X - L_REAL) / L_REAL. phi = (L_FS - L_X) / (L_FS - L_REAL). D = mean KL(REAL || X). PREDICTS: bracket of rel inside [-.15, +.15]; FAILS: wholly outside [-.30, +.30]; else PARTIAL")
    for i, c in enumerate(CONF):
        R, F = L[:, i, 0], L[:, i, 1]; easy = predicts(bra(REL, F, R)); V["FS", c] = easy; out(f"{c}" + ("   NOTE: FS, with no gain at all, already PREDICTS here: this set does not test the gains" if easy == "PREDICTS" else ""))
        for j, v in enumerate(NETS):
            s = f"  {v:8s} L {fm(bra(I_, L[:, i, j]), ''):>20s}  top-1 with the original {z['top1'][:, i, j].mean():.3f}  cross-entropy {z['ce'][:, i, j].mean():.3f}"
            if j: q = bra(REL, L[:, i, j], R); p = predicts(q); V[v, c] = p; s += f"  rel {fm(q):>24s}  {p if j > 1 else '(' + p + ')':10s} D / D_FS {fm(bra(RAT, D[:, i, j], D[:, i, 1]), ''):>20s}  top-1 with REAL {z['top1R'][:, i, j].mean():.3f}"
            if j > 1: s += "  phi " + (fm(bra(PHI, F, L[:, i, j], R)) if gap[c][1] > .2 else "not defined")
            out(s)
    out("VERDICTS"); w = lambda v: "PREDICTS THE LOSS" if v == "PREDICTS" else v
    V["H1"] = V["SHR", "full"]; out(f"  H1  SHR on full: {w(V['H1'])}")
    for v in PROBES: V["H2", v] = V[v, "full"]; out(f"  H2  {v:8s} on full: {w(V['H2', v])}")
    out(f"      six probes were tried ({sum(V['H2', v] == 'PREDICTS' for v in PROBES)} predict). The best of six is not a result")
    for v in SETS + ["TRAJ"]: k = [V[v, c] for c in CONF]; V["H3", v] = "COMPOSES" if all(x == "PREDICTS" for x in k) else "DOES NOT COMPOSE"; out(f"  H3  {v:8s} {V['H3', v]} ({k.count('PREDICTS')} of 5: " + ", ".join(f"{c} {x}" for c, x in zip(CONF, k)) + ")" + ("   reference, not block-local" if v == "TRAJ" else ""))
    table(z["traj"], ft, out); return V
def table(T, ft, out):
    A, m, g = ft["a"], ft["measured"], np.arange(N); live = g >= 2; att = g % 2 == 0; f3 = lambda x: f"{x:+7.3f}"
    out("EXPLORATORY, no verdict. Each block-local gain set against TRAJ over the 54 groups 2 to 55 (slope through the origin: set = slope x TRAJ)\n  set       groups | Pearson    slope | mean set  mean TRAJ  difference  rms difference | in [-1, 0]")
    for i, s in enumerate(SETS):
        for n, q in (("all", live), ("attention", live & att), ("MLP", live & ~att)): x, t = A[i, q], T[q]; out(f"  {s:8s} {n:9s} | {np.corrcoef(x, t)[0, 1]:+7.3f}  {(x @ t) / (t @ t):+7.3f} | {x.mean():+8.3f}  {t.mean():+9.3f}  {(x - t).mean():+10.3f}  {np.sqrt(((x - t) ** 2).mean()):14.3f} | {int(((x >= -1) & (x <= 0)).sum())} of {q.sum()}")
    out("gains by group. Group 1 is measured and never used: its input is clean in every network. damage: median over positions and fit windows of |h - h*| / |h*| on the REAL trajectory\ngroup block kind | damage |    TRAJ " + " ".join(f"{s:>8s}" for s in SETS))
    for k in g[1:]: out(f"{k:5d} {k // 2:5d} {'att' if att[k] else 'mlp'}  | {ft['damage'][k]:6.3f} | {(f3(T[k]) if k > 1 else '      -')} " + " ".join(f"{f3(x):>8s}" for x in m[:, k]))
    D = ft["damage"][live]; out(f"damage over the 54 groups: smallest {D.min():.3f}, median {np.median(D):.3f}, largest {D.max():.3f}; nearest probe size, count of groups: " + ", ".join(f"{e:g}: {n}" for e, n in zip(ft["eps"], np.bincount(np.abs(D[:, None] - ft["eps"]).argmin(1), minlength=3))))
    out("R2 of the one-number fit (= cos^2, in sample, not centred), for SHR the share of |E|^2 along F at the clean point\n  set       | mean  smallest  largest | attention    MLP | mean cos")
    for i, s in enumerate(SETS): r = ft["r2"][i]; out(f"  {s:8s}  | {r[live].mean():.3f}  {r[live].min():8.3f}  {r[live].max():7.3f} | {r[live & att].mean():9.3f}  {r[live & ~att].mean():.3f} | {ft['cos'][i][live].mean():+.3f}")
def synth():
    good = True
    def make(rels, W=16, off=(0., 0., 0.), chk=0., nan=False, fs=(1.84, .9, .8, .6, .7), one=False, noise=.02):
        """rels: network -> planted rel, one number or one a configuration"""
        rng = np.random.default_rng(5); R = np.array([2.5, 1.2, 1.4, 1., 1.1]) * (1 + .15 * rng.standard_normal((W, 1))); p = np.zeros((len(NETS), 5)); p[1] = fs
        for v, x in rels.items(): p[NETS.index(v)] = x
        L = R[:, :, None] * (1 + p.T[None]); L[:, :, 2:] *= 1 + noise * rng.standard_normal((W, 5, len(NETS) - 2))
        if one: L[3, 0, 3] += 16 * .25 * 2.5
        D = np.ones((W, 5, len(NETS))) * .3; D[:, :, 0] = 0; D[:, :, 1] = 2.; u = rng.gamma(.3, 1, (W, 5, len(NETS), 256)); u /= u.mean(-1, keepdims=True); T = np.r_[0, 0, rng.uniform(-.8, 0, N - 2)]; m = np.stack([T + .05 * rng.standard_normal(N) for _ in SETS]); m[:, 1] = -.3; m[:, 0] = np.nan; a = m.copy(); a[:, :2] = 0; q = np.full((7, N), -.8); q[:, 0] = np.nan; h = lambda x: np.full((W, 5, len(NETS), 256), x)
        z = dict(conf=np.array(CONF), nets=np.array(NETS), kl=L[..., None] * u, klR=D[..., None] * u, top1=h(.5), top1R=h(.5), ce=h(4.), chk=np.full((W, 13), chk), chk_names=[f"c{i}" for i in range(13)], traj=T); r = L[:, 0, :3] + np.array(off); one_ = lambda x: x[:, :, None] * np.ones(256)
        if nan: z["kl"][2, 3, 7, 9] = np.nan
        return z, dict(var=np.array(["REAL", "FS"]), kl=one_(r[:, :2])), dict(nets=np.array(["REAL", "FS", "G_scalar"]), kl=one_(r)), dict(sets=np.array(SETS), a=a, measured=m, cos=q, r2=q * q, damage=np.r_[0, 0, np.linspace(.1, 1.1, N - 2)], eps=np.array([.25, .5, 1.]))
    ALL = ("SHR",) + tuple(PROBES); same = lambda x: {v: x for v in ALL}
    for nm, kw, want in (("every set predicts everywhere", dict(rels=same(0.)), {"V0": "HOLDS", "H1": "PREDICTS"} | {("H2", v): "PREDICTS" for v in PROBES} | {("H3", v): "COMPOSES" for v in SETS + ["TRAJ"]} | {("FS", c): "FAILS" for c in CONF}),
                         ("every set 45 % too high", dict(rels=same(.45)), {"H1": "FAILS", ("H3", "SHR"): "DOES NOT COMPOSE", ("H3", "TRAJ"): "COMPOSES"} | {("H2", v): "FAILS" for v in PROBES}), ("SHR 50 % too low", dict(rels={"SHR": -.5}), {"H1": "FAILS", ("H2", "ISO_1"): "PREDICTS"}), ("SHR 22 % too high", dict(rels={"SHR": .22}), {"H1": "PARTIAL"}),
                         ("right on full, wrong on the attentions", dict(rels={"SHR": (0, .4, 0, 0, 0), "NAT_0.5": (0, 0, 0, 0, .2)}), {"H1": "PREDICTS", ("SHR", "attn"): "FAILS", ("H3", "SHR"): "DOES NOT COMPOSE", ("NAT_0.5", "late"): "PARTIAL", ("H3", "NAT_0.5"): "DOES NOT COMPOSE", ("H3", "NAT_1"): "COMPOSES"}), ("one probe of six predicts", dict(rels={v: .5 for v in PROBES[1:]}), {("H2", "ISO_0.25"): "PREDICTS", ("H2", "ISO_0.5"): "FAILS", ("H2", "NAT_1"): "FAILS"}),
                         ("the excess of SHR rests on one window", dict(rels=same(0.), one=True), {"H1": "PARTIAL"}), ("FS already right on the attentions: phi not defined, note printed", dict(rels=same(0.), fs=(1.84, .05, .8, .6, .7)), {("FS", "attn"): "PREDICTS", ("FS", "mlp"): "FAILS"}),
                         ("planted fault: full REAL .001 nat off F", dict(rels={}, off=(.001, 0, 0)), {"V0": "FAILS"}), ("planted fault: full TRAJ .001 nat off G", dict(rels={}, off=(0, 0, .001)), {"V0": "FAILS"}), ("planted fault: gains 0 is not FS", dict(rels={}, chk=1e-3), {"V0": "FAILS"}), ("planted fault: one value is not finite", dict(rels={}, nan=True), {"V0": "FAILS"})):
        lines = []; V = read(*make(**kw), lines.append); miss = {x: (V.get(x), v) for x, v in want.items() if V.get(x) != v}; txt = "\n".join(lines); ok = not miss and (V["V0"] == "HOLDS" or len(V) == 1)
        if nm.startswith("FS already"): ok &= txt.count("not defined") == 8 and txt.count("NOTE: FS") == 1
        good &= ok; print("ok  " if ok else "FAIL", nm, "|", {(" ".join(x) if isinstance(x, tuple) else x): V.get(x) for x in want}, miss or "")
        if nm.startswith("every set predicts"): print("  full print of this case:"); [print("   ", y) for y in txt.split("\n")]
    e = [predicts((0, -.15, .15)) == "PREDICTS", predicts((0, -.151, .1)) == "PARTIAL", predicts((0, -.1, .151)) == "PARTIAL", predicts((.4, .30, .5)) == "PARTIAL", predicts((.4, .301, .5)) == "FAILS", predicts((-.4, -.5, -.30)) == "PARTIAL", predicts((-.4, -.5, -.301)) == "FAILS", predicts((0, -.4, .4)) == "PARTIAL"]; good &= all(e); print("ok  " if all(e) else "FAIL", "the eight edges of the thresholds")
    print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    sys.dont_write_bytecode = True; import derived as dv; dv.check_seal(); h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); z, ft = dict(np.load(HD / "derived.npz")), dict(np.load(HD / "fit.npz"))
    assert str(z["fixed_sha"]) == h(dv.FNPZ) and str(z["gain_sha"]) == h(dv.GNPZ) and str(z["gfit_sha"]) == h(dv.GFIT) and str(z["fit_sha"]) == h(HD / "fit.npz") and str(ft["code"]) == dv.CODE(), "the arrays do not belong together"; read(z, dict(np.load(dv.FNPZ)), dict(np.load(dv.GNPZ)), ft)
