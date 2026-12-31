"""Reader of shape.npz (numpy only for the numbers). usage: read_shape.py          needs the seal, shape.npz and ../T/dose.npz
                                                         read_shape.py synth    planted truths, no real array is opened
A window first, then means over the 16 windows. Hidden error: median over the positions of a window, then mean over windows. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows, the same windows for every network. Verdicts follow LINES.md."""
import sys, hashlib; from pathlib import Path
import numpy as np
UD = Path(__file__).resolve().parent; DNPZ = UD.parent / "T/dose.npz"; NB = 4000; TOL = 1e-5
SRC = ("COD", "ISO", "PERM", "NAT", "OUT"); DOSES = (.03, .3, 1.); GAINS = (-1., 0.); NAMES = {"L": "loss, nat", "H": "relative hidden error, last state"}; QUART = ("blocks 1-6", "blocks 7-13", "blocks 14-20", "blocks 21-27")
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (NB, n))
def bra(f, *arr):
    """point, low, high of f(mean over windows of each array)"""
    J = draws(len(arr[0])); return float(f(*[a.mean(0) for a in arr])), *(float(x) for x in np.percentile(f(*[a[J].mean(1) for a in arr]), [2.5, 97.5]))
I_ = lambda x: x; RAT = lambda x, y: x / y
def fm(b, s=".3f"): return "n/a" if b is None else f"{b[0]:{s}} [{b[1]:{s}}, {b[2]:{s}}]"
def side(b, want):
    """a bracket against 1. want = -1: the line holds under 1; +1: above 1"""
    return "NOT READ" if b is None else "NOT SEPARATED" if b[1] <= 1 <= b[2] else "HOLDS" if (b[1] > 1) == (want > 0) else "KILLED"
def read(z, tz, out=print):
    V = {}; assert tuple(map(str, z["src"])) == SRC and tuple(z["doses"]) == DOSES and tuple(z["gains"]) == GAINS; W = len(z["kl"]); D = range(3)
    L = z["kl"].mean(-1); U = np.median(z["herr"].astype(float), -1); T1, CE = z["top1"].mean(-1), z["ce"].mean(-1)              # W x sources x doses x gains (x places)
    ok = np.isfinite(L).all(0) & np.isfinite(CE).all(0) & np.isfinite(U).all((0, -1)); ok[..., 1] &= np.isfinite(z["resp"][..., 2:, :]).all((0, 3, 4))
    # ---- V0
    tn = [str(v) for v in tz["nets"]]; gap = max(np.abs(L[:, 0, j, g] - tz["kl"][:, tn.index(f"t{t:g}_a{a:g}")].mean(-1)).max() for j, t in enumerate(DOSES) for g, a in enumerate(GAINS)); idn = [max([float(z["ident"][:, i, j].max()) for j in D if ok[i, j, 0]], default=0.) for i in range(5)]; nrm = z["norm"].max(0)
    fin = all(np.isfinite(z[k]).all() for k in ("coherence", "norm", "chk")) and np.isfinite(z["looks"][:, :, 1:]).all(); good = bool(gap < TOL and (z["chk"][..., 0] < TOL).all() and all(x < TOL for x in idn) and (nrm < TOL).all() and fin and ok[0].all())
    lost = [f"{s} t {t:g} a {a:g}" for i, s in enumerate(SRC) for j, t in enumerate(DOSES) for g, a in enumerate(GAINS) if not ok[i, j, g]]; V["V0"] = "FAILS" if not good else "HOLDS, SOME NOT FINITE" if lost else "HOLDS"
    out(f"V0 windows {W}. COD against T/dose.npz, worst window and network {gap:.1e} nat (hidden error {z['chk'][..., 1].max():.1e} relative, reported). By source " + ", ".join(SRC) + f": a = -1 identity {', '.join(f'{x:.1e}' for x in idn)}; norm against the coder's error {', '.join(f'{x:.1e}' for x in nrm)} relative. NOT FINITE: {lost or 'none'}. Positions of a source replaced by the ISO draw, PERM and NAT: {z['replaced'].sum(0).tolist()}: {V['V0']}")
    if not good: out("nothing below is read"); return V
    # ---- the numbers
    q = {"L": L, "H": U[..., 3]}; get = lambda k, i, j, g: q[k][:, i, j, g]; both = lambda i, j: bool(ok[i, j].all()); A = {}
    for j, t in enumerate(DOSES):
        out(f"DOSE {t:g}. L = mean KL to the original, nat; H = relative hidden error at the last state; the other places: {', '.join(map(str, z['taps'][:3]))}")
        for i, s in enumerate(SRC):
            for g, a in enumerate(GAINS): out(f"  {s:4s} a {a:+.0f}  " + (f"L {fm(bra(I_, get('L', i, j, g)), '.5f')}  top-1 {T1[:, i, j, g].mean():.4f}  cross-entropy {CE[:, i, j, g].mean():.4f}  H {fm(bra(I_, get('H', i, j, g)), '.5f')}  other places {'  '.join(f'{x:.5f}' for x in U[:, i, j, g, :3].mean(0))}" if ok[i, j, g] else "NOT FINITE"))
        for i, s in enumerate(SRC):
            for k in q: A[k, s, t] = bra(RAT, get(k, i, j, 1), get(k, i, j, 0)) if both(i, j) else None
            out(f"  {s:4s} A = L(0) / L(-1) {fm(A['L', s, t])}   A_h {fm(A['H', s, t])}   R = L(0) - L(-1) {fm(bra(I_, get('L', i, j, 1) - get('L', i, j, 0)) if both(i, j) else None, '+.5f')}   above 1 on {int((get('L', i, j, 1) > get('L', i, j, 0)).sum())} and {int((get('H', i, j, 1) > get('H', i, j, 0)).sum())} of {W} windows")
    def versus(k, s, j):
        """A(COD) / A(s), paired"""
        i = SRC.index(s); return bra(lambda a, b, c, d: a / b / (c / d), get(k, 0, j, 1), get(k, 0, j, 0), get(k, i, j, 1), get(k, i, j, 0)) if both(0, j) and both(i, j) else None
    out("VERDICTS (a bracket that contains 1 is NOT SEPARATED)")
    for n, txt, b, w in (("U1", "dose .03, ISO: the response helps on the hidden error, A_h under 1", A["H", "ISO", .03], -1), ("U1L", "dose .03, ISO: the response helps on the loss, A under 1", A["L", "ISO", .03], -1), ("U2", "dose .03: A(COD) / A(ISO) above 1", versus("L", "ISO", 0), 1), ("U2h", "dose .03: A_h(COD) / A_h(ISO) above 1", versus("H", "ISO", 0), 1), ("U3", "dose 1: A(COD) / A(ISO) above 1", versus("L", "ISO", 2), 1)):
        V[n] = side(b, w); V[n + "#"] = b and b[0]; out(f"  {n:3s} {txt}: {fm(b)}: {V[n]}")
    out("REPORTED, no verdict. The coder's errors against each other source, A(COD) / A(source), paired")
    for k in q:
        for j, t in enumerate(DOSES): out(f"  {NAMES[k]:34s} t {t:<4g} " + "  ".join(f"{s} {fm(versus(k, s, j))}" for s in SRC[1:]))
    out("ORDER of the sources by A, largest first (finite ones), and the share of the 4,000 resamplings with the same order")
    for k in q:
        for j, t in enumerate(DOSES):
            f = [i for i in range(5) if both(i, j)]; J = draws(W); a = np.stack([get(k, i, j, 1).mean() / get(k, i, j, 0).mean() for i in f]); b = np.stack([get(k, i, j, 1)[J].mean(1) / get(k, i, j, 0)[J].mean(1) for i in f], -1); o = np.argsort(-a); V["order" + k, t] = tuple(SRC[f[x]] for x in o)
            out(f"  {NAMES[k]:34s} t {t:<4g} " + " > ".join(f"{SRC[f[x]]} {a[x]:.3f}" for x in o) + f"   ({(np.argsort(-b, 1) == o).all(1).mean():.2f})")
    gq = [np.array([k for k in range(2, 56) if k // 2 // 7 == b]) for b in range(4)]; quart = lambda x, i: "  ".join(fm(bra(I_, x[:, gq[b]].mean(1)), "+.3f" if i else ".4f") for b in range(4))
    out("WHAT A BLOCK DOES TO THE ERROR IT READS, a = 0. Median over positions, mean over the groups of a quarter of the depth (groups 2 to 55): " + "; ".join(QUART))
    for j in (0, 2):
        for i, s in enumerate(SRC):
            if not ok[i, j, 1]: out(f"  t {DOSES[j]:<4g} {s:4s} NOT FINITE"); continue
            c, g = z["resp"][:, i, j, :, 0], z["resp"][:, i, j, :, 1]; V["cos", s, DOSES[j]] = c[:, 2:].mean(); V["grow", s, DOSES[j]] = g[:, 2:].mean(); out(f"  t {DOSES[j]:<4g} {s:4s} cos(error read, response) {quart(c, 1)}"); out(f"  {'':11s} |error + response| / |error| {quart(g, 0)}   groups where it shrinks the error {int((g[:, 2:].mean(0) < 1).sum())} of 54")
    out("WHAT THE SOURCES LOOK LIKE. Cosines, same medians and quarters (group 1 left out)")
    for i, s in enumerate(SRC):
        for m, n in enumerate(z["looks_names"]): out(f"  {s:4s} {str(n):28s} {quart(z['looks'][:, i, :, m], 1)}")
        out(f"  {s:4s} |sum of the 55 sources| / sqrt(sum of their squared norms) {fm(bra(I_, z['coherence'][:, i]))}")
    return V
def synth():
    good = True
    def make(al, ah, W=16, noise=.05, off=0., idn=1e-7, nrm=1e-7, bad=(), one=False):
        """al, ah: source -> planted A at the three doses"""
        rng = np.random.default_rng(7); w = np.exp(.15 * rng.standard_normal(W)); sh = (W, 5, 3, 2); L, U = np.zeros(sh), np.zeros(sh)
        for i, s in enumerate(SRC):
            for j, t in enumerate(DOSES):
                e = np.exp(noise * rng.standard_normal((4, W))); L[:, i, j, 0] = t * t * w * e[0]; L[:, i, j, 1] = t * t * w * e[1] * al[s][j]; U[:, i, j, 0] = .3 * t * w * e[2]; U[:, i, j, 1] = .3 * t * w * e[3] * ah[s][j]
        if one: U[:, 1, 0, 1] = U[:, 1, 0, 0] * (1 + .01 * rng.standard_normal(W)); U[3, 1, 0, 1] *= 5
        u = rng.gamma(.5, 1, sh + (256,)); u /= u.mean(-1, keepdims=True); v = np.exp(.3 * rng.standard_normal(sh + (4, 101))); v /= np.median(v, -1, keepdims=True); kl = L[..., None] * u; tk = kl[:, 0].reshape(W, 6, 256).copy(); tk[1, 1] += off
        P = np.full((W, 5, 3, 56, 2), np.nan); P[..., 2:, 0] = np.array([.3, -.2, .1, .2, 0.])[:, None, None] + .01 * rng.standard_normal((W, 5, 3, 54)); P[..., 2:, 1] = np.array([1.1, .95, 1.05, 1.08, 1.])[:, None, None] + .001 * rng.standard_normal((W, 5, 3, 54)); K = np.full((W, 5, 56, 3), np.nan); K[:, :, 1:] = .1
        for s, t, a in bad: kl[2, SRC.index(s), DOSES.index(t), GAINS.index(a), 7] = np.nan
        return dict(src=np.array(SRC), doses=np.array(DOSES), gains=np.array(GAINS), taps=np.array(["after block 6", "after block 13", "after block 20", "last state"]), kl=kl, top1=np.full(kl.shape, .5), ce=np.full(kl.shape, 4.), herr=U[..., None, None] * v, resp=P, looks=K, looks_names=np.array(["cos with the clean stream", "cos with the clean output", "cos with the coder's error"]), coherence=np.ones((W, 5)), norm=np.full((W, 5), nrm), ident=np.full((W, 5, 3), idn), chk=np.zeros((W, 3, 2, 2)), replaced=np.zeros((W, 2), int)), dict(nets=np.array([f"t{t:g}_a{a:g}" for t in DOSES for a in GAINS]), kl=tk)
    H, K, N = "HOLDS", "KILLED", "NOT SEPARATED"; LN = ("U1", "U1L", "U2", "U2h", "U3"); w = lambda *v: dict(zip(LN, v)); mk = lambda cod, iso_: dict(COD=cod, ISO=iso_, PERM=(2., 2., 2.), NAT=(1.5, 1.5, 1.5), OUT=(.5, .5, .5)); amp = (3., 6., 5.); lo = (.7, .7, 2.); eq = (1., 1., 1.)
    for nm, kw, want in (("the shape decides: ISO damped, the coder's errors amplified", dict(al=mk(amp, lo), ah=mk(amp, lo)), dict(V0=H) | w(H, H, H, H, H)), ("ISO amplified, but less", dict(al=mk(amp, (1.5, 2., 2.)), ah=mk(amp, (1.5, 2., 2.))), dict(V0=H) | w(K, K, H, H, H)), ("ISO amplified more", dict(al=mk(amp, (6., 9., 9.)), ah=mk(amp, (6., 9., 9.))), w(K, K, K, K, K)), ("the shape does not matter", dict(al=mk(amp, amp), ah=mk(amp, amp)), w(K, K, N, N, N)), ("no response effect for ISO", dict(al=mk(amp, eq), ah=mk(amp, eq)), w(N, N, H, H, H)),
                         ("loss and hidden error disagree", dict(al=mk(amp, (1.5, 2., 9.)), ah=mk(amp, lo)), w(H, K, H, H, K)), ("U1 rests on one window", dict(al=mk(amp, lo), ah=mk(amp, eq), one=True), dict(U1=N)), ("ISO t = .03 a = 0 not finite", dict(al=mk(amp, lo), ah=mk(amp, lo), bad=[("ISO", .03, 0.)]), dict(V0="HOLDS, SOME NOT FINITE") | w(*["NOT READ"] * 4, H)), ("OUT t = 1 not finite: the lines are read", dict(al=mk(amp, lo), ah=mk(amp, lo), bad=[("OUT", 1., -1.), ("OUT", 1., 0.)]), dict(V0="HOLDS, SOME NOT FINITE") | w(H, H, H, H, H)),
                         ("planted fault: COD .001 nat off T on one window", dict(al=mk(amp, lo), ah=mk(amp, lo), off=.001), dict(V0="FAILS")), ("planted fault: a = -1 identity 1e-3 off", dict(al=mk(amp, lo), ah=mk(amp, lo), idn=1e-3), dict(V0="FAILS")), ("planted fault: a source 1e-3 too long", dict(al=mk(amp, lo), ah=mk(amp, lo), nrm=1e-3), dict(V0="FAILS")), ("planted fault: COD itself not finite", dict(al=mk(amp, lo), ah=mk(amp, lo), bad=[("COD", 1., 0.)]), dict(V0="FAILS"))):
        lines = []; V = read(*make(**kw), lines.append); miss = {x: (V.get(x), v) for x, v in want.items() if V.get(x) != v}; first = nm.startswith("the shape decides")
        if first:
            for x, v in (("U1#", .7), ("U1L#", .7), ("U2#", 3 / .7), ("U2h#", 3 / .7), ("U3#", 2.5)): miss |= {} if abs(np.log(V[x] / v)) < .08 else {x: (V[x], v)}
            miss |= {} if V["orderL", .03] == ("COD", "PERM", "NAT", "ISO", "OUT") and abs(V["cos", "ISO", .03] + .2) < .01 and abs(V["grow", "ISO", .03] - .95) < .01 else {"order or response": V["orderL", .03]}
        good &= not miss and (V["V0"] != "FAILS" or len(V) == 1); print("ok  " if not miss else "FAIL", nm, "|", {x: v for x, v in V.items() if isinstance(v, str)}, miss or "")
        if first: print("  full print of this case (planted numbers, not measurements):"); [print("   ", y) for y in lines]
    edge = [side((1, .5, 1), -1) == N, side((1, 1, 2), 1) == N, side((.5, .2, 1 - 1e-9), -1) == H, side((2, 1 + 1e-9, 3), -1) == K, side((2, 1 + 1e-9, 3), 1) == H, side((.5, .2, .9), 1) == K, side(None, 1) == "NOT READ"]; good &= all(edge); print("ok  " if all(edge) else "FAIL", "seven edges: sides, brackets that touch 1, a missing bracket"); print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    if len(sys.argv) > 1: raise SystemExit(__doc__)
    sys.dont_write_bytecode = True; import shape; shape.check_seal(); h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); z = dict(np.load(UD / "shape.npz"))
    assert str(z["dose_sha"]) == h(DNPZ) and str(z["lot_sha"]) == h(shape.ND / "lot.json") and str(z["code"]) == shape.CODE() and len(z["kl"]) == 16, "shape.npz, dose.npz and the code do not belong together"; read(z, dict(np.load(DNPZ)))
