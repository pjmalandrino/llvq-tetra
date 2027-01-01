"""Reader of dose.npz (numpy only for the numbers). usage: read_dose.py          needs the seal, dose.npz and ../F/fixed.npz
                                                        read_dose.py synth    planted truths, no real array is opened
A window first, then means over the 16 windows. Hidden error: median over the positions of a window, then mean over windows. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows. Verdicts follow LINES.md."""
import sys, hashlib; from pathlib import Path
import numpy as np
TD = Path(__file__).resolve().parent; FNPZ = TD.parent / "F/fixed.npz"; NB = 4000; TOL = 1e-5
DOSES = (.03, .1, .3, 1.); GAINS = (-1., -.75, -.5, -.25, 0., .25); FAM = [(t, a) for t in DOSES for a in GAINS]; NETS = ["REAL"] + [f"t{t:g}_a{a:g}" for t, a in FAM]; IX = {x: j + 1 for j, x in enumerate(FAM)}; FS = IX[1., 0.]
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (NB, n))
def bra(f, *arr):
    """point, low, high of f(mean over windows of each array)"""
    J = draws(len(arr[0])); return float(f(*[a.mean(0) for a in arr])), *(float(x) for x in np.percentile(f(*[a[J].mean(1) for a in arr]), [2.5, 97.5]))
I_ = lambda x: x; RAT = lambda a, b: a / b
def fm(b, s="+"): return f"{b[0]:{s}.5f} [{b[1]:{s}.5f}, {b[2]:{s}.5f}]"
def sign(b, want): return "NOT READ" if b is None else "NOT SEPARATED" if b[1] <= 0 <= b[2] else "HOLDS" if (b[1] > 0) == (want > 0) else "KILLED"
def cross(R):
    """R: dose -> value. Doses where the point estimate changes sign, linear interpolation in log t"""
    d = [t for t in DOSES if R.get(t) is not None]; return [float(np.exp(np.log(s) + (np.log(t) - np.log(s)) * R[s] / (R[s] - R[t]))) for s, t in zip(d, d[1:]) if R[s] * R[t] < 0]
def read(z, fx, out=print):
    V = {}; assert [str(v) for v in z["nets"]] == NETS and tuple(z["doses"]) == DOSES and tuple(z["gains"]) == GAINS; W = len(z["kl"]); fv = [str(v) for v in fx["var"]]; taps = [str(x) for x in z["taps"]]
    ok = np.array([all(np.isfinite(z[k][:, j]).all() for k in ("kl", "ce", "herr")) for j in range(len(NETS))]); L = z["kl"].mean(-1); U = np.median(z["herr"].astype(float), -1)                 # W x nets, W x nets x taps
    d = [np.abs(L[:, j] - fx["kl"][:, fv.index(v)].mean(-1)).max() for j, v in ((0, "REAL"), (FS, "FS"))]; idn = [float(z["ident"][:, i].max()) for i, t in enumerate(DOSES) if ok[IX[t, -1.]]]
    good = max(d) < TOL and bool((np.abs(z["chk"]) < TOL).all()) and all(x < TOL for x in idn) and ok[0] and ok[FS]; lost = [NETS[j] for j in range(len(NETS)) if not ok[j]]; V["V0"] = "FAILS" if not good else "HOLDS" if not lost else "HOLDS, SOME NOT FINITE"
    out(f"V0 windows {W}. REAL and FS against F/fixed.npz, worst window {d[0]:.1e} and {d[1]:.1e} nat; a = -1 identity at the last state, worst window, by dose: {', '.join(f'{x:.1e}' for x in idn)} relative; NOT FINITE: {lost or 'none'}: {V['V0']}")
    if not good: out("nothing below is read"); return V
    out("LOSS (mean KL to the original, nat) and top-1 agreement, cross-entropy"); row = lambda j, n: f"  {n:16s} L {fm(bra(I_, L[:, j]), '')}  top-1 {z['top1'][:, j].mean():.4f}  cross-entropy {z['ce'][:, j].mean():.4f}"; out(row(0, "REAL"))
    for t, a in FAM: j = IX[t, a]; out(row(j, f"t {t:<4g} a {a:+.2f}") if ok[j] else f"  t {t:<4g} a {a:+.2f} NOT FINITE")
    out("RELATIVE HIDDEN ERROR |h - h*| / |h*|, median over positions 1 to T - 1, then mean over windows: " + "; ".join(taps))
    for j, n in [(0, "REAL")] + [(IX[x], f"t {x[0]:<4g} a {x[1]:+.2f}") for x in FAM]: out(f"  {n:16s} " + "  ".join(fm(bra(I_, U[:, j, i]), "") for i in range(len(taps))) if ok[j] else f"  {n:16s} NOT FINITE")
    out("GROWTH, last state over the state after block 6, ratio of means"); [out(f"  t {t:<4g} " + "  ".join(f"a {a:+.2f}: {U[:, IX[t, a], 3].mean() / U[:, IX[t, a], 0].mean():.2f}" if ok[IX[t, a]] else f"a {a:+.2f}: n/a" for a in GAINS)) for t in DOSES]
    q = {"L": L, "H": U[:, :, 3]}; R = {k: {} for k in q}; nm = {"L": "loss, nat", "H": "relative hidden error, last state"}
    out("R(t) = value at a = 0 minus value at a = -1. Above 0: the original response hurts. Then R(t) over the value at a = -1")
    for k in q:
        for t in DOSES:
            i, j = IX[t, 0.], IX[t, -1.]; R[k][t] = bra(I_, q[k][:, i] - q[k][:, j]) if ok[i] and ok[j] else None
            out(f"  {nm[k]:34s} t {t:<4g} " + (f"{fm(R[k][t])}  above 0 on {int((q[k][:, i] > q[k][:, j]).sum())} of {W}  relative {fm(bra(lambda x, y: x / y - 1, q[k][:, i], q[k][:, j]))}  {'NOT SEPARATED' if sign(R[k][t], 1) == 'NOT SEPARATED' else 'separated'}" if R[k][t] else "NOT READ"))
    out("IS THE LOSS QUADRATIC IN THE DOSE: L / t^2 at the four doses, then [L(.1) / .1^2] / [L(.03) / .03^2], 1 if quadratic")
    for a in GAINS: out(f"  a {a:+.2f} " + "  ".join(f"{L[:, IX[t, a]].mean() / t ** 2:9.4f}" if ok[IX[t, a]] else "      n/a" for t in DOSES) + (f"   ratio {fm(bra(lambda x, y: x / .1 ** 2 / (y / .03 ** 2), L[:, IX[.1, a]], L[:, IX[.03, a]]), '')}" if ok[IX[.1, a]] and ok[IX[.03, a]] else ""))
    out("VERDICTS")
    for n, k in (("", "L"), ("h", "H")):
        V["T1" + n] = sign(R[k][1.], 1); V["T2" + n] = sign(R[k][.03], -1)
        out(f"  T1{n:1s} at full dose the original response hurts   ({nm[k]}): R(1)   {fm(R[k][1.]) if R[k][1.] else 'n/a'}: {V['T1' + n]}"); out(f"  T2{n:1s} at dose .03 the original response helps      ({nm[k]}): R(.03) {fm(R[k][.03]) if R[k][.03] else 'n/a'}: {V['T2' + n]}")
    g = [a for a in GAINS if ok[IX[1., a]]]; best = g[int(np.argmin([L[:, IX[1., a]].mean() for a in g]))]; V["T3min"] = best
    if len(g) < len(GAINS): V["T3"] = "NOT READ"; out(f"  T3  not read, a network at t = 1 is not finite; lowest loss among the finite ones at a = {best:+.2f}")
    else: S = [bra(I_, L[:, IX[1., b]] - L[:, IX[1., a]]) for a, b in zip(g, g[1:])]; V["T3"] = "HOLDS" if all(s[1] > 0 for s in S) else "DOES NOT HOLD"; out(f"  T3  L(1, a) increases with a: {V['T3']}. Lowest loss at a = {best:+.2f}. Steps: " + "; ".join(f"{a:+.2f} to {b:+.2f}: {fm(s)}" for a, b, s in zip(g, g[1:], S)))
    out("REPORTED, no verdict. The a of the lowest value by dose, among the finite ones, and the share of the 4,000 resamplings where it stays the lowest")
    for k in q:
        for t in DOSES: g = [a for a in GAINS if ok[IX[t, a]]]; Y = q[k][:, [IX[t, a] for a in g]]; b = int(Y.mean(0).argmin()); s = (Y[draws(W)].mean(1).argmin(1) == b).mean(); V["min" + k, t] = g[b]; out(f"  {nm[k]:34s} t {t:<4g} a = {g[b]:+.2f} ({s:.2f})" + (" at the edge of the family" if g[b] in (g[0], g[-1]) else ""))
    for k in q:
        c = cross({t: r[0] if r else None for t, r in R[k].items()}); r = cross({t: R[k][t][0] / q[k][:, IX[t, -1.]].mean() if R[k][t] else None for t in DOSES}); V["cross" + k], V["rcross" + k] = c, r; f = lambda y: ", ".join(f"{x:.3f}" for x in y)
        out(f"  {nm[k]}: R changes sign at t = {f(c)}; the same on R over the value at a = -1: {f(r)} (INTERPOLATIONS, linear in log t, between measured doses, on point estimates)" if c else f"  {nm[k]}: the point estimate of R does not change sign between the measured doses")
    return V
def synth():
    good = True
    def make(rl, rh, W=16, noise=.03, bow=None, off=0., idn=1e-7, bad=(), one=False, quad=2.):
        """rl, rh: relative effect of the response, R(t) / value at a = -1, planted a dose; the value is linear in a (bow: a parabola at t = 1 with its minimum there)"""
        rng = np.random.default_rng(5); w = np.exp(.15 * rng.standard_normal((W, 1))); L = np.zeros((W, len(NETS))); U = np.zeros((W, len(NETS), 4)); L[:, 0] = 2.5 * w[:, 0]; U[:, 0] = .5
        for (t, a), j in IX.items():
            i = DOSES.index(t); e = noise * rng.standard_normal((W, 2)); L[:, j] = 3 * t ** quad * w[:, 0] * (1 + rl[i] * (1 + a) + e[:, 0]) if not (bow is not None and t == 1) else 3 * w[:, 0] * (1 + 2 * (a - bow) ** 2 + e[:, 0]); U[:, j] = (.5 * t * w[:, 0] * (1 + rh[i] * (1 + a) + e[:, 1]))[:, None] * np.array([.3, .5, .8, 1.])
        if one: L[:, FS] = L[:, IX[1., -1.]] + .01 * rng.standard_normal(W); L[3, FS] += 8
        u = rng.gamma(.5, 1, (W, len(NETS), 256)); u /= u.mean(-1, keepdims=True); v = np.exp(.3 * rng.standard_normal((W, len(NETS), 1, 101))); v /= np.median(v, -1, keepdims=True); f = L[:, [0, FS]].copy(); f[1, 1] += off
        z = dict(nets=np.array(NETS), doses=np.array(DOSES), gains=np.array(GAINS), taps=np.array(["after block 6", "after block 13", "after block 20", "last state"]), kl=L[..., None] * u, top1=np.full(u.shape, .5), ce=np.full(u.shape, 4.), herr=U[..., None] * v, chk=np.zeros((W, 2)), ident=np.full((W, 4), idn))
        for x in bad: z["kl"][2, IX[x], 7] = np.nan
        return z, dict(var=np.array(["REAL", "FS"]), kl=f[..., None] * u[:, [0, FS]])
    k = lambda *v: dict(zip(("T1", "T2", "T1h", "T2h"), v)); up = (-.4, -.2, .2, .8); dn = (.5, .3, -.2, -.5); no = (0., 0., 0., 0.); H, K, N_ = "HOLDS", "KILLED", "NOT SEPARATED"; X = np.sqrt(.03); TRUE = dict(crossL=.1 * 3 ** .1, crossH=.1 * 3 ** .25, rcrossL=X, rcrossH=X)          # R is planted relative to a value that goes as t^2 (loss) or t (hidden error)
    for nm, kw, want in (("the sign changes with the dose, loss and hidden error", dict(rl=up, rh=up), dict(V0=H, T3=H, T3min=-1.) | k(H, H, H, H)), ("the reverse", dict(rl=dn, rh=dn), dict(T3="DOES NOT HOLD", T3min=.25) | k(K, K, K, K)), ("the response has no effect", dict(rl=no, rh=no), dict(T3="DOES NOT HOLD") | k(N_, N_, N_, N_)),
                         ("hurts at every dose", dict(rl=(.4, .4, .5, .8), rh=(.2, .2, .3, .4)), dict(T3=H, crossL=[], crossH=[]) | k(H, K, H, K)), ("the loss and the hidden error disagree at the small dose", dict(rl=(.4, .4, .5, .8), rh=up), k(H, K, H, H)), ("minimum inside the family at t = 1", dict(rl=up, rh=up, bow=-.75), dict(T3="DOES NOT HOLD", T3min=-.75, T1=H)), ("a symmetric valley: R(1) sees nothing, T3 does", dict(rl=up, rh=up, bow=-.5), dict(T3="DOES NOT HOLD", T3min=-.5, T1=N_)),
                         ("T1 rests on one window", dict(rl=no, rh=no, one=True), dict(T1=N_)), ("t = 1, a = +.25 not finite", dict(rl=up, rh=up, bad=[(1., .25)]), dict(V0="HOLDS, SOME NOT FINITE", T3="NOT READ") | k(H, H, H, H)), ("t = .03, a = 0 not finite", dict(rl=up, rh=up, bad=[(.03, 0.)]), dict(V0="HOLDS, SOME NOT FINITE", T1=H, T2="NOT READ")),
                         ("planted fault: FS .001 nat off F on one window", dict(rl=up, rh=up, off=.001), dict(V0="FAILS")), ("planted fault: the a = -1 identity is 1e-3 off", dict(rl=up, rh=up, idn=1e-3), dict(V0="FAILS")), ("planted fault: FS itself not finite", dict(rl=up, rh=up, bad=[(1., 0.)]), dict(V0="FAILS"))):
        lines = []; V = read(*make(**kw), lines.append); miss = {x: (V.get(x), v) for x, v in want.items() if V.get(x) != v}
        if nm.startswith("the sign"): miss |= {} if all(len(V[n]) == 1 and abs(np.log(V[n][0] / x)) < .15 for n, x in TRUE.items()) else {n: (V[n], x) for n, x in TRUE.items()}
        good &= not miss and (V["V0"] != "FAILS" or len(V) == 1); print("ok  " if not miss else "FAIL", nm, "|", {x: v for x, v in V.items() if isinstance(x, str)}, miss or "")
        if nm.startswith("the sign"): print("  full print of this case:"); [print("   ", y) for y in lines]
    edge = [sign((1, 0, 2), 1) == N_, sign((1, 1e-9, 2), 1) == H, sign((-1, -2, 0), 1) == N_, sign((-1, -2, -1e-9), 1) == K, sign((-1, -2, -1e-9), -1) == H, sign((1, 1e-9, 2), -1) == K, abs(cross({.1: -1., .3: 1.})[0] - X) < 1e-12, cross({.03: 1., .1: None, .3: 2.}) == []]; good &= all(edge); print("ok  " if all(edge) else "FAIL", "eight edges: signs, brackets that touch 0, the interpolation")
    print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    if len(sys.argv) > 1: raise SystemExit(__doc__)
    sys.dont_write_bytecode = True; import dose; dose.check_seal(); h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); z = dict(np.load(TD / "dose.npz"))
    assert str(z["fixed_sha"]) == h(FNPZ) and str(z["code"]) == dose.CODE() and len(z["kl"]) == 16, "dose.npz and fixed.npz do not belong together"; read(z, dict(np.load(FNPZ)))
