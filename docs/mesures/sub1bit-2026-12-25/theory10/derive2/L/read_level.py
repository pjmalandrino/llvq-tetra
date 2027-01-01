"""Reader of level.py's arrays (numpy only). usage: read_level.py            reads the files present in this folder; solo.npz and diag.npz are needed, step, axes (or axlite) and axstep are used if there
                                            read_level.py synth      planted truths, no real array is opened
Per window first, then means over windows with brackets (2.5, 97.5 %) from 4,000 resamplings of the windows. No fitted scale. Verdicts follow the lines of LINES.md (LINES-DRAFT.md): the point value decides, the bracket says 'separated' or not."""
import sys; from pathlib import Path
import numpy as np
LD = Path(__file__).resolve().parent; ND_ = 4000; COLS = ["G", "D", "K_head", "K_norm", "K_qk", "K_att", "K_act"]; INT = ["K_norm", "K_qk", "K_att", "K_act"]
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (ND_, n))
def bra(f, *arr):
    """point, low, high of f(mean over windows of each array)"""
    J = draws(len(arr[0])); b = np.array([f(*[a[j].mean(0) for a in arr]) for j in J]); return float(f(*[a.mean(0) for a in arr])), *(float(x) for x in np.percentile(b, [2.5, 97.5]))
def fm(b, k=1.): return f"{k * b[0]:+.4f} [{k * b[1]:+.4f}, {k * b[2]:+.4f}]"
def sep(b, x): return "separated" if b[1] > x or b[2] < x else "not separated"
def partial(di, w, T):
    """integral over [0, T] of (T - t) L''(t), from the points of window w. The panels never straddle .25, .5, .75"""
    k = np.isfinite(di["t"][w]); t = di["t"][w][k]; X = di["X"][w][k].sum(1); s = 0.; ix = {float(a): i for i, a in enumerate(t)}
    for u, v in di["P"][w][np.isfinite(di["P"][w][:, 0])]:
        if v > T + 1e-12: continue
        for i, c in enumerate((1, 4, 2, 4, 1)): a = float(u + (v - u) * i / 4); s += 0. if a >= 1 else (v - u) / 12 * c * (T - a) * X[ix[a]] / (1 - a)
    return s
def read(Z, out=print):
    """Z: dict stage -> dict of arrays. returns dict line -> verdict"""
    V = {}; so, di = Z["solo"], Z["diag"]; L1, Ls = so["L1"], so["Ls"][:, 1:]; W = len(L1); I = di["I"][:, :7]; S = Ls.sum(1); gap = L1 - S; D = I[:, 1]; clo = I.sum(1) - L1; aD = di["absD"]; site = di["J"]
    out(f"windows {W}, coded groups {Ls.shape[1]}, L(0) largest {np.abs(so['L0']).max():.1e} nat"); out("window     L(1)  sum solo      gap  | " + "  ".join(f"{c:>8s}" for c in COLS) + " |  closure  |gap|  |gap-I_D|")
    for w in range(W): out(f"{w:4d}   {L1[w]:8.4f} {S[w]:8.4f} {gap[w]:+9.4f} | " + "  ".join(f"{x:+8.4f}" for x in I[w]) + f" | {clo[w]:+.4f}  {abs(gap[w]):.4f} {abs(gap[w] - D[w]):.4f}" + (" *" if abs(gap[w] - D[w]) < abs(gap[w]) else ""))
    idm = lambda x: x; bg = bra(idm, gap); out(f"means: L(1) {fm(bra(idm, L1))}, sum of solo {fm(bra(idm, S))}, GAP {fm(bg)}"); [out(f"  I_{c}(1) {fm(bra(idm, I[:, j]))} nat, over the level {fm(bra(lambda a, b: a / b, I[:, j], L1))}") for j, c in enumerate(COLS)]
    g = abs(bg[0]); solid = bg[1] * bg[2] > 0; out(f"integral of (1 - t)|D(t)|: {aD.mean():.4f}, |I_D| over it {abs(D.mean()) / max(aD.mean(), 1e-30):.2f} (1 = one sign along the path); sum over groups of |I_D,k| {np.abs(site[..., 0].mean(0)).sum():.4f}")
    # C0
    ok = abs(clo.mean()) <= .05 * g and np.sqrt((clo ** 2).mean()) <= .10 * g; out(f"points a window {int(di['n'].min())} to {int(di['n'].max())}, error estimate a window, largest {di['err'].max():.1e} nat"); out(f"C0 closure: mean {clo.mean():+.2e}, rms a window {np.sqrt((clo ** 2).mean()):.2e}, over |gap| {abs(clo.mean()) / g:.3f} and {np.sqrt((clo ** 2).mean()) / g:.3f}")
    pc = [np.array([partial(di, w, T) for w in range(W)]) - so["Lg"][:, j] for j, T in enumerate((.25, .5, .75))]; out("  partial closures, integral of (T - t) L'' to T against L(T), mean over |gap|: " + ", ".join(f"T {T}: {abs(x.mean()) / g:.3f}" for T, x in zip((.25, .5, .75), pc))); ok &= max(abs(x.mean()) for x in pc) <= .05 * g
    if "step" in Z:
        st = Z["step"]; n = len(st["I"]); dq = np.abs((st["I"][:, :7] - I[:n]).mean(0)) / g; out(f"  every panel halved, {n} windows, points {list(di['n'][:n])} to {list(st['n'])}: change of the mean over |gap| " + ", ".join(f"{c} {x:.3f}" for c, x in zip(COLS, dq)))
        ok &= dq.max() <= .05
    else: out("  no step.npz: the numerical control is missing, every verdict below is provisional")
    V["C0"] = "HOLDS" if ok else "FAILS"; out("C0 " + V["C0"])
    if not ok: out("nothing below is read"); return V
    # D lines
    bD = bra(idm, D); V["D1"] = "HOLDS (negative)" if bD[2] < 0 else "KILLED (positive)" if bD[1] > 0 else "UNRESOLVED"; out(f"D1 sign of I_D: {fm(bD)} nat, negative on {(D < 0).sum()} of {W} windows: {V['D1']}")
    lv = abs(bD[0]) / L1.mean(); out(f"   size against the LEVEL {lv:.3f} ({'at least' if lv >= .05 else 'under'} .05: practical size only, kills nothing)")
    if solid:
        bs = bra(lambda a, b: a / b, D, gap); x = abs(bs[0]); V["D2"] = "HOLDS" if x >= .25 else "KILLED" if x <= .10 else "UNRESOLVED"; out(f"D2 size against the GAP: I_D / gap {fm(bs)}: {V['D2']}, .25 {'separated' if bs[1] * bs[2] > 0 and (min(abs(bs[1]), abs(bs[2])) > .25 or max(abs(bs[1]), abs(bs[2])) < .25) else 'not separated'}")
    else: V["D2"] = "NOT READ (the gap is not separated from 0)"; out("D2 " + V["D2"])
    r = np.abs(gap) - np.abs(gap - D); c, c_ = int((r > 0).sum()), int((r < 0).sum()); hi = np.ceil(.75 * W); V["D3"] = "EXPLAINS" if c >= hi else "COUNTERBALANCES" if c_ >= hi else "MIXED"; out(f"D3 windows where |gap - I_D| < |gap|: {c} of {W}; mean of |gap| - |gap - I_D| {fm(bra(idm, r))}: {V['D3']}")
    M = site[..., 0].mean(0); out(f"depth profile of I_D (nat): blocks 0-3 {M[:8].sum():+.4f}, 4-13 {M[8:28].sum():+.4f}, 14-27 {M[28:].sum():+.4f}; attention {M[0::2].sum():+.4f}, MLP {M[1::2].sum():+.4f}; five largest groups " + ", ".join(f"{k}: {M[k]:+.4f}" for k in np.argsort(-np.abs(M))[:5]))
    ax = Z.get("axes") or Z.get("axlite"); full = "axes" in Z
    if ax is None: out("no axes.npz: gap_G, gap_K and every share of the gap by a curvature are NOT separated. gap_G + gap_K = gap - I_D " + fm(bra(idm, gap - D))); V |= dict.fromkeys(("H1", "H2", "H3"), "NOT READ (axes missing)"); return V
    Ia = ax["I"][..., :7]
    if not full: out("axlite.npz: G and K_head of the solo paths only. Their internal curvatures are L(e_i) - I_G - I_K_head, BY SUBTRACTION: the solo closure is empty, H2 rests on it, H3 cannot be read"); Ia = Ia.copy(); Ia[..., 3] = Ls - Ia[..., 0] - Ia[..., 2]; Ia[..., 4:] = 0
    cs = Ia.sum(-1) - Ls; out(f"solo paths: closure against the true L(e_i), sum over groups, mean {cs.sum(1).mean():+.2e} ({abs(cs.sum(1).mean()) / g:.3f} of |gap|), worst group mean {np.abs(cs.mean(0)).max():.1e}; largest solo I_D {np.abs(Ia[..., 1]).max():.1e}")
    ea = 0.
    if "axstep" in Z: a2 = Z["axstep"]; n = len(a2["I"]); j = np.array(a2["axs"]) - 1; e_ = (a2["I"][..., :7] - Ia[:n][:, j]).sum(1).mean(0); e_[3:] = e_[3:] if full else e_[3:].sum() * np.array([1, 0, 0, 0]); ea = np.abs(e_).max() / g; out("  resolution raised on " + str(len(j)) + " solo paths, summed change over |gap| " + ", ".join(f"{c} {abs(x) / g:.3f}" for c, x in zip(COLS, e_)))
    if abs(cs.sum(1).mean()) > .05 * g or ea > .05: out("solo paths do not close: H1 to H3 not read"); V |= dict.fromkeys(("H1", "H2", "H3"), "NOT READ (solo closure)"); return V
    DX = I - Ia.sum(1); ki = [COLS.index(k) for k in INT]; hd, kn, inn = DX[:, 2], DX[:, 3], DX[:, ki].sum(1)
    for j, k in enumerate(COLS if full else COLS[:4]): out(f"  gap_{k if full or j < 3 else 'all internal curvatures'} {fm(bra(idm, DX[:, j]))} nat" + (f", share of the gap {fm(bra(lambda a, b: a / b, DX[:, j], gap))}" if solid else ""))
    if solid:
        s = bra(lambda a, b: a / b, hd, gap); V["H1"] = "HOLDS" if s[0] >= .25 else "KILLED" if s[0] <= .05 else "UNRESOLVED"; out(f"H1 share of the last norm {fm(s)}: {V['H1']}, .25 {sep(s, .25)}")
        if not full: V["H3"] = "NOT READ (axlite)"
        s = bra(lambda a, b: a / b, kn, gap) if full else None
        if full: V["H3"] = "HOLDS" if s[0] >= .10 else "KILLED" if s[0] <= .02 else "UNRESOLVED"; out(f"H3 share of the stream norms inside the blocks {fm(s)}: {V['H3']}, .10 {sep(s, .10)}")
    else: V["H1"] = V["H3"] = "NOT READ (the gap is not separated from 0)"
    d = bra(lambda a, b: abs(a) - abs(b), hd, inn); V["H2"] = "HOLDS" if d[1] > 0 else "KILLED" if d[2] < 0 else "UNRESOLVED"; out(f"H2 |gap_K_head| - |gap of all internal curvatures| {fm(d)}, sum of the absolute values by type {sum(abs(DX[:, k].mean()) for k in ki):.4f}: {V['H2']}")
    if not full: return V
    pn = (site[..., 1] - ax["J"][..., 1].sum(1)).mean(0); out("  gap_K_norm by site, five largest: " + ", ".join(f"{k}: {pn[k]:+.4f}" for k in np.argsort(-np.abs(pn))[:5])); return V
def synth():
    """planted integrals (nat): D-sites carry the direct part. noise: relative, a window"""
    rng = np.random.default_rng(7); W, N = 16, 56
    def make(diag, solo, noise=.05, bug=None):
        """diag: 7 terms of the level; solo: 7 sums over the solo paths"""
        z = 1 + noise * rng.standard_normal((W, 7)); I = np.array(diag) * z; Is = np.array(solo) * (1 + noise * rng.standard_normal((W, 7))); sh = rng.dirichlet(np.ones(N - 1)); site = np.zeros((W, N, 5))
        site[:, 1:, 0] = I[:, 1:2] * sh; site[:, 1:, 1:] = I[:, None, 3:7] * sh[:, None]
        at = np.concatenate([Is[:, None] * sh[None, :, None], np.zeros((W, N - 1, 1))], -1); L1 = I.sum(1); Ls = np.concatenate([np.zeros((W, 1)), Is.sum(1)[:, None] * sh], 1)
        I0 = I
        if bug == "factor 2 forgotten": I = I.copy(); I[:, 1] /= 2
        if bug == "no projector": L1 = L1 * 1.03
        as_ = np.zeros((W, N - 1, N, 5)); axs = [1, 21, 54]; n_ = np.full(W, 33)
        st = dict(I=I[:4], n=n_[:4]); t = np.linspace(0, 1, 17); X_ = 2 * I[:, None] * (1 - t)[None, :, None]; Pn = np.array([[j / 4, (j + 1) / 4] for j in range(4)])[None].repeat(W, 0); Lg = np.stack([x * x * I0.sum(1) for x in (.25, .5, .75)], 1); return dict(solo=dict(L1=L1, L0=np.zeros(W), Lg=Lg, Ls=Ls), diag=dict(t=t[None].repeat(W, 0), X=X_, P=Pn, I=I, J=site, absD=np.abs(I[:, 1]), n=n_, err=0. * L1), step=st, axes=dict(I=at, J=as_), axstep=dict(I=at[:4][:, [a - 1 for a in axs]], axs=axs))
    C = [("agent 2's counterexample: direct 3.5 % of the level, 87 % of a negative gap", dict(diag=[.1196, -.004089, 0, 0, 0, 0, 0], solo=[.120227, 0, 0, 0, 0, 0, 0], noise=.0005), dict(C0="HOLDS", D1="HOLDS (negative)", D2="HOLDS", D3="EXPLAINS", H1="KILLED", H3="KILLED")),
         ("agent 2's masked toys: positive gap, negative direct, head above inside", dict(diag=[.70, -.05, .20, .03, .01, .005, .005], solo=[.55, 0, .04, .01, .005, 0, 0]), dict(C0="HOLDS", D1="HOLDS (negative)", D2="UNRESOLVED", D3="COUNTERBALANCES", H1="HOLDS", H2="HOLDS", H3="UNRESOLVED")),
         ("stream norms carry the gap, head nothing", dict(diag=[.60, .10, .02, .40, 0, 0, 0], solo=[.55, 0, .02, .10, 0, 0, 0]), dict(C0="HOLDS", D1="KILLED (positive)", D3="EXPLAINS", H1="KILLED", H2="KILLED", H3="HOLDS")),
         ("no gap: shares must not be read", dict(diag=[.60, 0, .02, 0, 0, 0, 0], solo=[.60, 0, .02, 0, 0, 0, 0]), dict(D2="NOT READ (the gap is not separated from 0)")),
         ("planted bug: factor 2 forgotten", dict(diag=[.70, -.05, .20, .03, .01, .005, .005], solo=[.55, 0, .04, .01, .005, 0, 0], bug="factor 2 forgotten"), dict(C0="FAILS")),
         ("planted bug: level 3 % off", dict(diag=[.70, -.05, .20, .03, .01, .005, .005], solo=[.55, 0, .04, .01, .005, 0, 0], bug="no projector"), dict(C0="FAILS"))]
    good = True
    for nm, kw, want in C:
        Z = make(**kw); L = []; V = read(Z, L.append); miss = {k: (V.get(k), v) for k, v in want.items() if V.get(k) != v}
        if nm.startswith("no gap") and V["C0"] == "FAILS": miss = {}                 # with no gap the closure scale is empty: refusing is a right answer too
        I = Z["diag"]["I"].mean(0); print(("ok   " if not miss else "FAIL "), nm, "|", V, "|", miss or "", f"| I_D read {I[1]:+.4f}"); good &= not miss
        if nm.startswith("agent 2's masked"): print("  full print of this case:"); [print("   ", l) for l in L]
    Z = make([.70, -.05, .20, .03, .01, .005, .005], [.55, 0, .04, .01, .005, 0, 0]); a = Z.pop("axes"); a["I"][..., 3:7] = 0; Z["axlite"] = a; V = read(Z, lambda *_: 0); g_ = (V["H1"], V["H2"], V["H3"]) == ("HOLDS", "HOLDS", "NOT READ (axlite)"); good &= g_; print("ok   " if g_ else "FAIL ", "axlite in place of axes |", V)
    Z.pop("axlite"); Z.pop("step"); V = read(Z, lambda *_: 0); g_ = V["H1"].startswith("NOT READ") and V["D3"] == "COUNTERBALANCES"; good &= g_; print("ok   " if g_ else "FAIL ", "solo and diag only |", V)
    print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    read({s: dict(np.load(LD / f"{s}.npz")) for s in ("solo", "diag", "step", "axes", "axlite", "axstep") if (LD / f"{s}.npz").exists()})
