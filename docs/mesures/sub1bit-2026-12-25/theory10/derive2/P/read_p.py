"""Sealed read-out of cut24.py (real.npz, map.npz, step.npz) and swap.py (one.npz, two.npz). usage: read_p.py cut | swap | split | synth  (split = secondary readings of M1, no sealed line)
Panel mean = mean over 4 nodes, windows, positions. R1(p, x) = 1 - sum (x - p)^2 / sum x^2 over panels, p used as it is: no fitted scale anywhere. Slope = sum p x / sum p^2, reported.
Brackets: 4,000 draws of quadruplets AND windows together, 2.5 and 97.5 %. 'separated' = the bracket excludes the threshold. The point value decides. rms of panel means are debiased for the window noise (2 SE^2 inside a draw)."""
import sys; sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P"); from pcommon import *
NDR = 4000
R1 = lambda p, x: 1 - ((x - p) ** 2).sum() / (x ** 2).sum()
slope = lambda p, x: (p * x).sum() / (p ** 2).sum()
sign = lambda p, x: float((p * x > 0).mean())
cosu = lambda p, x: (p * x).sum() / np.sqrt((p ** 2).sum() * (x ** 2).sum())
def rank(x): x = np.asarray(x, float); return np.array([(x < a).sum() + ((x == a).sum() - 1) / 2 for a in x])
def spear(a, b): a, b = rank(a), rank(b); a, b = a - a.mean(), b - b.mean(); d = np.sqrt((a ** 2).sum() * (b ** 2).sum()); return (a * b).sum() / d if d > 0 else 0.
def boot(f, pi, W, seed=20261231):
    """point value and bracket of the vector f(panels, windows)"""
    g = np.random.default_rng(seed); pi = np.asarray(pi); p = np.array(f(pi, np.arange(W), 1)); d = np.array([f(g.choice(pi, len(pi)), g.integers(0, W, W), 2) for _ in range(NDR)]); return p, *np.nanpercentile(d, [2.5, 97.5], axis=0)
def show(n, p, lo, hi, thr=None): print(f"  {n:58}{p:7.2f} [{lo:.2f}, {hi:.2f}]" + ("" if thr is None else f"  threshold {thr:.2f}: " + ("separated" if lo > thr or hi < thr else "not separated")))
def drms(X, pi, wi, k):
    """debiased rms over panels of the panel means. X panels x windows"""
    return np.sqrt(max(np.mean(X[pi][:, wi].mean(1) ** 2 - k * X[pi].var(1, ddof=1) / X.shape[1]), 1e-14))

def read_cut(real, mp, quads, step=None):
    """returns dict line -> verdict"""
    Y, y = real["O"].mean(1), mp["O"].mean(1); con = lambda K: K[:, 0] - K[:, 1] - K[:, 2] + K[:, 3]; m = lambda a: a.mean(2); G, NL, F = (m(Y[..., j]) for j in range(3)); Dr = NL - F; g, nl, f = (m(y[..., j]) for j in range(3)); d = nl - f; C, c = con(real["K"]), con(mp["K"]); W = C.shape[1]
    F2, D2 = m(Y[..., 2] ** 2), m((Y[..., 1] - Y[..., 2]) ** 2); first = np.array([q["first"] for q in quads]); S0 = np.where(first == 1)[0]; PR = np.where(first > 1)[0]; AL = np.arange(len(first)); V = {}; mm = lambda X, pi, wi: X[pi][:, wi].mean(1)
    print("panel  stratum first |   C  (SE)   |  GN    FIXED  DIRECT (SE) | map GN  FIXED  DIRECT   C | size ratio | closure   (1e-3 nat)")
    for i, q in enumerate(quads): se = lambda X: X[i].std(ddof=1) / W ** .5; print(f"  {q['id']} {q['stratum']} {q['cell']:12} {first[i]:3d} |" + "".join(f"{1e3 * v:7.2f}" for v in (C[i].mean(), se(C), G[i].mean(), F[i].mean(), Dr[i].mean(), se(Dr), g[i].mean(), f[i].mean(), d[i].mean(), c[i].mean())) + f" | {np.sqrt(D2[i].mean() / F2[i].mean()):.2f} | {1e3 * (G[i] + NL[i] - C[i]).mean():+.2f}")
    print(f"closure GN + NL - C, rms over rms C: real {np.sqrt(((G + NL - C).mean(1) ** 2).mean() / (C.mean(1) ** 2).mean()):.3f}, map {np.sqrt(((g + nl - c).mean(1) ** 2).mean() / (c.mean(1) ** 2).mean()):.3f}")
    fn = lambda pi, wi, k: (R1(mm(Dr, pi, wi), mm(NL, pi, wi)), R1(mm(F, pi, wi), mm(NL, pi, wi)), R1(mm(d, pi, wi), mm(Dr, pi, wi)), sign(mm(d, pi, wi), mm(Dr, pi, wi)), slope(mm(d, pi, wi), mm(Dr, pi, wi)), R1(mm(g + d, pi, wi), mm(C, pi, wi)), R1(mm(g, pi, wi), mm(C, pi, wi)), R1(mm(g + d, pi, wi), mm(C, pi, wi)) - R1(mm(g, pi, wi), mm(C, pi, wi)), R1(mm(c, pi, wi), mm(C, pi, wi)), sign(mm(g + d, pi, wi), mm(C, pi, wi)), slope(mm(g + d, pi, wi), mm(C, pi, wi)),
        1e3 * (drms(G, pi, wi, k) - drms(NL, pi, wi, k)), drms(Dr, pi, wi, k) / np.sqrt(D2[pi][:, wi].mean()), drms(F, pi, wi, k) / np.sqrt(F2[pi][:, wi].mean()))
    nm = ("P1  R1 of DIRECT alone on NL, real", "    R1 of FIXED alone on NL, real", "P2  R1 of map DIRECT on real DIRECT", "P2  share of equal signs", "    slope of real on map DIRECT (reported)", "P3  R1 of map GN + map DIRECT on real C", "    R1 of map GN alone on real C", "P3  the first minus the second, paired", "    R1 of the map's own C on real C", "    share of equal signs, map GN + DIRECT and C", "    slope of C on map GN + DIRECT (reported)", "P5a debiased rms GN minus debiased rms NL, real (1e-3)", "    coherence of DIRECT, real", "    coherence of FIXED, real"); th = (.5, None, 0., 2 / 3, None, .3, None, 0., None, None, None, 0., None, None); res = {}
    zc = np.abs(C.mean(1)) > 2 * C.std(1, ddof=1) / W ** .5
    for lab, pi in (("PRIMARY: 18 panels without group 1", PR), ("STRATUM S0: 6 panels with group 1", S0), ("beside: all 24", AL), ("beside: without group 1 and |C| beyond 2 window SE", np.where(zc & (first > 1))[0])):
        if len(pi) < 3: print(lab, "fewer than 3 panels"); continue
        p, lo, hi = boot(fn, pi, W); res[lab[:7]] = (p, lo, hi); print(lab, f"({len(pi)})"); [show(n, *x) for n, *x in zip(nm, p, lo, hi, th)]
    p, lo, hi = res["PRIMARY"]; V["P1"] = "HOLDS" if p[0] > .5 else "KILLED" if p[0] <= max(0., p[1]) else "UNRESOLVED"                          # R1(DIRECT) <= R1(FIXED) is the same as rms FIXED >= rms DIRECT
    V["P2"] = "KILLED" if p[2] <= 0 else "HOLDS" if p[3] >= 2 / 3 - 1e-9 else "MIXED: R1 above 0, signs under 2/3"
    V["P3"] = "KILLED" if p[5] <= 0 or p[7] <= 0 else "HOLDS" if p[5] >= .3 else "UNRESOLVED"
    a, b = res["STRATUM"][0][11], res["STRATUM"][0][0]; V["P5"] = "HOLDS: block 0 is another regime" if a > 0 and b < .5 else "KILLED: block 0 is no exception" if a <= 0 and b >= .5 else "MIXED"
    print(f"  S0: panels where FIXED and DIRECT have opposite signs {int((F[S0].mean(1) * Dr[S0].mean(1) < 0).sum())} of {len(S0)}; the others {int((F[PR].mean(1) * Dr[PR].mean(1) < 0).sum())} of {len(PR)}")
    h = lambda pi, wi, k: (spear(first[pi], np.sqrt(D2[pi][:, wi].mean(1) / F2[pi][:, wi].mean(1))),); print("P6, Spearman of the depth of the shallowest gated group with the size ratio (rms a position, DIRECT over FIXED)")
    for lab, pi in (("P6  all 24", AL), ("    without group 1, 18", PR)):
        x = [float(t[0]) for t in boot(h, pi, W)]; show(lab, *x, .5)
        if pi is AL: V["P6"] = "HOLDS" if x[0] > .5 else "KILLED" if x[0] < .2 else "UNRESOLVED"
    if step is not None:
        i = [[q["id"] for q in quads].index(str(k)) for k in step["ids"]]; s = step["O"].mean((1, 2, 3)); print("step, DIRECT at h = .1 and .2 (1e-3)", [(quads[a]["id"], round(1e3 * (s[j, 1] - s[j, 2]), 3), round(1e3 * Dr[a].mean(), 3)) for j, a in enumerate(i)], "| FIXED", [(round(1e3 * s[j, 2], 3), round(1e3 * F[a].mean(), 3)) for j, a in enumerate(i)])
    print("VERDICTS", V); return V

def read_swap(one, two=None, tan=None):
    ids = [str(x) for x in one["ids"]]; col = [str(x) for x in one["cols"]]; sg = one["sign"]; T = np.einsum("p,anpwc->awc", sg, one["Y"]) / 4; W = T.shape[1]; keep = np.array([i for i, n in enumerate(ids) if not n.startswith("q07")]); NU = {n: [col.index(f"{n}{i}") for i in range(8)] for n in ("AS", "ES", "GS")}; mm = lambda c, pi, wi: T[pi][:, wi, c].mean(1)
    print("panel   DIRECT (SE) | swap 1 | scalar | next group's A | mean |null| AS, ES, GS   (1e-3 nat)"); [print(f"  {n} {1e3 * T[i, :, 0].mean():7.2f} ({1e3 * T[i, :, 0].std(ddof=1) / W ** .5:.2f}) |" + "".join(f"{1e3 * T[i, :, c].mean():7.2f}" for c in (1, 2, 3)) + " |" + "".join(f"{1e3 * np.abs(T[i][:, NU[k]].mean(0)).mean():7.2f}" for k in NU)) for i, n in enumerate(ids)]
    if tan is not None: t = tan["O"].mean((1, 3)); o = [list(map(str, tan["ids"])).index(n) for n in ids]; print("cross-check with N/tan.npz, same panels and windows, largest window gap (1e-3): DIRECT", round(1e3 * np.abs(t[o][..., 2] - T[..., 0]).max(), 3), "| rotated, s0", round(1e3 * np.abs(t[o][..., 4] - T[..., col.index("ES0")]).max(), 3), "| rms DIRECT a window", round(1e3 * np.sqrt((T[..., 0] ** 2).mean()), 3))
    def fn(pi, wi, k):
        x = mm(0, pi, wi); a = [mm(c, pi, wi) for c in (1, 2, 3)]; r = [R1(p, x) for p in a]; nu = {n: np.array([R1(mm(c, pi, wi), x) for c in NU[n]]) for n in NU}; return [r[0], sign(a[0], x), slope(a[0], x), cosu(a[0], x), r[1], slope(a[1], x), cosu(a[1], x), r[0] - r[1], r[2]] + [np.median(nu[n]) for n in NU] + [max(nu[n].max() for n in NU), r[0] - max(0., max(np.median(nu[n]) for n in NU))]
    nm = ("SW1 R1 of swap 1 on real DIRECT", "SW1 share of equal signs", "SW1 slope of real on swap 1", "    uncentred cosine", "    R1 of the scalar cut", "    slope of the scalar cut", "    uncentred cosine of the scalar cut", "SW3 R1 swap 1 minus R1 scalar, paired", "    R1 with the next group's A", "    null AS (A, rotated), median R1 of 8", "    null ES (real response, rotated), median R1 of 8", "    null GS (Gaussian, same norm), median R1 of 8", "    best of the 24 nulls", "SW2 R1 swap 1 minus the best null median (or 0), paired"); th = (.8, None, None, None, None, None, None, 0., None, None, None, None, None, 0.)
    for lab, pi in (("PRIMARY: 7 panels without q07s", keep), ("beside: 8 panels", np.arange(len(ids)))):
        p, lo, hi = boot(fn, pi, W); print(lab); [show(n, *x) for n, *x in zip(nm, p, lo, hi, th)]
        if pi is keep: P = p; L = lo
    V = {}; ok = P[0] >= .8 and .8 <= P[2] <= 1.25 and P[1] >= 6 / 7 - 1e-9; beats = P[0] > max(0., P[12]); V["SW1"] = "KILLED" if P[0] < .5 or not beats else "HOLDS" if ok else "PARTIAL"; V["SW2"] = "HOLDS" if L[13] > 0 else "KILLED" if P[13] <= 0 else "NOT SEPARATED"; V["SW3"] = "HOLDS: the matrix adds to one number a group" if L[7] > 0 else "KILLED: one number a group does as well" if P[7] <= 0 else "NOT SEPARATED"
    M = one["M"].sum((1, 3)); A = np.einsum("anpwc->apwc", one["Y"]) / 4; q = json.loads((TH / "interact/panels.json").read_text()); PPn = {p["id"]: p["q"] for p in q["panels"]}; kd = np.array([[max(PPn[n][x], PPn[n][z]) % 2 for x, z in ("ab", "ac", "db", "dc")] for n in ids])
    for lab, z in (("MLP", 1), ("attention", 0)):
        s = (kd == z) & np.isin(np.arange(len(ids)), keep)[:, None]
        if s.any(): x, a = A[s].mean(1)[:, 0], A[s].mean(1)[:, 1]; n = M[s].sum(0); print(f"  by pair, downstream {lab} ({int(s.sum())} pairs, reported): R1 {R1(a, x):.2f}, slope {slope(a, x):.2f}, signs {sign(a, x):.2f} | vectors: <E,A>/|A|^2 {n[2] / n[1]:.2f}, |A|/|E| {np.sqrt(n[1] / n[0]):.2f}, cosine {n[2] / np.sqrt(n[0] * n[1]):.2f}")
    if two is not None:
        t2 = np.einsum("p,anpw->aw", sg, two["Y"][..., 1]) / 4; f2 = lambda pi, wi, k: (R1(t2[pi][:, wi].mean(1), mm(0, pi, wi)), sign(t2[pi][:, wi].mean(1), mm(0, pi, wi)), slope(t2[pi][:, wi].mean(1), mm(0, pi, wi))); p, lo, hi = boot(f2, keep, W); print("SWAP 2, A in every transport too, 7 panels"); [show(n, *x) for n, *x in zip(("SW4 R1 on real DIRECT", "    share of equal signs", "    slope"), p, lo, hi)]
        V["SW4"] = "both good: the map's deficit is its node state, sources or readout" if ok and p[0] >= .8 and .8 <= p[2] <= 1.25 and p[1] >= 6 / 7 - 1e-9 else "swap 1 good, swap 2 not: the operator fails by accumulation in the transports" if ok else "read only beside SW1"
    print("VERDICTS", V); return V

def read_split(one):
    """SECONDARY readings of M1/RESULT.md ('Predictions to check tonight'), written before any result. They change no sealed line and enter no sealed verdict. Bare pairs: before the gate signs. Pair mean = mean over 4 nodes and 16 windows"""
    col = [str(x) for x in one["cols"]]
    if "E_up" not in col: print("no adjoint split in this file"); return {}
    ids = [str(x) for x in one["ids"]]; Z = one["Y"].mean(1); W = Z.shape[2]; q = {p["id"]: p["q"] for p in json.loads((TH / "interact/panels.json").read_text())["panels"]}; pr = [[tuple(sorted((q[n][x], q[n][z]))) for x, z in ("ab", "ac", "db", "dc")] for n in ids]; mlp = np.array([[k % 2 == 1 for _, k in p] for p in pr]); names = ["E", "E_own", "E_up", "E_rest", "A", "A_own", "A_up", "A_rest", "SC"]; ci = {n: col.index(n) for n in names}; V = {}
    print("\nSECONDARY (M1): bare pairs, 1e-3 nat:  panel (j, k) kind of k | E = own + up + rest | A = own + up + rest")
    for a, n in enumerate(ids):
        for i, (j, k) in enumerate(pr[a]): m = {c: 1e3 * Z[a, i, :, ci[c]].mean() for c in names}; print(f"  {n} ({j:2d},{k:2d}) {'MLP' if mlp[a, i] else 'att'} | {m['E']:+7.2f} = {m['E_own']:+7.2f} {m['E_up']:+7.2f} {m['E_rest']:+7.2f} | {m['A']:+7.2f} = {m['A_own']:+7.2f} {m['A_up']:+7.2f} {m['A_rest']:+7.2f}")
    if "split_closure" in one: print(f"  largest closure gap of the run, over the column's rms at a node: {float(one['split_closure']):.1e}")
    with np.errstate(all="ignore"):
        for lab, pi in (("all 8 panels, 32 pairs", np.arange(len(ids))), ("without q07s, 28 pairs", np.array([i for i, n in enumerate(ids) if not n.startswith("q07")]))):
            print(lab, "| share of negative pairs, count, signed mean over rms; brackets over quadruplets and windows"); n_ = 4 * len(pi); M = lambda c, p, w: Z[p][:, :, w][..., ci[c]].mean(2)
            for c in names:
                f = lambda p, w, k: (float((M(c, p, w) < 0).mean()), M(c, p, w).mean() / np.sqrt((M(c, p, w) ** 2).mean())); p, lo, hi = boot(f, pi, W); print(f"  {c:7} negative {p[0] * n_:3.0f} of {n_} [{lo[0] * n_:.0f}, {hi[0] * n_:.0f}]   mean / rms {p[1]:+.2f} [{lo[1]:+.2f}, {hi[1]:+.2f}]")
                if n_ == 32 and c in ("E", "E_up"): V[c] = (p, lo, hi)
            f = lambda p, w, k: tuple(M(c, p, w)[mlp[p] == t].__lt__(0).mean() if (mlp[p] == t).any() else np.nan for c in ("E", "E_up") for t in (True, False)); g = lambda p, w, k: (lambda a: a + (a[0] - a[1], a[2] - a[3]))(f(p, w, k)); p, lo, hi = boot(g, pi, W); nm = int(mlp[pi].sum())
            for i, t in enumerate((f"E negative, MLP downstream ({nm} pairs)", f"E negative, attention downstream ({n_ - nm})", "E_up negative, MLP downstream", "E_up negative, attention downstream", "E: MLP share minus attention share", "E_up: MLP share minus attention share")): show(t, p[i], lo[i], hi[i], 0. if i > 3 else None)
            f = lambda p, w, k: tuple((M(c, p, w) * M("E", p, w)).sum() / (M("E", p, w) ** 2).sum() for c in ("E_own", "E_up", "E_rest")); p, lo, hi = boot(f, pi, W); [show(f"share of the total carried by {c} (slope on E; the three sum to 1)", p[i], lo[i], hi[i]) for i, c in enumerate(("own", "up", "rest"))]
    n, r_ = round(V["E"][0][0] * 32), V["E"][0][1]; u = round(V["E_up"][0][0] * 32); sep = lambda x, t: "separated" if x[2][0] * 32 < t or x[1][0] * 32 > t else "NOT separated"
    S = {"M1 total": "KILLED" if n <= 16 or r_ >= 0 else "AS PREDICTED" if n >= 21 and r_ <= -.30 else "UNRESOLVED", "M1 up": "DEAD" if u <= 20 else "AS PREDICTED" if u >= 26 else "UNRESOLVED"}
    print(f"SECONDARY READING, not a sealed line: total {n} of 32 negative, mean / rms {r_:+.2f}: {S['M1 total']} (count {sep(V['E'], 16)} from 16) | up {u} of 32: {S['M1 up']} (count {sep(V['E_up'], 20)} from 20)"); return S

def synth():
    """planted truths, invented numbers only"""
    g = np.random.default_rng(3); quads = json.loads((PD / "quads.json").read_text())["quads"]; first = np.array([q["first"] for q in quads]); n = 24; W = 16; s0 = first == 1; ok = True
    def build(case):
        amp = g.standard_t(4, n) * 3e-3; D = amp.copy(); F = g.normal(0, .5e-3, n); G = g.normal(0, .8e-3, n)
        if case != "block 0 like the others": G[s0] = -8e-3 + g.normal(0, 2e-3, s0.sum()); F[s0] = -D[s0] * .8
        if case == "NL carried by FIXED": F, D = 3 * D, .3 * F
        ds = .65 * D + g.normal(0, 1e-3, n) if case != "map direct unrelated" else g.permutation(D) * g.choice([-1, 1], n); gs = .8 * G
        rat = .8 + 1.6 * first / 55 if case != "depth unrelated" else g.uniform(.8, 2.4, n); sD = .06 * np.ones(n); sF = sD / rat
        tok = lambda mean, sd: mean[:, None, None, None] + g.normal(0, 1, (n, 4, W, 256)) * sd[:, None, None, None] * 2; tF, tD, tG = tok(F, sF), tok(D, sD), tok(G, sF)
        t2 = [tok(x, .7 * s) for x, s in ((F, sF), (ds, sD), (gs, sF))]; mk = lambda a, b, c: (lambda O: dict(O=O, K=np.stack([(O[..., 0] + O[..., 1]).mean((1, 3))] + [np.zeros((n, W))] * 3, 1)))(np.stack([c, a + b, a], -1)); return mk(tF, tD, tG), mk(t2[0], t2[1], t2[2])
    for case, want in (("everything holds", dict(P1="HOLDS", P2="HOLDS", P3="HOLDS", P5="HOLDS", P6="HOLDS")), ("NL carried by FIXED", dict(P1="KILLED")), ("map direct unrelated", dict(P2="KILLED", P3="KILLED")), ("depth unrelated", dict(P6=("KILLED", "UNRESOLVED"))), ("block 0 like the others", dict(P5="KILLED"))):
        print("\n#### SYNTHETIC cut:", case); V = read_cut(*build(case), quads); r = all(V[k].startswith(v) for k, v in want.items()); ok &= r; print("#### planted verdict", want, "->", "RIGHT" if r else "WRONG")
    import re; ids = ["q07s", "q13s", "q15s", "q08s", "q14s", "q03s", "q11s", "q12s"]; col = ["E", "A", "SC", "An"] + [f"{a}{i}" for a in ("AS", "ES", "GS") for i in range(8)]; sg = np.array([1, -1, -1, 1.])
    def bs(case):
        E = g.normal(0, 3e-3, (8, 4)) * sg; nz = lambda s: g.normal(0, s, (8, 4)); Y = np.zeros((8, 4, 4, W, 28)); m = np.zeros((8, 4, 28)); m[..., 0] = E; m[..., 1] = dict(carries=.95 * E + nz(.3e-3), unrelated=nz(3e-3), half=.5 * E + nz(.2e-3), scalar=.95 * E + nz(.3e-3))[case]; m[..., 2] = E + nz(.1e-3) if case == "scalar" else .5 * E + nz(1.5e-3); m[..., 3] = nz(3e-3); m[..., 4:] = g.normal(0, 1.5e-3, (8, 4, 24))
        w = g.normal(0, 3e-3, (8, 1, 4, W, 1)); Y = m[:, None, :, None] * (1 + w * 100) + g.normal(0, .5e-3, (8, 4, 4, W, 28)); return dict(ids=ids, cols=col, sign=sg, Y=Y, M=np.ones((8, 4, 4, W, 4)))
    for case, want in (("carries", dict(SW1="HOLDS", SW2="HOLDS", SW3="HOLDS")), ("unrelated", dict(SW1="KILLED")), ("half", dict(SW1="PARTIAL")), ("scalar", dict(SW1="HOLDS", SW3="KILLED"))):
        print("\n#### SYNTHETIC swap:", case); V = read_swap(bs(case)); r = all(V[k].startswith(v) for k, v in want.items()); ok &= r; print("#### planted verdict", want, "->", "RIGHT" if r else "WRONG")
    for case, want in (("up carries a negative sign", {"M1 total": "AS PREDICTED", "M1 up": "AS PREDICTED"}), ("no sign", {"M1 total": "KILLED", "M1 up": "DEAD"}), ("total negative, up without a sign", {"M1 total": "AS PREDICTED", "M1 up": "DEAD"})):
        b = bs("carries"); m = lambda s, sd: np.abs(g.normal(s, sd, (8, 4))); al = np.array([[1, -1, 1, -1]] * 8) * 1.; al[1::2] *= -1; neg = -np.ones((8, 4)); up = (neg if case.startswith("up") else al) * m(2e-3, .3e-3); own = al * m(.5e-3, .1e-3); rest = (-m(5e-3, .3e-3) if case.startswith("total") else al * m(.3e-3, .1e-3)); P3 = np.stack([own, up, rest], -1)[:, None, :, None] + g.normal(0, .3e-3, (8, 4, 4, W, 3)); b["Y"][..., 0] = P3.sum(-1); b["Y"] = np.concatenate([b["Y"], P3, P3], -1); b["cols"] = col + [f"{x}_{y}" for x in "EA" for y in ("own", "up", "rest")]
        print("\n#### SYNTHETIC split:", case); V = read_split(b); r = V == want; ok &= r; print("#### planted verdict", want, "->", "RIGHT" if r else "WRONG")
    print("\nALL PLANTED VERDICTS", "RIGHT" if ok else "WRONG"); return ok
def ld(f): return np.load(PD / f) if (PD / f).exists() else None
if __name__ == "__main__":
    md = sys.argv[1]
    if md == "synth": sys.exit(0 if synth() else 1)
    check_seal()
    if md == "cut": read_cut(ld("real.npz"), ld("map.npz"), json.loads((PD / "quads.json").read_text())["quads"], ld("step.npz"))
    if md == "split": read_split(ld("one.npz"))
    if md == "swap": read_swap(ld("one.npz"), ld("two.npz"), np.load(ND / "tan.npz") if (ND / "tan.npz").exists() else None)
