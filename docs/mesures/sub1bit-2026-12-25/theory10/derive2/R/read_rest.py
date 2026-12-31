"""Reader of rest.py (new.npz, old.npz). usage: read_rest.py all | synth | power
Pair value = mean over the 4 nodes, the windows and 256 positions, BARE (before the gate signs). gamma of a pair = sum <a, b> / sum <a, a> over positions, nodes and windows. R1(p, x) = 1 - sum (x - p)^2 / sum x^2 over pairs, no fitted scale.
Brackets: 4,000 draws of quadruplets AND windows together, 2.5 and 97.5 %; gamma is recomputed in every draw. The sign COUNTS are also given with quadruplets drawn and windows fixed: with windows drawn, small pairs change sign inside the draws and even a perfect predictor is separated in 3 % of cases (power_a1.txt, SPEC 6); a quadruplet brings its 4 pairs, the windows drawn are the same for all quadruplets. The 18 new quadruplets without group 1 decide (72 pairs)."""
import sys; sys.dont_write_bytecode = True; sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P"); from read_p import *
RD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/R"); NSG = 8; C0 = -2.006e-3; SMALL = .01; STABLE = .975; MAXSMALL = 1 / 3     # C0: mean E_rest of the 28 old pairs without q07s, P/one.npz
CR = ["E", "OWN", "U", "R", "aa", "ab", "bb", "vv", "GUT", "RG", "gg", "bg", "RC", "cc", "bc", "KL", "KLG", "KLC"] + [f"SB{i}" for i in range(NSG)] + [f"SG{i}" for i in range(NSG)]; C = {n: i for i, n in enumerate(CR)}
ST = ("A1  signs: gamma U right", "A1  signs: constant negative right", "A1  the first minus the second, paired", "    half-half accuracy of gamma U (constant = .50)", "    share of pairs with gamma > 0", "    share of pairs with U < 0",
      "A2  R1 of gamma U on R", "    R1 of the constant -2.006e-3 (old mean) on R", "    R1 of gamma U minus max(0, that constant), paired", "A2  orthogonal remainder, rms over rms R", "    share of pairs with |remainder| < |gamma U|", "    slope of R on gamma U", "    uncentred cosine of gamma U and R", "    gamma token by token: R1", "    gamma token by token: signs right",
      "B1  R1 of the scalar-gain rest on R", "B1  median R1, 8 sign surrogates of b", "B1  median R1, 8 sign surrogates of the gain rest", "B1  R1 minus max(0, both medians), paired", "    signs: scalar-gain rest right", "    signs: scalar-gain minus constant, paired", "    slope of R on the scalar-gain rest", "    uncentred cosine", "    R1 with one gain a type", "    R1 own gain a group minus one gain a type, paired",
      "    cosine of b and bg in the mu metric", "    |bg| / |b| in the mu metric", "A1w signs weighted by |R|: gamma U right", "A1w signs weighted by |R|: constant right", "A1w the first minus the second, paired", "    signs weighted by |R|: gain rest minus constant")
TH_ = {29: 0., 30: 0., 2: 0., 6: 0., 8: 0., 18: 0., 20: 0., 24: 0.}
def stats(m):
    """m: pairs x columns"""
    g = m[:, C["ab"]] / m[:, C["aa"]]; U, R, RG, RC = (m[:, C[n]] for n in ("U", "R", "RG", "RC")); p = g * U; wt = lambda z: np.abs(R[z]).sum() / np.abs(R).sum(); neg = R < 0; hit = p * R > 0; nb = [float(np.median([R1(m[:, C[f"{s}{i}"]], R) for i in range(NSG)])) for s in ("SB", "SG")]; r = R1(p, R); k = R1(np.full_like(R, C0), R); b = R1(RG, R); q = np.sqrt((R ** 2).mean()); bal = np.mean([hit[z].mean() for z in (neg, ~neg) if z.any()])
    return [hit.mean(), neg.mean(), hit.mean() - neg.mean(), bal, (g > 0).mean(), (U < 0).mean(), r, k, r - max(0., k), np.sqrt(((R - p) ** 2).mean()) / q, (np.abs(R - p) < np.abs(p)).mean(), slope(p, R), cosu(p, R), R1(m[:, C["GUT"]], R), sign(m[:, C["GUT"]], R),
            b, *nb, b - max(0., *nb), sign(RG, R), sign(RG, R) - neg.mean(), slope(RG, R), cosu(RG, R), R1(RC, R), b - R1(RC, R), m[:, C["bg"]].sum() / np.sqrt(m[:, C["bb"]].sum() * m[:, C["gg"]].sum()), np.sqrt(m[:, C["gg"]].sum() / m[:, C["bb"]].sum()), wt(hit), wt(neg), wt(hit) - wt(neg), wt(RG * R > 0) - wt(neg)]
def pooled(Z, pi, wi): return Z[pi][:, :, wi].mean(2).reshape(-1, Z.shape[-1])
def flags(Z, pi, seed=7):
    """per pair: a too small (|a| < SMALL |b|), gamma's sign not stable over windows"""
    m = pooled(Z, pi, np.arange(Z.shape[2])); small = np.sqrt(m[:, C["aa"]] / m[:, C["bb"]]) < SMALL; g = np.random.default_rng(seed); W = Z.shape[2]; s = np.sign(m[:, C["ab"]]); st = np.mean([np.sign(pooled(Z, pi, g.integers(0, W, W))[:, C["ab"]]) == s for _ in range(1000)], 0); return small, st < STABLE
def table(Z, pi, lab, quiet=False):
    with np.errstate(all="ignore"): p, lo, hi = boot(lambda a, w, k: stats(pooled(Z, a, w)), pi, Z.shape[2])
    if not quiet: print(f"\n{lab} ({len(pi)} quadruplets, {4 * len(pi)} pairs, {Z.shape[2]} windows), rms R {1e3 * np.sqrt((pooled(Z, pi, np.arange(Z.shape[2]))[:, C['R']] ** 2).mean()):.2f}e-3 nat"); [show(n, p[i], lo[i], hi[i], TH_.get(i)) for i, n in enumerate(ST)]
    f = lambda a, w, k: [stats(pooled(Z, a, np.arange(Z.shape[2])))[i] for i in (2, 20)]
    with np.errstate(all="ignore"): q = boot(f, pi, Z.shape[2])
    if not quiet: [show(n, q[0][i], q[1][i], q[2][i], 0.) for i, n in enumerate(("A1  gamma U minus constant, quadruplets drawn, windows fixed", "    gain rest minus constant, windows fixed"))]
    return p, lo, hi, q
def verdicts(t):
    p, lo, hi, q = t; V = {}; a, b = q[1][0] > 0, lo[30] > 0
    V["A1"] = "KILLED: gamma U's sign is no better than the constant" if p[2] <= 0 else "HOLDS" if a and b else "PARTIAL: the count only, the gain sits on small pairs" if a else "PARTIAL: the weighted share only" if b else "NOT SEPARATED from the constant"
    if p[4] == 1 and p[5] == 1: V["A1"] += " (gamma U is negative in every pair: it IS the constant, the line cannot hold)"
    V["A2"] = "HOLDS" if p[6] >= .5 and lo[6] > 0 and .5 <= p[11] <= 2 else "KILLED: with its own size, gamma U is no better than 0" if p[6] <= 0 else "PARTIAL"
    V["B1"] = "KILLED" if p[18] <= 0 else "HOLDS" if lo[18] > 0 else "NOT SEPARATED"
    if V["B1"] == "HOLDS" and not (p[15] >= .5 and .5 <= p[21] <= 2): V["B1"] += ", but R1 under .5 or slope outside [.5, 2]: no sentence 'the rest is a loss of gain'"
    return V
def read(new, old=None, first=None, real=None, s4=None, listing=True):
    Z = new["Y"].mean(1); ids = [str(x) for x in new["ids"]]; first = np.asarray(first); PR_ = np.where(first > 1)[0]; void = []; assert [str(x) for x in new["cols"]] == CR
    if old is not None:
        ZO = old["Y"].mean(1); io = [str(x) for x in old["ids"]]; void += [f"old panels leave P/one.npz by {float(old['worst']):.1e}"] if not float(old["worst"]) <= 1e-3 else []; table(ZO, np.arange(len(io)), "DIAGNOSIS: the 8 old panels, E_rest's signs known before"); table(ZO, np.array([i for i, n in enumerate(io) if not n.startswith("q07")]), "DIAGNOSIS: without q07s")
    if listing:
        print("\npair means, 1e-3 nat: panel (j, k) |   E  =  own    U     R  | gamma  gamma U  remainder | gain rest, one gain a type | |a|/|b| | KL with j, k off: real, gains")
        for lab, I, zz, pr in ([("old", io, ZO, old["pairs"])] if old is not None else []) + [("new", ids, Z, new["pairs"])]:
            sm, un = flags(zz, np.arange(len(I))); m = pooled(zz, np.arange(len(I)), np.arange(zz.shape[2])); f = lambda r, n: 1e3 * r[C[n]]
            for i, r in enumerate(m): g = r[C["ab"]] / r[C["aa"]]; print(f"  {I[i // 4]} ({pr[i // 4][i % 4][0]:2d},{pr[i // 4][i % 4][1]:2d}) | {f(r, 'E'):+7.2f} = {f(r, 'OWN'):+6.2f} {f(r, 'U'):+6.2f} {f(r, 'R'):+7.2f} | {g:+6.2f} {g * f(r, 'U'):+7.2f} {f(r, 'R') - g * f(r, 'U'):+7.2f} | {f(r, 'RG'):+7.2f} {f(r, 'RC'):+7.2f} | {np.sqrt(r[C['aa']] / r[C['bb']]):.3f} | {r[C['KL']]:.2f} {r[C['KLG']]:.2f}" + (" SMALL a" if sm[i] else "") + (" gamma's sign not stable" if un[i] else ""))
    t = table(Z, PR_, "PRIMARY: new quadruplets without group 1"); sm, un = flags(Z, PR_); print(f"  flagged: a too small {int(sm.sum())}, gamma's sign not stable over windows {int((un & ~sm).sum())} more, of {len(sm)} pairs (kept in the count above)")
    m = pooled(Z, PR_, np.arange(Z.shape[2])); k = ~(sm | un); R = m[:, C["R"]]; se = Z[PR_].reshape(-1, *Z.shape[2:])[..., C["R"]].std(1, ddof=1) / Z.shape[2] ** .5
    for lab, z in (("unflagged pairs", k), ("pairs with |R| beyond 2 window SE", np.abs(R) > 2 * se)):
        if z.sum() > 3: x = stats(m[z]); print(f"  beside, {lab} ({int(z.sum())}), point values: gamma U right {x[0]:.2f}, constant {x[1]:.2f}, R1 of gamma U {x[6]:.2f}, R1 of the gain rest {x[15]:.2f}, its signs {x[19]:.2f}")
    if (first == 1).sum() > 2: table(Z, np.where(first == 1)[0], "APART: new quadruplets with group 1")
    if sm.mean() > MAXSMALL: void.append(f"a too small in {int(sm.sum())} of {len(sm)} pairs")
    T = np.einsum("p,apw->aw", new["sign"], Z[..., C["E"]])
    if real is not None: assert [str(x) for x in real["ids"]] == ids; D = (real["O"][..., 1] - real["O"][..., 2]).mean((1, 3)); a, b = T[PR_].mean(1), D[PR_].mean(1); r = R1(a, b); print(f"cross-check, DIRECT from the pairs against P/real.npz (stencil h = .2), 18 panels: R1 {r:.3f}, slope {slope(a, b):.3f}"); void += [f"DIRECT against P/real.npz: R1 {r:.2f} under .95"] if r < .95 else []
    if s4 is not None: o = [[str(x) for x in s4["ids"]].index(n) for n in ids]; e = s4["Y"][o][..., 0]; x = new["Y"][..., C["E"]]; g = float((np.abs(x - e).max((2, 3)) / np.sqrt((e ** 2).mean((2, 3)))).max()); print(f"cross-check, bare E against S4/new.npz, every pair, node and window, over the node's rms: {g:.1e}"); void += [f"E leaves S4/new.npz by {g:.1e}"] if g > 1e-3 else []
    V = verdicts(t); V["VOID"] = void or "no"; print("VERDICTS", V); return V

# ------------------------------------------------------------------------------------------------ invented data
def pack(g, R, U, gam, RG, nq, W=16, wn=.3, small=None):
    """pair vectors of length 4 nq -> the arrays of rest.py; windows and nodes jitter around them, nodes share the pair's value"""
    n = 4 * nq; Y = np.zeros((nq, 4, 4, W, len(CR))); j = lambda x: (np.asarray(x)[:, None] * (1 + wn * g.standard_normal((n, W)))).reshape(nq, 1, 4, W); aa = np.ones(n) * 1e-4 if small is None else small; q = np.sqrt((R ** 2).mean()); put = lambda c, x: Y.__setitem__((Ellipsis, C[c]), x)
    put("U", j(U)); put("R", j(R)); put("OWN", 0); put("E", Y[..., C["U"]] + Y[..., C["R"]]); put("aa", aa.reshape(nq, 1, 4, 1)); put("ab", (gam * aa).reshape(nq, 1, 4, 1) * (1 + .1 * g.standard_normal((nq, 1, 4, W)))); put("bb", 1e-2); put("gg", 1e-2); put("cc", 1e-2); put("bg", 5e-3); put("RG", j(RG)); put("RC", j(RG)); put("GUT", j(gam * U)); put("KL", 1.); put("KLG", 1.); put("KLC", 1.)
    for s in ("SB", "SG"):
        for i in range(NSG): put(f"{s}{i}", j(.3 * q * g.standard_normal(n)))
    return dict(ids=[f"n{i:02d}" for i in range(nq)], pairs=np.tile([[1, 2]], (nq, 4, 1)), cols=CR, sign=np.array([1., -1., -1., 1.]), Y=Y, worst=0.)
def synth():
    sys.path.insert(0, str(RUNS / "agent2-2026-12-31/kit")); import control; g = np.random.default_rng(5); ok = True; nq = 24; n = 4 * nq; first = [1] * 6 + [9] * 18; R = np.where(g.random(n) < .7, -1, 1) * g.uniform(5e-4, 6e-3, n); U = -g.uniform(2e-4, 1.5e-3, n); z = lambda s: s * 3e-3 * g.standard_normal(n)
    d = [control.projection(np.array([[.32, .33, .35]]), np.array([[.34, .32, .34]]), np.array([[.33, .33, .34]]), np.array([[0., 1., -1.]]))][0]; print("agent 2's counterexample, one pair:", {k: round(float(d[k]), 4) for k in ("up", "rest", "gamma", "overlap", "perp")})
    W = {"gamma U carries sign and size, the gains too": ((R, U, (R + z(.1)) / U, .8 * R + z(.1)), "HOLDS HOLDS HOLDS no"), "positive overlap everywhere, U negative everywhere, R with its own sign": ((R, U, g.uniform(1, 8, n), z(1.)), "KILLED KILLED KILLED no"), "agent 2's counterexample in every pair": ((np.full(n, d["rest"]), np.full(n, d["up"]), np.full(n, d["gamma"]), np.full(n, -d["rest"])), "KILLED KILLED KILLED no"),
         "right sign, a third of the size": ((R, U, R / 3 / U, R / 5), "HOLDS PARTIAL HOLDS no"), "a too small in half of the pairs": ((R, U, R / U, R, np.where(np.arange(n) % 2, 1e-4, 1e-8)), "HOLDS HOLDS HOLDS ['a")}
    for lab, (x, want) in W.items():
        print("\n#### INVENTED:", lab); small = x[4] if len(x) > 4 else None; V = read(pack(g, *x[:4], nq, small=small), None, first, listing=False); r = all(str(V[k]).startswith(w) for k, w in zip(("A1", "A2", "B1", "VOID"), want.split())); ok &= r; print("#### planted", want, "->", "RIGHT" if r else "WRONG")
    b = pack(g, R, U, R / U, R, nq); T = np.einsum("p,apw->aw", b["sign"], b["Y"].mean(1)[..., 0]); O = np.zeros((nq, 4, 16, 1, 3)); O[..., 1] = -T[:, None, :, None]; e = b["Y"][..., :1].copy(); e[3, 1, 2, 5] *= 1.1; V = read(b, None, first, dict(ids=b["ids"], O=O), dict(ids=b["ids"], Y=e), listing=False); r = len(V["VOID"]) == 2; ok &= r; print("#### planted: wrong sign in real.npz, one number moved in S4/new.npz ->", "RIGHT" if r else "WRONG"); print("\nALL PLANTED VERDICTS", "RIGHT" if ok else "WRONG"); return ok
def power(nrep=60):
    """chance that a line is separated on 18 quadruplets, when R's sizes, signs and window noise are those of the 7 old panels (P/one.npz, already read), and the predictor is R plus an independent error, or a mix"""
    import read_p; read_p.NDR = 400; z = np.load(PD / "one.npz"); c = [str(x) for x in z["cols"]]; Ro = z["Y"][1:].mean(1)[..., c.index("E_rest")]; Uo = z["Y"][1:].mean(1)[..., c.index("E_up")]; g = np.random.default_rng(9)
    print("18 quadruplets drawn from the 7 old ones. error = rms of the predictor's error over rms R | signs right, constant right | A1 holds, killed by the point value | R1 mean | A2 holds | B1 holds")
    for size, err in ((1., .1), (1., .2), (1., .35), (1., .5), (1., .8), (.4, .1), (0., 1.)):
        a = np.zeros(6); x = np.zeros(2)
        for _ in range(nrep):
            i = g.integers(0, 7, 18); R, U = Ro[i], Uo[i]; q = np.sqrt((R.mean(2) ** 2).mean()); e = size * R + err * q * g.standard_normal((18, 4, 1)); Z = np.zeros((18, 4, 16, len(CR))); Z[..., C["R"]] = R; Z[..., C["U"]] = U; Z[..., C["aa"]] = 1; Z[..., C["bb"]] = Z[..., C["gg"]] = 1; Z[..., C["ab"]] = e.mean(2, keepdims=True) / U.mean(2, keepdims=True); Z[..., C["RG"]] = Z[..., C["RC"]] = e; Z[..., C["SB0"]:] = .3 * q * g.standard_normal((18, 4, 1, 2 * NSG)); t = table(Z, np.arange(18), "", True); p = t[0]; V = verdicts(t); a += [p[0], p[1], V["A1"].startswith("HOLDS"), V["A1"].startswith("KILLED"), p[6], V["A2"].startswith("HOLDS")]; x += [V["B1"].startswith("HOLDS"), 1]
        a /= nrep; print(f"  predictor = {size:.1f} R + {err:.2f} | {a[0]:.2f} {a[1]:.2f} | {a[2]:.2f} {a[3]:.2f} | {a[4]:+.2f} | {a[5]:.2f} | {x[0] / x[1]:.2f}", flush=True)
def ldr(f): return dict(np.load(f)) if Path(f).exists() else None
if __name__ == "__main__":
    md = sys.argv[1]
    if md == "synth": sys.exit(0 if synth() else 1)
    if md == "power": power(); sys.exit()
    assert md == "all"; seal = {p[1]: p[0] for p in (l.split() for l in (RD / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in ("LINES.md", "rest.py", "read_rest.py", "run_rest.sh"): assert seal.get(f) == sha(RD / f), f"{f} is not the sealed file"
    read(ldr(RD / "new.npz"), ldr(RD / "old.npz"), [q["first"] for q in json.loads((PD / "quads.json").read_text())["quads"]], np.load(PD / "real.npz"), ldr(PD.parent / "S4/new.npz"))
