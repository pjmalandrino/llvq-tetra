"""Reader of struct.npz and fit.npz (numpy only for the numbers). usage: read_struct.py          needs the seal, fit.npz, struct.npz, ../H/derived.npz and ../H/fit.npz
                                                                     read_struct.py synth    planted truths, no real array is opened
A window first, then means over the 16 windows. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows; a ratio is a ratio of means. Verdicts follow LINES.md."""
import sys, hashlib; from pathlib import Path
import numpy as np
SD = Path(__file__).resolve().parent; NB = 4000; TOL = 1e-5; N = 56
CONF = ["full", "attn", "mlp", "early", "late"]; NETS = ["REAL", "FS", "CUT", "REFIT", "CUT_g", "RECON"]; PROBES = ["CLEAN", "ISO_0.5", "NAT_0.5"]; H_SET = ["SHR", "ISO_0.5", "NAT_0.5"]
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (NB, n))
def bra(f, *arr):
    """point, low, high of f(mean over windows of each array)"""
    J = draws(len(arr[0])); return float(f(*[a.mean(0) for a in arr])), *(float(x) for x in np.percentile(f(*[a[J].mean(1) for a in arr]), [2.5, 97.5]))
I_ = lambda x: x; REL = lambda x, r: (x - r) / r; PHI = lambda f, x, r: (f - x) / (f - r); RAT = lambda a, b: a / b
def fm(b, s="+"): return f"{b[0]:{s}.3f} [{b[1]:{s}.3f}, {b[2]:{s}.3f}]"
def predicts(b): return "PREDICTS" if b[1] >= -.15 and b[2] <= .15 else "FAILS" if b[1] > .30 or b[2] < -.30 else "PARTIAL"
def reproduces(b): return "REPRODUCES" if b[2] < .10 else "DOES NOT" if b[1] > .50 else "PARTIAL"
def read(z, hz, ft, hf, out=print):
    V = {}; assert [str(v) for v in z["nets"]] == NETS and [str(v) for v in z["conf"]] == CONF and [str(v) for v in hz["conf"]] == CONF; L = z["kl"].mean(-1); D = z["klR"].mean(-1); W = len(L); hn = [str(v) for v in hz["nets"]]; H = hz["kl"].mean(-1)
    d = [np.abs(L[:, :, j] - H[:, :, hn.index(v)]).max(0) for j, v in enumerate(NETS[:2])]; chk = np.abs(z["chk"]).max(0); fin = np.stack([np.isfinite(z[k]).all((0, 3)) for k in ("kl", "top1", "ce", "klR", "top1R")]).all(0); old = bool(fin[:, :2].all() and np.isfinite(z["chk"]).all()); V["V0"] = "HOLDS" if old and max(x.max() for x in d) < TOL and (chk < TOL).all() else "FAILS"
    out(f"V0 windows {W}. Against H/derived.npz, worst window, nat: " + "; ".join(f"{c} REAL {d[0][i]:.1e}, FS {d[1][i]:.1e}" for i, c in enumerate(CONF)) + ". By construction: " + "; ".join(f"{n}: {x:.1e}" for n, x in zip(z["chk_names"][2:], chk[:, 2:].max(0))) + f"; REAL, FS and checks finite: {old}; new networks finite: {bool(fin[:, 2:].all())}: {V['V0']}")
    if V["V0"] == "FAILS": out("nothing below is read"); return V
    for i, j in zip(*np.nonzero(~fin)): out(f"  NOTE: {NETS[j]} on {CONF[i]} has values that are not finite. It reads FAILS there; the others are read")
    out("reported, no verdict. L = mean KL(original || network), nat\n  set   |              L_REAL |                L_FS |           L_FS - L_REAL |     L_FS / L_REAL"); gap = {}
    for i, c in enumerate(CONF): R, F = L[:, i, 0], L[:, i, 1]; gap[c] = bra(I_, F - R); out(f"  {c:5s} | {fm(bra(I_, R), ''):>19s} | {fm(bra(I_, F), ''):>19s} | {fm(gap[c]):>23s} | {fm(bra(RAT, F, R), ''):>19s}")
    out("rel = (L_X - L_REAL) / L_REAL. phi = (L_FS - L_X) / (L_FS - L_REAL). D = mean KL(REAL || X). PREDICTS: bracket of rel inside [-.15, +.15]; FAILS: wholly outside [-.30, +.30]; else PARTIAL\noutputs: REPRODUCES: bracket of D / D_FS under .10; DOES NOT: its lower end above .50; else PARTIAL")
    for i, c in enumerate(CONF):
        R, F = L[:, i, 0], L[:, i, 1]; easy = predicts(bra(REL, F, R)); V["FS", c] = easy; out(f"{c}" + ("   NOTE: FS already PREDICTS here: this set does not test the stand-ins" if easy == "PREDICTS" else ""))
        for j, v in enumerate(NETS):
            if not fin[i, j]: V[v, c] = "FAILS"; V["D", v, c] = "DOES NOT"; out(f"  {v:6s} not finite  FAILS"); continue
            s = f"  {v:6s} L {fm(bra(I_, L[:, i, j]), ''):>20s}  top-1 with the original {z['top1'][:, i, j].mean():.3f}  cross-entropy {z['ce'][:, i, j].mean():.3f}"
            if j: q = bra(REL, L[:, i, j], R); V[v, c] = predicts(q); r = bra(RAT, D[:, i, j], D[:, i, 1]); V["D", v, c] = reproduces(r); s += f"  rel {fm(q):>24s}  {V[v, c] if j > 1 else '(' + V[v, c] + ')':10s} D / D_FS {fm(r, ''):>20s} {V['D', v, c] if j > 1 else '':10s} top-1 with REAL {z['top1R'][:, i, j].mean():.3f}"
            if j > 1: s += "  phi " + (fm(bra(PHI, F, L[:, i, j], R)) if gap[c][1] > .2 else "not defined")
            out(s)
    out("do the two effects add at the level of the loss? CUT removes the structural part of the lost answer, RECON the part lost inside the kept structure. Reported, nat\n  set   |            L_FS - L_CUT |          L_FS - L_RECON |              their sum |           L_FS - L_REAL |  sum over L_FS - L_REAL")
    for i, c in enumerate(CONF):
        if not (fin[i, 2] and fin[i, 5]): out(f"  {c:5s} | not finite"); continue
        R, F, A, B = (L[:, i, j] for j in (0, 1, 2, 5)); out(f"  {c:5s} | {fm(bra(I_, F - A)):>23s} | {fm(bra(I_, F - B)):>23s} | {fm(bra(I_, 2 * F - A - B)):>23s} | {fm(gap[c]):>23s} | {fm(bra(RAT, 2 * F - A - B, F - R)) if gap[c][1] > .2 else 'not defined':>23s}")
    out("VERDICTS"); w = lambda v: "PREDICTS THE LOSS" if v == "PREDICTS" else v
    for a, v in (("S", "CUT"), ("R", "REFIT"), ("", "CUT_g"), ("", "RECON")):
        k = [V[v, c] for c in CONF]; one, two, three = V[v, "full"], "COMPOSES" if all(x == "PREDICTS" for x in k) else "DOES NOT COMPOSE", V["D", v, "full"]; t = f"({k.count('PREDICTS')} of 5: " + ", ".join(f"{c} {x}" for c, x in zip(CONF, k)) + ")"
        if a: V[a + "1"], V[a + "2"], V[a + "3"] = one, two, three; out(f"  {a}1  {v} on full: {w(one)}\n  {a}2  {v} {two} {t}\n  {a}3  {v}, outputs on full: {three}")
        else: out(f"  reported, no verdict: {v} on full {w(one)}; {two} {t}; outputs on full {three}")
    table(ft, hf, out); roads(z, out); return V
def table(ft, hf, out):
    """gains[probe, group, (Q, CUT, REFIT)], share[probe, group, (CUT, REFIT)]"""
    g = np.arange(N); live = g >= 2; att = g % 2 == 0; early = g < N // 2; hs = [str(s) for s in hf["sets"]]; Q = hf["measured"][[hs.index(s) for s in H_SET]]; GR = (("all", live), ("attention", live & att), ("MLP", live & ~att), ("early", live & early), ("late", live & ~early), ("att early", live & att & early), ("att late", live & att & ~early), ("MLP early", live & ~att & early), ("MLP late", live & ~att & ~early))
    out("EXPLORATORY, no verdict. Gain against the original group, a = <dR - dF, dF> / <dF, dF>, over groups 2 to 55 (CLEAN: values in place of changes). Coded gains: H/fit.npz\n  probe    stand-in groups      n | Pearson | mean coded  mean stand-in  difference  rms difference | share of the coded answer carried: mean  smallest")
    f = lambda x: f"{np.corrcoef(*x)[0, 1]:+7.3f}" if min(np.std(y) for y in x) > 0 else "    n/a"
    for i, p in enumerate(PROBES):
        for j, v in enumerate(("CUT", "REFIT")):
            for n, q in GR: x, y, s = ft["gains"][i, q, 1 + j], Q[i, q], ft["share"][i, q, j]; out(f"  {p:8s} {v:8s} {n:9s} {q.sum():3d} | {f((x, y))} | {y.mean():+10.3f}  {x.mean():+13.3f}  {(x - y).mean():+10.3f}  {np.sqrt(((x - y) ** 2).mean()):14.3f} | {s.mean():42.3f}  {s.min():8.3f}")
    out("by group. Group 1 is measured and never used: its input is clean in every network. coded / CUT / REFIT gain, then share CUT / REFIT, under each probe; c = the shrinkage of CUT_g\ngroup block kind |      c | " + " | ".join(f"{p:^37s}" for p in PROBES))
    for k in g[1:]: out(f"{k:5d} {k // 2:5d} {'att' if att[k] else 'mlp'}  | {ft['c'][k]:+6.3f} | " + " | ".join(f"{Q[i, k]:+6.2f} / {ft['gains'][i, k, 1]:+6.2f} / {ft['gains'][i, k, 2]:+6.2f}  {ft['share'][i, k, 0]:+6.2f} / {ft['share'][i, k, 1]:+5.2f}" for i in range(3)))
def parts(q, j):
    """q: ... x 4 x 4 sums of dF, dQ, dCUT, dREFIT. j = 2 CUT, 3 REFIT. -> |total|^2, |structure|^2, |reconstruction|^2, <structure, reconstruction>, and <x, dF> of the three. total = dF - dQ, structure = dF - d(j), reconstruction = d(j) - dQ"""
    v = np.zeros((3, 4)); v[0, [0, 1]] = 1, -1; v[1, [0, j]] = 1, -1; v[2, [j, 1]] = 1, -1; p = lambda a, b: np.einsum("...ij,i,j->...", q, a, b); f = np.eye(4)[0]
    return [p(x, x) for x in v] + [p(v[1], v[2])] + [p(x, f) for x in v]
def roads(z, out):
    """along the trajectories of stage run"""
    g = np.arange(N); att = g % 2 == 0; first = g < N // 2; T = z["road"].sum(0); mem = {"full": g >= 1, "attn": att & (g >= 1), "mlp": ~att, "early": first & (g >= 1), "late": ~first}
    out("EXPLORATORY, no verdict. The lost answer dF - dQ of each coded group under the damage of the REAL trajectory of the set, split exactly: structure dF - dR, reconstruction dR - dQ, R = CUT or REFIT. Sums over the 16 windows, one ratio a group, then means over groups. The first coded group of a set has no damage and is left out\n  gain of a part = - <part, dF> / <dF, dF>: the two add up to the coded gain\n  set   R     groups      n | |structure|^2 / |total|^2  |reconstruction|^2 / |total|^2 | cosine of the two | gain: structure  reconstruction      total")
    for i, c in enumerate(CONF):
        for j, v in ((2, "CUT"), (3, "REFIT")):
            t, s, r, x, tf, sf, rf = parts(T[i], j); ff = T[i][:, 0, 0]; use = mem[c] & (g > g[mem[c]].min()) & (ff > 0)
            for n, q in (("all", use), ("att early", use & att & first), ("att late", use & att & ~first), ("MLP early", use & ~att & first), ("MLP late", use & ~att & ~first)):
                if not q.any(): continue
                m = lambda a, b: np.divide(a[q], b[q], out=np.full(q.sum(), np.nan), where=b[q] > 0); av = lambda y: float(np.nanmean(y)) if np.isfinite(y).any() else float("nan"); out(f"  {c:5s} {v:5s} {n:9s} {q.sum():3d} | {av(m(s, t)):25.3f}  {av(m(r, t)):30.3f} | {av(m(x, np.sqrt(np.maximum(s * r, 0)))):+17.3f} | {-av(m(sf, ff)):+15.3f}  {-av(m(rf, ff)):+14.3f}  {-av(m(tf, ff)):+9.3f}")
    S = z["size"].mean(0); out("streams along REAL and FS, at the input of the groups: median over positions, mean over windows, then mean over the groups of a quarter of depth. Every group counts, coded or not; before the first coded group the damage is 0\n  set   net  | |h - h*| / |h*|: groups 1-13   14-27   28-41   42-55   largest | |h| / |h*|: groups 1-13   14-27   28-41   42-55   smallest   largest")
    for i, c in enumerate(CONF):
        for j, v in enumerate(("REAL", "FS")): y = S[i, j]; qu = lambda x: "  ".join(f"{x[a:b].mean():6.3f}" for a, b in ((1, 14), (14, 28), (28, 42), (42, 56))); out(f"  {c:5s} {v:4s} | {'':21s}{qu(y[:, 0])}  {y[1:, 0].max():8.3f} | {'':16s}{qu(y[:, 1])}  {y[1:, 1].min():9.3f}  {y[1:, 1].max():8.3f}")
def synth():
    good = True
    def make(rels, dd=None, W=16, off=(0, 0, 0.), chk=0., nan=None, fs=(1.84, .9, .8, .6, 2.1), one=False, noise=.02):
        """rels, dd: network -> planted rel and D / D_FS, one number or one a set"""
        rng = np.random.default_rng(5); R = np.array([2.5, 1.2, 1.4, 1., 1.1]) * (1 + .15 * rng.standard_normal((W, 1))); p, q = np.zeros((6, 5)), np.full((6, 5), .3); p[1] = fs; q[0], q[1] = 0, 1
        for v, x in rels.items(): p[NETS.index(v)] = x
        for v, x in (dd or {}).items(): q[NETS.index(v)] = x
        L = R[:, :, None] * (1 + p.T[None]); L[:, :, 2:] *= 1 + noise * rng.standard_normal((W, 5, 4)); D = 2 * q.T[None] * (1 + .05 * rng.standard_normal((W, 5, 6)))
        B = np.array([[1, .5, .7, .6], [0, .3, 0, 0], [0, 0, .4, 0], [0, 0, 0, .5]]); road = np.broadcast_to(B.T @ B, (W, 5, N, 4, 4)).copy(); road[:, :, 1] = 0            # dF = e0, dQ = .5 e0 + .3 e1, dCUT = .7 e0 + .4 e2
        if one: L[3, 0, 2] += 16 * .25 * 2.5
        u = rng.gamma(.3, 1, (W, 5, 6, 256)); u /= u.mean(-1, keepdims=True); h = lambda x: np.full((W, 5, 6, 256), x); z = dict(conf=np.array(CONF), nets=np.array(NETS), kl=L[..., None] * u, klR=D[..., None] * u, top1=h(.5), top1R=h(.5), ce=h(4.), chk=np.full((W, 5, 4), chk), chk_names=["a", "b", "c", "d"], road=road, size=np.stack([np.zeros((W, 5, 2, N)) + .4, np.ones((W, 5, 2, N))], -1)); ref = L[:, :, :2].copy(); ref[:, off[0], off[1]] += off[2]
        if nan: z["kl"][(2,) + nan + (9,)] = np.nan
        t = np.r_[0, 0, rng.uniform(-.8, 0, N - 2)]; m = np.stack([t] * 7); m[:, 0] = np.nan; ga = np.stack([np.stack([t, t + .05 * rng.standard_normal(N), t + .1], -1)] * 3); return z, dict(conf=np.array(CONF), nets=np.array(["REAL", "FS"]), kl=ref[..., None] * np.ones(256)), dict(gains=ga, share=np.full((3, N, 2), .7), c=t), dict(sets=np.array(["SHR", "ISO_0.25", "ISO_0.5", "ISO_1", "NAT_0.25", "NAT_0.5", "NAT_1"]), measured=m)
    z0 = {"CUT": 0., "REFIT": 0., "CUT_g": 0., "RECON": 0.}; lo = {"CUT": .05, "REFIT": .05}
    for nm, kw, want in (("CUT and REFIT predict everywhere and give the outputs", dict(rels=z0, dd=lo), {"V0": "HOLDS", "S1": "PREDICTS", "S2": "COMPOSES", "S3": "REPRODUCES", "R1": "PREDICTS", "R2": "COMPOSES", "R3": "REPRODUCES"} | {("FS", c): "FAILS" for c in CONF}),
                         ("CUT 45 % too high, outputs wrong", dict(rels=z0 | {"CUT": .45}, dd={"CUT": .7}), {"S1": "FAILS", "S2": "DOES NOT COMPOSE", "S3": "DOES NOT", "R1": "PREDICTS", "R3": "PARTIAL"}), ("CUT 50 % too low", dict(rels=z0 | {"CUT": -.5}), {"S1": "FAILS"}), ("REFIT 22 % too high", dict(rels=z0 | {"REFIT": .22}), {"R1": "PARTIAL", "R2": "DOES NOT COMPOSE", "S2": "COMPOSES"}),
                         ("CUT right on full, wrong on late", dict(rels=z0 | {"CUT": (0, 0, 0, 0, .4)}), {"S1": "PREDICTS", "S2": "DOES NOT COMPOSE", ("CUT", "late"): "FAILS"}), ("right loss, wrong outputs", dict(rels=z0, dd={"CUT": .8, "REFIT": .3}), {"S1": "PREDICTS", "S3": "DOES NOT", "R3": "PARTIAL"}), ("the excess of CUT rests on one window", dict(rels=z0, one=True), {"S1": "PARTIAL"}),
                         ("FS already right on the attentions: phi not defined, note printed", dict(rels=z0, fs=(1.84, .05, .8, .6, 2.1)), {("FS", "attn"): "PREDICTS", ("FS", "mlp"): "FAILS"}), ("CUT not finite on full: CUT fails, REFIT is read", dict(rels=z0, dd=lo, nan=(0, 2)), {"V0": "HOLDS", "S1": "FAILS", "S2": "DOES NOT COMPOSE", "S3": "DOES NOT", "R1": "PREDICTS", "R2": "COMPOSES", ("CUT", "attn"): "PREDICTS"}),
                         ("planted fault: REAL of mlp .001 nat off H", dict(rels={}, off=(2, 0, .001)), {"V0": "FAILS"}), ("planted fault: FS of late .001 nat off H", dict(rels={}, off=(4, 1, .001)), {"V0": "FAILS"}), ("planted fault: R = Q is not REAL", dict(rels={}, chk=1e-3), {"V0": "FAILS"}), ("planted fault: a value of REAL is not finite", dict(rels={}, nan=(3, 0)), {"V0": "FAILS"})):
        lines = []; V = read(*make(**kw), lines.append); miss = {x: (V.get(x), v) for x, v in want.items() if V.get(x) != v}; txt = "\n".join(lines); ok = not miss and (V["V0"] == "HOLDS" or len(V) == 1)
        if nm.startswith("FS already"): ok &= txt.count("not defined") == 5 and txt.count("NOTE: FS") == 1
        good &= ok; print("ok  " if ok else "FAIL", nm, "|", {(" ".join(x) if isinstance(x, tuple) else x): V.get(x) for x in want}, miss or "")
        if nm.startswith("CUT and REFIT"): print("  full print of this case:"); [print("   ", y) for y in txt.split("\n")]
    e = [predicts((0, -.15, .15)) == "PREDICTS", predicts((0, -.151, .1)) == "PARTIAL", predicts((0, -.1, .151)) == "PARTIAL", predicts((.4, .30, .5)) == "PARTIAL", predicts((.4, .301, .5)) == "FAILS", predicts((-.4, -.5, -.30)) == "PARTIAL", predicts((-.4, -.5, -.301)) == "FAILS", reproduces((.05, 0, .099)) == "REPRODUCES", reproduces((.05, 0, .1)) == "PARTIAL", reproduces((.6, .5, .7)) == "PARTIAL", reproduces((.6, .501, .7)) == "DOES NOT"]; good &= all(e); print("ok  " if all(e) else "FAIL", "the eleven edges of the thresholds")
    B = np.array([[1, .5, .7, .6], [0, .3, 0, 0], [0, 0, .4, 0], [0, 0, 0, .5]]); x = parts(B.T @ B, 2); w = [.25 + .09, .09 + .16, .04 + .16 + .09, .3 * .2 - .16, .5, .3, .2]; r = bool(np.allclose(x, w)) and bool(np.isclose(x[0], x[1] + x[2] + 2 * x[3])) and bool(np.isclose(x[4], x[5] + x[6])); good &= r; print("ok  " if r else "FAIL", "split of the lost answer on planted vectors: seven sums by hand, total = structure + reconstruction")
    print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    sys.dont_write_bytecode = True; import structure as st; st.check_seal(); h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); z, ft = dict(np.load(SD / "struct.npz")), dict(np.load(SD / "fit.npz"))
    assert str(z["derived_sha"]) == h(st.HNPZ) and str(z["hfit_sha"]) == h(st.HFIT) == str(ft["hfit_sha"]) and str(z["fit_sha"]) == h(SD / "fit.npz") and str(z["build_sha"]) == h(SD / "build.json") and str(ft["code"]) == st.CODE(), "the arrays do not belong together"; read(z, dict(np.load(st.HNPZ)), ft, dict(np.load(st.HFIT)))
