"""Reader of confirm.npz and fit.npz (numpy only for the numbers). usage: read_confirm.py          needs the seal, fit.npz and confirm.npz
                                                                       read_confirm.py synth    planted truths, no real array is opened
A window first, then means over the 16 windows. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows, the same draws for every quantity (paired). Verdicts follow LINES.md."""
import sys, hashlib; from pathlib import Path
import numpy as np
VD = Path(__file__).resolve().parent; NB = 4000; TOL = 1e-5; N = 56; CONF = ["full", "attn", "mlp", "early", "late"]; NETS = ["REAL", "FS", "CUT", "RECON", "CUT_perm", "CUT_next", "CUT_perm_s", "CUT_next_s"]; RANKS = [168, 120, 120, 168]; KEPT = 696; PROBES = ["CLEAN", "ISO_0.5", "NAT_0.5"]
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (NB, n))
def bra(f, *arr):
    """point, low, high of f(mean over windows of each array)"""
    J = draws(len(arr[0])); return float(f(*[a.mean(0) for a in arr])), *(float(x) for x in np.percentile(f(*[a[J].mean(1) for a in arr]), [2.5, 97.5]))
I_ = lambda x: x; REL = lambda x, r: (x - r) / r; RAT = lambda a, b: a / b; ABS = lambda p, x, r: np.abs((p - r) / r) - np.abs((x - r) / r)
def fm(b, s="+"): return f"{b[0]:{s}.3f} [{b[1]:{s}.3f}, {b[2]:{s}.3f}]"
def predicts(b): return "PREDICTS" if b[1] >= -.15 and b[2] <= .15 else "FAILS" if b[1] > .30 or b[2] < -.30 else "PARTIAL"
def side(b, x): return "HOLDS" if b[1] > x else "KILLED" if b[2] < x else "UNDECIDED"
def valid(z, out):
    """V0. -> verdict, finite networks (set x network)"""
    fin = np.stack([np.isfinite(z[k]).all((0, 3)) for k in ("kl", "top1", "ce", "klR", "top1R")]).all(0); chk = np.abs(z["chk"]); ok = bool(fin[:, :2].all() and (chk < TOL).all())
    n, q, I = z["kept_n"], z["rank_ratio"], [z[f"I_{a}"] for a in ("cut", "perm", "next")]; size = bool((n == KEPT).all() and (z["coder_n"] == KEPT).all() and list(z["ranks"]) == RANKS and n.shape == (3, 28) and q.shape == (3, 27, 4) and (q < 1e-2).all() and all(x.shape == (28, KEPT) and all(len(set(y)) == KEPT for y in x) for x in I) and not any(set(a) & set(b) for a, b in zip(I[0], I[2]))); same = float(z["cut_gap"]) < 1e-6; c = z["c"]; size &= bool(c.shape == (2, N) and np.isfinite(c).all() and (c > 0).all() and (c[:, 1] == 1).all())
    out(f"V0 windows {len(z['kl'])}. By construction, worst window and set, nat: " + "; ".join(f"{a}: {x:.1e}" for a, x in zip(z["chk_names"], chk.max((0, 1)))) + f"; REAL and FS finite: {bool(fin[:, :2].all())}; sizes: neurons {sorted(set(n.ravel().astype(int).tolist()))} (coder {KEPT}), ranks {'/'.join(map(str, z['ranks']))}, singular value r + 1 over r, worst {q.max():.1e}; CUT against S/, relative {float(z['cut_gap']):.1e}; new networks finite: {bool(fin[:, 2:].all())}: {'HOLDS' if ok and size and same else 'FAILS'}"); return "HOLDS" if ok and size and same else "FAILS", fin
def read(z, ft, out=print):
    V = {}; assert [str(v) for v in z["nets"]] == NETS and [str(v) for v in z["conf"]] == CONF; V["V0"], fin = valid(z, out)
    if V["V0"] == "FAILS": out("nothing below is read"); return V
    for i, j in zip(*np.nonzero(~fin)): out(f"  NOTE: {NETS[j]} on {CONF[i]} has values that are not finite. It reads FAILS there; the others are read")
    L = z["kl"].mean(-1); D = z["klR"].mean(-1); Q = {}
    out("rel = (L_X - L_REAL) / L_REAL, L = mean KL(original || X), nat. D = mean KL(REAL || X). PREDICTS: bracket of rel inside [-.15, +.15]; FAILS: wholly outside [-.30, +.30]; else PARTIAL")
    for i, c in enumerate(CONF):
        out(c); R, F = L[:, i, 0], L[:, i, 1]
        for j, v in enumerate(NETS):
            if not fin[i, j]: V[v, c] = "FAILS"; out(f"  {v:10s} not finite  FAILS"); continue
            s = f"  {v:10s} L {fm(bra(I_, L[:, i, j]), ''):>20s}  top-1 with the original {z['top1'][:, i, j].mean():.3f}  cross-entropy {z['ce'][:, i, j].mean():.3f}"
            if j: b = bra(REL, L[:, i, j], R); V[v, c] = predicts(b); s += f"  rel {fm(b):>24s}  {V[v, c] if j != 3 else '(' + V[v, c] + ')':10s} D {D[:, i, j].mean():.3f}  D / D_FS {fm(bra(RAT, D[:, i, j], D[:, i, 1]), ''):>20s}  top-1 with REAL {z['top1R'][:, i, j].mean():.3f}"
            out(s)
        Q["A1", c] = bra(RAT, F, R)
        if fin[i, 2] and fin[i, 3]: x = (L[:, i, 2] - R) - (F - L[:, i, 3]); Q["J", c] = bra(I_, x); Q["n", c] = int((x > 0).sum())
        out(f"  L_FS / L_REAL {fm(Q['A1', c], '')}; J = (L_CUT - L_REAL) - (L_FS - L_RECON) " + (f"{fm(Q['J', c])} nat, positive on {Q['n', c]} windows of {len(L)}" if ("J", c) in Q else "not defined: CUT or RECON is not finite"))
    a1 = [Q["A1", c][1] > 1.5 for c in CONF]; a3 = [("J", c) in Q and Q["J", c][1] > 0 for c in CONF]; k = [V["CUT", c] for c in CONF]; V["A1"], V["A3"] = ("HOLDS" if all(x) else "DOES NOT HOLD" for x in (a1, a3)); V["A2"] = V["CUT", "full"]; V["A2c"] = "COMPOSES" if all(x == "PREDICTS" for x in k) else "DOES NOT COMPOSE"
    who = lambda x: ", ".join(c for c, y in zip(CONF, x) if not y) or "none"
    out(f"VERDICTS\n  A1   FS over REAL above 1.5 in the five sets: {V['A1']} ({sum(a1)} of 5; missing: {who(a1)})\n  A2   CUT on full: {V['A2']}\n  A2c  CUT {V['A2c']} ({k.count('PREDICTS')} of 5: " + ", ".join(f"{c} {x}" for c, x in zip(CONF, k)) + f")\n  A3   J above 0 in the five sets: {V['A3']} ({sum(a3)} of 5; missing: {who(a3)})")
    for v, t, o, l in (("CUT_perm", "", "B2", "B1"), ("CUT_next", "n", "B2", "B1"), ("CUT_perm_s", "", "B3", "B4"), ("CUT_next_s", "n", "B3", "B4")):
        j = NETS.index(v)
        if not (fin[0, 2] and fin[0, j]): V[l + t] = V[o + t] = "NOT READ"; out(f"  {l}{t}, {o}{t}  NOT READ: {'CUT' if not fin[0, 2] else v} is not finite on full"); continue
        b = bra(ABS, L[:, 0, j], L[:, 0, 2], L[:, 0, 0]); d = bra(RAT, D[:, 0, j], D[:, 0, 2]); V[l + t], V[o + t] = side(b, 0), side(d, 1); out(f"  {l}{t:1s}  loss, full: |rel({v})| - |rel(CUT)| {fm(b)}: {V[l + t]}\n  {o}{t:1s}  outputs, full: D({v}) / D(CUT) {fm(d, '')}: {V[o + t]}")
    head(z, L, D, fin, out); alt(z, ft, out); return V
def head(z, L, D, fin, out):
    out("PART C, set full, no verdict. z_add = z_CUT + z_RECON - z_FS, position by position")
    if not fin[0, :4].all() or not all(np.isfinite(z[k]).all() for k in ("Ladd", "klRadd", "defect", "num", "den")): out("  not read: a value is not finite"); return
    A, K = z["Ladd"].mean(-1), z["klRadd"].mean(-1); R, F, C, E = (L[:, 0, j] for j in range(4)); J, a, b = C + E - F - R, C + E - F - A, A - R
    out(f"  J                                              {fm(bra(I_, J))} nat\n  after the head,  L_CUT + L_RECON - L_FS - L_add  {fm(bra(I_, a))} nat, positive on {int((a > 0).sum())} windows of {len(a)}, over J {fm(bra(RAT, a, J)) if bra(I_, J)[1] > .2 else 'not defined (J too close to 0)'}\n  before the head, L_add - L_REAL                  {fm(bra(I_, b))} nat, positive on {int((b > 0).sum())} windows of {len(b)}\n  the split closes, worst window                 {np.abs(a + b - J).max():.1e} nat; the four losses formed again by slices, worst position {z['slices'].max():.1e} nat")
    out(f"  L_add {fm(bra(I_, A), '')}, L_REAL {fm(bra(I_, R), '')}\n  KL(REAL || add) {fm(bra(I_, K), '')}, KL(REAL || CUT) {fm(bra(I_, D[:, 0, 2]), '')}, ratio {fm(bra(RAT, K, D[:, 0, 2]), '')}\n  logit defect |z_add - z_REAL| / |z_FS - z_REAL|, centred: mean over positions {fm(bra(I_, z['defect'].mean(-1)), '')}, median {np.median(z['defect']):.3f}, ratio of the mean norms {fm(bra(RAT, z['num'].mean(-1), z['den'].mean(-1)), '')}")
def alt(z, ft, out):
    out("EXPLORATORY, no verdict. Share of the coder's own score held by each structure on its calibration windows, mean over blocks: CUT / CUT_perm / CUT_next\n  MLP, energy of the neurons " + " / ".join(f"{x:.3f}" for x in z["share_mlp"].mean(0)) + "; " + "; ".join(f"{t} " + " / ".join(f"{x:.3f}" for x in z["share_att"].mean(0)[i]) for i, t in enumerate("qkvo")) + f"\n  neurons common to CUT and CUT_perm, mean of 28 blocks: {np.mean([len(set(a) & set(b)) for a, b in zip(z['I_cut'], z['I_perm'])]):.0f} of {KEPT}")
    S = ft["S"].sum(0); g = np.arange(N); live = g >= 2; att = g % 2 == 0; early = g < N // 2; d = np.sqrt(np.diagonal(S, axis1=-2, axis2=-1)); q = lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    out("  Each group alone, groups 2 to 55, means over groups, 8 fit windows. CLEAN: values in place of changes. size = |dR| / |dF|; gain = <dR - dF, dF> / <dF, dF>; cosines of dR with dF and with dQ. Same size and another cosine = a difference of direction\n  probe    groups       n | " + " | ".join(f"{v:^35s}" for v in ("coded Q", "CUT", "CUT_perm", "CUT_next")) + "\n" + " " * 26 + "| " + " | ".join(["  size    gain  cos(dF)  cos(dQ)  "] * 4))
    for i, p in enumerate(PROBES):
        for n, m in (("all", live), ("attention", live & att), ("MLP", live & ~att), ("early", live & early), ("late", live & ~early)):
            out(f"  {p:8s} {n:10s} {m.sum():3d} | " + " | ".join(f"{q(d[i, m, j], d[i, m, 0]).mean():6.3f}  {(q(S[i, m, j, 0], S[i, m, 0, 0]) - 1).mean():+6.3f}  {q(S[i, m, j, 0], d[i, m, j] * d[i, m, 0]).mean():7.3f}  {q(S[i, m, j, 1], d[i, m, j] * d[i, m, 1]).mean():7.3f}  " for j in (1, 2, 3, 4)))
    scaled(z, ft, S, live, att, early, out)
def scaled(z, ft, S, live, att, early, out):
    """the two stand-ins of matched size: c by kind and depth, block-local sizes and gains"""
    G = (("att early", live & att & early), ("att late", live & att & ~early), ("MLP early", live & ~att & early), ("MLP late", live & ~att & ~early)); c, ci = z["c"], ft["c_iso"]
    out("  Matched size: c = |dCUT| / |dR| under NAT_0.5, one number a group, group 1 at 1. In brackets, smallest and largest. Then the same ratio under ISO_0.5, not used\n  stand-in   groups     n |            c, NAT_0.5            c, ISO_0.5")
    for a, v in enumerate(NETS[6:]):
        for n, m in G: out(f"  {v:10s} {n:9s} {m.sum():2d} | " + "   ".join(f"{x[a, m].mean():6.2f} [{x[a, m].min():6.2f}, {x[a, m].max():6.2f}]" for x in (c, ci)))
    out("  With c in place: size = c |dR| / |dF| and gain = c <dR, dF> / <dF, dF> - 1, means over groups. Do equal sizes give equal gains? Under NAT_0.5 the sizes are those of CUT by construction\n  probe    groups     n |  CUT: size    gain | CUT_perm_s: size    gain | CUT_next_s: size    gain | rms gain difference to CUT: perm_s  next_s")
    for i in (1, 2):
        s = np.sqrt(np.diagonal(S[i], axis1=-2, axis2=-1)); k = np.stack([np.ones(N), c[0], c[1]], 1)
        for n, m in (("all", live),) + G: r = k[m] * s[m, 2:] / s[m, :1]; g = k[m] * S[i, m, 2:, 0] / S[i, m, 0, 0][:, None] - 1; e = np.sqrt(((g[:, 1:] - g[:, :1]) ** 2).mean(0)); out(f"  {PROBES[i]:8s} {n:9s} {m.sum():2d} |" + " |".join(f" {w}{r[:, a].mean():6.3f}  {g[:, a].mean():+6.3f}" for a, w in enumerate(("     ", " " * 11, " " * 11))) + f" | {e[0]:34.3f}  {e[1]:6.3f}")
def synth():
    good = True; rng0 = np.random.default_rng(1); perm = [rng0.permutation(3072) for _ in range(28)]
    def make(cut=0., perm_=1.2, nxt=.8, fs=(1.84, .9, .8, 1.2, 2.1), recon=None, dc=.1, dp=.6, dn=.5, ps=.7, ns=-.6, dps=.4, dns=.35, c1=1., chk=0., nan=None, kept=None, ratio=1e-6, gap=1e-8, one=False, after=.5, W=16, noise=.02):
        """cut, perm_, nxt: rel, one number or one a set. recon: L_RECON - L_FS + (L_CUT - L_REAL) = J, in units of L_REAL"""
        rng = np.random.default_rng(5); R = np.array([2.5, 1.2, 1.4, 1., 1.1]) * (1 + .15 * rng.standard_normal((W, 1))); p = np.zeros((8, 5)); p[1], p[2], p[4], p[5], p[6], p[7] = fs, cut, perm_, nxt, ps, ns; j = np.zeros(5) + (.5 if recon is None else recon); p[3] = j + p[1] - p[2]
        L = R[:, :, None] * (1 + p.T[None]); L[:, :, 2:] *= 1 + noise * rng.standard_normal((W, 5, 6)); D = 2 * np.array([0, 1, dc, .9, dp, dn, dps, dns])[None, None] * (1 + .05 * rng.standard_normal((W, 5, 8)))
        if one: L[3, 0, 2] += 16 * .25 * 2.5
        u = rng.gamma(.3, 1, (W, 5, 8, 256)); u /= u.mean(-1, keepdims=True); h = lambda x: np.full((W, 5, 8, 256), x); x = lambda a: np.repeat(np.asarray(a)[:, None], 256, 1); J = L[:, 0, 2] + L[:, 0, 3] - L[:, 0, 1] - L[:, 0, 0]
        z = dict(conf=np.array(CONF), nets=np.array(NETS), kl=L[..., None] * u, klR=D[..., None] * u, top1=h(.5), top1R=h(.5), ce=h(4.), chk=np.full((W, 5, 4), chk), chk_names=["a", "b", "c", "d"], Ladd=x(L[:, 0, 0] + (1 - after) * J), klRadd=x(np.full(W, .05)), defect=x(np.full(W, .3)), num=x(np.full(W, 3.)), den=x(np.full(W, 10.)), slices=np.zeros((W, 4)), kept_n=np.full((3, 28), 696.), rank_ratio=np.full((3, 27, 4), ratio), coder_n=np.full(28, 696), ranks=np.array(RANKS), cut_gap=gap, c=np.r_[np.full((1, N), 2.), np.full((1, N), 3.)], I_cut=np.stack([q[:696] for q in perm]), I_next=np.stack([q[696:1392] for q in perm]), I_perm=np.stack([q[::-1][:696] for q in perm]), share_mlp=np.full((28, 3), .3), share_att=np.full((27, 4, 3), .4))
        z["c"][:, :2] = c1
        if nan: z["kl"][(2,) + nan + (9,)] = np.nan
        if kept: z["kept_n"][kept] = 695
        B = np.array([[1, .5, .7, .2, .1], [0, .3, 0, 0, 0], [0, 0, .4, 0, 0], [0, 0, 0, .5, 0], [0, 0, 0, 0, .6]]); return z, dict(S=np.broadcast_to(B.T @ B, (8, 3, N, 5, 5)).copy(), c_iso=z["c"] * 1.1)
    ok4 = {"V0": "HOLDS", "A1": "HOLDS", "A2": "PREDICTS", "A2c": "COMPOSES", "A3": "HOLDS", "B1": "HOLDS", "B2": "HOLDS", "B1n": "HOLDS", "B2n": "HOLDS", "B3": "HOLDS", "B3n": "HOLDS", "B4": "HOLDS", "B4n": "HOLDS"}; dead = {"V0": "FAILS"}
    for nm, kw, want in (("everything holds", {}, ok4), ("FS over REAL at 1.4 on late", dict(fs=(1.84, .9, .8, 1.2, .4)), {"A1": "DOES NOT HOLD", "A2": "PREDICTS"}), ("CUT 45 % too high on full", dict(cut=(.45, 0, 0, 0, 0)), {"A2": "FAILS", "A2c": "DOES NOT COMPOSE"}), ("CUT right on full, 22 % too high on late", dict(cut=(0, 0, 0, 0, .22)), {"A2": "PREDICTS", "A2c": "DOES NOT COMPOSE", ("CUT", "late"): "PARTIAL"}), ("the excess of CUT rests on one window", dict(one=True), {"A2": "PARTIAL"}),
                         ("J negative on early", dict(recon=(.5, .5, .5, -.3, .5)), {"A3": "DOES NOT HOLD", "A1": "HOLDS"}), ("J at 0 on full", dict(recon=(0, .5, .5, .5, .5)), {"A3": "DOES NOT HOLD"}), ("any structure does as well: loss", dict(cut=.3, perm_=0., nxt=.3), {"B1": "KILLED", "B1n": "UNDECIDED"}), ("CUT_perm 40 % too LOW: the choice still matters", dict(perm_=-.4), {"B1": "HOLDS"}), ("CUT_perm closer to REAL than CUT", dict(dc=.6, dp=.3, dn=.6), {"B2": "KILLED", "B2n": "UNDECIDED"}),
                         ("amplitude alone: unscaled stand-ins worse, scaled ones as good as CUT", dict(cut=.3, ps=.3, ns=.3, dps=.1, dns=.1), {"B1": "HOLDS", "B2": "HOLDS", "B3": "UNDECIDED", "B4": "UNDECIDED", "B3n": "UNDECIDED"}), ("scaled random structure better than CUT", dict(cut=.4, ps=.1, dc=.4, dps=.2), {"B2": "HOLDS", "B3": "KILLED", "B4": "KILLED"}), ("CUT_next_s not finite on full", dict(nan=(0, 7)), ok4 | {"B3n": "NOT READ", "B4n": "NOT READ", ("CUT_next_s", "full"): "FAILS"}),
                         ("planted fault: c of group 1 is not 1", dict(c1=2.), dead),
                         ("CUT_perm not finite on full", dict(nan=(0, 4)), ok4 | {"B1": "NOT READ", "B2": "NOT READ", ("CUT_perm", "full"): "FAILS"}), ("CUT not finite on attn", dict(nan=(1, 2)), {"V0": "HOLDS", "A2": "PREDICTS", "A2c": "DOES NOT COMPOSE", "A3": "DOES NOT HOLD", "B1": "HOLDS"}), ("CUT not finite on full", dict(nan=(0, 2)), {"A2": "FAILS", "A3": "DOES NOT HOLD", "B1": "NOT READ", "B2n": "NOT READ"}), ("RECON not finite on full", dict(nan=(0, 3)), {"A2": "PREDICTS", "A3": "DOES NOT HOLD", "B1": "HOLDS"}),
                         ("planted fault: an identity at 1e-3 nat", dict(chk=1e-3), dead), ("planted fault: 695 neurons in one block of CUT_perm", dict(kept=(1, 5)), dead), ("planted fault: a rank too high", dict(ratio=.2), dead), ("planted fault: CUT is not that of S/", dict(gap=1e-4), dead), ("planted fault: REAL not finite", dict(nan=(3, 0)), dead)):
        lines = []; V = read(*make(**kw), lines.append); miss = {x: (V.get(x), v) for x, v in want.items() if V.get(x) != v}; ok = not miss and (V["V0"] == "HOLDS" or len(V) == 1); good &= ok; print("ok  " if ok else "FAIL", nm, "|", {(" ".join(x) if isinstance(x, tuple) else x): V.get(x) for x in want}, miss or "")
        if nm == "everything holds": print("  full print of this case:"); [print("   ", y) for t in lines for y in t.split("\n")]
    z, _ = make(); L = z["kl"].mean(-1)[:, 0]; J = L[:, 2] + L[:, 3] - L[:, 1] - L[:, 0]; A = z["Ladd"].mean(-1); e = np.abs((L[:, 2] + L[:, 3] - L[:, 1] - A) / J - .5).max(); r = e < 1e-9; good &= r; print("ok  " if r else "FAIL", f"part C: the planted half of J after the head comes back, worst window {e:.1e}")
    e = [predicts((0, -.15, .15)) == "PREDICTS", predicts((0, -.151, .1)) == "PARTIAL", predicts((.4, .30, .5)) == "PARTIAL", predicts((.4, .301, .5)) == "FAILS", predicts((-.4, -.5, -.301)) == "FAILS", side((.1, 0, .2), 0) == "UNDECIDED", side((.1, .001, .2), 0) == "HOLDS", side((-.1, -.2, -.001), 0) == "KILLED", side((1.1, 1.001, 1.2), 1) == "HOLDS", side((.9, .8, .999), 1) == "KILLED"]; good &= all(e); print("ok  " if all(e) else "FAIL", "the ten edges of the thresholds"); print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    sys.dont_write_bytecode = True; import confirm as cf; cf.check_seal(); h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); z, ft = (dict(np.load(VD / f)) for f in ("confirm.npz", "fit.npz"))
    assert str(z["code"]) == cf.CODE() and str(z["build_sha"]) == h(VD / "build.json") and str(z["lot_sha"]) == h(VD / "lot2.json") and str(z["fit_sha"]) == h(VD / "fit.npz") and np.array_equal(z["c"], ft["c"]) and str(ft["code"]) == cf.CODE() and str(ft["sfit_sha"]) == h(cf.SD / "fit.npz"), "the arrays do not belong together"; read(z, ft)
