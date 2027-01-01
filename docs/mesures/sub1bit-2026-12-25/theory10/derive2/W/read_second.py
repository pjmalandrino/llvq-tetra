"""Reader of second.npz, paired with ../V/confirm.npz (same 16 windows). numpy only for the numbers. usage: read_second.py          needs the seal and second.npz
                                                                                                read_second.py synth    planted truths, no real array is opened
A window first, then means over the 16 windows. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows, the same draws for every quantity and for both containers. Verdicts follow LINES.md."""
import sys, hashlib; from pathlib import Path
import numpy as np
WD = Path(__file__).resolve().parent; VD, SD = WD.parent / "V", WD.parent / "S"; NB = 4000; TOL = 1e-5; N = 56; CONF = ["full", "attn", "mlp", "early", "late"]; NETS = ["REAL", "FS", "CUT", "RECON", "NORESP"]; OLD = NETS[:4]
def draws(n, seed=20261231): return np.random.default_rng(seed).integers(0, n, (NB, n))
def bra(f, *arr):
    """point, low, high of f(mean over windows of each array)"""
    J = draws(len(arr[0])); return float(f(*[a.mean(0) for a in arr])), *(float(x) for x in np.percentile(f(*[a[J].mean(1) for a in arr]), [2.5, 97.5]))
I_ = lambda x: x; REL = lambda x, r: (x - r) / r; RAT = lambda a, b: a / b; DIF = lambda a, b, c, d: a / b - c / d
def fm(b, s="+"): return f"{b[0]:{s}.3f} [{b[1]:{s}.3f}, {b[2]:{s}.3f}]"
def predicts(b): return "PREDICTS" if b[1] >= -.15 and b[2] <= .15 else "FAILS" if b[1] > .30 or b[2] < -.30 else "PARTIAL"
def side(b, x): return "HOLDS" if b[1] > x else "KILLED" if b[2] < x else "UNDECIDED"
def valid(z, v, out):
    fin = np.stack([np.isfinite(z[k]).all((0, 3)) for k in ("kl", "top1", "ce", "klR", "top1R")]).all(0); chk = np.abs(z["chk"]); fv = bool(np.isfinite(v["kl"][:, :, :4]).all()); s = bool(np.isfinite(z["solo"][:, 1:]).all() and np.isfinite(z["size"]).all()); g = float(np.max(z["ref_gap"])); n = z["sizes"]
    ok = bool(fin[:, :2].all() and (chk < TOL).all() and s and bool(z["size_ok"]) and g < 1e-4 and fv and len(z["kl"]) == len(v["kl"]))
    out(f"V0 windows {len(z['kl'])}. By construction, worst window and set, nat: " + "; ".join(f"{a}: {x:.1e}" for a, x in zip(z["chk_names"], chk.max((0, 1)))) + f"\n   REAL and FS finite: {bool(fin[:, :2].all())}; solo losses and stream sizes finite: {s}; ../V/ finite on the four networks read here: {fv}; CUT, RECON, NORESP finite: {bool(fin[:, 2:].all())}\n   sizes as read (neurons, value rows, output columns, rank q, rank k): container {sorted({tuple(int(x) for x in r) for r in n[0]})}, CUT blocks 1 to 27 {sorted({tuple(int(x) for x in r) for r in n[1, 1:]})}: {'as announced' if z['size_ok'] else 'NOT as announced'}\n   external reference: the 28 stream errors the build logged on its calibration windows, worst relative gap {g:.1e}\nV0 {'HOLDS' if ok else 'FAILS'}"); return "HOLDS" if ok else "FAILS", fin
def block(L, D, top, topR, ce, names, fin, out):
    """the lines of one set of one container. -> brackets of rel, J"""
    R = L[:, 0]; rel = {}
    for j, v in enumerate(names):
        if not fin[j]: out(f"  {v:7s} not finite"); continue
        s = f"  {v:7s} L {fm(bra(I_, L[:, j]), ''):>20s}  top-1 with the original {top[:, j].mean():.3f}  cross-entropy {ce[:, j].mean():.3f}"
        if j: rel[v] = bra(REL, L[:, j], R); s += f"  rel {fm(rel[v]):>24s}  D {D[:, j].mean():.3f}  D / D_FS {fm(bra(RAT, D[:, j], D[:, 1]), ''):>20s}  top-1 with REAL {topR[:, j].mean():.3f}"
        out(s)
    J = None
    if fin[:4].all(): x = (L[:, 2] - R) - (L[:, 1] - L[:, 3]); J = bra(I_, x)
    out(f"  L_FS / L_REAL {fm(bra(RAT, L[:, 1], R), '')}; J " + (f"{fm(J)} nat, positive on {int((x > 0).sum())} windows of {len(x)}; J / L_REAL {fm(bra(RAT, x, R))}" if J else "not defined: CUT or RECON is not finite")); return rel, J
def read(z, v, old=None, out=print):
    """old: the stream sizes of ../S/struct.npz (.5 b/w, first lot), W x 5 x 2 x 56 x 2, or None"""
    V = {}; assert [str(x) for x in z["nets"]] == NETS and [str(x) for x in z["conf"]] == CONF == [str(x) for x in v["conf"]] and [str(x) for x in v["nets"]][:4] == OLD; V["V0"], fin = valid(z, v, out)
    if V["V0"] == "FAILS": out("nothing below is read"); return V
    A = {k: z[k].mean(-1) for k in ("kl", "klR", "top1", "top1R", "ce")}; B = {k: v[k][:, :, :4].mean(-1) for k in A}; L, M = A["kl"], B["kl"]; Q = {}
    out("rel = (L_X - L_REAL) / L_REAL, L = mean KL(original || X), nat. D = mean KL(REAL || X). J = (L_CUT - L_REAL) - (L_FS - L_RECON). Same 16 windows for the two containers")
    for i, c in enumerate(CONF):
        g = lambda E: [E[k][:, i] for k in ("kl", "klR", "top1", "top1R", "ce")]; out(f"{c}, .970 b/w"); rel, J = block(*g(A), NETS, fin[i], out); out(f"{c}, .5 b/w, from ../V/"); block(*g(B), OLD, np.ones(4, bool), out)
        Q["r", c] = bra(RAT, L[:, i, 1], L[:, i, 0]); Q["d", c] = bra(DIF, L[:, i, 1], L[:, i, 0], M[:, i, 1], M[:, i, 0]); Q["J", c] = J; V["CUT", c] = predicts(rel["CUT"]) if "CUT" in rel else "FAILS"; out(f"  paired: FS over REAL at .970 minus at .5 b/w {fm(Q['d', c])}; CUT at .970 b/w: {V['CUT', c]}")
    V["W1"] = side(Q["r", "full"], 1.5); V["W2"] = {"HOLDS": "KILLED", "KILLED": "HOLDS"}.get(side(Q["d", "full"], 0), "UNDECIDED"); V["W3"] = V["CUT", "full"]; V["W4"] = side(Q["J", "full"], 0) if Q["J", "full"] else "NOT READ"; k = [V["CUT", c] for c in CONF]
    out(f"VERDICTS\n  W1  FS over REAL above 1.5 on full, {fm(Q['r', 'full'], '')}: {V['W1']}. Other sets, no verdict: " + ", ".join(f"{c} {fm(Q['r', c], '')}" for c in CONF[1:]) + f"\n  W2  FS over REAL lower at .970 than at .5 b/w, full, {fm(Q['d', 'full'])}: {V['W2']}\n  W3  CUT predicts the loss of full: {V['W3']}. Count: {k.count('PREDICTS')} sets of 5 (" + ", ".join(f"{c} {x}" for c, x in zip(CONF, k)) + ")\n  W4  J above 0 on full, " + (f"{fm(Q['J', 'full'])} nat" if Q["J", "full"] else "not defined") + f": {V['W4']}")
    s = z["solo"].mean(-1)[:, 1:]; T = s.sum(1); g = np.arange(1, N); out(f"REPORTED, no verdict\n  sum of the 55 solo losses, .970 b/w {fm(bra(I_, T), '')} nat, attention {s[:, g % 2 == 0].sum(1).mean():.3f}, MLP {s[:, g % 2 == 1].sum(1).mean():.3f}; the largest group {int(g[s.mean(0).argmax()])}, {s.mean(0).max():.3f}\n  REAL over that sum {fm(bra(RAT, L[:, 0, 0], T), '')}, FS over that sum {fm(bra(RAT, L[:, 0, 1], T), '')}. At .5 b/w on the FIRST lot, other windows: 1.20 and 3.41")
    for i, c in enumerate(CONF[1:], 1): m = np.array([(x % 2 == 0, x % 2 == 1, x < N // 2, x >= N // 2)[i - 1] for x in g]); out(f"  {c:5s} REAL over the sum of its solo losses {fm(bra(RAT, L[:, i, 0], s[:, m].sum(1)), '')}, FS {fm(bra(RAT, L[:, i, 1], s[:, m].sum(1)), '')}")
    out("  NORESP over REAL: " + ", ".join(f"{c} {fm(bra(RAT, L[:, i, 4], L[:, i, 0]), '')}" if fin[i, 4] else f"{c} not finite" for i, c in enumerate(CONF)))
    out("  |h - h*| / |h*|, median over positions, mean over the groups of a quarter of depth (input of the groups 2 to 13, 14 to 27, 28 to 41, 42 to 55) and over windows"); q = [range(2, 14), range(14, 28), range(28, 42), range(42, 56)]; f = lambda x: "  ".join(f"{x[:, list(r)].mean():.3f}" for r in q)
    for i, c in enumerate(CONF): out(f"  {c:5s} .970 b/w  REAL {f(z['size'][:, i, 0, :, 0])} | FS {f(z['size'][:, i, 1, :, 0])}" + ("" if old is None else f"    .5 b/w, first lot  REAL {f(old[:, i, 0, :, 0])} | FS {f(old[:, i, 1, :, 0])}"))
    return V
def synth():
    good = True
    def make(fs=(1., .8, .9, .5, 1.2), old=1.85, cut=0., J=.5, nore=1., chk=0., nan=None, size=True, ref=1e-6, one=False, W=16, noise=.02):
        """fs, cut, nore: rel of FS, CUT, NORESP. old: rel of FS at .5 b/w. J in units of L_REAL"""
        rng = np.random.default_rng(5); R = np.array([.9, .4, .5, .4, .4]) * (1 + .15 * rng.standard_normal((W, 1))); u = rng.gamma(.3, 1, (W, 5, 5, 256)); u /= u.mean(-1, keepdims=True); h = lambda x, n: np.full((W, 5, n, 256), x)
        def nets_(f): p = np.zeros((5, 5)); p[1], p[2], p[4] = f, cut, nore; p[3] = J + p[1] - p[2]; L = R[:, :, None] * (1 + p.T[None]); L[:, :, 1:] *= 1 + noise * rng.standard_normal((W, 5, 4)); return L
        L, M = nets_(fs), 2.7 * nets_(old)
        if one: L[3, 0, 2] += 16 * .25 * .9
        z = dict(conf=np.array(CONF), nets=np.array(NETS), kl=L[..., None] * u, klR=h(.3, 5), top1=h(.5, 5), top1R=h(.5, 5), ce=h(4., 5), chk=np.full((W, 5, 5), chk), chk_names=list("abcde"), solo=np.full((W, 56, 256), .9 / 1.2 / 55), size=np.full((W, 5, 2, 56, 2), .1), sizes=np.full((2, 28, 5), 7.), size_ok=size, ref_gap=np.full(28, ref)); v = dict(conf=np.array(CONF), nets=np.array(OLD), kl=M[:, :, :4, None] * u[:, :, :4], klR=h(.3, 4), top1=h(.5, 4), top1R=h(.5, 4), ce=h(4., 4))
        if nan: z["kl"][(2,) + nan + (9,)] = np.nan
        return z, v
    all_ = {"V0": "HOLDS", "W1": "HOLDS", "W2": "HOLDS", "W3": "PREDICTS", "W4": "HOLDS"}; dead = {"V0": "FAILS"}
    for nm, kw, want in (("everything holds", {}, all_), ("FS over REAL at 1.3", dict(fs=.3), all_ | {"W1": "KILLED"}), ("FS over REAL at 1.5", dict(fs=.5), {"W1": "UNDECIDED", "W2": "HOLDS"}), ("the same ratio at both rates", dict(fs=1.85), {"W2": "UNDECIDED", "W1": "HOLDS"}), ("the ratio is higher at .970", dict(fs=2.5), {"W2": "KILLED"}), ("CUT 45 % too high", dict(cut=.45), {"W3": "FAILS"}), ("CUT 45 % too low", dict(cut=-.45), {"W3": "FAILS"}), ("CUT 22 % too high", dict(cut=.22), {"W3": "PARTIAL"}),
                         ("CUT right on full, wrong on late", dict(cut=(0, 0, 0, 0, .5)), {"W3": "PREDICTS", ("CUT", "late"): "FAILS"}), ("the excess of CUT rests on one window", dict(one=True), {"W3": "PARTIAL"}), ("J at 0", dict(J=0.), {"W4": "UNDECIDED"}), ("J negative", dict(J=-.4), {"W4": "KILLED"}), ("CUT not finite on full", dict(nan=(0, 2)), all_ | {"W3": "FAILS", "W4": "NOT READ"}), ("RECON not finite on full", dict(nan=(0, 3)), all_ | {"W4": "NOT READ"}), ("NORESP not finite on attn", dict(nan=(1, 4)), all_),
                         ("planted fault: an identity at 1e-3 nat", dict(chk=1e-3), dead), ("planted fault: a size is not as announced", dict(size=False), dead), ("planted fault: the logged errors are off by 1 %", dict(ref=.01), dead), ("planted fault: FS not finite", dict(nan=(3, 1)), dead)):
        lines = []; V = read(*make(**kw), out=lines.append); miss = {x: (V.get(x), y) for x, y in want.items() if V.get(x) != y}; ok = not miss and (V["V0"] == "HOLDS" or len(V) == 1); good &= ok; print("ok  " if ok else "FAIL", nm, "|", {(" ".join(x) if isinstance(x, tuple) else x): V.get(x) for x in want}, miss or "")
        if nm == "everything holds": print("  full print of this case:"); [print("   ", y) for t in lines for y in t.split("\n")]
    r = 2 + np.random.default_rng(3).random(16); one_ = np.ones(16); w = lambda q: q[2] - q[1]; a, b = bra(DIF, r, one_, r + .85, one_), bra(DIF, r, one_, (r + .85)[::-1], one_); ok = abs(a[0] + .85) < 1e-12 and w(a) < 1e-12 and w(b) > .1; good &= ok; print("ok  " if ok else "FAIL", f"pairing: a ratio that varies by window the same way on both sides gives a bracket of width {w(a):.1e}; windows in another order, {w(b):.2f}")
    e = [predicts((0, -.15, .15)) == "PREDICTS", predicts((.4, .30, .5)) == "PARTIAL", predicts((.4, .301, .5)) == "FAILS", side((1.6, 1.5, 1.7), 1.5) == "UNDECIDED", side((1.6, 1.501, 1.7), 1.5) == "HOLDS", side((-.1, -.2, -.001), 0) == "KILLED"]; good &= all(e); print("ok  " if all(e) else "FAIL", "the six edges of the thresholds"); print("ALL OK" if good else "SOME CASE FAILED"); return good
if __name__ == "__main__":
    if sys.argv[1:] == ["synth"]: sys.exit(not synth())
    sys.dont_write_bytecode = True; import second as sc; sc.check_seal(); h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); z, v = dict(np.load(WD / "second.npz")), dict(np.load(VD / "confirm.npz")); s = np.load(SD / "struct.npz")
    assert str(z["code"]) == sc.CODE() and str(z["ref_sha"]) == h(WD / "ref.json") and str(z["lot_sha"]) == str(v["lot_sha"]) == h(VD / "lot2.json"), "the arrays do not belong together, or the windows are not the same"; assert [str(x) for x in s["conf"]] == CONF; read(z, v, s["size"])
