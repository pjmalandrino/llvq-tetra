"""Dose arm on the real model. NOT RUN by agent N. Imports ../../frozen/frozen.py and ../../curv/curv.py unchanged.
usage (under the GPU lock, through run_dose.sh, after the seal):  dose.py gate | tan | src | fin
       CPU only, no model:                                         dose.py lot      (draws lot.json once, train split)
E_k(h) = coded_k(h) - orig_k(h) of a gated group. Rotation R(t) = cos t I + sin t S on the output side (D x D, the same at every position), S skew and orthogonal: |R e| = |e| and <e, S e> = 0 for every e.
 tangent dials: a gated group adds g* E(h) + (g - g*) [ RS e + RJ (E(h) - e) ], e = E(h*). Node state, q - p, every transport are the real ones.   RJ -> 'TJ' (response), RS -> 'TS' (source)
 finite dial 'FJ': E'(h) = e0 + R (E(h) - e0), e0 = E at the centre of the square (all four gates 1/2): a model of its own, so corners, C and the KL exist.  'FW': E'(h) = R E(h).  'off': E'(h) = e0
 seeds: 's0', 's1' isotropic S;  'b0' S inside bands of 32 consecutive eigenvectors of the second moment of E_k on the clean stream (4 FIT windows)
Every array is per window and position: C, sizes and coherences are read afterwards."""
import sys, json, math, hashlib
from pathlib import Path
NN = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/N"); RUNS = NN.parents[2]
Q8 = ["q07s", "q13s", "q15s", "q08s", "q14s", "q03s", "q11s", "q12s"]                       # small contexts of theory10/curv's 12 panels. q07 (group 1) is read apart. earliest group 1 | 5, 2 | 14, 21, 19, 19 | 34
NW = 16; NF = 8; HH = .2; SEEDS = ("s0", "s1", "b0"); BAND = 32
def draw_lot():
    """16 train chunks no lots.json names, outside the first 240 of the default_rng(11) order (bench, calibration, pilots) and the default_rng(0) sets. Taken from the END of the rng(11) order. First 1,024 tokens"""
    sys.path.insert(0, str(RUNS / "theory5")); import os; os.environ["DEV"] = "cpu"; from lib import sb, np, R, MODELS
    f = f"ids_{MODELS['q'][1][:12]}_train.npy"; ids = next(np.load(d / f) for d in (R / "cache", R / "duel/cache") if (d / f).exists()); cal = sb.grid(ids, 2048); n = len(cal)
    p11, p0 = np.random.default_rng(11).permutation(n), np.random.default_rng(0).permutation(n); used = set(p11[:240].tolist()) | set(p0[:32].tolist()) | set(p0[-2:].tolist()); files = []
    def scan(o, train=False):
        if isinstance(o, dict):
            if o.get("split") == "train": used.update(o["chunks"])
            for k, v in o.items(): scan(v, k == "train_chunks") if not train else used.update(v)
    for g in sorted(list(RUNS.glob("theory10/*/lots.json")) + list(RUNS.glob("autoquant/lots.json"))): scan(json.loads(g.read_text())); files.append(str(g.relative_to(RUNS)))
    ch = [int(c) for c in p11[::-1] if int(c) not in used][:NW]; x = cal[np.array(ch)][:, :1024].astype(np.int64)
    out = NN / "lot.json"; assert not out.exists(), "lot.json exists"; out.write_text(json.dumps(dict(split="train", chunks=ch, tokens="0..1023 of each 2,048-token chunk", sha256=hashlib.sha256(x.tobytes()).hexdigest(), excluded_from=files, free_left=n - len(used)), indent=1)); print(out.read_text())
if __name__ == "__main__" and sys.argv[1] == "lot": draw_lot(); sys.exit(0)

sys.path.insert(0, str(NN.parents[1] / "frozen")); import frozen; from frozen import *       # loads both models on DEV
TOP = NN; import curv as _cv; _cv.TOP = NN
def skew(D_, seed, k, C=None):
    """D x D, S' = -S, S S = -I. C None: Haar. Else inside bands of consecutive eigenvectors of C"""
    g = np.random.default_rng([20261230, seed, k])
    def one(n):
        Q, r = np.linalg.qr(g.standard_normal((n, n))); Q = Q * np.sign(np.diag(r)); J = np.zeros((n, n)); h = n // 2; J[:h, h:] = np.eye(h); J[h:, :h] = -np.eye(h); return Q @ J @ Q.T
    if C is None: S = one(D_)
    else:
        V = np.linalg.eigh(C)[1]; S = np.zeros((D_, D_)); b = min(BAND, D_)
        for i in range(0, D_, b): S[i:i + b, i:i + b] = one(b)
        S = V @ S @ V.T
    return torch.from_numpy(S).float().to(DEV)
def moments(X, groups):
    """second moment of E_k on the clean stream, positions 1 on"""
    c = clean_pass(X); out = {}
    for k in groups: e = (raw(cod, k, c["H"][k]) - raw(org, k, c["H"][k]))[:, 1:].reshape(-1, D); out[k] = (e.T @ e).cpu().double().numpy() / len(e)
    return out
def rots(q, name, deg, M=None):
    """group -> R, for rows of states (right-multiplied by the transpose)"""
    a = math.radians(deg); I = torch.eye(D, device=DEV)
    if deg == 180: return {k: -I for k in q.values()}
    return {k: math.cos(a) * I + math.sin(a) * skew(D, int(name[1]) + (100 if name[0] == "b" else 0), k, M[k] if name[0] == "b" else None).T for k in q.values()}

class Dose(Panel):
    """Panel of frozen.py, kind 'real', with the two dials. R, ref: finite. RS, RJ: tangent (used by mode 'tan' and 'T' only). R = 0 is 'off'"""
    def __init__(s, c, q, T_, R=None, ref=None): s.R, s.ref, s.RS, s.RJ = R, ref, None, None; super().__init__(c, q, T_, "real")
    def jump(s, k, h, o, rep):
        e = raw(cod, k, h) - o
        if s.R is None or k not in s.G: return e
        if isinstance(s.R, int): return s.ref[k].repeat(rep, 1, 1)
        if s.ref is None: return e @ s.R[k]
        r = s.ref[k].repeat(rep, 1, 1); return r + (e - r) @ s.R[k]
    def step(s, k, h, g, how, rep, e=None, gs=None, keep=None):
        if how != "tan" and not (how == "T" and s.RS is not None): return super().step(k, h, g, how, rep, e, gs, keep)
        cc = s.c["c0"][k + 1].repeat(rep, 1); o = raw(org, k, h); t = g[:, None, None]; J = s.jump(k, h, o, rep); e = e.repeat(rep, 1, 1); src = e if s.RS is None else e @ s.RS[k]
        d = 0. if how == "T" else (J - e) if s.RJ is None else (J - e) @ s.RJ[k]; return fix0(h + (o + (gs * J + (t - gs) * (src + d))), cc)
    def run(s, pts, mode, e=None, node=None, keep=None):
        if mode != "tan": return super().run(pts, mode, e, node, keep)
        n = len(pts); h = s.h0.repeat(n, 1, 1)
        for k in range(s.k0, N):
            gated = k in s.G; g = torch.tensor([p[k] if gated else 1. for p in pts], device=DEV).repeat_interleave(s.B)
            h = s.step(k, h, g, "tan" if gated else "live", n, e.get(k), node.get(k) if gated else None, keep)
        return org.norm(h)[:, ix].view(n, s.B, NPOS, D)
def centre(c, q, T_): kp = {}; Dose(c, q, T_).run([pt(q, .5, .5)], "full", keep=kp); return {k: kp[k] for k in q.values()}
def cut(P, u, v, h, tj=(), ts=()):
    """per window and position. base columns GN, F, D, KL, then one D a tangent response rotation, then (GN, F, D) a tangent source rotation. The base is node_split's own 5 FULL and 4 T points"""
    node = pt(P.q, u, v); S4 = S5[1:]; pts = [pt(P.q, u + h * x, v + h * y) for x, y in S5]; e = {}; f = P.run(pts, "full", keep=e); fu, fv, Z = diffs(f[1:], h); T0 = diffs(P.run(pts[1:], "T", e, node), h)[2]; cols = []; J = []; SS = []
    for R in tj: P.RJ = R; J.append(diffs(P.run(pts[1:], "tan", e, node), h)[2]); P.RJ = None
    for R in ts: P.RS = R; a = diffs(P.run(pts[1:], "T", e, node), h); b = diffs(P.run(pts[1:], "tan", e, node), h); SS.append((a[0], a[1], a[2], b[2])); P.RS = None
    out = np.zeros((P.B, NPOS, 4 + len(tj) + 3 * len(ts)))
    for w in range(P.B):
        d, qq = weight(P.c, w, f[0]); lp = P.c["lp"][w]; x = [covp(qq, fu[w] @ E.T, fv[w] @ E.T), inner(d, T0, w), inner(d, Z - T0, w), (lp.exp() * (lp - qq.log())).sum(-1).cpu().double().numpy()]
        x += [inner(d, z - T0, w) for z in J]
        for a, b, t, z in SS: x += [covp(qq, a[w] @ E.T, b[w] @ E.T), inner(d, t, w), inner(d, z - t, w)]
        out[w] = np.stack(x, -1)
    return out
UV4 = [(1, 1), (1, 0), (0, 1), (0, 0)]
def corner(P):
    """KL at the four allocations, 4 x B x NPOS. C = 0 - 1 - 2 + 3"""
    f = P.run([pt(P.q, *x) for x in UV4], "full"); out = np.zeros((4, P.B, NPOS))
    for i in range(4):
        for w in range(P.B): lp = P.c["lp"][w]; out[i, w] = (lp.exp() * (lp - (f[i, w] @ E.T).log_softmax(-1))).sum(-1).cpu().double().numpy()
    return out
FIN = [("real", None, 0)] + [("FJ", s, t) for t in (45, 90, 135) for s in ("s0", "s1")] + [("FJ", "s0", 180), ("off", None, 0)] + [("FW", s, t) for t in (45, 90) for s in ("s0", "s1")]
FCUT = [("FJ", "s0", 90), ("FJ", "s1", 90)]
def dose_panel(c, q, T_, x, M, ref):
    nm, s, t = x; return Dose(c, q, T_) if nm == "real" else Dose(c, q, T_, 0, ref) if nm == "off" else Dose(c, q, T_, rots(q, s, t, M), ref if nm == "FJ" else None)
def forwards(st): return dict(tan=4 * (9 + 4 * len(SEEDS)), src=4 * (9 + 2 * 8), fin=1 + 4 * len(FIN) + 36 * len(FCUT))[st]                    # window-forwards of the suffix, a window and panel

def gate(c, id_, M, tol=1e-3):
    """before the numbers are read: one panel, one batch. returns the largest gaps, nat"""
    p = PP[id_]; q, T_ = p["q"], ctx(p); u, v = NODES[1]; ref = centre(c, q, T_); G = {}
    R90, R45 = rots(q, "s0", 90, M), rots(q, "s0", 45, M); G["S skew and orthogonal"] = max(float((r @ r.T - torch.eye(D, device=DEV)).abs().max()) for r in R90.values()); k = max(q.values()); e = c["H"][k] - c["H"][k - 1]; G["token norm kept, relative"] = float(((e @ R90[k]).norm(dim=-1) / e.norm(dim=-1) - 1).abs().max())
    m = lambda x: x.mean(1); P = Dose(c, q, T_); b = cut(P, u, v, HH, [rots(q, "s0", 0, M), R90, R45, rots(q, "s0", 180, M)], [R90]); o = node_split(Panel(c, q, T_, "real"), u, v, HH, modes=("T",)); ref_ = np.array([[inner(weight(c, w, o[0])[0], o[1][x], w).mean() for x in ("full", "T")] for w in range(c["B"])]); b = m(b)
    G["base against frozen.py, NL and FIXED"] = max(np.abs(b[:, 1] + b[:, 2] - ref_[:, 0]).max(), np.abs(b[:, 1] - ref_[:, 1]).max()); G["TJ 0 = DIRECT"] = np.abs(b[:, 4] - b[:, 2]).max(); lin = lambda b: [np.abs(b[:, 7] + b[:, 2]).max(), np.abs(b[:, 6] - (b[:, 2] + b[:, 5]) * 2 ** -.5).max()]
    a1, a2 = lin(b), lin(m(cut(P, u, v, HH / 2, [R90, R90, R45, rots(q, "s0", 180, M)]))); size = np.sqrt((b[:, 2] ** 2).mean()); say("stencil: gaps of 'TJ 180 = -DIRECT' and 'TJ 45 linear' at h", HH, [f"{x:.1e}" for x in a1], "at h / 2", [f"{x:.1e}" for x in a2], "rms DIRECT a window", f"{size:.1e}")
    G["TJ identities at h / 2, over rms DIRECT, times 1e-3"] = 1e-3 * max(a2) / size                                                          # exact for exact derivatives; the stencil leaves order h^2. passes under .10 of DIRECT
    f0, z0 = corner(P), corner(Dose(c, q, T_, rots(q, "s0", 0, M), ref)); G["FJ 0 = real, corners"] = np.abs(f0 - z0).mean(-1).max(); G["off has no DIRECT"] = np.abs(m(cut(Dose(c, q, T_, 0, ref), u, v, HH))[:, 2]).max()
    for x, y in G.items(): say("gate", x, f"{y:.2e}")
    G["mutant: rotation forgotten, seen by"] = -np.abs(b[:, 5] - b[:, 2]).max(); say("mutant gap (must be large)", f"{-G['mutant: rotation forgotten, seen by']:.2e}"); return G
def main(st):
    seal = (TOP / "SEAL.sha256").read_text()
    for f in ("dose.py", "run_dose.sh", "lot.json", "LINES.md"): assert sha(TOP / f) in seal, f"{f} not sealed"
    for f in (NN.parents[1] / "frozen/frozen.py", NN.parents[1] / "curv/curv.py", IT / "panels.json"): assert sha(f) in seal, f"{f} not sealed"
    if st != "gate": assert not (TOP / f"{st}.npz").exists() and (TOP / "gate.pass").exists()
    rec = json.loads((TOP / "lot.json").read_text()); assert rec["split"] == "train"; X = sb.grid(ids("train"), 2048)[np.array(rec["chunks"])][:, :T].astype(np.int64); assert hashlib.sha256(X.tobytes()).hexdigest() == rec["sha256"]
    load_anchor("A"); fit = windows("FIT", 4); M = moments(fit, sorted({k for i in Q8 for k in PP[i]["q"].values()})); empty(); t0 = time.perf_counter(); clock(f"{st} opened")
    if st == "gate":
        g = gate(clean_pass(fit), "q17s", M); bad = [k for k, v in g.items() if v > (1e-5 if "orthogonal" in k or "norm" in k else 1e-4)]; say("GATE", "FAIL" if bad or -min(g.values()) < 1e-3 else "PASS", bad); assert not bad and -min(g.values()) >= 1e-3; (TOP / "gate.pass").write_text(sha(TOP / "dose.py")); return
    assert (TOP / "gate.pass").read_text() == sha(TOP / "dose.py"); W = dict(tan=NW, src=NF, fin=NF)[st]; X = torch.from_numpy(X[:W]).to(DEV); nc = 4 + len(SEEDS) if st == "tan" else 10; pn = TOP / f"{st}.partial.npz"
    A = dict(O=np.full((len(Q8), 4, W, NPOS, nc), np.nan)) if st != "fin" else dict(K=np.full((len(Q8), len(FIN), 4, W, NPOS), np.nan), O=np.full((len(Q8), len(FCUT), 4, W, NPOS, 4), np.nan)); i0 = 0
    if pn.exists(): z = np.load(pn); i0 = int(z["done"]); A = {k: z[k] for k in A}; say("resumed at window", i0)
    for i in range(i0, W, BS):
        c = clean_pass(X[i:i + BS]); sl = slice(i, i + BS)
        for pi, id_ in enumerate(Q8):
            p = PP[id_]; q, T_ = p["q"], ctx(p)
            if st == "tan":
                R = [rots(q, s, 90, M) for s in SEEDS]; P = Dose(c, q, T_)
                for ni, (u, v) in enumerate(NODES): A["O"][pi, ni, sl] = cut(P, u, v, HH, tj=R)
            elif st == "src":
                R = [rots(q, s, 90, M) for s in ("s0", "s1")]; P = Dose(c, q, T_)
                for ni, (u, v) in enumerate(NODES): A["O"][pi, ni, sl] = cut(P, u, v, HH, ts=R)
            else:
                ref = centre(c, q, T_)
                for xi, x in enumerate(FIN): A["K"][pi, xi, :, sl] = corner(dose_panel(c, q, T_, x, M, ref))
                for xi, x in enumerate(FCUT):
                    P = dose_panel(c, q, T_, x, M, ref)
                    for ni, (u, v) in enumerate(NODES): A["O"][pi, xi, ni, sl] = cut(P, u, v, HH)
            say(st, id_, "windows", i + BS, round(time.perf_counter() - t0), "s")
        del c; empty(); np.savez(pn, done=i + BS, **A)
    np.savez(TOP / f"{st}.npz", ids=Q8, cols=(["GN", "F", "D", "KL"] + (["Dr_" + s for s in SEEDS] if st == "tan" else [a + "_" + s for s in ("s0", "s1") for a in ("GN", "F", "D")] if st == "src" else [])), fin=[str(x) for x in FIN], fcut=[str(x) for x in FCUT], **A)
    pn.unlink(); clock(f"{st}.npz written {sha(TOP / f'{st}.npz')[:16]}, {time.perf_counter() - t0:.0f} s"); say("DONE", st)
if __name__ == "__main__": main(sys.argv[1])
