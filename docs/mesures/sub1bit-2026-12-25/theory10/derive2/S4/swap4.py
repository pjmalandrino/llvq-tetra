"""Swap 2 in four combinations: which piece of the end-to-end map loses the DIRECT term. Definitions in SPEC.md.
usage: swap4.py gate | eta | old | new | step      (eta: diagnostic of the finite step on the noise quadruplet only)
Imports P/swap.py, frozen.py and curv.py unchanged. gate reads FIT windows, the noise quadruplet and two old panels (E and RR only); it prints no version of any panel that is to be read.
Columns, one bare pair (j upstream, k downstream), node and window. First letter = tangent, second = adjoint, R real, P predicted. Every column but E has A_k J_F_k at the downstream group.
  E  <r_R, J_E_k d_R>        the real direct term, the target
  RR <r_R, A J_F d_R>        swap 1 of P/one.npz
  PR <r_R, A J_F d_P>        RP <r_P, A J_F d_R>        PP <r_P, A J_F d_P>     all at the REAL node state, real source, real q - p
  SS PP with the map's source e_j = e_clean + [F_j(h_j) - F_j(H_j)] A_j, still at the real node state
  MM the end-to-end map: its own node state, source, q - p and transports (map.npz of P in pair form)"""
import sys, time
sys.dont_write_bytecode = True; sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P")
import swap, curv as _cv, frozen
from swap import *
S4 = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/S4"); PDIR = PD; OUT = S4; _cv.TOP = S4
COLS = ["E", "RR", "PR", "RP", "PP", "SS", "MM"]; NRMS = ["dR2", "dP2", "dR.dP", "rR2", "rP2", "rR.rP"]
OLD = ["q13s", "q15s", "q08s", "q14s", "q03s", "q11s", "q12s"]; NEWQ = json.loads((PDIR / "quads.json").read_text())["quads"]
STEP = ["q13s", "q14s", "n00", "n08", "n16", "n20"]; WSTEP = 8; ESTEP = .05; RTOL = 1e-3; MSTEP = .25        # MM is read at eta / 4: at eta .1 its step error reached .25 of rms E on one window of q17s (log/eta.log), the other columns .02
SEALED = ("LINES.md", "swap4.py", "read_s4.py", "run_s4.sh")
def check_seal4(top=S4):
    """old, new and step refuse without LINES.md and SEAL.sha256, or if a listed file changed. P's own seal covers swap.py, frozen.py, curv.py, the maps, both lots and the panels: it is checked too"""
    for f in ("LINES.md", "SEAL.sha256"):
        if not (top / f).exists(): raise SystemExit(f"NOT SEALED: {top / f} is missing")
    seal = {p[1]: p[0] for p in (l.split() for l in (top / "SEAL.sha256").read_text().splitlines()) if len(p) == 2}
    for f in SEALED + (str(PDIR / "one.npz"), str(PDIR / "real.npz"), str(PDIR / "map.npz")):
        if seal.get(f) != sha(top / f): raise SystemExit(f"NOT SEALED: {f} is absent from SEAL.sha256 or changed")
    check_seal()

class MapNode(Node):
    """the node of the end-to-end map: every coded group answers e_clean + [F(h) - F(H)] A. Panel's kind 'map', the object of P/map.npz"""
    def __init__(s, c, q, T_, u, v):
        s.P = P = Panel(c, q, T_, "map"); s.c, s.q, s.A = c, q, None; s.g = pt(q, u, v); s.h = {}; s.st = {}; h = P.h0
        for k in range(P.k0, N): s.h[k] = h; h = s.step(k, h, 1)
        s.h[N] = h; s.f = org.norm(h)[:, ix]; s.down = sorted({max(q[x], q[y]) for x, y, _ in PAIRS})
def tangent(nd, j, ks, eta, two, e, wantE=False, end=False):
    """k -> (J_F_k d, J_E_k d or None, d), d = the source e of group j transported to k. end: also N -> the final stream's tangent. two: every coded group on the way answers (F(h) - F(h*)) A"""
    B = nd.P.B; c0 = nd.c["c0"][j + 1].repeat(2, 1); h = fix0(nd.h[j + 1].repeat(2, 1, 1) + torch.cat([eta * e, -eta * e]), c0); out = {}; cd = lambda x: (x[:B] - x[B:]) / (2 * eta); last = N if end else max(ks)
    for k in range(j + 1, last + 1):
        if k == N: out[N] = cd(h); break
        if k in ks: o = raw(org, k, h); out[k] = (cd(o), cd(raw(cod, k, h) - o) if wantE else None, cd(h))
        if k < last: h = nd.step(k, h, 2, two)
    return out
def map_source(c, j, h): return c["cH"][j] - c["oH"][j] + (raw(org, j, h) - c["oH"][j]) @ c["A"][j - 1]
def dot(a, b): return (a * b).sum(-1).cpu().double().sum(1).numpy()
def panel_node(c, q, T_, u, v, A, eta=ETA, cols=COLS):
    """4 bare pairs x B x COLS (NaN for a column not asked) and 4 pairs x B x NRMS"""
    pred = "PP" in cols; B = c["B"]; Y = np.full((4, B, len(COLS)), np.nan); M = np.full((4, B, len(NRMS)), np.nan); prs = [tuple(sorted((q[x], q[y]))) for x, y, _ in PAIRS]; src = {}
    for j, k in prs: src.setdefault(j, set()).add(k)
    nd = Node(c, q, T_, u, v, A if pred else None); rR = nd.cotangents(False); rP = nd.cotangents(True) if pred else None
    if "MM" in cols: mn = MapNode(c, q, T_, u, v); rM = mn.cotangents(False)
    for j, ks in src.items():
        e = raw(cod, j, nd.h[j]) - raw(org, j, nd.h[j]); tR = tangent(nd, j, ks, eta, False, e, wantE=True)
        tP = tangent(nd, j, ks, eta, True, e) if pred else None; tS = tangent(nd, j, ks, eta, True, map_source(c, j, nd.h[j])) if "SS" in cols else None; tM = tangent(mn, j, ks, eta * MSTEP, False, map_source(c, j, mn.h[j])) if "MM" in cols else None
        for i, (j_, k) in enumerate(prs):
            if j_ != j: continue
            put = lambda n, x: Y[i].__setitem__((slice(None), COLS.index(n)), x); Ak = A[k - 1]; aR = tR[k][0] @ Ak; put("E", dot(rR[k], tR[k][1])); put("RR", dot(rR[k], aR))
            if pred:
                aP = tP[k][0] @ Ak; put("PR", dot(rR[k], aP)); put("RP", dot(rP[k], aR)); put("PP", dot(rP[k], aP)); x, y = tR[k][2], tP[k][2]; M[i] = np.stack([dot(x, x), dot(y, y), dot(x, y), dot(rR[k], rR[k]), dot(rP[k], rP[k]), dot(rR[k], rP[k])], -1)
            if tS: put("SS", dot(rP[k], tS[k][0] @ Ak))
            if tM: put("MM", dot(rM[k], tM[k][0] @ Ak))
    return Y, M
def rel(x, ref): return float(np.abs(x - ref).max() / np.sqrt((ref ** 2).mean()))
def duality(nd, eta, A=None):
    """the backward and the forward transports are one operator: <r at the output of j, e_j> = <r at the final stream, transported e_j>, tokens 1 on. Largest gap over rms, for the real, the predicted and the map's transports"""
    j = min(nd.q.values()); keep = nd.down; nd.down = sorted({j, N - 1}); out = {}; is_map = isinstance(nd, MapNode); e = map_source(nd.c, j, nd.h[j]) if is_map else raw(cod, j, nd.h[j]) - raw(org, j, nd.h[j])
    for two in ((False,) if is_map else (False, True)):
        r = nd.cotangents(two); d = [tangent(nd, j, set(), x, two, e, end=True)[N] for x in (eta, eta / 2)]; a = dot(r[j], e); b = (4 * dot(r[N - 1], d[1]) - dot(r[N - 1], d[0])) / 3; out["map" if is_map else "predicted" if two else "real"] = rel(b, a)
    nd.down = keep; return out

# ------------------------------------------------------------------------------------------------ gate
# P/log/swap-gate.log, q17s (noise quadruplet), node 1, 4 FIT windows, 1e-3 nat: DIRECT, swap 1, swap 2. P/cut24.py REF, q17h, map: DIRECT, mean of 4 nodes, stencil h = .2
REF17 = np.array([[-9.829, -.113, -1.061], [-2.525, -3.448, -5.139], [-9.449, -3.883, 2.115], [5.265, 1.015, -6.468]]) * 1e-3; REF17M = np.array([.487, -7.5, 8.4, 4.51]) * 1e-3
def gate(A, fit, lotN, ref=REF17, refM=REF17M, one=None, olds=(("q15s", 0), ("q11s", 3))):
    G = {}; c = with_maps(clean_pass(fit), A); p = PP["q17s"]; q, T_ = p["q"], ctx(p); u, v = NODES[1]; t0 = time.perf_counter(); Y = signed(panel_node(c, q, T_, u, v, A)[0]); sync(); t1 = time.perf_counter(); Y = signed(panel_node(c, q, T_, u, v, A)[0]); sync(); say(f"one node x {c['B']} windows, 7 columns: {t1 - t0:.1f} s, again {time.perf_counter() - t1:.1f} s"); say("noise quadruplet q17s, node 1, FIT windows (1e-3 nat)", COLS, (1e3 * Y).round(3).tolist())
    G["E, RR, PP against P/log/swap-gate.log, nat (limit 1e-5)"] = (float(np.abs(Y[:, [0, 1, 4]] - ref).max()), 1e-5)
    Y2 = signed(panel_node(c, q, T_, u, v, A, ETA / 2)[0]); G["halving eta, any column over rms E (limit .10)"] = (float(np.abs(Y2 - Y).max() / np.sqrt((Y[:, 0] ** 2).mean())), .10)
    for nd in (Node(c, q, T_, u, v, A), MapNode(c, q, T_, u, v)):
        for n, x in duality(nd, ETA).items(): G[f"backward against forward transport, {n} (limit .02)"] = (x, .02)
    nd = Node(c, q, T_, u, v, A); r = [nd.cotangents(t) for t in (False, True)]; j, k = sorted((q["d"], q["c"])); e = raw(cod, j, nd.h[j]) - raw(org, j, nd.h[j]); f = [tangent(nd, j, {k}, ETA, t, e)[k][0] @ A[k - 1] for t in (False, True)]; pi = [tuple(sorted((q[x], q[y]))) for x, y, _ in PAIRS].index((j, k)); Yb = panel_node(c, q, T_, u, v, A, cols=COLS[:5])[0][pi]
    i4 = dot(r[1][k] - r[0][k], f[1] - f[0]); say("bilinear identity PP - PR - RP + RR = <r_P - r_R, A J_F (d_P - d_R)>"); G["bilinear identity, over rms RR (limit .001)"] = (float(np.abs(Yb[:, 4] - Yb[:, 2] - Yb[:, 3] + Yb[:, 1] - i4).max() / np.sqrt((Yb[:, 1] ** 2).mean())), 1e-3); del nd, r, f
    p = PP["q17h"]; m = np.mean([signed(panel_node_map(c, p["q"], ctx(p), *x, A)) for x in NODES], 0); say("q17h, MM by pairs, mean of 4 nodes (1e-3)", (1e3 * m).round(3).tolist(), "frozen.py's stencil h = .2", (1e3 * refM).round(3).tolist()); G["MM against the map's DIRECT of q17h, over rms (limit .15, two different steps)"] = (rel(m, refM), .15); del c; empty()
    c = clean_pass(lotN[:BS]); ids_ = [str(x) for x in one["ids"]]; t0 = time.perf_counter()
    for id_, ni in olds:
        p = PP[id_]; Y = panel_node(c, p["q"], ctx(p), *NODES[ni], A, cols=("E", "RR"))[0][..., :2]; say(id_, f"E and RR only, one node: {time.perf_counter() - t0:.1f} s"); t0 = time.perf_counter(); w = one["Y"][ids_.index(id_), ni, :, :BS, :2]; G[f"E and RR of {id_}, node {ni}, 4 pairs x 4 windows, against P/one.npz, over rms (limit {RTOL})"] = (max(rel(Y[..., i], w[..., i]) for i in (0, 1)), RTOL)
    for k, (x, lim) in G.items(): say("gate", "ok  " if x <= lim else "FAIL", k, f"{x:.2e}")
    return [k for k, (x, lim) in G.items() if not x <= lim]
def panel_node_map(c, q, T_, u, v, A):
    """MM alone, 4 pairs x B"""
    mn = MapNode(c, q, T_, u, v); r = mn.cotangents(False); out = np.zeros((4, c["B"])); prs = [tuple(sorted((q[x], q[y]))) for x, y, _ in PAIRS]
    for j in {p[0] for p in prs}:
        ks = {k for j_, k in prs if j_ == j}; t = tangent(mn, j, ks, ETA * MSTEP, False, map_source(c, j, mn.h[j]))
        for i, (j_, k) in enumerate(prs):
            if j_ == j: out[i] = dot(r[k], t[k][0] @ A[k - 1])
    return out
def sync():
    if DEV == "mps": torch.mps.synchronize()

# ------------------------------------------------------------------------------------------------ stages
def panel(id_): return (PP[id_]["q"], ctx(PP[id_])) if id_[0] == "q" else next((p["q"], p["T"]) for p in NEWQ if p["id"] == id_)
def stage(st, groups, A, eta=ETA, one=None):
    """groups: list of (panel ids, windows). one: P/one.npz, then E and RR are compared to it at every node and batch, and the run stops on a gap above RTOL of the column's rms there"""
    pan = [i for g, _ in groups for i in g]; W = len(groups[0][1]); assert all(len(x) == W for _, x in groups); Y = np.full((len(pan), 4, 4, W, len(COLS)), np.nan); M = np.full((len(pan), 4, 4, W, len(NRMS)), np.nan); pn = OUT / f"{st}.partial.npz"; i0 = 0; worst = 0.; t0 = time.perf_counter()
    if pn.exists(): z = np.load(pn); i0, Y, M, worst = int(z["done"]), z["Y"], z["M"], float(z["worst"]); say("resumed at window", i0)
    for i in range(i0, W, BS):
        a = 0
        for g, X in groups:
            c = with_maps(clean_pass(X[i:i + BS]), A)
            for id_ in g:
                q, T_ = panel(id_); assert not set(T_) & set(q.values()) and 0 not in T_
                for ni, (u, v) in enumerate(NODES):
                    Y[a, ni, :, i:i + BS], M[a, ni, :, i:i + BS] = panel_node(c, q, T_, u, v, A, eta)
                    if one is not None:
                        w = one["Y"][[str(x) for x in one["ids"]].index(id_), ni, :, i:i + BS, :2]; worst = max([worst] + [rel(Y[a, ni, :, i:i + BS, z_], w[..., z_]) for z_ in (0, 1)])
                        if not worst <= RTOL: raise SystemExit(f"VOID: E or RR leaves P/one.npz by {worst:.1e} of its rms, {id_}, node {ni}, window {i}")
                a += 1; say(st, id_, "windows", i + BS, round(time.perf_counter() - t0), "s", f"| worst gap to P/one.npz {worst:.1e}" if one is not None else "")
            del c; empty()
        np.savez(pn, done=i + BS, Y=Y, M=M, worst=worst)
    assert np.isfinite(Y).all() and np.isfinite(M).all(); np.savez(OUT / f"{st}.npz", ids=pan, cols=COLS, norms=NRMS, sign=SG, Y=Y, M=M, eta=eta, worst=worst); pn.unlink(); clock(f"{st}.npz written {sha(OUT / f'{st}.npz')[:16]}, {time.perf_counter() - t0:.0f} s"); say("DONE", st)
def eta_scan(A, fit, etas=(.1, .05, .025)):
    """noise quadruplet q17s, node 1: every column at three steps, and which piece costs what"""
    c = with_maps(clean_pass(fit), A); p = PP["q17s"]; q, T_ = p["q"], ctx(p); t0 = time.perf_counter(); y = {x: panel_node(c, q, T_, *NODES[1], A, x)[0] for x in etas}; say(f"{(time.perf_counter() - t0) / len(etas):.1f} s a call"); a = etas[-1]; ref = (4 * y[a] - y[2 * a]) / 3; prs = [tuple(sorted((q[x], q[y]))) for x, y, _ in PAIRS]; say("pairs", prs)
    for x in etas: d = signed(y[x]) - signed(ref); say(f"eta {x}: gap to the extrapolated value over rms signed E, largest window", dict(zip(COLS, (np.abs(d).max(0) / np.sqrt((signed(ref)[:, 0] ** 2).mean())).round(3).tolist())), "| mean of the 4 windows", dict(zip(COLS, (d.mean(0) / np.sqrt((signed(ref)[:, 0] ** 2).mean())).round(3).tolist())))
    for i, pr in enumerate(prs): say("pair", pr, "eta .1 minus extrapolated (1e-3 nat), windows x columns", (1e3 * (y[etas[0]] - ref)[i]).round(2).tolist(), "values", (1e3 * ref[i]).round(2).tolist())
def main(st):
    assert st in ("gate", "eta", "old", "new", "step")
    if st not in ("gate", "eta"): check_seal4(); assert not (OUT / f"{st}.npz").exists() and (OUT / "swap4.pass").read_text() == sha(S4 / "swap4.py")
    _cv.TOP = ND; load_anchor("A"); _cv.TOP = S4                                                           # the container is read in place at N/w/q_n0.5
    A = torch.load(IT / "maps-A.pt")["A"].to(DEV); clock(f"swap4 {st} opened"); tr = sb.grid(ids("train"), 2048); XN = torch.from_numpy(read_lot(tr, ND / "lot.json", 16)).to(DEV); one = dict(np.load(PDIR / "one.npz"))
    if st == "gate":
        bad = gate(A, windows("FIT", 4), XN, one=one); say("GATE", "FAIL" if bad else "PASS", bad, "peak GB", round(torch.mps.driver_allocated_memory() / 2 ** 30, 1)); assert not bad; (OUT / "swap4.pass").write_text(sha(S4 / "swap4.py")); return
    if st == "eta": eta_scan(A, windows("FIT", 4)); return
    if st == "old": stage(st, [(OLD, XN)], A, one=one); return
    XP = torch.from_numpy(read_lot(tr, PDIR / "lot.json", 16)).to(DEV)
    if st == "new": stage(st, [([p["id"] for p in NEWQ], XP)], A)
    if st == "step": stage(st, [([i for i in STEP if i[0] == "q"], XN[:WSTEP]), ([i for i in STEP if i[0] == "n"], XP[:WSTEP])], A, eta=ESTEP)
if __name__ == "__main__": main(sys.argv[1])
