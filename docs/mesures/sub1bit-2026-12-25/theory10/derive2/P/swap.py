"""Experiment 2: does the fitted operator carry the response of the DOWNSTREAM coded group? Agent B's swaps 1 and 2 (B/RESULT.md section 4), on the 8 old small-context panels and the windows of N/lot.json. Imports frozen.py and curv.py unchanged.
usage: swap.py gate | one | two
At a node of the REAL gated model, for a pair (j upstream, k downstream, on different axes):  d = T_{j+1->k} P0 E_j(h_j),  r_k = cotangent of <q - p, z> / 256 at the output of group k, position 0 dropped.
  y   = sum over tokens of r_k' J_E_k d       (J_E d by a central difference of coded_k - orig_k at h_k +- eta d)
  s   = sum over tokens of r_k' A_k J_F_k d   (the same difference of orig_k, then the 1024 x 1024 matrix A_k of interact/maps-A.pt: ridge .01, clean stream, 16 FIT train windows; the map model's own A)
DIRECT = signed sum of y over the 4 pairs; swap 1 = the same with s: node, sources, transports, r are untouched. Swap 2: E_k(h) -> E_k(h*) + (F_k(h) - F_k(h*)) A_k in every coded group's transport too (d and r recomputed).
r_k by one group-wise backward pass. Every operator below is read on the same r_k and d: no extra pass.
Columns: E real | A swap 1 | SC scalar cut s_k (one number a group) | An the A of the next group of the same type | AS0..7 A then a 90 degree rotation (same norm a token, same singular values) | ES0..7 real response rotated by 90 degrees (seeds 0, 1 = N's) | GS0..7 Gaussian operator on J_F d, its norm set to that of A J_F d a pair and window
Adjoint split (added after the first seal, for M1/RESULT.md; stage 'one' and the gate; bare, before the gate signs): the same J_E d (E_) and A J_F d (A_) against the cotangents of three pieces of q - p, through the same node transports:
  own = q - q(k off), up = q(k off) - q(k and j off), rest = q(k and j off) - p.  'off' = the real model at the same node with that gate at 0 (the group answers as the original). The run stops if own + up + rest leaves the older column E or A."""
import sys, time
sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P"); from pcommon import *
sys.path.insert(0, str(TH / "frozen"))
if __name__ == "__main__": check_seal()
import frozen, curv as _cv; from frozen import *
OUT = PD; _cv.TOP = PD; Q8 = ["q07s", "q13s", "q15s", "q08s", "q14s", "q03s", "q11s", "q12s"]; NW = 16; ETA = .1; NS = 8
PAIRS = (("a", "b", 1.), ("a", "c", -1.), ("d", "b", -1.), ("d", "c", 1.)); COL = ["E", "A", "SC", "An"] + [f"{n}{i}" for n in ("AS", "ES", "GS") for i in range(NS)]; NC1 = len(COL); SPL = [f"{x}_{y}" for x in "EA" for y in ("own", "up", "rest")]; COL = COL + SPL; CTOL = .02; WORST = [0.]; NRM = ["|E|2", "|A|2", "E.A", "|F|2"]
def operators(groups, A, s):
    """group -> dict of D x D matrices acting on rows from the right. Drawn on the CPU"""
    out = {}
    for k in sorted(groups): S = [torch.from_numpy(skew(D, i, k)).float().to(DEV).T for i in range(NS)]; out[k] = dict(A=A[k - 1], s=float(s[k - 1]), An=A[(k + 2 if k + 2 < N else k - 2) - 1], S=S, G=[torch.from_numpy(np.random.default_rng([20261232, i, k]).standard_normal((D, D)) / D ** .5).float().to(DEV) for i in range(NS)])
    return out
class Node:
    """one panel, batch and node of the real gated model. two = False: real transports. two = True: every coded group answers E* + (F(h) - F*) A"""
    def __init__(s, c, q, T_, u, v, A=None):
        s.P = P = Panel(c, q, T_, "real"); s.c, s.q, s.A = c, q, A; s.g = pt(q, u, v); s.h = {}; s.st = {}; h = P.h0
        for k in range(P.k0, N):
            s.h[k] = h
            if A is not None and k not in P.rest: o = raw(org, k, h); s.st[k] = (o, raw(cod, k, h) - o)
            h = s.step(k, h, 1)
        s.h[N] = h; s.f = org.norm(h)[:, ix]; s.down = sorted({max(q[x], q[y]) for x, y, _ in PAIRS})
    def step(s, k, h, rep, two=False):
        P = s.P
        if not two or k in P.rest: return P.step(k, h, h.new_full((len(h),), s.g.get(k, 1.)), "live", rep)
        o = raw(org, k, h); F0, E0 = s.st[k]; return fix0(h + (o + s.g.get(k, 1.) * (E0.repeat(rep, 1, 1) + (o - F0.repeat(rep, 1, 1)) @ s.A[k - 1])), s.c["c0"][k + 1].repeat(rep, 1))
    def cotangents(s, two=False):
        """r_k at the output of every downstream gated group"""
        G = torch.zeros(s.P.B, NPOS, D, device=DEV)
        for w in range(s.P.B): G[w] = weight(s.c, w, s.f)[0] / NPOS
        r = {}; x = s.h[N].detach().clone().requires_grad_(True)
        with torch.enable_grad(): y = org.norm(x)[:, ix]
        G = torch.autograd.grad(y, x, G)[0]
        for k in range(N - 1, s.down[0] - 1, -1):
            if k in s.down: r[k] = G.clone(); r[k][:, 0] = 0                      # the group's output is added before the reset of position 0
            if k == s.down[0]: break
            x = s.h[k].detach().clone().requires_grad_(True)
            with torch.enable_grad(): y = s.step(k, x, 1, two)
            G = torch.autograd.grad(y, x, G)[0]
        return r
    def off(s, gone):
        """final state (positions scored) with the gates of 'gone' at 0, the others at the node"""
        j = min(gone); h = s.h[j]
        for k in range(j, N): h = s.P.step(k, h, h.new_full((len(h),), 0. if k in gone else s.g.get(k, 1.)), "live", 1)
        return org.norm(h)[:, ix]
    def split_cotangents(s):
        """(j, k) -> [own, up, rest] at the output of k, three separate backward passes a pair (own is shared by the pairs of one k)"""
        prs = sorted({tuple(sorted((s.q[x], s.q[y]))) for x, y, _ in PAIRS}); st = {(): s.f} | {g: s.off(g) for g in sorted({(k,) for _, k in prs} | set(prs))}; W = {}
        for w in range(s.P.B):
            p = s.c["lp"][w].exp(); u = {g: ((f[w] @ E.T).softmax(-1) - p) @ E / NPOS for g, f in st.items()}                                          # E z of each state minus E z under p
            for j, k in prs:
                for n, t in ((("own", k), u[()] - u[(k,)]), (("up", j, k), u[(k,)] - u[(j, k)]), (("rest", j, k), u[(j, k)])): W.setdefault(n, []).append(t) if len(W.get(n, [])) == w else None
        x = s.h[N].detach().clone().requires_grad_(True)
        with torch.enable_grad(): y = org.norm(x)[:, ix]
        G = {n: torch.autograd.grad(y, x, torch.stack(t), retain_graph=True)[0] for n, t in W.items()}; r = {}
        for k in range(N - 1, s.down[0] - 1, -1):
            for n in [n for n in G if n[-1] == k]: r[n] = G.pop(n); r[n][:, 0] = 0
            if not G: break
            x = s.h[k].detach().clone().requires_grad_(True)
            with torch.enable_grad(): y = s.step(k, x, 1)
            G = {n: torch.autograd.grad(y, x, t, retain_graph=True)[0] for n, t in G.items()}
        return {(j, k): [r["own", k], r["up", j, k], r["rest", j, k]] for j, k in prs}
    def responses(s, j, ks, eta, two=False):
        """k -> (J_E_k d, J_F_k d), d = the error of group j at the node, transported"""
        e = raw(cod, j, s.h[j]) - raw(org, j, s.h[j]); c0 = s.c["c0"][j + 1].repeat(2, 1); h = fix0(s.h[j + 1].repeat(2, 1, 1) + torch.cat([eta * e, -eta * e]), c0); out = {}; B = s.P.B
        for k in range(j + 1, max(ks) + 1):
            if k in ks: o = raw(org, k, h); E_ = raw(cod, k, h) - o; out[k] = ((E_[:B] - E_[B:]) / (2 * eta), (o[:B] - o[B:]) / (2 * eta))
            if k < max(ks): h = s.step(k, h, 2, two)
        return out
def pair_rows(nd, ops, eta, two=False):
    """4 pairs x B x columns, and 4 pairs x B x 4 norms"""
    r = nd.cotangents(two); nc = len(COL); Y = np.zeros((4, nd.P.B, nc)); M = np.zeros((4, nd.P.B, 4)); src = {}
    for x, y, _ in PAIRS: j, k = sorted((nd.q[x], nd.q[y])); src.setdefault(j, set()).add(k)
    R = {(j, k): v for j, ks in src.items() for k, v in nd.responses(j, ks, eta, two).items()}; dot = lambda a, b: (a * b).sum(-1).cpu().double().sum(1)
    sp = None if two else nd.split_cotangents()
    for pi, (x, y, _) in enumerate(PAIRS):
        j, k = sorted((nd.q[x], nd.q[y])); e, f = R[j, k]; o = ops[k]; rk = r[k]; a = f @ o["A"]; aa = dot(a, a); rows = [dot(rk, e), dot(rk, a)]
        if two: Y[pi, :, :2] = torch.stack(rows, -1).cpu().numpy(); continue
        rows += [o["s"] * dot(rk, f), dot(rk, f @ o["An"])] + [dot(rk, a @ S) for S in o["S"]] + [dot(rk, e @ S) for S in o["S"]]
        for g in o["G"]: z = f @ g; rows.append(dot(rk, z) * (aa / dot(z, z)).sqrt())
        rows += [dot(t, z) for z in (e, a) for t in sp[j, k]]
        Y[pi] = torch.stack(rows, -1).cpu().numpy(); M[pi] = torch.stack([dot(e, e), aa, dot(e, a), dot(f, f)], -1).cpu().numpy()
    if not two: closure(Y)
    return Y, M
def closure(Y):
    """stops the run if own + up + rest leaves E (or A) by more than CTOL of that column's rms over the 4 pairs and the batch's windows of this node"""
    i = NC1
    for c in (0, 1):
        g = np.abs(Y[..., i + 3 * c:i + 3 * c + 3].sum(-1) - Y[..., c]).max() / np.sqrt((Y[..., c] ** 2).mean()); WORST[0] = max(WORST[0], g)
        if not g <= CTOL: raise SystemExit(f"ADJOINT SPLIT DOES NOT CLOSE on column {COL[c]}: {g:.1e} of its rms, limit {CTOL}")
SG = np.array([p[2] for p in PAIRS])
def signed(Y): return np.tensordot(SG, Y, (0, 0))                                                      # B x columns: DIRECT and its swaps, a window
class Fwd(Panel):
    """swap 1 by forward passes only, for the gate: T's tangent model with the response replaced, g* E(h) + (g - g*) [e + (F(h) - F*) A]"""
    def step(s, k, h, g, how, rep, e=None, gs=None, keep=None):
        if how != "T" or k not in s.G: return super().step(k, h, g, how, rep, e, gs, keep)
        o = raw(org, k, h); t = g[:, None, None]; return fix0(h + (o + (gs * (raw(cod, k, h) - o) + (t - gs) * (e.repeat(rep, 1, 1) + (o - s.F0[k].repeat(rep, 1, 1)) @ s.Am[k - 1]))), s.c["c0"][k + 1].repeat(rep, 1))
def fwd_swap(c, q, T_, u, v, h, A):
    """B x (DIRECT of frozen.py, swap-1 DIRECT), stencil h"""
    P = Panel(c, q, T_, "real"); f, Z, _, _ = node_split(P, u, v, h, modes=("T",)); X = Fwd(c, q, T_, "real"); X.Am = A; node = pt(q, u, v); keep = {}; nd = Node(c, q, T_, u, v); X.F0 = {k: raw(org, k, nd.h[k]) for k in q.values()}; e = {k: raw(cod, k, nd.h[k]) - X.F0[k] for k in q.values()}
    Z1 = diffs(X.run([pt(q, u + h * x, v + h * y) for x, y in S5[1:]], "T", e, node), h)[2]; return np.array([[inner(weight(c, w, f)[0], z - Z["T"], w).mean() for z in (Z["full"], Z1)] for w in range(P.B)])
def gate(c, id_, A, s):
    p = PP[id_]; q, T_ = p["q"], ctx(p); u, v = NODES[1]; ops = operators(q.values(), A, s); G = {}; nd = Node(c, q, T_, u, v, A); t0 = time.perf_counter(); Y = signed(pair_rows(nd, ops, ETA)[0]); t1 = time.perf_counter(); Y2 = signed(pair_rows(nd, ops, ETA / 2)[0]); ref = {h: fwd_swap(c, q, T_, u, v, h, A) for h in (.2, .1, .05)}
    ex = (4 * ref[.05] - ref[.1]) / 3; ey = (4 * Y2[:, :2] - Y[:, :2]) / 3; size = np.sqrt((ex[:, 0] ** 2).mean()); say(id_, f"one node x {c['B']} windows by pairs {t1 - t0:.1f} s; DIRECT, swap 1 a window (1e-3): pairs, eta {ETA}", (1e3 * Y[:, :2]).round(3).tolist(), "| frozen.py's stencil", {h: (1e3 * r).round(3).tolist() for h, r in ref.items()})
    G["halving eta, over rms DIRECT"] = np.abs(Y2[:, :2] - Y[:, :2]).max() / size; G["pairs against forwards, both extrapolated, over rms DIRECT"] = np.abs(ex - ey).max() / size
    kk = max(q.values()); jj = min(q.values()); fo = nd.off((jj, kk)); fr = Panel(c, q, T_, "real").run([pt(q, u, v) | {jj: 0., kk: 0.}], "full")[0]; G["state with two groups off against frozen.py's Panel.run, relative"] = float((fo - fr).norm() / (nd.f - fr).norm()); G["adjoint split, own + up + rest against E and A, over rms (limit .02 at every node)"] = WORST[0]
    Yt = pair_rows(nd, ops, ETA, True)[0]; G["swap 2 is finite"] = 0. if np.isfinite(Yt).all() else 1.; say("swap 2 (1e-3)", (1e3 * signed(Yt)[:, 1]).round(3).tolist())
    A_ = {k: dict(o, A=o["A"].T) for k, o in ops.items()}; mt = np.abs(signed(pair_rows(nd, A_, ETA)[0])[:, 1] - Y[:, 1]).max() / size; say(f"mutant, A transposed, moves swap 1 by {mt:.2f} of rms DIRECT (must be above .10)")
    for k, x in G.items(): say("gate", k, f"{x:.3f}")
    return G, mt
def main(st):
    if st != "gate": assert not (OUT / f"{st}.npz").exists() and (OUT / "swap.pass").read_text() == sha(PD / "swap.py")
    load_anchor("A"); mp = torch.load(IT / "maps-A.pt"); A, s = mp["A"].to(DEV), mp["s"]; clock(f"swap {st} opened")
    if st == "gate":
        G, mt = gate(clean_pass(windows("FIT", 4)), "q17s", A, s); bad = [k for k, x in G.items() if x > .10]; say("GATE", "FAIL" if bad or mt < .1 else "PASS", bad, "peak GB", torch.mps.driver_allocated_memory() / 2 ** 30 if DEV == "mps" else ""); assert not bad and mt >= .1; (OUT / "swap.pass").write_text(sha(PD / "swap.py")); return
    stage(st, torch.from_numpy(read_lot(sb.grid(ids("train"), 2048), ND / "lot.json", NW)).to(DEV), A, s)
def stage(st, X, A, s):
    W = len(X); Y = np.full((len(Q8), 4, 4, W, len(COL)), np.nan); M = np.full((len(Q8), 4, 4, W, 4), np.nan); i0 = 0; pn = OUT / f"{st}.partial.npz"; two = st == "two"; t0 = time.perf_counter(); ops = operators({k for i in Q8 for k in PP[i]["q"].values()}, A, s); say("operators drawn", round(time.perf_counter() - t0), "s")
    if pn.exists(): z = np.load(pn); i0, Y, M = int(z["done"]), z["Y"], z["M"]; say("resumed at window", i0)
    for i in range(i0, W, BS):
        c = clean_pass(X[i:i + BS])
        for pi, id_ in enumerate(Q8):
            p = PP[id_]
            for ni, (u, v) in enumerate(NODES): nd = Node(c, p["q"], ctx(p), u, v, A if two else None); Y[pi, ni, :, i:i + BS], M[pi, ni, :, i:i + BS] = pair_rows(nd, ops, ETA, two); del nd
            say(st, id_, "windows", i + BS, round(time.perf_counter() - t0), "s", f"| worst closure of the adjoint split so far {WORST[0]:.1e}")
        del c; empty(); np.savez(pn, done=i + BS, Y=Y, M=M)
    np.savez(OUT / f"{st}.npz", ids=Q8, cols=COL, norms=NRM, sign=SG, Y=Y, M=M, eta=ETA, split_closure=WORST[0]); pn.unlink(); clock(f"{st}.npz written {sha(OUT / f'{st}.npz')[:16]}, {time.perf_counter() - t0:.0f} s"); say("DONE", st)
if __name__ == "__main__": main(sys.argv[1])
