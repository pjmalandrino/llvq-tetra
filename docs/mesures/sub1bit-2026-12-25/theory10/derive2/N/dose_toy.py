"""Dose arm on agent C's TRAINED toy (trained_c.py is an unchanged copy of ../C/trained.py). CPU, float64, exact derivatives (nested jvp), coded context, eps 1.
usage: dose_toy.py KIND [nets]     KIND in sign lowrank mask noise ; writes dose_KIND.npy ; dose_toy.py check
Rotation of group k: R_k(t) = cos t I + sin t S_k, S_k = Q J Q' (skew, S^2 = -I, Q Haar), so S e is orthogonal to e and |R e| = |e| for every e.
General gated error at a node: value (source) s_k, response Jacobian J_k, transport M_k. Three dials:
 TJ  tangent, response : node, transport, sources REAL; the mixed response J_E x becomes R J_E x                      (FIXED, GN, p, q unchanged by construction)
 TS  tangent, source   : node, transport, response REAL; the source e_k becomes R e_k
 FJ  finite, response  : E'(h) = e0 + R (E(h) - e0), e0 = E at the centre of the square (u = v = 1/2). A real model, corners and KL exist
 FW  finite, whole     : E'(h) = R E(h).  A real model
Every row holds per token arrays reduced to: mean and rms of GN, FIXED, DIRECT (tokens averaged over the four Gauss nodes first, as in C/posthoc.py), and C from the four corners."""
import warnings; warnings.filterwarnings('ignore')
from trained_c import *
import trained_c as tc, os, time
from pathlib import Path
GLN = [.5 - 3 ** -.5 / 2, .5 + 3 ** -.5 / 2]
def skew(D, g):
    Q, r = torch.linalg.qr(torch.randn(D, D, generator=g)); Q = Q * r.diagonal().sign(); J = torch.zeros(D, D); h = D // 2; J[:h, h:] = torch.eye(h); J[h:, :h] = -torch.eye(h); return Q @ J @ Q.T
def rot(S, t): return math.cos(t) * torch.eye(len(S)) + math.sin(t) * S                     # column convention; rows of states are right-multiplied by R'
def skew_band(C, g, w=8):
    """skew, S^2 = -I, acting inside bands of w consecutive eigenvectors of the second moment C: the rotated error stays in the same subspaces, energy a band kept exactly"""
    V = torch.linalg.eigh(C)[1]; D = len(C); S = torch.zeros(D, D)
    for i in range(0, D, w): S[i:i + w, i:i + w] = skew(w, g)
    return V @ S @ V.T
class Ctx:
    def __init__(s, net, B): s.p, s.U, s.pos, s.x = net; s.B = B; s.N = len(s.p); s.h0 = s.U[s.x] + s.pos; s.lp = (nrm(fwd(s.p, s.U, s.x, pos=s.pos)) @ s.U.T).log_softmax(-1)
    def F(s, k, h): return grp(s.p, k, h, s.p[k][-1])
    def E(s, k, h): return grp(s.p, k, h, s.B[k])
def gates(q, u, v, N, ctx=1.):
    a, b, c, d = q; g = [ctx] * N; gu, gv = [0.] * N, [0.] * N; g[a], g[d], g[b], g[c] = u, 1 - u, v, 1 - v; gu[a], gu[d], gv[b], gv[c] = 1., -1., 1., -1.; return g, gu, gv
def centre(cx, q):
    g, _, _ = gates(q, .5, .5, cx.N); h = cx.h0; e0 = {}
    for k in range(cx.N):
        e = cx.E(k, h)
        if k in q: e0[k] = e
        h = h + cx.F(k, h) + g[k] * e
    return e0
def finite_E(cx, q, R=None, e0=None):
    """the error functions of every group under a finite dial (R None = real), as (matrices, constants): E'_k(h) = act_k(h) B'_k^T + const_k. The error of the toy is on the output matrix only, so R E(h) is the weight error R B"""
    B, c = list(cx.B), [0.] * cx.N
    if R is not None:
        for k in q:
            B[k] = R[k] @ cx.B[k]
            if e0 is not None: c[k] = e0[k] - e0[k] @ R[k].T
    return B, c
def node_exact(cx, q, u, v, Ef, RS=None, RJs=(None,)):
    """exact split at a node. Ef: the model's error functions. RS: tangent rotation of the sources. RJs: list of tangent rotations of the responses (DIRECT is computed once per entry). per token arrays"""
    B, cs = Ef; g, gu, gv = gates(q, u, v, cx.N); h = cx.h0; z = torch.zeros_like(h); xu, xv, yF = z, z, z; yD = [z for _ in RJs]; nr = 0.
    for k in range(cx.N):
        M = cx.p[k][-1] + g[k] * B[k]; G = lambda s: grp(cx.p, k, s, M); J = lambda f, d: jvp(f, (h,), (d,))[1]; gd = gu[k] or gv[k]
        ju, jv = J(G, xu), J(G, xv); H = jvp(lambda s: jvp(G, (s,), (xu,))[1], (h,), (xv,))[1]; dr = J(lambda s: grp(cx.p, k, s, B[k]), gu[k] * xv + gv[k] * xu) if gd else z; nr = nr + dr.norm(dim=-1) ** 2
        yF = yF + J(G, yF) + H; yD = [y + J(G, y) + (dr if R is None or not gd else dr @ R[k].T) for y, R in zip(yD, RJs)]
        e = grp(cx.p, k, h, B[k]) + cs[k] if gd else z; o = G(h) + g[k] * cs[k]; es = e if RS is None or not gd else e @ RS[k].T; xu, xv, h = xu + ju + gu[k] * es, xv + jv + gv[k] * es, h + o
    J = lambda d: jvp(nrm, (h,), (d,))[1]; r = (nrm(h) @ cx.U.T).softmax(-1); w = (r - cx.lp.exp()) @ cx.U; zu, zv = J(xu) @ cx.U.T, J(xv) @ cx.U.T
    fF = J(yF) + jvp(lambda s: jvp(nrm, (s,), (xu,))[1], (h,), (xv,))[1]; gn = (r * zu * zv).sum(-1) - (r * zu).sum(-1) * (r * zv).sum(-1); c = lambda t: t[:, 1:].reshape(-1)
    return c(gn), c((w * fF).sum(-1)), [c((w * J(y)).sum(-1)) for y in yD], c(nr)
HH = .02
def walk(cx, q, Ef, g, gs=None, e=None, RS=None, RJ=0):
    """final normed state. gs, e None: the model itself at gates g. Else gated groups add gs E(h) + (g - gs) [RS e + RJ (E(h) - e)], RJ 0 = variant T, None = identity"""
    B, cs = Ef; h = cx.h0; keep = {}
    for k in range(cx.N):
        if k in q:
            E = grp(cx.p, k, h, B[k]) + cs[k]; o = cx.F(k, h); keep[k] = E
            if e is None: j = g[k] * E
            else: src = e[k] if RS is None else e[k] @ RS[k].T; d = 0. if isinstance(RJ, int) else (E - e[k]) if RJ is None else (E - e[k]) @ RJ[k].T; j = gs[k] * E + (g[k] - gs[k]) * (src + d)
            h = h + o + j
        else: h = h + grp(cx.p, k, h, cx.p[k][-1] + g[k] * B[k]) + g[k] * cs[k]
    return nrm(h), keep
def node(cx, q, u, v, Ef, RS=None, RJs=(None,)):
    """the same four outputs by the stencil of the real harness (central differences, step HH), checked against node_exact"""
    gs = gates(q, u, v, cx.N)[0]; f, e = walk(cx, q, Ef, gs); r = (f @ cx.U.T).softmax(-1); w = (r - cx.lp.exp()) @ cx.U; P4 = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    st = lambda RJ: [walk(cx, q, Ef, gates(q, u + HH * a, v + HH * b, cx.N)[0], gs, e, RS, RJ)[0] for a, b in P4]; mx = lambda x: (x[0] - x[1] - x[2] + x[3]) / (4 * HH * HH)
    t = st(0); xu, xv = (t[0] + t[1] - t[2] - t[3]) / (4 * HH), (t[0] - t[1] + t[2] - t[3]) / (4 * HH); fF = mx(t); zu, zv = xu @ cx.U.T, xv @ cx.U.T; gn = (r * zu * zv).sum(-1) - (r * zu).sum(-1) * (r * zv).sum(-1); c = lambda t: t[:, 1:].reshape(-1)
    return c(gn), c((w * fF).sum(-1)), [c((w * (mx(st(R)) - fF)).sum(-1)) for R in RJs], None
def KL(cx, g, Ef):
    B, cs = Ef; h = cx.h0
    for k in range(cx.N): h = h + grp(cx.p, k, h, cx.p[k][-1] + g[k] * B[k]) + g[k] * cs[k]
    return (cx.lp.exp() * (cx.lp - (nrm(h) @ cx.U.T).log_softmax(-1))).sum(-1)[:, 1:].reshape(-1)
def corners(cx, q, Ef): K = [float(KL(cx, gates(q, u, v, cx.N)[0], Ef).mean()) for u, v in ((1, 1), (1, 0), (0, 1), (0, 0))]; return K[0] - K[1] - K[2] + K[3], sum(K) / 4
NODES = [(u, v) for u in GLN for v in GLN]
def pool(cx, q, Ef, RS=None, RJs=(None,)):
    P = [node(cx, q, u, v, Ef, RS, RJs) for u, v in NODES]; gn = torch.stack([p[0] for p in P]).mean(0); f = torch.stack([p[1] for p in P]).mean(0); d = [torch.stack([p[2][i] for p in P]).mean(0) for i in range(len(RJs))]; return gn, f, d
S2 = lambda t: [float(t.mean()), float(t.pow(2).mean().sqrt())]
def nets(n):
    out = []
    for sd in range(n):
        f = Path(f"net_{sd}.pt")
        if not f.exists(): p, U, pos, x, L = train(sd); torch.save((p, U, pos, x), f); print("net", sd, "loss", round(L, 3), flush=True)
        out.append(torch.load(f))
    return out
TH = (45, 90, 135); SEEDS = 2
def run(kind, n):
    rows = []; t0 = time.time()
    for sd, net in enumerate(nets(n)):
        g = torch.Generator().manual_seed(100 + sd); cx = Ctx(net, err(net[0], kind, g)); rng = random.Random(sd); gs = [torch.Generator().manual_seed(9000 + 10 * sd + s) for s in range(SEEDS)]; S = [[skew(48, x) for _ in range(cx.N)] for x in gs]
        for qi in range(8):
            q = rng.sample(range(cx.N), 4); e0 = centre(cx, q); Ef = finite_E(cx, q); R = lambda s, t: {k: rot(S[s][k], math.radians(t)) for k in q}; RJ = [None] + [R(s, 90) for s in range(SEEDS)]
            gn, f, d = pool(cx, q, Ef, None, RJ); C, L = corners(cx, q, Ef); base = dict(net=sd, q=tuple(q), dial="base", t=0, s=-1, GN=S2(gn), F=S2(f), D=S2(d[0]), C=C, KL=L); rows.append(base)
            for s in range(SEEDS): rows.append(dict(net=sd, q=tuple(q), dial="TJ", t=90, s=s, GN=S2(gn), F=S2(f), D=S2(d[1 + s]), C=np.nan, KL=np.nan, x=float((d[0] * d[1 + s]).mean())))
            Rb = []
            for s in range(SEEDS):
                y = {k: (e0[k].reshape(-1, 48).T @ e0[k].reshape(-1, 48)) for k in q}; Rb.append({k: rot(skew_band(y[k], gs[s]), math.pi / 2) for k in q})
            _, _, db = pool(cx, q, Ef, None, Rb)
            for s in range(SEEDS): rows.append(dict(net=sd, q=tuple(q), dial="TB", t=90, s=s, GN=S2(gn), F=S2(f), D=S2(db[s]), C=np.nan, KL=np.nan))
            for s in range(SEEDS): a, b, c = pool(cx, q, Ef, R(s, 90), [None]); rows.append(dict(net=sd, q=tuple(q), dial="TS", t=90, s=s, GN=S2(a), F=S2(b), D=S2(c[0]), C=np.nan, KL=np.nan))
            for nm, ref in (("FJ", e0), ("FW", None)):
                for s in range(SEEDS):
                    for t in TH + ((180,) if s == 0 else ()):
                        Eg = finite_E(cx, q, R(s, t), ref); C, L = corners(cx, q, Eg); r = dict(net=sd, q=tuple(q), dial=nm, t=t, s=s, C=C, KL=L)
                        if t == 90 or (t == 180 and nm == 'FJ'): a, b, c = pool(cx, q, Eg); r |= dict(GN=S2(a), F=S2(b), D=S2(c[0]))
                        rows.append(r)
            Z = {k: torch.zeros(48, 48) for k in q}; C, L = corners(cx, q, finite_E(cx, q, Z, e0)); rows.append(dict(net=sd, q=tuple(q), dial="off", t=0, s=-1, C=C, KL=L))
        print(kind, "net", sd, round(time.time() - t0), "s", flush=True)
    np.save(f"dose_{kind}.npy", rows, allow_pickle=True)
def check():
    torch.manual_seed(0); g = torch.Generator().manual_seed(1); net = nets(1)[0]; net = (net[0], net[1], net[2], net[3][:4]); cx = Ctx(net, err(net[0], "sign", g)); S = [skew(48, g) for _ in range(8)]; q = [2, 5, 3, 7]; e0 = centre(cx, q)
    s = S[0]; print("skew, square = -I:", float((s + s.T).abs().max()), float((s @ s + torch.eye(48)).abs().max())); e = torch.randn(5, 48, generator=g); print("norm kept", float(((e @ rot(s, 1.).T).norm(dim=-1) / e.norm(dim=-1) - 1).abs().max()), "e . S e", float(((e @ s.T) * e).sum(-1).abs().max()))
    R = lambda t: {k: rot(S[k], math.radians(t)) for k in q}; u, v = NODES[1]
    for nm, Ef in (("real", finite_E(cx, q)), ("FJ 60", finite_E(cx, q, R(60), e0)), ("FW 60", finite_E(cx, q, R(60)))):
        a, b, c, _ = node_exact(cx, q, u, v, Ef); f = lambda t: KL(cx, gates(q, t[0], t[1], cx.N)[0], Ef).mean(); H = torch.autograd.functional.hessian(f, torch.tensor([u, v])); print(nm, "D_uv autodiff - (GN + F + D)", float(H[0, 1] - (a + b + c[0]).mean()), "D", float(c[0].mean()))
    Ef = finite_E(cx, q); a, b, c, _ = node_exact(cx, q, u, v, Ef, None, [None, R(90), R(40)]); t = math.radians(40); print("TJ linearity at 40 deg, largest token gap", float((c[2] - math.cos(t) * c[0] - math.sin(t) * c[1]).abs().max()), "scale", float(c[0].abs().max()))
    F0 = node_exact(cx, q, u, v, Ef, None)[1]; F9 = node_exact(cx, q, u, v, Ef, R(90))[1]; F45 = node_exact(cx, q, u, v, Ef, R(45))[1]; F135 = node_exact(cx, q, u, v, Ef, R(135))[1]; print("TS: F(45) + F(135) = F(0) + F(90) (quadratic form)", float((F45 + F135 - F0 - F9).abs().max()), float(F0.abs().max()))
    d1 = node_exact(cx, q, u, v, Ef, R(90), [R(90)])[2][0]; d2 = node_exact(cx, q, u, v, Ef, R(180), [None])[2][0]; print("TS at 180 = -DIRECT", float((d2 + c[0]).abs().max()))
    for nm, a_ in (("real", (Ef, None, [None, R(90)])), ("TS 90", (Ef, R(90), [None])), ("FJ 60", (finite_E(cx, q, R(60), e0), None, [None])), ("FW 60", (finite_E(cx, q, R(60)), None, [None]))):
        x, y = node_exact(cx, q, u, v, *a_), node(cx, q, u, v, *a_); print(nm, "stencil against exact, relative rms gap: GN %.1e FIXED %.1e DIRECT %s" % (float((x[0] - y[0]).norm() / x[0].norm()), float((x[1] - y[1]).norm() / x[1].norm()), ["%.1e" % float((i - j).norm() / i.norm()) for i, j in zip(x[2], y[2])]))
    print("finite FJ at 0 deg = real", float((node_exact(cx, q, u, v, finite_E(cx, q, R(0), e0))[2][0] - c[0]).abs().max()), "| mutant (rotation forgotten on the response) gap", float((c[1] - c[0]).abs().max()))
if __name__ == "__main__":
    if sys.argv[1] == "check": check()
    else: run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10)
