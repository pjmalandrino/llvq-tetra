"""Agent A toy. CPU, float64, exact derivatives (torch.func.jvp). No model, no window, no stored array.
Setting copied from frozen.py: h_{k+1} = P0[h + F_k(h) + P_k(h, g_k)], F_k a pre-normed causal attention (k even) or a gated MLP (k odd),
final RMS norm, linear readout, softmax, KL(p || q) averaged over positions 1..L-1, p = the intact net.
Path 'o': P = g E(h), E = coded - orig. Path 'w': P = F[W + g dW](h) - F[W](h), every matrix of the group coded.  Kind 'map': E = e + [F(h) - F(H)] A."""
import math, torch
from torch.func import jvp, vmap
torch.set_default_dtype(torch.float64); torch.set_num_threads(2)
D, L, N, V, HD = 8, 5, 9, 24, 2
MASK = torch.full((L, L), -math.inf).triu(1)
rms = lambda h: h / (h.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
ONE = torch.tensor(1.)
def func(k, W, h):
    n = rms(h)
    if k % 2: return (torch.nn.functional.silu(n @ W[0].T) * (n @ W[1].T)) @ W[2].T
    q, ke, v = ((n @ W[i].T).view(L, HD, D // HD).transpose(0, 1) for i in range(3))
    return (torch.softmax(q @ ke.transpose(1, 2) / (D // HD) ** .5 + MASK, -1) @ v).transpose(0, 1).reshape(L, D) @ W[3].T
def P0(x): return torch.cat([torch.zeros_like(x[:1]), x[1:]], 0)              # linear part of fix0
class Net:
    """order: which gate letter sits at which depth, shallow to deep. ctx: other groups, 1 coded, 0 restored."""
    def __init__(s, seed, eps=.5, order=None, path="o", kind="real", ctx_eps=None, gauge=1., amap=1.):
        r = torch.Generator().manual_seed(seed); w = lambda sc: sc * torch.randn(D, D, generator=r) / D ** .5; nm = lambda k: 3 if k % 2 else 4
        s.W = [[w(.9) for _ in range(nm(k))] for k in range(N)]; dW = [[w(.9) for _ in range(nm(k))] for k in range(N)]
        s.U = torch.randn(V, D, generator=r); s.h0 = 1.5 * torch.randn(L, D, generator=r); s.path, s.kind = path, kind
        dep = torch.randperm(N, generator=r)[:4].sort().values.tolist(); perm = torch.randperm(4, generator=r).tolist(); s.order = order or "".join("abcd"[i] for i in perm)
        s.G = dict(zip(s.order, dep)); c = (torch.rand(N, generator=r) < .5).tolist(); s.ctx = {k: float(c[k]) for k in range(N) if k not in dep}
        s.C = [[a + (eps if ctx_eps is None or k in dep else ctx_eps) * b for a, b in zip(s.W[k], dW[k])] for k in range(N)]
        if gauge != 1.:                                                      # same function of the coded group, other weights: output factor / c, inner linear factor * c
            for k in range(N): i, j = ((1, 2) if k % 2 else (2, 3)); s.C[k][i] = s.C[k][i] * gauge; s.C[k][j] = s.C[k][j] / gauge
        s.gu = {s.G["a"]: 1., s.G["d"]: -1.}; s.gv = {s.G["b"]: 1., s.G["c"]: -1.}; s.extra = {}
        h = s.h0; s.H = []; s.c0 = []                                        # intact pass; c0 = its position-0 states
        for k in range(N): s.H.append(h); h = h + func(k, s.W[k], h); s.c0.append(h[:1])
        s.lp = torch.log_softmax(rms(h) @ s.U.T, -1); s.A = [amap * w(.5) for _ in range(N)]
    def F(s, k, h): return func(k, s.W[k], h)
    def E(s, k, h):
        if s.kind == "map": return func(k, s.C[k], s.H[k]) - s.F(k, s.H[k]) + (s.F(k, h) - s.F(k, s.H[k])) @ s.A[k]
        x = func(k, s.C[k], h) - s.F(k, h)
        if k in s.extra: K, hs = s.extra[k]; x = x + (h - hs) @ K            # changes J_E at the node, not E
        return x
    def P(s, k, h, g):
        if s.path == "o": return g * s.E(k, h)
        return func(k, [a + g * (b - a) for a, b in zip(s.W[k], s.C[k])], h) - s.F(k, h)
    def gates(s, u, v): return {s.G["a"]: u, s.G["d"]: 1 - u, s.G["b"]: v, s.G["c"]: 1 - v}
    def fix0(s, k, h): return torch.cat([s.c0[k], h[1:]], 0)
    def fwd(s, u, v, mode="full", node=None, keep=None):
        """mode T, any path: P(h, g*) + P(h*, g) - P(h*, g*); on path 'o' this is g* E(h) + (g - g*) e, frozen.py's T"""
        h, g = s.h0, s.gates(u, v)
        for k in range(N):
            if keep is not None: keep.append(h)
            if k in s.ctx: j = s.E(k, h) if s.ctx[k] else 0.
            elif mode == "full": j = s.P(k, h, g[k])
            else: gs, hs = node[0][k], node[1][k]; j = s.P(k, h, gs) + s.P(k, hs, g[k]) - s.P(k, hs, gs)
            h = s.fix0(k, h + s.F(k, h) + j)
        return rms(h)
    def node(s, u, v): H = []; f = s.fwd(u, v, keep=H); return (s.gates(u, v), H), f
    def mixed(s, u, v, mode="full"):
        nd = s.node(u, v)[0]; return jvp(lambda b: jvp(lambda a: s.fwd(a, b, mode, nd), (u,), (ONE,))[1], (v,), (ONE,))[1]
    def first(s, u, v, mode="full"):
        nd = s.node(u, v)[0]; return jvp(lambda a: s.fwd(a, v, mode, nd), (u,), (ONE,))[1], jvp(lambda b: s.fwd(u, b, mode, nd), (v,), (ONE,))[1]
    # ---- closed formulas of Steps 1 to 3 and 5, by recursion
    def parts(s, k, g):
        """functions of h at frozen gate: whole group, the jump velocity dP/dg, and the part of the jump that is not F"""
        if k in s.ctx: e = s.E if s.ctx[k] else (lambda k, h: torch.zeros_like(h)); return (lambda h: h + s.F(k, h) + e(k, h)), None, (lambda h: e(k, h))
        vel = (lambda h: s.E(k, h)) if s.path == "o" else (lambda h: jvp(lambda t: s.P(k, h, t), (g[k],), (ONE,))[1])
        return (lambda h: h + s.F(k, h) + s.P(k, h, g[k])), vel, (lambda h: s.P(k, h, g[k]))
    def closed(s, u, v):
        """f, f_u, f_v, FIXED, DIRECT, and FIXED's D2E share, from the recursion only"""
        (g, H), f = s.node(u, v); z = torch.zeros(L, D); xu, xv, yf, yd, ye = z, z, z, z, z
        for k in range(N):
            Gk, vel, jmp = s.parts(k, g); M = lambda x: P0(jvp(Gk, (H[k],), (x,))[1]); D2 = lambda fn: P0(jvp(lambda h: jvp(fn, (h,), (xu,))[1], (H[k],), (xv,))[1])
            su = s.gu.get(k, 0.); sv = s.gv.get(k, 0.); yf, ye = M(yf) + D2(Gk), M(ye) + D2(jmp); yd = M(yd)
            if vel: yd = yd + P0(jvp(vel, (H[k],), (su * xv + sv * xu,))[1])
            xu, xv = M(xu), M(xv)
            if vel: e = P0(vel(H[k])); xu, xv = xu + su * e, xv + sv * e
        hN = s.last(g, H); Jn = lambda x: jvp(rms, (hN,), (x,))[1]
        return f, Jn(xu), Jn(xv), Jn(yf) + jvp(lambda h: jvp(rms, (h,), (xu,))[1], (hN,), (xv,))[1], Jn(yd), Jn(ye)
    def last(s, g, H): k = N - 1; return s.fix0(k, s.parts(k, g)[0](H[k]))
    def pairs(s, u, v, p0src=True, readp0=True):
        """the four ordered cross-axis pairs, each from a single source; p0src=False follows DERIVATION.md to the letter (no P0 on E_j)"""
        g, H = s.node(u, v)[0]; hN = s.last(g, H); out = {}
        for x in "ad":
            for y in "bc":
                j, k = sorted((s.G[x], s.G[y])); sign = s.gu[s.G[x]] * s.gv[s.G[y]]; t = s.parts(j, g)[1](H[j]); t = P0(t) if p0src else t
                for i in range(j + 1, k): t = P0(jvp(s.parts(i, g)[0], (H[i],), (t,))[1])
                t = jvp(s.parts(k, g)[1], (H[k],), (t,))[1]; t = P0(t) if readp0 else t
                for i in range(k + 1, N): t = P0(jvp(s.parts(i, g)[0], (H[i],), (t,))[1])
                out[x + y] = sign * jvp(rms, (hN,), (t,))[1]
        return out
    # ---- scalars
    def kl(s, u, v): return (s.lp.exp() * (s.lp - torch.log_softmax(s.fwd(u, v) @ s.U.T, -1))).sum(-1)[1:].mean()
    def C4(s): o, i = torch.tensor(0.), torch.tensor(1.); return s.kl(i, i) - s.kl(i, o) - s.kl(o, i) + s.kl(o, o)
    def gnnl(s, f, fu, fv, *Z):
        q = torch.softmax(f @ s.U.T, -1); a, b = fu @ s.U.T, fv @ s.U.T; d = (q - s.lp.exp()) @ s.U
        return torch.stack([((q * a * b).sum(-1) - (q * a).sum(-1) * (q * b).sum(-1))[1:].mean()] + [(d * z).sum(-1)[1:].mean() for z in Z])
def gl(n):
    """Gauss-Legendre on [0,1]^2, Golub-Welsch"""
    i = torch.arange(1., n); b = i / (4 * i * i - 1).sqrt(); x, Q = torch.linalg.eigh(torch.diag(b, 1) + torch.diag(b, -1)); x, w = (x + 1) / 2, Q[0] ** 2
    return x.repeat_interleave(n), x.repeat(n), (w[:, None] * w).flatten()
def integral(net, n):
    """GN, NL_fixed, NL_direct integrated over the square"""
    U, V_, w = gl(n); r = vmap(lambda u, v: (lambda c: net.gnnl(c[0], c[1], c[2], c[3], c[4]))(net.closed(u, v)))(U, V_); return (w[:, None] * r).sum(0)
