"""Exact second-order pass along a gated residual path. No model is loaded here, no stencil in the pass: every derivative is analytic.
Stream: h_{k+1} = P0[ h_k + F_k(h_k) + g_k E_k(h_k) ], E_k = coded_k - orig_k, g = t a. x = dh/dt.
A Jet carries (value v, first derivative d, dict s: type -> second-derivative SOURCE born inside the group and carried to the group's output). The stream's own second derivative is not in s: it goes through the transport.
Types: norm (RMSNorm by which a block reads the stream), qk (q_norm, k_norm inside attention), att (scores, softmax, A v), act (SiLU and the product with the up branch).
L''(t) = G + D + sum of K types + K_head. Each site's share of D and of every K type = <adjoint of (q - p)'z at the group's output, its source>: nothing is obtained by subtraction."""
import torch
TYPES = ("norm", "qk", "att", "act"); COLS = ("G", "D", "K_head") + tuple("K_" + t for t in TYPES) + ("KL",); SITE = ("D",) + TYPES

class Jet:
    __slots__ = ("v", "d", "s")
    def __init__(j, v, d=None, s=None): j.v, j.d, j.s = v, d, s or {}
    def lin(j, f): return Jet(f(j.v), None if j.d is None else f(j.d), {k: f(x) for k, x in j.s.items()})
def _add(s, k, x): s[k] = s[k] + x if k in s else x
def bil(a, b, f, typ, second):
    """f bilinear"""
    v = f(a.v, b.v)
    if a.d is None: return Jet(v)
    d = f(a.d, b.v) + f(a.v, b.d); s = {}
    if second:
        for k, x in a.s.items(): _add(s, k, f(x, b.v))
        for k, x in b.s.items(): _add(s, k, f(a.v, x))
        _add(s, typ, 2 * f(a.d, b.d))
    return Jet(v, d, s)
def mean_(x): return x.mean(-1, keepdim=True)
def rms_parts(v, eps):
    r = (mean_(v * v) + eps).rsqrt(); n = v * r; return r, n
def rms_j(r, n, x): return r * (x - n * mean_(n * x))
def rms_h(r, n, x):
    """second derivative of v / rms(v) along x, twice"""
    a = mean_(n * x); return r * r * (n * (3 * a * a - mean_(x * x)) - 2 * a * x)
def rms(j, w, eps, typ, second, at=None):
    """at: linearise the norm at this input (value only, for the finite-difference check of K_norm)"""
    if at is not None: r, n = rms_parts(at, eps); return Jet(w * (n + rms_j(r, n, j.v - at)))
    r, n = rms_parts(j.v, eps)
    if j.d is None: return Jet(w * n)
    s = {k: w * rms_j(r, n, x) for k, x in j.s.items()}
    if second: _add(s, typ, w * rms_h(r, n, j.d))
    return Jet(w * n, w * rms_j(r, n, j.d), s)
def silu(j, typ, second):
    s0 = torch.sigmoid(j.v); v = j.v * s0
    if j.d is None: return Jet(v)
    p = s0 * (1 - s0); d1 = s0 + j.v * p; s = {k: d1 * x for k, x in j.s.items()}
    if second: _add(s, typ, p * (2 + j.v * (1 - 2 * s0)) * j.d * j.d)
    return Jet(v, d1 * j.d, s)
def softmax(j, typ, second):
    A = j.v.softmax(-1)
    if j.d is None: return Jet(A)
    c = lambda x: x - (A * x).sum(-1, keepdim=True); y = c(j.d); s = {k: A * c(x) for k, x in j.s.items()}
    if second: y2 = y * y; _add(s, typ, A * (y2 - (A * y2).sum(-1, keepdim=True)))
    return Jet(A, A * y, s)

def rope(x, cos, sin): h = x.shape[-1] // 2; return x * cos + torch.cat((-x[..., h:], x[..., :h]), -1) * sin
def qwen_group(layer, kind, j, pe, second, at=None):
    """one Qwen3 residual branch. kind 0 = attention, 1 = MLP. at: linearise the stream norm at this input"""
    L = lambda m: (lambda x: x @ m.weight.T)
    if kind:
        m = layer.mlp; ln = layer.post_attention_layernorm; n = rms(j, ln.weight, ln.variance_epsilon, "norm", second, at)
        g = silu(n.lin(L(m.gate_proj)), "act", second); return bil(g, n.lin(L(m.up_proj)), torch.mul, "act", second).lin(L(m.down_proj))
    a = layer.self_attn; ln = layer.input_layernorm; n = rms(j, ln.weight, ln.variance_epsilon, "norm", second, at); B, T_, _ = j.v.shape; hd = a.head_dim; cos, sin = pe
    r = a.num_key_value_groups; sp = lambda x: x.view(B, T_, -1, hd); tr = lambda x: x.transpose(1, 2)
    q = rms(n.lin(L(a.q_proj)).lin(sp), a.q_norm.weight, a.q_norm.variance_epsilon, "qk", second).lin(tr).lin(lambda x: rope(x, cos[:, None], sin[:, None]).view(B, -1, r, T_, hd))
    k = rms(n.lin(L(a.k_proj)).lin(sp), a.k_norm.weight, a.k_norm.variance_epsilon, "qk", second).lin(tr).lin(lambda x: rope(x, cos[:, None], sin[:, None]).unsqueeze(2))
    v = n.lin(L(a.v_proj)).lin(sp).lin(tr).lin(lambda x: x.unsqueeze(2))
    S = bil(q, k, lambda x, y: (x @ y.transpose(-1, -2)) * a.scaling, "att", second); up = torch.ones(T_, T_, dtype=torch.bool, device=j.v.device).triu(1); S.v = S.v.masked_fill(up, float("-inf"))
    A = softmax(S, "att", second); del S
    return bil(A, v, torch.matmul, "att", second).lin(lambda x: x.reshape(B, -1, T_, hd).transpose(1, 2).reshape(B, T_, -1)).lin(L(a.o_proj))

class Net:
    """what the pass needs. N sites 0..N-1. Loss = mean over the scored tokens of KL(p || softmax(f E' + bias))"""
    E = None; bias = 0.; lp = None; NP = 1
    def branch(s, which, k, j, second, at=None): raise NotImplementedError      # which 0 = original, 1 = coded -> Jet
    def raw(s, which, k, h): return s.branch(which, k, Jet(h), False).v          # the plain forward used by the adjoint and the losses
    def fix(s, h, k): return h                                                    # value reset of position 0 at the output of site k
    def zero(s, x): return x                                                      # its linear part, equal to its transpose
    def pick(s, h): return h                                                      # scored positions
    def unpick(s, g, like): return g
    def head(s, h): return h                                                      # final normed state
    def head_j(s, h, x): return x
    def head_h(s, h, x): return torch.zeros_like(x)
    def head_t(s, h, g): return g
def logits(net, f): return f @ net.E.T + net.bias
def loss(net, h):
    """per window"""
    f = net.pick(net.head(h)); out = []
    for w in range(len(f)): lq = logits(net, f[w]).log_softmax(-1); lp = net.lp[w]; out.append((lp.exp() * (lp - lq)).sum(-1).mean())
    return torch.stack(out)
def advance(net, k, h, g, raw=None):
    raw = raw or net.raw; o = raw(0, k, h); return net.fix(h + (o if g == 0 else o + g * (raw(1, k, h) - o)), k)
def path_loss(net, h, g, k0=0):
    for k in range(k0, net.N): h = advance(net, k, h, g[k])
    return loss(net, h)
def step(net, k, h, x, g, a, second):
    """-> h', x', sources {D, types} at the output of site k, before P0 (D carries the factor 2)"""
    j = Jet(h, x); o = net.branch(0, k, j, second)
    if g == 0 and a == 0: return net.fix(h + o.v, k), net.zero(x + o.d), o.s
    c = net.branch(1, k, j, second); ev, ed = c.v - o.v, c.d - o.d
    s = {t: (o.s[t] if t in o.s else 0) + g * (c.s.get(t, 0) - o.s.get(t, 0)) for t in set(o.s) | set(c.s)}
    if second and a != 0: s["D"] = 2 * a * ed
    return net.fix(h + (o.v + g * ev), k), net.zero(x + o.d + g * ed + a * ev), s
def cov2(q, x): m = (q * x).sum(-1, keepdim=True); return (q * (x - m) * x).sum(-1)
def node(net, h, g, a, k0=0, x=None, second=True, forward=False):
    """one node of the path g(t), dg/dt = a, from site k0 with stream h and velocity x. -> tot: B x len(COLS), site: B x N x len(SITE), dict of extras
    forward: also carries D and every K type to the end by the tangent recursion (a second route to the same numbers)"""
    B = len(h); x = torch.zeros_like(h) if x is None else x; H = {}; S = {}; Y = {}
    for k in range(k0, net.N):
        H[k] = h; h1, x1, s = step(net, k, h, x, g[k], a[k], second)
        if second: S[k] = {t: net.zero(v) for t, v in s.items()}
        if forward:
            for t in SITE:
                y = Y.get(t); y = None if y is None else step(net, k, h, y, g[k], 0., False)[1]
                if t in S[k]: y = S[k][t] if y is None else y + S[k][t]
                if y is not None: Y[t] = y
        h, x = h1, x1
    f, fd = net.pick(net.head(h)), net.pick(net.head_j(h, x)); hh = net.pick(net.head_h(h, x)); tot = torch.zeros(B, len(COLS), dtype=torch.float64); G = []; ex = dict(h=h, x=x, hs=H)
    for w in range(B):
        lq = logits(net, f[w]).log_softmax(-1); q = lq.exp(); lp = net.lp[w]; p = lp.exp(); r = (q - p) @ net.E; G.append(r / net.NP)
        tot[w, 0] = float(cov2(q, fd[w] @ net.E.T).mean()); tot[w, 2] = float((r * hh[w]).sum(-1).mean()); tot[w, -1] = float((p * (lp - lq)).sum(-1).mean())
    G = torch.stack(G)
    if forward: ex["fwd"] = {t: (net.pick(net.head_j(h, y)) * G).flatten(1).sum(1).cpu().double() for t, y in Y.items()}
    site = torch.zeros(B, net.N, len(SITE), dtype=torch.float64)
    if second:
        lam = net.head_t(h, net.unpick(G, h))
        for k in range(net.N - 1, k0 - 1, -1):
            lam = net.zero(lam)
            for t, v in S.pop(k).items(): site[:, k, SITE.index(t)] = (lam * v).flatten(1).sum(1).cpu().double()
            if k == k0: break
            y = H[k].detach().clone().requires_grad_(True)
            with torch.enable_grad(): o = advance(net, k, y, g[k])
            lam = torch.autograd.grad(o, y, lam)[0]
        tot[:, 1] = site[..., 0].sum(1); tot[:, 3:7] = site[..., 1:].sum(1)
    return tot, site, ex

class QwenNet(Net):
    """org, cod: two Qwen3 models with the same norms. Group k: attention of block k/2 (even) or MLP of block (k-1)/2 (odd). c0[k+1]: clean first position at the output of group k"""
    def __init__(s, org, cod, pe, E, lp, c0, ix, raw=None, N=None):
        s.M = (org, cod); s.pe, s.E, s.lp, s.c0, s.ix = pe, E, lp, c0, ix; s.NP = len(ix); s.N = N or 2 * len(org.layers); s.w, s.eps = org.norm.weight, org.norm.variance_epsilon
        if raw: s.raw = lambda which, k, h: raw(s.M[which], k, h)
    def branch(s, which, k, j, second, at=None): return qwen_group(s.M[which].layers[k // 2], k % 2, j, s.pe, second, at)
    def fix(s, h, k): c = s.c0[k + 1]; return torch.cat([c.repeat(len(h) // len(c), 1)[:, None], h[:, 1:]], 1)
    def zero(s, x): return torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:]], 1)
    def pick(s, h): return h[:, s.ix]
    def unpick(s, g, like): o = torch.zeros_like(like); o[:, s.ix] = g; return o
    def head(s, h): return s.w * rms_parts(h, s.eps)[1]
    def head_j(s, h, x): r, n = rms_parts(h, s.eps); return s.w * rms_j(r, n, x)
    def head_t(s, h, g): r, n = rms_parts(h, s.eps); return rms_j(r, n, s.w * g)
    def head_h(s, h, x):
        """agent 2's formula: (beta^2 - m) f - 2 beta f', beta = h'u / s^2, m = |u|^2 / s^2, s^2 = |h|^2 + d eps. The learned weight and E are linear after it"""
        s2 = (h * h).sum(-1, keepdim=True) + h.shape[-1] * s.eps; b = (h * x).sum(-1, keepdim=True) / s2; m = (x * x).sum(-1, keepdim=True) / s2; return (b * b - m) * s.head(h) - 2 * b * s.head_j(h, x)

# ---- the fast pass: the same numbers as node(), by the adjoint inside each group. No second-order channel is carried: a type's amount is <cotangent at the operation's output, its local second derivative>. Checked against node() in toy.py
def _ps(a, b): return (a * b).flatten(1).sum(1)
def qwen_fwd(layer, kind, h, x, pe):
    """value, derivative along x, cache"""
    ln = layer.post_attention_layernorm if kind else layer.input_layernorm; r, n = rms_parts(h, ln.variance_epsilon); n_, dn = ln.weight * n, ln.weight * rms_j(r, n, x); C = dict(r=r, n=n, x=x)
    if kind:
        m = layer.mlp; a, da = n_ @ m.gate_proj.weight.T, dn @ m.gate_proj.weight.T; s = torch.sigmoid(a); p = s * (1 - s); g, s1 = a * s, s + a * p; dg = s1 * da; u, du = n_ @ m.up_proj.weight.T, dn @ m.up_proj.weight.T
        C |= dict(g=g, dg=dg, s1=s1, c2=p * (2 + a * (1 - 2 * s)) * da * da, u=u, du=du); W = m.down_proj.weight.T; return (g * u) @ W, (dg * u + g * du) @ W, C
    a = layer.self_attn; B, T_, _ = h.shape; hd = a.head_dim; rp = a.num_key_value_groups; cos, sin = pe[0][:, None], pe[1][:, None]
    def side(proj, nm, rep):
        q0, dq0 = ((t @ proj.weight.T).view(B, T_, -1, hd) for t in (n_, dn)); rq, nq = rms_parts(q0, nm.variance_epsilon); f = lambda t: rope((nm.weight * t).transpose(1, 2), cos, sin).view(B, -1, rep, T_, hd); return f(nq), f(rms_j(rq, nq, dq0)), (rq, nq, dq0)
    q, dq, C["q"] = side(a.q_proj, a.q_norm, rp); k, dk, C["k"] = side(a.k_proj, a.k_norm, 1); v, dv = ((t @ a.v_proj.weight.T).view(B, T_, -1, hd).transpose(1, 2).unsqueeze(2) for t in (n_, dn)); up = torch.ones(T_, T_, dtype=torch.bool, device=h.device).triu(1)
    A = ((q @ k.transpose(-1, -2)) * a.scaling).masked_fill(up, float("-inf")).softmax(-1); y = (dq @ k.transpose(-1, -2) + q @ dk.transpose(-1, -2)) * a.scaling; y = y - (A * y).sum(-1, keepdim=True); dAv = lambda t: (A * y) @ t; back = lambda t: t.reshape(B, -1, T_, hd).transpose(1, 2).reshape(B, T_, -1) @ a.o_proj.weight.T
    C |= dict(Q=q, dQ=dq, K=k, dK=dk, V=v, dV=dv, A=A, y=y); return back(A @ v), back(dAv(v) + A @ dv), C
def qwen_bwd(layer, kind, C, lam, pe):
    """cotangent at the group's input, type -> amount a window"""
    ln = layer.post_attention_layernorm if kind else layer.input_layernorm; s = {}
    if kind:
        m = layer.mlp; cm = lam @ m.down_proj.weight; cg = cm * C["u"]; s["act"] = _ps(cg, C["c2"]) + 2 * _ps(cm, C["dg"] * C["du"]); cn = (cg * C["s1"]) @ m.gate_proj.weight + (cm * C["g"]) @ m.up_proj.weight
    else:
        a = layer.self_attn; A, y = C["A"], C["y"]; B, T_, _ = lam.shape; hd = a.head_dim; cos, sin = pe[0][:, None], pe[1][:, None]; cy = (lam @ a.o_proj.weight).view(B, T_, -1, hd).transpose(1, 2).reshape(C["Q"].shape)
        att = 2 * _ps(cy, (A * y) @ C["dV"]); cA = cy @ C["V"].transpose(-1, -2); cS = A * (cA - (A * cA).sum(-1, keepdim=True)); del cA
        s["att"] = att + _ps(cS, y * y) + 2 * a.scaling * _ps(cS @ C["dK"], C["dQ"]); cv = (A.transpose(-1, -2) @ cy).sum(2).transpose(1, 2).reshape(B, T_, -1); s["qk"] = 0.; cn = cv @ a.v_proj.weight
        for c, key, nm, proj in ((cS @ C["K"], "q", a.q_norm, a.q_proj), ((cS.transpose(-1, -2) @ C["Q"]).sum(2, keepdim=True), "k", a.k_norm, a.k_proj)):
            r, n, d = C[key]; c = nm.weight * rope(c.reshape(B, -1, T_, hd) * a.scaling, cos, -sin).transpose(1, 2); s["qk"] = s["qk"] + _ps(c, rms_h(r, n, d)); cn = cn + rms_j(r, n, c).reshape(B, T_, -1) @ proj.weight
    cn = ln.weight * cn; s["norm"] = _ps(cn, rms_h(C["r"], C["n"], C["x"])); return rms_j(C["r"], C["n"], cn), s
def node_fast(net, h, g, a, k0=0, x=None, second=True):
    """same outputs as node(..., forward=False)"""
    B = len(h); x = torch.zeros_like(h) if x is None else x; T_ = []; site = torch.zeros(B, net.N, len(SITE), dtype=torch.float64); keep = second
    for k in range(k0, net.N):
        gc, ac = g[k], a[k]; two = not (gc == 0 and ac == 0); L_ = [m.layers[k // 2] for m in net.M]; o, do, Co = qwen_fwd(L_[0], k % 2, h, x, net.pe); rec = [k, gc, ac, x, Co, None]
        if two: c, dc, Cc = qwen_fwd(L_[1], k % 2, h, x, net.pe); rec[5] = Cc; h, x = net.fix(h + (o + gc * (c - o)), k), net.zero(x + do + gc * (dc - do) + ac * (c - o))
        else: h, x = net.fix(h + o, k), net.zero(x + do)
        if keep: T_.append(rec)
    f, fd, hh = net.pick(net.head(h)), net.pick(net.head_j(h, x)), net.pick(net.head_h(h, x)); tot = torch.zeros(B, len(COLS), dtype=torch.float64); G = []
    for w in range(B):
        lq = logits(net, f[w]).log_softmax(-1); q = lq.exp(); lp = net.lp[w]; p = lp.exp(); r = (q - p) @ net.E; G.append(r / net.NP); tot[w, 0] = float(cov2(q, fd[w] @ net.E.T).mean()); tot[w, 2] = float((r * hh[w]).sum(-1).mean()); tot[w, -1] = float((p * (lp - lq)).sum(-1).mean())
    if keep:
        lam = net.head_t(h, net.unpick(torch.stack(G), h))
        while T_:
            k, gc, ac, xk, Co, Cc = T_.pop(); lam = net.zero(lam); L_ = [m.layers[k // 2] for m in net.M]; co, so = qwen_bwd(L_[0], k % 2, Co, lam, net.pe); m = {t: (1 - gc) * v for t, v in so.items()}; new = lam + (1 - gc) * co
            if Cc is not None:
                cc, sc = qwen_bwd(L_[1], k % 2, Cc, lam, net.pe); new = new + gc * cc; m = {t: m[t] + gc * sc[t] for t in m}; m["D"] = 2 * ac * (_ps(cc, xk) - _ps(co, xk))                    # <lam, J_E x> = <J_E' lam, x>
            for t, v in m.items(): site[:, k, SITE.index(t)] = v.cpu().double()
            lam = new
        tot[:, 1] = site[..., 0].sum(1); tot[:, 3:7] = site[..., 1:].sum(1)
    return tot, site, dict(h=h, x=x)
