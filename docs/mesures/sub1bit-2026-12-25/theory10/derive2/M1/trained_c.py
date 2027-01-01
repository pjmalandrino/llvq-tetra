"""TRAINED toy: pre-RMSnorm transformer (4 blocks = 8 groups, attention + SwiGLU, D 48, 16 tokens, V 48), trained on a random sparse second-order chain. Then the same exact split, by nested jvp, errors on the output matrices."""
import sys, math, random, numpy as np, torch, torch.nn.functional as Fn
from torch.func import jvp
torch.set_num_threads(2); torch.set_default_dtype(torch.float64); T, V = 16, 48
nrm = lambda h: h * math.sqrt(h.shape[-1]) / h.norm(dim=-1, keepdim=True)
def data(P, n, g):
    x = torch.randint(0, V, (n, T + 1), generator=g); u = torch.rand(n, T + 1, generator=g)
    for t in range(2, T + 1): c = P[x[:, t - 2] % 8, x[:, t - 1]].cumsum(-1); x[:, t] = (u[:, t, None].to(c) > c).sum(-1).clamp(max=V - 1)
    return x
def grp(p, k, h, O):
    n = nrm(h); q = p[k]
    if k % 2 == 0:
        S, L, D = h.shape; a = lambda M: (n @ M.T).view(S, L, 4, D // 4).transpose(1, 2); m = torch.full((L, L), -math.inf, dtype=h.dtype).triu(1)
        return (((a(q[0]) @ a(q[1]).transpose(-1, -2)) / (D // 4) ** .5 + m).softmax(-1) @ a(q[2])).transpose(1, 2).reshape(S, L, D) @ O.T
    return (Fn.silu(n @ q[0].T) * (n @ q[1].T)) @ O.T
def fwd(p, U, x, W=None, pos=None):
    h = U[x] + pos
    for k in range(len(p)): h = h + grp(p, k, h, p[k][-1] if W is None else W[k])
    return h
def train(seed, D=48, B=4, steps=700):
    g = torch.Generator().manual_seed(seed); P = Fn.softmax(3.0 * torch.randn(8, V, V, generator=g), -1); f = torch.float32
    R = lambda *a, s=1.: (torch.randn(*a, generator=g) * s).to(f).requires_grad_(); M = 2 * D
    p = [[R(D, D, s=D ** -.5) for _ in range(3)] + [R(D, D, s=.3 * D ** -.5)] if k % 2 == 0 else [R(M, D, s=D ** -.5), R(M, D, s=D ** -.5), R(D, M, s=.3 * D ** -.5)] for k in range(2 * B)]
    U, pos = R(V, D, s=.15), R(T, D, s=.1); al = [t for q in p for t in q] + [U, pos]; opt = torch.optim.AdamW(al, lr=3e-3, weight_decay=.01)
    for i in range(steps):
        x = data(P, 96, g); z = nrm(fwd(p, U, x[:, :-1], pos=pos)) @ U.T; L = Fn.cross_entropy(z.reshape(-1, V), x[:, 1:].reshape(-1)); opt.zero_grad(); L.backward()
        for q in opt.param_groups: q["lr"] = 3e-3 * min(1, i / 50) * (1 - i / steps) + 1e-5
        opt.step()
    x = data(P, 96, g)[:, :-1]; return [[t.detach().double() for t in q] for q in p], U.detach().double(), pos.detach().double(), x, float(L.detach())
def err(p, kind, g, r=.363):
    out = []
    for q in p:
        O = q[-1]
        if kind == "noise": B = torch.randn(O.shape, generator=g) * O.pow(2).mean().sqrt() * r ** .5
        elif kind == "sign": s = O.abs().mean(0, keepdim=True); B = O.sign() * s - O
        elif kind == "mask": B = torch.zeros_like(O); c = torch.randperm(O.shape[1], generator=g)[:int(r * O.shape[1])]; B[:, c] = -O[:, c]
        elif kind == "lowrank": u, S, v = torch.linalg.svd(O, full_matrices=False); c = 1 - (S ** 2).cumsum(0) / (S ** 2).sum(); m = int((c > r).sum()) + 1; B = -(u[:, m:] * S[m:]) @ v[m:]
        out.append(B)
    return out
def split(p, U, pos, x, B, g, gu, gv):
    h = U[x] + pos; z = torch.zeros_like(h); xu, xv, yF, yD = z, z, z, z; num = den = 0.; nr = lambda t: t.norm(dim=-1)
    for k in range(len(p)):
        O = p[k][-1] + g[k] * B[k]; G = lambda s: grp(p, k, s, O); E = lambda s: grp(p, k, s, B[k]); J = lambda f, d: jvp(f, (h,), (d,))[1]
        ju, jv = J(G, xu), J(G, xv); H = jvp(lambda s: jvp(G, (s,), (xu,))[1], (h,), (xv,))[1]; gd = gu[k] or gv[k]; dr = J(E, gu[k] * xv + gv[k] * xu) if gd else z
        r = nr(h); num = num + nr(dr) ** 2; den = den + (nr(ju) * nr(xv) / r) ** 2 + (nr(jv) * nr(xu) / r) ** 2
        yF, yD = yF + J(G, yF) + H, yD + J(G, yD) + dr; e = E(h) if gd else z; o = G(h); xu, xv, h = xu + ju + gu[k] * e, xv + jv + gv[k] * e, h + o
    J = lambda d: jvp(nrm, (h,), (d,))[1]; den = den + 2 * (nr(xu) * nr(xv) / nr(h)) ** 2
    q = (nrm(h) @ U.T).softmax(-1); lp = (nrm(fwd(p, U, x, pos=pos)) @ U.T).log_softmax(-1); w = (q - lp.exp()) @ U; zu, zv = J(xu) @ U.T, J(xv) @ U.T
    fF = J(yF) + jvp(lambda s: jvp(nrm, (s,), (xu,))[1], (h,), (xv,))[1]; gn = (q * zu * zv).sum(-1) - (q * zu).sum(-1) * (q * zv).sum(-1)
    return [t[:, 1:].reshape(-1) for t in (gn, (w * fF).sum(-1), (w * J(yD)).sum(-1), (lp.exp() * (lp - q.log())).sum(-1), num, den)]
if __name__ == "__main__":
    r = lambda v: float(np.sqrt(np.mean(np.square(np.asarray(v))))); KS = [("noise", 1.), ("noise", .1), ("sign", 1.), ("sign", .1), ("mask", 1.), ("lowrank", 1.)]; res = {}; ns = int(sys.argv[1])
    for sd in range(ns):
        p, U, pos, x, L = train(sd); N = len(p); h = U[x] + pos; sz = []
        for k in range(N): o = grp(p, k, h, p[k][-1]); sz.append(float((o.norm(dim=-1) / h.norm(dim=-1)).mean())); h = h + o
        print("net", sd, "loss", round(L, 3), "|F_k|/|h_k|", np.round(sz, 2), flush=True)
        for kind, eps in KS:
            g = torch.Generator().manual_seed(100 + sd); B = [eps * b for b in err(p, kind, g)]
            for ctx in (0., 1.):
                rng = random.Random(sd)
                for _ in range(8):
                    a, b, c, d = rng.sample(range(N), 4); G = [ctx] * N; gu, gv = [0.] * N, [0.] * N; G[a] = G[b] = G[c] = G[d] = .5; gu[a], gu[d], gv[b], gv[c] = 1., -1., 1., -1.
                    o = split(p, U, pos, x, B, G, gu, gv); res.setdefault((kind, eps, ctx), []).append([sd, min(a, b, c, d)] + [float(t.mean()) for t in o[:4]] + [r(o[1]), r(o[2]), float(o[4].mean()), float(o[5].mean())])
    print(f"\n{'kind':8}{'eps':>5}{'ctx':>4}{'KL':>9} |{'GN':>9}{'fixed':>9}{'direct':>9}{'R mean':>7} [min, max leaving one net out]{'med net':>8}{'R size':>7}{'cohF':>6}{'cohD':>6}{'X':>6}{'D>F':>5} | earliest = 0: fixed direct R; earliest > 0: R")
    for (kd, e, c), v in res.items():
        v = np.array(v); f = lambda m: r(v[m, 4]) / r(v[m, 3]); al = np.ones(len(v), bool); lo = [f(v[:, 0] != s) for s in range(ns)]; pn = [f(v[:, 0] == s) for s in range(ns)]; z = v[:, 1] == 0
        print(f"{kd:8}{e:5}{int(c):4}{v[:, 5].mean():9.4f} |{r(v[:, 2]):9.1e}{r(v[:, 3]):9.1e}{r(v[:, 4]):9.1e}{f(al):7.2f} [{min(lo):.2f}, {max(lo):.2f}]{np.median(pn):8.2f}{r(v[:, 7]) / r(v[:, 6]):7.2f}{r(v[:, 3]) / r(v[:, 6]):6.2f}{r(v[:, 4]) / r(v[:, 7]):6.2f}{math.sqrt(v[:, 8].mean() / v[:, 9].mean()):6.2f}{(abs(v[:, 4]) > abs(v[:, 3])).mean():5.2f} | {r(v[z, 3]):.1e} {r(v[z, 4]):.1e} {f(z):.2f}; {f(~z):.2f}")
    np.save("trained.npy", {str(k): v for k, v in res.items()}, allow_pickle=True)
