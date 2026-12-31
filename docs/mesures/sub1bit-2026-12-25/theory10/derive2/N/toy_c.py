"""Toy residual net with exact first and mixed derivatives (float64). h_{k+1}=h_k+F_k(h_k)+g_k E_k(h_k), F_k=sig*W2 act(G n(h), W n(h)), n = RMS norm, act = silu(a)*b.
Error on W2 only: E_k(h) = s * dW2_k act(...). Logits z = tau * U n(h_N). FIXED / DIRECT exactly as in DERIVATION.md, step 2."""
import math, torch
torch.set_num_threads(2); torch.set_default_dtype(torch.float64)
def nrm(h): return h * math.sqrt(h.shape[-1]) / h.norm(dim=-1, keepdim=True)
def nJ(h, x):
    r = h.norm(dim=-1, keepdim=True); u = h / r; c = math.sqrt(h.shape[-1]) / r; return c * (x - u * (u * x).sum(-1, keepdim=True))
def nH(h, x, y):
    r = h.norm(dim=-1, keepdim=True); u = h / r; c = math.sqrt(h.shape[-1]) / r ** 2; a = (u * x).sum(-1, keepdim=True); b = (u * y).sum(-1, keepdim=True)
    return -c * (a * y + b * x + ((x * y).sum(-1, keepdim=True) - 3 * a * b) * u)
def silu(a):
    s = torch.sigmoid(a); d = s * (1 - s); return a * s, s + a * d, 2 * d + a * d * (1 - 2 * s)
class Net:
    def __init__(s, D, N, seed, sig=1., tau=2., V=256, h0=1., m=2, S=64):
        g = torch.Generator().manual_seed(seed); R = lambda *a: torch.randn(*a, generator=g); s.D, s.N, s.g, M = D, N, g, m * D
        s.G = [R(M, D) / D ** .5 for _ in range(N)]; s.W = [R(M, D) / D ** .5 for _ in range(N)]; s.O = [R(D, M) * sig / (.6 * M ** .5) for _ in range(N)]
        s.U = tau * R(V, D) / D ** .5; s.h0 = h0 * R(S, D); s.B = [None] * N
    def errors(s, kind, eps=1., p=.363):
        """dW2 with relative Frobenius size sqrt(p) for every kind, then times eps"""
        for k, O in enumerate(s.O):
            D, M = O.shape; R = lambda *a: torch.randn(*a, generator=s.g)
            if kind == "noise": B = R(D, M) * O.std() * p ** .5
            elif kind == "mask": B = O.clone(); keep = torch.randperm(M, generator=s.g)[int(round(p * M)):]; B[:, keep] = 0; B = -B
            elif kind == "sign": B = O.sign() * O.abs().mean() - O
            elif kind == "lowrank":
                U, S, Vh = torch.linalg.svd(O, full_matrices=False); c = 1 - (S ** 2).cumsum(0) / (S ** 2).sum(); r = int((c > p).sum()) + 1; B = -(U[:, r:] * S[r:]) @ Vh[r:]
            elif kind == "shrink": B = -p ** .5 * O                       # pure lost response, no noise
            s.B[k] = eps * B
    def pre(s, k, h):
        n = nrm(h); a, b = n @ s.G[k].T, n @ s.W[k].T; f, f1, f2 = silu(a); return a, b, f, f1, f2
    def J(s, k, c, h, x):
        a, b, f, f1, f2 = c; d = nJ(h, x); da, db = d @ s.G[k].T, d @ s.W[k].T; return f1 * da * b + f * db, da, db
    def H(s, k, c, h, x, y, X, Y):
        a, b, f, f1, f2 = c; d2 = nH(h, x, y); return f2 * X[1] * Y[1] * b + f1 * (X[1] * Y[2] + Y[1] * X[2]) + f1 * b * (d2 @ s.G[k].T) + f * (d2 @ s.W[k].T)
    def logits(s, g):
        h = s.h0
        for k in range(s.N):
            a, b, f, *_ = s.pre(k, h); h = h + (f * b) @ (s.O[k] + g[k] * s.B[k]).T if s.B[k] is not None else h + (f * b) @ s.O[k].T
        return nrm(h) @ s.U.T
def split(net, g, gu, gv):
    """g, gu, gv: lists over groups. Returns dict of per-sample GN, NL_fixed, NL_direct and first-order diagnostics"""
    h = net.h0; z = torch.zeros_like(h); xu, xv, yF, yD = z, z, z, z; num = 0.; den = 0.; per = []
    for k in range(net.N):
        c = net.pre(k, h); act = c[2] * c[1]; Og = net.O[k] + g[k] * net.B[k]; B = net.B[k]
        X, Y, PF, PD = (net.J(k, c, h, q) for q in (xu, xv, yF, yD)); r = h.norm(dim=-1)
        H2 = net.H(k, c, h, xu, xv, X, Y) @ Og.T; dr = (gu[k] * Y[0] + gv[k] * X[0]) @ B.T
        jx, jy = X[0] @ Og.T, Y[0] @ Og.T
        num = num + (dr.norm(dim=-1)) ** 2; den = den + (jx.norm(dim=-1) * xv.norm(dim=-1) / r) ** 2 + (jy.norm(dim=-1) * xu.norm(dim=-1) / r) ** 2
        yF = yF + PF[0] @ Og.T + H2; yD = yD + PD[0] @ Og.T + dr
        e = act @ B.T; xu, xv, h = xu + jx + gu[k] * e, xv + jy + gv[k] * e, h + act @ Og.T
    r = h.norm(dim=-1); den = den + 2 * (xu.norm(dim=-1) * xv.norm(dim=-1) / r) ** 2
    q = (nrm(h) @ net.U.T).softmax(-1); lp = net.logits([0.] * net.N).log_softmax(-1); w = (q - lp.exp()) @ net.U
    zu, zv = nJ(h, xu) @ net.U.T, nJ(h, xv) @ net.U.T; fF = nJ(h, yF) + nH(h, xu, xv); fD = nJ(h, yD)
    gn = (q * zu * zv).sum(-1) - (q * zu).sum(-1) * (q * zv).sum(-1)
    return dict(GN=gn, F=(w * fF).sum(-1), D=(w * fD).sum(-1), nF=fF.norm(dim=-1), nD=fD.norm(dim=-1), num=num, den=den, KL=(lp.exp() * (lp - q.log())).sum(-1))
def gates(N, a, b, c=None, d=None, ctx=0., u=.5, v=.5):
    g, gu, gv = [ctx] * N, [0.] * N, [0.] * N; g[a], gu[a] = u, 1.; g[b], gv[b] = v, 1.
    if c is not None: g[c], gv[c] = 1 - v, -1.
    if d is not None: g[d], gu[d] = 1 - u, -1.
    return g, gu, gv
if __name__ == "__main__":
    # check against autodiff of the KL and the two homogeneity identities
    net = Net(16, 6, 0, S=8, V=20); net.errors("sign"); G = gates(6, 1, 3, 4, 2, 1., .21, .79); o = split(net, *G); lp = net.logits([0.] * 6).log_softmax(-1)
    def KL(t):
        g = [G[0][k] + G[1][k] * (t[0] - .21) + G[2][k] * (t[1] - .79) for k in range(6)]; return (lp.exp() * (lp - net.logits(g).log_softmax(-1))).sum(-1).mean()
    H = torch.autograd.functional.hessian(KL, torch.tensor([.21, .79])); print("D_uv autodiff", float(H[0, 1]), "GN+F+D", float((o["GN"] + o["F"] + o["D"]).mean()), "F", float(o["F"].mean()), "D", float(o["D"].mean()))
    h = net.h0; y = torch.randn_like(h); c = net.pre(0, h); al = torch.rand(8, 1); X, Y = net.J(0, c, h, al * h), net.J(0, c, h, y)
    print("Euler: |J h|", float(X[0].norm()), " |D2[al h,y] + al J y| / |J y|", float((net.H(0, c, h, al * h, y, X, Y) + al * Y[0]).norm() / Y[0].norm()))
