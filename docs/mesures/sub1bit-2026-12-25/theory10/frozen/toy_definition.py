"""CPU toy, float64, exact derivatives, NO model and NO window: does freezing the gated jumps isolate the direct term R E'(x) x_other?
h <- h + F_k(h) + g_k E_k(h), 9 groups, a, b, c, d gated, the others context (g = 1) or restored (g = 0). z = U h."""
import torch
from torch.func import jvp
torch.set_default_dtype(torch.float64); torch.set_num_threads(2); D, N = 12, 9; G = dict(a=1, b=3, c=5, d=7)
def run(seed, u0=.2113, v0=.7887):
    r = torch.Generator().manual_seed(seed); w = lambda s: s * torch.randn(N, D, D, generator=r) / D ** .5; A, B, C, E_ = w(.8), w(.8), w(.8), w(.8); U = torch.randn(30, D, generator=r); h0 = torch.randn(D, generator=r); ctx = {0: 1., 2: 1., 4: 0., 6: 1., 8: 1.}
    F = lambda k, h: B[k] @ torch.tanh(A[k] @ h); J = lambda k, h: E_[k] @ torch.tanh(C[k] @ h)
    gates = lambda u, v: {1: u, 7: 1 - u, 3: v, 5: 1 - v}; gu, gv = {1: 1., 7: -1.}, {3: 1., 5: -1.}
    def fwd(u, v, mode, H=None, start=0, h=None, keep=None):
        h = h0 if h is None else h; g = gates(u, v); gs = gates(u0, v0)
        for k in range(start, N):
            if keep is not None: keep.append(h)
            e = J(k, H[k]) if H else None
            if k in ctx: j = ctx[k] * (e if mode == "F" else J(k, h))
            elif mode == "full": j = g[k] * J(k, h)
            elif mode in ("P", "F"): j = g[k] * e
            elif mode == "T": j = gs[k] * J(k, h) + (g[k] - gs[k]) * e          # gated group live at its node gate, the MOVING part of the gate multiplies a constant
            h = h + F(k, h) + j
        return U @ h
    H = []; fwd(u0, v0, "full", keep=H); one = torch.tensor(1.); u, v = torch.tensor(u0), torch.tensor(v0)
    mixed = lambda m: jvp(lambda v_: jvp(lambda u_: fwd(u_, v_, m, H), (u,), (one,))[1], (v,), (one,))[1]
    Z = {m: mixed(m) for m in ("full", "P", "F", "T")}
    # the direct term computed apart: sources g_u E'(x) x_v + g_v E'(x) x_u at each gated group, carried by the FULL downstream Jacobian
    def st(d, k):
        def f(t):
            K = []; fwd(u0 + (t if d == "u" else 0), v0 + (t if d == "v" else 0), "full", keep=K); return K[k]
        return jvp(f, (torch.tensor(0.),), (one,))[1]
    direct = 0
    for k in G.values():
        x = gu.get(k, 0) * st("v", k) + gv.get(k, 0) * st("u", k); s = jvp(lambda h: J(k, h), (H[k],), (x,))[1]
        nxt = H[k] + F(k, H[k]) + gates(u0, v0)[k] * J(k, H[k]); direct = direct + jvp(lambda h: fwd(u0, v0, "full", start=k + 1, h=h), (nxt,), (s,))[1]
    n = lambda x: float(x.norm()); return n(Z["full"] - Z["T"] - direct) / n(direct), n(Z["full"] - Z["P"] - direct) / n(direct), n(direct) / n(Z["full"])
R = torch.tensor([run(s) for s in range(20)]); print("20 random nets. relative distance to the direct term R E'(x) x_other (computed apart):"); print("  Z - Z_T: max %.1e" % R[:, 0].max()); print("  Z - Z_P: median %.2f, min %.2f, max %.2f" % (R[:, 1].median(), R[:, 1].min(), R[:, 1].max())); print("  |direct| / |Z|: median %.2f" % R[:, 2].median())
