"""TOY (float64, CPU). Pre-norm residual net of gated MLP groups: F(h) = a(x) W', a = silu(x G') * (x U'), x = h/rms(h)*gamma. Row-vector convention, E(h) ~ F(h) A as in the lab.
A fitted as interact.py's fitmaps: uncentred ridge of e = E(H) on g = F(H), CLEAN stream, penalty .01 tr(g'g)/D, 16 tokens a regressor.
For each arm: J_E d against (J_F d) A, d = one upstream group's error transported to group k by the real gated net; the same comparison on the fit's own objects (clean values).
Then DIRECT (sum of four signed pairs through (q-p)) for: real; map model end to end; one swap (only J_E replaced, node, sources, transports and readout real)."""
import torch, numpy as np, sys
from torch.func import jvp
torch.set_num_threads(2); torch.set_default_dtype(torch.float64)
D, N, L, V, NT, NF = 32, 96, 12, 200, 2048, 16 * 32; silu = torch.nn.functional.silu
def act(x, G, U): return silu(x @ G.T) * (x @ U.T)
class Net:
    def __init__(s, seed, arm):
        g = s.g = torch.Generator().manual_seed(seed); R = lambda *a: torch.randn(*a, generator=g)
        sp = torch.arange(1, D + 1) ** -.7; sp = sp / sp.square().mean().sqrt(); Q = torch.linalg.qr(R(D, D))[0]; s.emb = lambda n: (R(n, D) * sp) @ Q.T + 1.2 * mu
        mu = Q[:, 0] * D ** .5 * .5; s.gam = 1 + .3 * R(L, D); s.G, s.U = R(L, N, D) * D ** -.5, R(L, N, D) * D ** -.5; s.W = R(L, D, N) * N ** -.5 * 1.0 * (.4 + 1.2 * torch.rand(L, 1, N, generator=g)); s.un = R(V, D) * .45; s.code(arm, R)
    def x(s, k, h): return h / h.square().mean(-1, keepdim=True).sqrt() * s.gam[k]
    def F(s, k, h): return act(s.x(k, h), s.G[k], s.U[k]) @ s.W[k].T
    def C(s, k, h): return act(s.x(k, h), s.Gc[k], s.Uc[k]) @ s.Wc[k].T
    def E(s, k, h): return s.C(k, h) - s.F(k, h)
    def clean(s, h): H = [h]; [H.append(H[-1] + s.F(k, H[-1])) for k in range(L)]; return H
    def code(s, arm, R):
        Hc = s.clean(s.emb(NF)); s.Hfit = Hc; s.Gc, s.Uc, s.Wc = s.G.clone(), s.U.clone(), s.W.clone(); s.Lw = torch.zeros(L, D, N)
        sg = lambda M: M.sign() * M.abs().mean(1, keepdim=True)
        for k in range(L):
            if arm == "a0 writer, rank cut": Uo, S, _ = torch.linalg.svd(s.W[k], full_matrices=False); s.Wc[k] = Uo[:, :D // 2] @ Uo[:, :D // 2].T @ s.W[k]
            if arm == "a1 writer, sign code": s.Wc[k] = sg(s.W[k])
            if arm == "a2 writer, noise": s.Wc[k] = s.W[k] + .5 * s.W[k].pow(2).mean().sqrt() * R(D, N)
            if arm == "b all, sign code": s.Wc[k], s.Gc[k], s.Uc[k] = sg(s.W[k]), sg(s.G[k]), sg(s.U[k])
            if arm[0] == "c":                                    # keep the N/4 neurons of largest clean output energy, refit the writer on clean tokens
                a = act(s.x(k, Hc[k]), s.G[k], s.U[k]); keep = (a.square().mean(0) * s.W[k].square().sum(0)).topk(N // 4)[1]; m = torch.zeros(N); m[keep] = 1
                if "coded" in arm: s.Gc[k] = s.G[k] + .35 * D ** -.5 * R(N, D); s.Uc[k] = s.U[k] + .35 * D ** -.5 * R(N, D)
                ac = act(s.x(k, Hc[k]), s.Gc[k], s.Uc[k])[:, keep]; B = torch.linalg.solve(ac.T @ ac + .01 * ac.square().sum() / len(keep) * torch.eye(len(keep)), ac.T @ (a @ s.W[k].T)); s.Wc[k] = 0; s.Wc[k][:, keep] = B.T
            s.Lw[k] = s.Wc[k] - s.W[k]
        s.A = {}
        for nm, lam, cen in (("lab", .01, 0), ("no ridge", 1e-9, 0), ("centred", .01, 1)):
            s.A[nm] = []
            for k in range(L):
                g_, e_ = s.F(k, Hc[k]), s.E(k, Hc[k])
                if cen: g_, e_ = g_ - g_.mean(0), e_ - e_.mean(0)
                S = g_.T @ g_; s.A[nm].append(torch.linalg.solve(S + lam * S.trace() / D * torch.eye(D), g_.T @ e_))
    def je(s, k, h, d, how):
        if how == "real": return jvp(lambda y: s.E(k, y), (h,), (d,))[1]
        if how == "neuron": return jvp(lambda y: act(s.x(k, y), s.G[k], s.U[k]), (h,), (d,))[1] @ s.Lw[k].T
        return jvp(lambda y: s.F(k, y), (h,), (d,))[1] @ s.A[how][k]
def direct(n, H, lp, q, gate, model, how):
    """the four signed pairs at one node. model: whose stream, sources, transport and readout ('real' or 'lab'); how: whose J_E at the gated downstream group. returns tokens; and the triplets (k, h, d, r)"""
    ec = [n.E(k, H[k]) for k in range(L)]; e_ = (lambda k, h: n.E(k, h)) if model == "real" else (lambda k, h: ec[k] + (n.F(k, h) - (H[k + 1] - H[k])) @ n.A["lab"][k]); f = lambda k: (lambda y: y + n.F(k, y) + gate[k] * e_(k, y))
    hs = [H[0]]; [hs.append(f(k)(hs[-1])) for k in range(L)]; fin = lambda y: (y / y.square().mean(-1, keepdim=True).sqrt()) @ n.un.T
    lq = fin(hs[-1]).log_softmax(-1); w = lq.exp() - lp.exp(); r = [None] * (L + 1); r[L] = torch.func.vjp(fin, hs[-1])[1](w)[0]
    for k in range(L - 1, 0, -1): r[k] = torch.func.vjp(f(k), hs[k])[1](r[k + 1])[0]
    out = torch.zeros(len(H[0])); tr = []; sgn = dict(a=1, d=-1, b=1, c=-1)
    for x, y in ("ab", "ac", "db", "dc"):
        j, k = sorted((q[x], q[y])); d = e_(j, hs[j])
        for i in range(j + 1, k): d = jvp(f(i), (hs[i],), (d,))[1]
        z = n.je(k, hs[k], d, how); out = out + sgn[x] * sgn[y] * (r[k + 1] * z).sum(-1); tr.append((k, hs[k], d, r[k + 1]))
    return out, tr, float((lp.exp() * (lp - lq)).sum(-1).mean())
rat = lambda m, r: (float((m.square().sum() / r.square().sum()).sqrt()), float((m * r).sum() / m.square().sum()), float(1 - (m - r).square().sum() / r.square().sum()))
ARMS = ("a0 writer, rank cut", "a1 writer, sign code", "a2 writer, noise", "b all, sign code", "c mask, refit", "c mask, refit, kept coded"); med = lambda x: np.median(np.array(x), 0)
for arm in ARMS:
    T = {}; Dr, Dm, Ds, Dn, KL, KM = [], [], [], [], [], []
    for seed in range(4):
        n = Net(seed, arm); H = n.clean(n.emb(NT)); lp = ((H[-1] / H[-1].square().mean(-1, keepdim=True).sqrt()) @ n.un.T).log_softmax(-1); rg = np.random.default_rng(seed)
        for k in range(1, L): hf = n.Hfit; T.setdefault("fit tokens, clean values", []).append(rat(n.F(k, hf[k]) @ n.A["lab"][k], n.E(k, hf[k]))); T.setdefault("new tokens, clean values", []).append(rat(n.F(k, H[k]) @ n.A["lab"][k], n.E(k, H[k])))
        for _ in range(8):
            p = rg.permutation(np.arange(0, L))[:4]; q = dict(zip("abcd", p.tolist())); gate = {k: 1. for k in range(L)} | {k: .5 for k in p.tolist()}
            o, tr, kl = direct(n, H, lp, q, gate, "real", "real"); Dr.append(float(o.mean())); KL.append(kl); m, _, km = direct(n, H, lp, q, gate, "lab", "lab"); Dm.append(float(m.mean())); KM.append(km)
            Ds.append(float(direct(n, H, lp, q, gate, "real", "lab")[0].mean())); Dn.append(float(direct(n, H, lp, q, gate, "real", "neuron")[0].mean()))
            for k, h, d, r in tr:
                y = n.je(k, h, d, "real"); G = jvp(lambda z: n.F(k, z), (h,), (d,))[1]; kp = lambda z: float(-(z * G).sum() / G.square().sum()); T.setdefault("kappa real / lab map / neuron", []).append((kp(y), kp(n.je(k, h, d, "lab")), kp(n.je(k, h, d, "neuron"))))
                for w in ("lab", "no ridge", "centred", "neuron"): T.setdefault("J_E d along transported errors: " + w, []).append(rat(n.je(k, h, d, w), y))
                yh = n.je(k, h, d, "lab"); T.setdefault("  the same read through r = R'(q-p), token by token", []).append(rat((r * yh).sum(-1), (r * y).sum(-1)))
                S = G.T @ G; Ao = torch.linalg.solve(S + 1e-9 * S.trace() * torch.eye(D), G.T @ y); T.setdefault("  oracle: A refitted on these very directions", []).append(rat(G @ Ao, y))
    print(f"\n=== {arm} | KL real {np.mean(KL):.2f} map {np.mean(KM):.2f}\n{'median over groups or pairs':62s} |map|/|real|  slope(real on map)  R1")
    for k, v in T.items(): x = med(v); print(f"  {k:60s} {x[0]:8.2f} {x[1]:12.2f} {x[2]:14.2f}")
    Dr, Dm, Ds, Dn = map(np.array, (Dr, Dm, Ds, Dn)); sm = lambda m: f"|map|/|real| {np.sqrt((m**2).sum()/(Dr**2).sum()):.2f} scale {(m*Dr).sum()/(m**2).sum():+.2f} R1 {1-((m-Dr)**2).sum()/(Dr**2).sum():+.2f} sign {(np.sign(m)==np.sign(Dr)).sum()}/{len(m)}"
    print("  DIRECT, 32 quadruplets: map model end to end  ", sm(Dm)); print("                          one swap, J_E only    ", sm(Ds)); print("                          one swap, neuron space", sm(Dn)); sys.stdout.flush()
