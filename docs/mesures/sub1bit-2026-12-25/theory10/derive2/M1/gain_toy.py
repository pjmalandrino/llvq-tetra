"""The gain tensor of the ORIGINAL net, no coder: h_1 = s_0 h0, h_{k+1} = h_k + s_k F_k(h_k), derivatives at s = 1. index 0 = embedding (with positions), 1..8 = groups.
z_i = dz/ds_i ; z_ij (i < j) = DIRECT zD_ij = J_norm T J_F_j x_i(j) + FIXED zF_ij. T_{m;ij} = mean over tokens of <z_m, G z_ij>, G = diag p - p p'. Exact jvp.
usage: gain_toy.py tensor | predict"""
import warnings; warnings.filterwarnings("ignore")
from pairs_toy import *
def tensor(net):
    p, U, pos, x = net; h = (U[x] + pos); N = len(p); n = N + 1; S = h.shape; X = torch.zeros(n, *S); X[0] = h; prs = [(i, j) for i in range(n) for j in range(i + 1, n)]; ix = {q: t for t, q in enumerate(prs)}; YD = torch.zeros(len(prs), *S); YF = torch.zeros(len(prs), *S); I = [q[0] for q in prs]; Jx = [q[1] for q in prs]; nF = []
    J = lambda f, h, Y: jvp(f, (h.repeat(len(Y), 1, 1),), (Y.reshape(-1, *S[1:]),))[1].view(Y.shape)
    def H2(f, h, A, B): hh = h.repeat(len(A), 1, 1); a, b = A.reshape(hh.shape), B.reshape(hh.shape); return jvp(lambda s: jvp(f, (s,), (a,))[1], (hh,), (b,))[1].view(A.shape)
    for k in range(N):
        f = lambda s: grp(p, k, s, p[k][-1]); JX = J(f, h, X); YF = YF + J(f, h, YF) + H2(f, h, X[I], X[Jx]); YD = YD + J(f, h, YD)
        for i in range(k + 1): YD[ix[i, k + 1]] += JX[i]
        F_ = f(h); nF.append(float((F_.norm(dim=-1) / h.norm(dim=-1)).mean())); X = X + JX; X[k + 1] = F_; h = h + F_
    z = J(nrm, h, X) @ U.T; zF = (J(nrm, h, YF) + H2(nrm, h, X[I], X[Jx])) @ U.T; zD = J(nrm, h, YD) @ U.T; pr = (nrm(h) @ U.T).softmax(-1); c = lambda t: t[:, :, 1:].reshape(len(t), -1, V); z, zF, zD = c(z), c(zF), c(zD); pr = pr[:, 1:].reshape(-1, V); cen = lambda t: t - (t * pr).sum(-1, keepdim=True)
    z, zF, zD = cen(z), cen(zF), cen(zD); w = z * pr; ip = lambda Y: torch.einsum("mtv,ptv->mpt", w, Y); TD, TF = ip(zD), ip(zF); nz = (w * z).sum(-1); nD = (zD ** 2 * pr).sum(-1); nFx = (zF ** 2 * pr).sum(-1)
    # diagonal z_jj for the sum rule: second derivative in s_j
    zs = z.sum(0); r1 = float(zs.abs().max()); r2 = max(float(sum(zD[ix[i, j]] for i in range(j)).abs().max()) for j in range(1, n))
    return dict(prs=prs, TD=TD.mean(-1).numpy(), TF=TF.mean(-1).numpy(), cohD=(TD.mean(-1) / TD.pow(2).mean(-1).sqrt()).numpy(), nz=nz.mean(-1).numpy(), nD=nD.mean(-1).numpy(), nFx=nFx.mean(-1).numpy(), nF=nF, rule1=r1, rule2=r2, scale=float(zD.abs().max()))
def sumrule_full(net):
    """Euler on z: sum_i z_ij = -z_j, i over all including j; checked by autodiff on a few windows"""
    p, U, pos, x = net; x = x[:3]; N = len(p)
    def f(s):
        h = s[0] * (U[x] + pos)
        for k in range(N): h = h + s[k + 1] * grp(p, k, h, p[k][-1])
        return nrm(h) @ U.T
    o = torch.ones(N + 1); e = torch.zeros(N + 1); e[4] = 1.; g = lambda s: jvp(f, (s,), (e,))[1]; return float((jvp(g, (o,), (o,))[1] + g(o)).abs().max()), float(g(o).abs().max())
def nets_at(steps):
    out = []
    for sd in range(10):
        fn = Path(f"net{steps}_{sd}.pt")
        if not fn.exists(): p, U, pos, x, L = train(sd, steps=steps); torch.save((p, U, pos, x, L), fn)
        out.append(torch.load(fn))
    return out
def do_tensor():
    res = {}
    for nm, NT in (("init", nets_at(1)), ("100 steps", nets_at(100)), ("trained", nets(10))):
        res[nm] = [tensor(n[:4]) for n in NT]; print(nm, "loss", [round(float(Fn.cross_entropy((nrm(fwd(n[0], n[1], n[3][:, :-1], pos=n[2][:-1])) @ n[1].T).reshape(-1, V), n[3][:, 1:].reshape(-1))), 2) for n in NT], "sum rules: z", max(r["rule1"] for r in res[nm]), "direct", max(r["rule2"] for r in res[nm]), "scale", max(r["scale"] for r in res[nm]), "full", sumrule_full(NT[0][:4]), flush=True)
    np.save("gain_tensor.npy", res, allow_pickle=True)
def do_predict():
    """DIRECT of real coders at the centre node: (T) leading order, tensor of the original net with gains a = -trace(A)/D or the energy-weighted cut; (G) the net with pure-gain errors at finite size; (O) the net with the full operator, error F_k(h) A_k, at finite size"""
    rows = []; NT = nets(10); TT = np.load("gain_tensor.npy", allow_pickle=True).item()["trained"]
    for kind in ("sign", "lowrank", "mask", "shrink", "proj", "noise"):
        for sd, net in enumerate(NT):
            cx = setup(sd, net, kind); mp = maps(cx); at = [-float(m["ops"][0].trace()) / 48 for m in mp]; h = cx.h0; ac = []
            for k in range(cx.N): G, E = cx.F(k, h), cx.E(k, h); ac.append(-float((G * E).sum() / G.pow(2).sum())); h = h + G
            t = TT[sd]; ix = {q: i for i, q in enumerate(t["prs"])}; B0 = cx.B; Bs = dict(real=B0, Gt=[-a * net[0][k][-1] for k, a in enumerate(at)], Gc=[-a * net[0][k][-1] for k, a in enumerate(ac)], O=[mp[k]["ops"][0].T @ net[0][k][-1] for k in range(cx.N)], Osym=[(lambda A: (A + A.T) / 2)(mp[k]["ops"][0]) @ net[0][k][-1] for k in range(cx.N)])
            Bs["Onot"] = [b - g for b, g in zip(Bs["O"], Bs["Gt"])]
            for q in quads(cx, sd):
                a, b, c, d = q; g, gu, gv = gates(q, .5, .5, cx.N); r = dict(kind=kind, net=sd, q=tuple(q)); prs = [tuple(sorted(x)) for x in ((a, b), (a, c), (d, b), (d, c))]
                for nm, al in (("Tt", at), ("Tc", ac)): r[nm] = -sum((gu[i] + gv[i]) * (gu[j] + gv[j]) * al[i] * al[j] * sum(al[m] * g[m] * t["TD"][m + 1, ix[i + 1, j + 1]] for m in range(cx.N)) for i, j in prs)
                for nm, B in Bs.items(): cx.B = B; dr = pairs(cx, g, q, None, prs); r[nm] = float(sum((gu[i] + gv[i]) * (gu[j] + gv[j]) * dr[i, j][0, 0].mean() for i, j in prs)); r["P_" + nm] = [float(dr[x][0, 0].mean()) for x in prs]
                cx.B = B0; rows.append(r)
        print(kind, flush=True); np.save("gain_predict.npy", rows, allow_pickle=True)
if __name__ == "__main__": dict(tensor=do_tensor, predict=do_predict)[sys.argv[1]]()
