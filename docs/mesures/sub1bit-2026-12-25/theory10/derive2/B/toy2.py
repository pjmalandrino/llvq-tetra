"""TOY. (1) identity checks of RESULT.md to rounding error. (2) the same quadruplets, same operators A_k, with 2 or 6 of the 8 context groups restored: is DIRECT smaller in the map when more context groups stay coded? one swap (J_E only) beside."""
src = open("toy.py").read().split("ARMS = (")[0]; exec(src)
n = Net(0, "c mask, refit"); H = n.clean(n.emb(NT)); k = 6; h = H[k] + .3 * H[k][torch.randperm(NT, generator=n.g)]; d = torch.randn(NT, D, generator=n.g)
Ja = jvp(lambda y: act(n.x(k, y), n.G[k], n.U[k]), (h,), (d,))[1]; G = Ja @ n.W[k].T; y = n.je(k, h, d, "real"); At = n.A["no ridge"][k].T; M = n.Lw[k] - At @ n.W[k]
print("writer class: |J_E d - A J_F d - M J_a d| / |J_E d|  %.1e" % float((y - G @ At.T - Ja @ M.T).norm() / y.norm()), "| M over L, Frobenius %.2f" % float(M.norm() / n.Lw[k].norm()))
a = act(n.x(k, n.Hfit[k]), n.G[k], n.U[k]); print("M C W' over |M C| %.1e (zero without ridge)" % float((M @ (a.T @ a) @ n.W[k].T).norm() / (M @ (a.T @ a)).norm()))
Uo = torch.linalg.svd(n.Wc[k], full_matrices=True); r = int((Uo[1] > 1e-9 * Uo[1][0]).sum()); Pc = Uo[0][:, r:] @ Uo[0][:, r:].T; print("rank of the coded writer", r, "of", D, "| range part: |Pc (J_E + J_F) d| %.1e, |Pc (A + 1)| %.1e no ridge, %.2f lab ridge (Frobenius, over |Pc|)" % (float(((y + G) @ Pc).norm() / G.norm()), float((Pc @ (At + torch.eye(D))).norm() / Pc.norm()), float((Pc @ (n.A["lab"][k].T + torch.eye(D))).norm() / Pc.norm())))
for arm in ("c mask, refit", "c mask, refit, kept coded", "b all, sign code"):
    X = {}
    for seed in range(3):
        n = Net(seed, arm); H = n.clean(n.emb(1024)); lp = ((H[-1] / H[-1].square().mean(-1, keepdim=True).sqrt()) @ n.un.T).log_softmax(-1); rg = np.random.default_rng(seed)
        for _ in range(5):
            p = rg.permutation(L); q = dict(zip("abcd", p[:4].tolist()))
            for nr in (2, 6):
                gate = {k: 1. for k in range(L)} | {k: .5 for k in p[:4].tolist()} | {k: 0. for k in p[4:4 + nr].tolist()}; o, _, kl = direct(n, H, lp, q, gate, "real", "real"); m, _, km = direct(n, H, lp, q, gate, "lab", "lab"); s, _, _ = direct(n, H, lp, q, gate, "real", "lab"); X.setdefault(nr, []).append((rat(m, o)[0], rat(s, o)[0], kl, km))
    for nr in X: v = np.array(X[nr]); print(f"{arm:28s} context restored {nr} of 8: rms map/real at token level, end to end {np.exp(np.log(v[:,0]).mean()):.2f}, one swap {np.exp(np.log(v[:,1]).mean()):.2f} | KL real {v[:,2].mean():.2f} map {v[:,3].mean():.2f}")
    w = np.log(np.array(X[2])[:, 0] / np.array(X[6])[:, 0]); print(f"{'':28s} paired small over half {np.exp(w.mean()):.2f}, SE of the log {w.std(ddof=1)/len(w)**.5:.2f}, below 1 in {(w<0).sum()} of {len(w)}")
