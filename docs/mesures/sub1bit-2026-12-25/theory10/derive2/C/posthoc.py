"""POST HOC, arrays on disk. Can a quantity known per panel rank |direct| / |fixed| over the 12 panels? No fit, no threshold."""
import json, numpy as np, itertools
R = "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/"; P = {p["id"]: p for p in json.load(open(R + "interact/panels.json"))["panels"]}
rk = lambda v: np.argsort(np.argsort(v)).astype(float); sp = lambda x, y: float(np.corrcoef(rk(x), rk(y))[0, 1])
rng = np.random.default_rng(0)
for nm, f in (("REAL", "s1"), ("MAP", "s2")):
    z = np.load(R + f"frozen/{f}.npz"); ids = [str(i) for i in z["ids"]]; O = z["O"]; KL = z["KL"].mean((1, 2)); w = O.mean((1, 3)) * 1e3   # panels x windows x 5
    GN, NL, T = w[..., 0], w[..., 1], w[..., 2]; F, D = T.mean(1), (NL - T).mean(1); sF = T.std(1, ddof=1) / 4; r = np.log(np.abs(D) / np.abs(F))
    # incoherent size: rms over positions of the per-position terms, node-averaged square
    pF = np.sqrt((O[..., 2] ** 2).mean((1, 2, 3))) * 1e3; pD = np.sqrt(((O[..., 1] - O[..., 2]) ** 2).mean((1, 2, 3))) * 1e3
    wF = np.sqrt((T ** 2).mean(1)); wD = np.sqrt(((NL - T) ** 2).mean(1))
    print(f"\n### {nm}\n{'panel':6}{'groups':>16}{'KL':>7}{'GN':>8}{'fixed':>8}{'se':>6}{'direct':>8}{'se':>6}{'|D/F|':>7}{'win rms D/F':>12}{'pos rms D':>10}{'pos rms F':>10}{'ratio':>6}")
    X = {k: [] for k in ("earliest group", "earliest pair's downstream group", "deepest group", "gap of ordered pairs (mean)", "restored context count", "KL at node", "|GN|", "number of MLPs", "GN share |GN|/(|GN|+|NL|) (uses NL, not a predictor)")}
    for i, d in enumerate(ids):
        q = P[d]["q"]; g = sorted(q.values()); prs = [(min(q[x], q[y]), max(q[x], q[y])) for x in "ad" for y in "bc"]; gn, nl = GN[i].mean(), NL[i].mean()
        for k, v in zip(X, (g[0], min(b for a, b in prs), g[-1], np.mean([b - a for a, b in prs]), len(P[d]["alloc"]["ab"]) - 2, KL[i], abs(gn), sum(x % 2 for x in g), abs(gn) / (abs(gn) + abs(nl)))): X[k].append(v)
        s2 = (NL - T)[i].std(ddof=1) / 4
        print(f"{d:6}{str(g):>16}{KL[i]:7.2f}{gn:8.2f}{F[i]:8.2f}{sF[i]:6.2f}{D[i]:8.2f}{s2:6.2f}{np.exp(r[i]):7.2f}{wD[i] / wF[i]:12.2f}{pD[i]:10.1f}{pF[i]:10.1f}{pD[i] / pF[i]:6.2f}")
    print("rms panels: fixed %.2f direct %.2f; pos rms ratio pooled %.2f; panels with fixed beyond 2 se: %d, direct: %d" % (np.sqrt((F ** 2).mean()), np.sqrt((D ** 2).mean()), np.sqrt((pD ** 2).mean() / (pF ** 2).mean()), (abs(F) > 2 * sF).sum(), (abs(D) > 2 * (NL - T).std(1, ddof=1) / 4).sum()))
    ex = np.maximum(F ** 2 - sF ** 2, 0); print("noise-corrected rms fixed %.2f; without q07 fixed %.2f direct %.2f" % (np.sqrt(np.mean(F ** 2 - sF ** 2)), *[np.sqrt(np.mean([v[i] ** 2 for i in range(12) if ids[i][:3] != "q07"])) for v in (F, D)]))
    print("sample-free pairs: r(direct, GN) %.2f, r(fixed, GN) %.2f, r(fixed, direct) %.2f" % tuple(np.corrcoef(a, b)[0, 1] for a, b in ((D, GN.mean(1)), (F, GN.mean(1)), (F, D))))
    tg = {"log |D/F|": r, "|F|": abs(F), "log pos-rms ratio": np.log(pD / pF)}; quads = sorted({d[:3] for d in ids})
    for tn, t in tg.items():
        print(f"target {tn}: spearman, [min, max] leaving one quadruplet out, permutation p (two-sided)")
        for k, v in X.items():
            v = np.array(v, float); full = sp(v, t); loo = [sp(v[m], t[m]) for q0 in quads for m in [np.array([d[:3] != q0 for d in ids])]]; pm = np.mean([abs(sp(v, rng.permutation(t))) >= abs(full) - 1e-12 for _ in range(4000)])
            print(f"   {k:58s} {full:+.2f} [{min(loo):+.2f}, {max(loo):+.2f}] p {pm:.2f}")
    if nm == "REAL":
        h = [np.log(np.abs((NL - T)[:, s].mean(1)) / np.abs(T[:, s].mean(1))) for s in (slice(0, 16, 2), slice(1, 16, 2))]; print("split-half spearman of log |D/F| itself (ceiling):", round(sp(*h), 2), "; of |F|:", round(sp(abs(T[:, ::2].mean(1)), abs(T[:, 1::2].mean(1))), 2), "; of pos-rms ratio:", round(sp(*[np.log(np.sqrt(((O[..., 1] - O[..., 2])[:, :, s] ** 2).mean((1, 2, 3)) / (O[..., 2][:, :, s] ** 2).mean((1, 2, 3)))) for s in (slice(0, 16, 2), slice(1, 16, 2))]), 2))
        pp = (np.array([np.log(pD / pF), r])); rr = pp[1]
    else: print("real against map, log |D/F| spearman", round(sp(rr, r), 2), "; pos-rms ratio", round(sp(pp[0], np.log(pD / pF)), 2))
