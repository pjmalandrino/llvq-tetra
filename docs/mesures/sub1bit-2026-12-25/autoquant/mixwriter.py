"""AFTER the pilot, not sealed. The int4 writer becomes a third option of the knapsack (Tetra, rounded, GPTQ), S1 prices on SELECT; read on PILOT, exploratory."""
import sys; sys.argv = ["x", "dev", "0"]
from bench import *
z = np.load(D_ / "run0/prices.npz")["s1"]; P = np.stack([z[0].T, z[1].T, z[2].T], -1); S = np.stack([A.BYTES[:, 0], A.BYTES[:, 1], A.BYTES[:, 1]], 1); net = Net(DEV); O = load_options(0, DEV); X = lot("PILOT"); R = {}; AX = {}
pt = np.load(D_ / "run0/pilot_text.npz"); AL = json.loads((D_ / "run0/DECISIONS.json").read_text())["alloc"]; K = {k: i for i, k in enumerate(pt["keys"])}; BI = np.random.default_rng(7).integers(0, 64, (10000, 64))
for c in BUD:
    for bn, B in BUD[c].items():
        ok = A.allowed(c); ok3 = np.stack([ok[:, 0], ok[:, 1], ok[:, 1]], 1); x = opt.solve(P.mean(0)[RID], S[RID], B - A.FIXED, ok3[RID], B // 1000); y = back(x["x"]); W = [{t: O[("T", "r", "g")[y[MI[(l, t)]]]][l][t] for t in TY} for l in range(NL)]
        q = measure(net, X, [W])[0]; r = pt["R"][K[AL[f"{c}/{bn}/r/S1"]["key"]]]; d = q[BI, 0].mean(1) / r[BI, 0].mean(1) - 1; tot = A.total((y > 0).astype(int)); AX[f"{c}/{bn}"] = y.tolist(); R[f"{c}/{bn}"] = q
        print(f"| {c} {bn} | {tot:,} | {(y==1).sum()} rounded, {(y==2).sum()} GPTQ | {q[:,0].mean():.4f} | {100*q[:,1].mean():.2f} | {np.exp(q[:,2].mean()):.2f} | {100*(q[:,0].mean()/r[:,0].mean()-1):+.1f} [{100*np.quantile(d,.025):+.1f}, {100*np.quantile(d,.975):+.1f}] |", flush=True)
np.savez(D_ / "run0/mixwriter.npz", **{k.replace("/", "_"): v for k, v in R.items()}); (D_ / "run0/MIXWRITER.json").write_text(json.dumps(AX)); print(date())
