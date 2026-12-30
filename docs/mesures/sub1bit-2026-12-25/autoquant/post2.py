"""AFTER the pilot, not sealed, exploratory. (a) three options (Tetra, rounded, GPTQ) with S2 prices, on PILOT; (b) every ARC-Challenge test question with four options, for the main allocations."""
import sys; sys.argv = ["x", "dev", "0"]
from bench import *
z = np.load(D_ / "run0/prices.npz")["s2"]; P = np.stack([0 * z[0].T, z[0].T, z[1].T], -1); S = np.stack([A.BYTES[:, 0], A.BYTES[:, 1], A.BYTES[:, 1]], 1); net = Net(DEV); O = load_options(0, DEV); X = lot("PILOT"); AX = {}; R = {}
pt = np.load(D_ / "run0/pilot_text.npz"); AL = json.loads((D_ / "run0/DECISIONS.json").read_text())["alloc"] | json.loads((D_ / "run0/HAND.json").read_text()); K = {k: i for i, k in enumerate(pt["keys"])}; BI = np.random.default_rng(7).integers(0, 64, (10000, 64)); M1 = json.loads((D_ / "run0/MIXWRITER.json").read_text()); m1 = np.load(D_ / "run0/mixwriter.npz")
asm = lambda y: [{t: O[("T", "r", "g")[y[MI[(l, t)]]]][l][t] for t in TY} for l in range(NL)]; rel = lambda a, b: "%+.1f [%+.1f, %+.1f]" % (100 * (a.mean() / b.mean() - 1), *(100 * np.quantile(a[BI].mean(1) / b[BI].mean(1) - 1, (.025, .975))))
for c in BUD:
    for bn, B in BUD[c].items():
        ok = A.allowed(c); ok3 = np.stack([ok[:, 0], ok[:, 1], ok[:, 1]], 1); y = back(opt.solve(P.mean(0)[RID], S[RID], B - A.FIXED, ok3[RID], B // 1000)["x"]); q = measure(net, X, [asm(y)])[0]; AX[f"{c}/{bn}"] = y.tolist(); R[f"{c}_{bn}"] = q
        print(f"| {c} {bn} | {A.total((y>0).astype(int)):,} | {(y==1).sum()} rounded, {(y==2).sum()} GPTQ | {q[:,0].mean():.4f} | {rel(q[:,0], pt['R'][K[AL[f'{c}/{bn}/r/S1']['key']]][:,0])} | {rel(q[:,0], m1[f'{c}_{bn}'][:,0])} |", flush=True)
np.savez(D_ / "run0/mixwriter_s2.npz", **R); (D_ / "run0/MIXWRITER_S2.json").write_text(json.dumps(AX))
LET, Q = arc_prompts(100000); ans = np.array([a for _, a in Q]); z0 = arc(net, net.W, Q, LET); print(len(Q), "questions, original accuracy", 100 * (z0.argmax(-1) == ans).mean()); W = {}
for n in ("ref/allT", "ref/all4", "ref/all4g", "hand/mid/r", "hand/mid/g") + tuple(f"{c}/{b}/r/{s}" for c in BUD for b in ("mid", "high") for s in ("S1", "S2")) + ("free/mid/r/S5A", "prod/mid/r/S5A"): W[n] = [0 if v == 0 else 1 + (AL[n]["writer"] == "g") for v in AL[n]["x"]]
for c in BUD:
    for b in ("mid", "high"): W[f"{c}/{b}/3-option S1"] = M1[f"{c}/{b}"]; W[f"{c}/{b}/3-option S2"] = AX[f"{c}/{b}"]
Zs = {n: arc(net, asm(y), Q, LET) for n, y in W.items()}; np.savez(D_ / "run0/arc_full.npz", z0=z0, ans=ans, names=list(Zs), z=np.stack(list(Zs.values()))); H = {n: arc_kl(z0, v) for n, v in Zs.items()}; G = {n: (v.argmax(-1) == ans) * 100. for n, v in Zs.items()}; BJ = np.random.default_rng(7).integers(0, len(Q), (4000, len(Q))); h = "hand/mid/r"
for n in Zs: d = (G[n] - G[h])[BJ].mean(1); e = H[n][BJ].mean(1) / H[h][BJ].mean(1) - 1; print(f"| {n} | {H[n].mean():.4f} | {100*(H[n].mean()/H[h].mean()-1):+.0f} [{100*np.quantile(e,.025):+.0f}, {100*np.quantile(e,.975):+.0f}] | {G[n].mean():.1f} | {(G[n]-G[h]).mean():+.1f} [{np.quantile(d,.025):+.1f}, {np.quantile(d,.975):+.1f}] |")
print(date())
