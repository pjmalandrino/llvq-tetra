"""(1) Orders with a coded context held at full size and only the gated errors scaled. (2) POST HOC coherence of the real panels: mean over positions against per-position rms, with a window-block null."""
from sweep import *
print("sign code, context coded at eps 1 and held, gated errors scaled by e; 12 nets x 8 quadruplets, N 16, D 64"); T = []; es = [.01, .03, .1, .3, 1.]
for e in es:
    v = []
    for sd in range(12):
        n = Net(64, 16, sd); n.errors("sign"); B = list(n.B); rg = random.Random(sd)
        for _ in range(8):
            q = rg.sample(range(1, 16), 4); n.B = [e * b if k in q else b for k, b in enumerate(B)]; o = split(n, *gates(16, *q, ctx=1.)); v.append([float(o[k].mean()) for k in ("GN", "F", "D")])
    T.append([rms(x) for x in np.array(v).T]); print(e, "GN %.2e fixed %.2e direct %.2e R %.2f" % (*T[-1], T[-1][2] / T[-1][1]))
print("slopes .01 to .3 (GN, fixed, direct):", np.round(np.polyfit(np.log(es[:4]), np.log(np.array(T)[:4]), 1)[0], 2))
z = np.load("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/frozen/s1.npz"); O = z["O"].mean(1)      # panels x windows x positions x 5, node mean
for nm, f in (("real s1", "s1"), ("map s2", "s2")):
    O = np.load(f"/Users/pjmalandrino/llvq-sub1bit-runs/theory10/frozen/{f}.npz")["O"].mean(1) * 1e3; F, D = O[..., 2], O[..., 1] - O[..., 2]; n = 4096; print("\nPOST HOC", nm, "node-mean per position, 1e-3 nat")
    for lab, X in (("fixed", F), ("direct", D)):
        m = X.mean((1, 2)); s = np.sqrt((X ** 2).mean((1, 2))); print(f"{lab:7} rms over panels: per position {rms(s):6.1f}  mean {rms(m):5.2f}  coherence mean/rms {rms(m) / rms(s):.3f} (independent positions of zero mean: {1 / n ** .5:.3f})  median |x| {np.median(abs(X)):.2f}  excess of window rms over independence {rms(X.mean(2)) / rms(s) * 16:.2f}")
        a = abs(X).reshape(12, -1); a.sort(1); print("        share of sum |x| on the top 1 %% of positions, median panel: %.2f; trimmed mean without those, rms over panels: %.2f" % (np.median(a[:, -41:].sum(1) / a.sum(1)), rms([x[abs(x) <= np.sort(abs(x))[-41]].mean() for x in X.reshape(12, -1)])))
