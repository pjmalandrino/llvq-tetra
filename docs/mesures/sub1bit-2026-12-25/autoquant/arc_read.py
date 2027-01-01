"""AFTER the pilot: paired intervals on ARC, and rank agreement between the text KL and the ARC KL"""
import json, numpy as np
D = "d/run0/"; A = json.load(open(D + "DECISIONS.json"))["alloc"] | json.load(open(D + "HAND.json")); a = np.load(D + "pilot_arc.npz"); z = np.load(D + "pilot_text.npz"); K = {k: i for i, k in enumerate(z["keys"])}; Q = {k: i for i, k in enumerate(a["keys"])}
kl = (np.exp(a["z0"]) * (a["z0"] - a["z"])).sum(-1); ok = a["z"].argmax(-1) == a["ans"]; B = np.random.default_rng(7).integers(0, 300, (10000, 300)); f = lambda n: kl[Q[A[n]["key"]]]; g = lambda n: ok[Q[A[n]["key"]]].astype(float)
def rel(x, y): d = f(x)[B].mean(1) / f(y)[B].mean(1) - 1; e = 100 * (g(x) - g(y))[B].mean(1); return f"ARC KL {100*(f(x).mean()/f(y).mean()-1):+.0f} [{100*np.quantile(d,.025):+.0f}, {100*np.quantile(d,.975):+.0f}] %, accuracy {100*(g(x)-g(y)).mean():+.1f} [{np.quantile(e,.025):+.1f}, {np.quantile(e,.975):+.1f}] points"
for w in "rg":
    for c in ("free", "prod"):
        for q in ("S1", "S2", "S3") + (("S5A",) if w == "r" else ()): print(f"{c} mid {w} {q} against the hand recipe:", rel(f"{c}/mid/{w}/{q}", f"hand/mid/{w}"))
n = [k for k in A if A[k]["key"] in Q and not k.startswith("ref")]; rk = lambda v: np.argsort(np.argsort(v)); x = np.array([z["R"][K[A[k]["key"]]][:, 0].mean() for k in n]); y = np.array([f(k).mean() for k in n]); u = np.array([g(k).mean() for k in n]); print(len(n), "allocations: rank correlation of text KL with ARC KL %.2f, with ARC accuracy %.2f" % (np.corrcoef(rk(x), rk(y))[0, 1], np.corrcoef(rk(x), rk(-u))[0, 1])); print("answer shares by letter, original", np.bincount(a["z0"].argmax(-1), minlength=4) / 300, "S1 free mid", np.bincount(a["z"][Q[A["free/mid/r/S1"]["key"]]].argmax(-1), minlength=4) / 300, "hand", np.bincount(a["z"][Q[A["hand/mid/r"]["key"]]].argmax(-1), minlength=4) / 300, "all int4", np.bincount(a["z"][Q[A["ref/all4"]["key"]]].argmax(-1), minlength=4) / 300)
h = z["R"][K[A["hand/mid/r"]["key"]]][:, 0]; R = lambda n: z["R"][K[A[n]["key"]]][:, 0]
for c in ("free", "prod"): print(c, "mid r: random sets under the hand recipe:", sum(R(f"{c}/mid/r/random{j}").mean() < h.mean() for j in range(8)), "of 8"); 
BI = np.random.default_rng(7).integers(0, 64, (10000, 64)); d = lambda x, y: (100 * (x.mean() / y.mean() - 1), *(100 * np.quantile(x[BI].mean(1) / y[BI].mean(1) - 1, (.025, .975))))
for c in ("free", "prod"): print(c, "S5m against S5 %.1f [%.1f, %.1f]" % d(R(f"{c}/mid/r/S5mA"), R(f"{c}/mid/r/S5A")), "S5A against S2 %.1f [%.1f, %.1f]" % d(R(f"{c}/mid/r/S5A"), R(f"{c}/mid/r/S2")))
