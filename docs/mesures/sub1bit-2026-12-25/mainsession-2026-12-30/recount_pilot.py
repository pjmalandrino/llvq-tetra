import numpy as np, json, os, csv
A = os.path.expanduser("~/llvq-sub1bit-runs/autoquant/"); D = A + "d/run0/"
AL = json.load(open(D + "DECISIONS.json"))["alloc"] | json.load(open(D + "HAND.json"))
z = np.load(D + "pilot_text.npz"); K = {str(k): i for i, k in enumerate(z["keys"])}; R = z["R"]
kl = lambda n: R[K[AL[n]["key"]], :, 0]
g = np.random.default_rng(20261230); BI = g.integers(0, 64, (10000, 64))
def rel(a, b):
    x, y = kl(a), kl(b); v = x[BI].mean(1) / y[BI].mean(1) - 1; return "%+.1f %% [%+.1f, %+.1f]" % (100 * (x.mean() / y.mean() - 1), *np.percentile(100 * v, [2.5, 97.5]))
print("orig columns mean", z["orig"].mean(0).round(4), "| R columns of allT", R[K[AL["ref/allT"]["key"]]].mean(0).round(4))
print("allT %.4f all4 %.4f all4g %.4f hand r %.4f hand g %.4f" % tuple(kl(n).mean() for n in ("ref/allT", "ref/all4", "ref/all4g", "hand/mid/r", "hand/mid/g")))
for c in ("free", "prod"):
    for b in ("low", "mid", "high"):
        row = [f"{c}/{b}"] + ["%s %.4f" % (s, kl(f"{c}/{b}/r/{s}").mean()) for s in ("S1", "S2", "S3")]
        rn = [n for n in AL if n.startswith(f"{c}/{b}/r/") and ("rand" in n.lower() or "R0" in n)]
        print(" ".join(row), "| S2 vs S1", rel(f"{c}/{b}/r/S2", f"{c}/{b}/r/S1"))
print("names sample:", [n for n in AL if "mid/r" in n and n.startswith("free")])
print("A7/A8  S1 vs hand: free", rel("free/mid/r/S1", "hand/mid/r"), "| prod", rel("prod/mid/r/S1", "hand/mid/r"))
print("A1 S5A vs S1: free", rel("free/mid/r/S5A", "free/mid/r/S1"), "| prod", rel("prod/mid/r/S5A", "prod/mid/r/S1"))
print("A1b S5A vs S3: free", rel("free/mid/r/S5A", "free/mid/r/S3"), "| prod", rel("prod/mid/r/S5A", "prod/mid/r/S3"))
print("A2 S5A vs S5mA: free", rel("free/mid/r/S5A", "free/mid/r/S5mA"), "| prod", rel("prod/mid/r/S5A", "prod/mid/r/S5mA"))
print("W1 hand g vs hand r:", rel("hand/mid/g", "hand/mid/r"), "| all4g vs all4:", rel("ref/all4g", "ref/all4"))
print("S5A vs S2: prod", rel("prod/mid/r/S5A", "prod/mid/r/S2"), "| free", rel("free/mid/r/S5A", "free/mid/r/S2"))
# budgets
B = json.load(open(A + "budgets.json"))["budgets"]; over = 0; n = 0
for r in csv.DictReader(open(D + "table.csv")):
    p = r["name"].split("/")
    if p[0] in B and p[1] in B[p[0]]:
        n += 1; over += int(r["bytes"]) > B[p[0]][p[1]]
    if p[0] == "hand": print("hand bytes", r["bytes"], "budget mid", B["free"]["mid"])
print("allocations over their budget: %d of %d" % (over, n))
# production: which types get int4 (order q k v o gate up down per block)
T = ("q", "k", "v", "o", "gate", "up", "down"); cnt = lambda n: {t: int(sum(1 for i, v in enumerate(AL[n]["x"]) if v and T[i % 7] == t)) for t in T}
print("len x", len(AL["hand/mid/r"]["x"]), "hand", cnt("hand/mid/r")); print("free/mid S1", cnt("free/mid/r/S1")); print("prod/mid S1", cnt("prod/mid/r/S1"))
bad = [n for n in AL if n.startswith("prod") and (cnt(n)["k"] or cnt(n)["q"])]; print("prod allocations with int4 on q or k:", len(bad), bad[:3])
# randoms
for c in ("free", "prod"):
    for b in ("low", "mid", "high"):
        rn = [n for n in AL if n.startswith(f"{c}/{b}/r/") and n.split("/")[-1] not in ("S1", "S2", "S3", "S5A", "S5B", "S5mA", "S5mB")]
        m = np.array([kl(n).mean() for n in rn]); s1 = kl(f"{c}/{b}/r/S1").mean(); d2 = np.array([AL[n]["x"][2 * 7 + 6] for n in rn])
        print(f"{c}/{b} randoms {len(rn)} mean {m.mean():.4f} min {m.min():.4f} | S1 vs mean {100*(s1/m.mean()-1):+.1f} % | sets with down2 in Tetra: {int((d2==0).sum())}, S1 vs their mean {100*(s1/m[d2==0].mean()-1) if (d2==0).any() else float('nan'):+.1f} %", "| S1 down2:", AL[f"{c}/{b}/r/S1"]["x"][20], "S3 down2:", AL[f"{c}/{b}/r/S3"]["x"][20])
# ARC
a = np.load(D + "pilot_arc.npz"); akl = (np.exp(a["z0"]) * (a["z0"] - a["z"])).sum(-1).mean(1); AK = {str(k): i for i, k in enumerate(a["keys"])}
names = [n for n in AL if AL[n]["key"] in AK and AL[n]["key"] in K]; tk = np.array([kl(n).mean() for n in names]); ak = np.array([akl[AK[AL[n]["key"]]] for n in names])
rk = lambda v: np.argsort(np.argsort(v)); print("ARC 300: allocations %d, rank correlation text KL vs ARC KL %.2f, Pearson %.2f" % (len(names), np.corrcoef(rk(tk), rk(ak))[0, 1], np.corrcoef(tk, ak)[0, 1]), "| log-softmax check:", np.exp(a["z0"]).sum(-1)[:2].round(3))
bud = [i for i, n in enumerate(names) if not n.startswith("ref")]; print("  budgeted only: %d, rank %.2f" % (len(bud), np.corrcoef(rk(tk[bud]), rk(ak[bud]))[0, 1]))
f = np.load(D + "arc_full.npz"); fn = [str(x) for x in f["names"]]; P0 = np.exp(f["z0"]); fk = (P0[None] * (f["z0"][None] - f["z"])).sum(-1); ok = f["z"].argmax(-1) == f["ans"][None]
print("ARC full: original accuracy %.1f %%" % (100 * (f["z0"].argmax(-1) == f["ans"]).mean()))
BJ = g.integers(0, 1144, (10000, 1144)); h = fn.index("hand/mid/r")
for n in ("free/mid/r/S1", "free/high/r/S1", "free/high/r/S2", "prod/mid/r/S1", "prod/mid/3-option S1", "ref/allT", "ref/all4"):
    i = fn.index(n); v = fk[i][BJ].mean(1) / fk[h][BJ].mean(1) - 1; w = (ok[i][BJ].mean(1) - ok[h][BJ].mean(1)) * 100
    print(f"  {n:22s} ARC KL {fk[i].mean():.4f} vs hand {100*(fk[i].mean()/fk[h].mean()-1):+.0f} % [{np.percentile(100*v,2.5):+.0f}, {np.percentile(100*v,97.5):+.0f}] | acc {100*ok[i].mean():.1f} ({100*(ok[i].mean()-ok[h].mean()):+.1f} [{np.percentile(w,2.5):+.1f}, {np.percentile(w,97.5):+.1f}])")
print("  budgeted accuracies min/max: %.1f %.1f" % (100 * ok[3:].mean(1).min(), 100 * ok[3:].mean(1).max()))
# three options
m = np.load(D + "mixwriter.npz")
for k in m.files:
    c, b = k.split("_"); x = m[k][:, 0]; y = kl(f"{c}/{b}/r/S1"); v = x[BI].mean(1) / y[BI].mean(1) - 1
    print(f"3 options {k}: {x.mean():.4f}  vs S1 rounded {100*(x.mean()/y.mean()-1):+.1f} % [{np.percentile(100*v,2.5):+.1f}, {np.percentile(100*v,97.5):+.1f}]")
