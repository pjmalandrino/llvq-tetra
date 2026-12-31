import numpy as np, sys
rows = list(np.load("pairs_main.npy", allow_pickle=True)); KS = []; [KS.append(r["kind"]) for r in rows if r["kind"] not in KS]
r_ = lambda v: float(np.sqrt(np.mean(np.square(v)))) + 1e-300; OP = ["real", "A", "A neg", "A pos", "A skew"]; CT = ["all", "own", "up", "rest"]
def tab(k, net=None): return [r for r in rows if r["kind"] == k and r["net"] != net]
def pr(R, o, c): return np.array([[p[0][o][c], p[1][o][c]] for r in R for p in r["pairs"].values()])   # mean, size
br = lambda f, k: "%6.2f [%5.2f,%5.2f]" % (f(tab(k)), min(f(tab(k, n)) for n in range(10)), max(f(tab(k, n)) for n in range(10)))
print("80 quadruplets, 320 pairs a kind, centre node. Units 1e-3 nat. Brackets leave one net out. pairs are BARE (before gate signs)")
print("\n[1] quadruplet level\n%-9s %8s %8s %8s %8s | %s   %s" % ("kind", "rms F", "rms D", "size F", "size D", "coherence D", "coherence F"))
for k in KS:
    R = tab(k); f = lambda x, i: 1e3 * r_([r[x][i] for r in R]); print("%-9s %8.2f %8.2f %8.1f %8.1f | %s   %s" % (k, f("F", 0), f("D", 0), f("F", 1), f("D", 1), br(lambda R: r_([r["D"][0] for r in R]) / r_([r["D"][1] for r in R]), k), br(lambda R: r_([r["F"][0] for r in R]) / r_([r["F"][1] for r in R]), k)))
print("\n[2] pair level, real J_E: share of pairs with a NEGATIVE mean; signed mean over pairs / rms of pair means; rms mean / size (coherence)")
for k in KS: print("%-9s neg share %s | signed %s | coherence %s | mean %7.2f" % (k, br(lambda R: (pr(R, 0, 0)[:, 0] < 0).mean(), k), br(lambda R: pr(R, 0, 0)[:, 0].mean() / r_(pr(R, 0, 0)[:, 0]), k), br(lambda R: r_(pr(R, 0, 0)[:, 0]) / r_(pr(R, 0, 0)[:, 1]), k), 1e3 * pr(tab(k), 0, 0)[:, 0].mean()))
print("\n[3] split of the pair mean over the COTANGENT (real J_E): slope of each part on the total (parts sum to 1), share of negative means, coherence")
for k in KS:
    R = tab(k); t = pr(R, 0, 0)[:, 0]; print("%-9s" % k, " | ".join("%s slope %5.2f neg %.2f coh %.2f" % (CT[c], (pr(R, 0, c)[:, 0] * t).sum() / (t * t).sum(), (pr(R, 0, c)[:, 0] < 0).mean(), r_(pr(R, 0, c)[:, 0]) / r_(pr(R, 0, c)[:, 1])) for c in (1, 2, 3)))
print("\n[4] split over the OPERATOR (all cotangent): slope on the A term's mean (neg + pos + skew = 1), coherence; and A against the real term")
for k in KS:
    R = tab(k); t = pr(R, 1, 0)[:, 0]; y = pr(R, 0, 0)[:, 0]; print("%-9s" % k, " | ".join("%s slope %5.2f coh %.2f size/|A| %.2f" % (OP[o], (pr(R, o, 0)[:, 0] * t).sum() / (t * t).sum(), r_(pr(R, o, 0)[:, 0]) / r_(pr(R, o, 0)[:, 1]), r_(pr(R, o, 0)[:, 1]) / r_(pr(R, 1, 0)[:, 1])) for o in (2, 3, 4)), "| A vs real: R1 %.2f rms ratio %.2f coh %.2f" % (1 - ((y - t) ** 2).sum() / (y * y).sum(), r_(t) / r_(y), r_(t) / r_(pr(R, 1, 0)[:, 1])))
print("\n[5] descriptors of the coded groups (medians over 80 groups)")
D = {k: [d for r in {r["net"]: r for r in tab(k)}.values() for d in r["desc"]] for k in KS}; cols = ["neg", "pos", "skew", "normA", "cosF", "cosH", "hneg", "hpos", "R2", "evmin", "evmax"]
print("%-9s" % "kind", *["%7s" % c for c in cols])
for k in KS: print("%-9s" % k, *["%7.2f" % np.median([d[c] for d in D[k]]) for c in cols])
rk = lambda v: np.argsort(np.argsort(v)).astype(float); sp = lambda x, y: np.corrcoef(rk(x), rk(y))[0, 1]
print("\n[6] does a descriptor RANK the coherence of DIRECT?")
cD = {(k, n): r_([r["D"][0] for r in tab(k) if r["net"] == n]) / r_([r["D"][1] for r in tab(k) if r["net"] == n]) for k in KS for n in range(10)}
X = {}
for c in cols:
    for k in KS:
        for n in range(10): X[c, k, n] = np.mean([d[c] for d in next(r for r in tab(k) if r["net"] == n)["desc"]])
X.update({("|cosH|", k, n): abs(X["cosH", k, n]) for k in KS for n in range(10)}); X.update({("|cosF|", k, n): abs(X["cosF", k, n]) for k in KS for n in range(10)}); X.update({("neg+pos-.5", k, n): X["neg", k, n] + X["pos", k, n] for k in KS for n in range(10)}); X.update({("max(neg,pos)", k, n): max(X["neg", k, n], X["pos", k, n]) for k in KS for n in range(10)})
for c in ("neg", "max(neg,pos)", "neg+pos-.5", "|cosF|", "|cosH|", "R2", "normA"):
    a = [np.mean([X[c, k, n] for n in range(10)]) for k in KS]; b = [np.mean([cD[k, n] for n in range(10)]) for k in KS]; w = [sp([X[c, k, n] for n in range(10)], [cD[k, n] for n in range(10)]) for k in KS]
    print("  %-13s across %d kinds: spearman %+.2f | across nets inside a kind: median %+.2f, range [%+.2f, %+.2f]" % (c, len(KS), sp(a, b), np.median(w), min(w), max(w)))
print("  pair level inside a kind: spearman of the downstream group's neg share with the pair's coherence |mean|/size, then of the upstream group's cosH")
for k in KS:
    R = tab(k); x, u, y = [], [], []
    for r in R:
        for (j, l), p in r["pairs"].items(): x.append(r["desc"][l]["neg"]); u.append(-r["desc"][j]["cosH"]); y.append(abs(p[0][0][0]) / p[1][0][0])
    print("   %-9s %+.2f  %+.2f" % (k, sp(np.array(x), np.array(y)), sp(np.array(u), np.array(y))))
