"""Main session's table of the sub-1-bit arms from build/eval/*.npz. Paired bootstrap over windows (questions for ARC), 5,000 draws.
usage: arms.py NAME...   (first = reference, default HAND S2 S3 X)"""
import numpy as np, json, sys, os
E = "/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/build/eval/"
names = sys.argv[1:] or ["HAND", "S2", "S3", "X"]; names = [n for n in names if os.path.exists(E + n + "_s0.npz")]
Z = {n: np.load(E + n + "_s0.npz") for n in names}; J = {n: json.load(open(E + n + "_s0.json")) for n in names}
if len(sys.argv) < 2: print({k: Z[names[0]][k].shape for k in Z[names[0]].files})
g = np.random.default_rng(20261231)
def win(x): x = np.asarray(x, float); return x.reshape(len(x), -1).mean(1)
def br(d): i = g.integers(0, len(d), (5000, len(d))); m = d[i].mean(1); return d.mean(), *np.percentile(m, [2.5, 97.5])
def row(lab, key, f=lambda x: x, fmt="%.4f"):
    v = {n: win(Z[n][key]) for n in names}; s = f"{lab:14}" + "".join(f"  {n} " + fmt % f(v[n].mean()) for n in names); print(s)
    for a in names[1:]:
        for b in names:
            if b == a or names.index(b) > names.index(a): continue
            m, lo, hi = br(v[a] - v[b]); print(f"      {a} - {b}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  better on {(v[a] < v[b]).sum()}/{len(v[a])}" + ("  SEPARATED" if lo > 0 or hi < 0 else ""))
for lot in ("F", "V20", "C4"):
    print("==", lot); row(lot + " KL", lot + "_kl"); row(lot + " ppl", lot + "_ce", np.exp, "%.3f"); row(lot + " top-1 %", lot + "_top1", lambda x: 100 * x, "%.2f")
print("== ARC"); row("ARC letter KL", "arc_kl"); row("ARC acc %", "arc_correct", lambda x: 100 * x, "%.1f")
for n in names: print(n, {k: J[n][k] for k in J[n] if any(t in k.lower() for t in ("bit", "second", "time", "bpw"))})
