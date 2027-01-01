"""Prices and clocks of two output folders, cell by cell. usage: compare.py A B   ('stored' = prices/)"""
import sys, re, numpy as np
from pathlib import Path
S = Path.home() / "llvq-sub1bit-runs/autoquant/sub1/prices"; A, B = (S if x == "stored" else Path(x) for x in sys.argv[1:3]); worst = 0.
for f in sorted((A / "blocks").glob("*.npz")):
    if not (B / "blocks" / f.name).exists(): continue
    a, b = np.load(f), np.load(B / "blocks" / f.name); cells = [k for k in a.files if k in b.files and k[:2] in ("qk", "vo", "ml") and a[k].ndim]; out = []
    for k in cells:
        n = min(len(a[k]), len(b[k])); x, y = a[k][:n], b[k][:n]; assert a[f"bits_{k}"] == b[f"bits_{k}"]; out.append((k, x.mean(), y.mean(), y.mean() / x.mean() - 1, np.abs(y / x - 1).max(), bool((x == y).all())))
    import safetensors.numpy as sn
    ca, cb = (sn.load_file(str(D / "cells" / (f.stem + ".safetensors"))) for D in (A, B)); same = {k: float((ca[k] == cb[k]).mean()) for k in ca if k in cb}
    print(f.stem, "| codes equal at the hand level (share of entries):", {k: round(v, 5) for k, v in same.items()})
    for k, x, y, r, w, e in out: print(f"   {k} {x:.7f} {y:.7f} mean {r:+.3%}, worst window {w:.3%}{', bit for bit' if e else ''}"); worst = max(worst, abs(r))
print(f"worst difference of a price {worst:.4%}")
for D in (A, B):
    for f in sorted(D.glob("log_*.txt")):
        for L, s in re.findall(r"block (\d+) .*?\}[,]? ([\d.]+) s", f.read_text()): print(f"{D.name or D} {f.stem[4:]} block {L}: {s} s")
