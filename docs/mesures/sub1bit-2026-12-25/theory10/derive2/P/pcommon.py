"""Shared by draw.py, cut24.py, swap.py, read_p.py. No model is loaded here."""
import json, hashlib, sys
from pathlib import Path
import numpy as np
PD = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P"); RUNS = PD.parents[2]; TH = PD.parents[1]; ND = PD.parent / "N"
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
HERE = ("LINES.md", "pcommon.py", "draw.py", "cut24.py", "swap.py", "read_p.py", "run_p.sh", "lot.json", "quads.json")
OUTSIDE = (ND / "lot.json", TH / "frozen/frozen.py", TH / "curv/curv.py", TH / "interact/interact.py", TH / "interact/panels.json", TH / "interact/lots.json", TH / "interact/maps-A.pt")
def check_seal(top=PD):
    """refuses to run without LINES.md and SEAL.sha256, or if any listed file changed. A line of the seal is 'hash  path' (shasum -a 256)"""
    for f in ("LINES.md", "SEAL.sha256"):
        if not (top / f).exists(): raise SystemExit(f"NOT SEALED: {top / f} is missing")
    seal = {}
    for l in (top / "SEAL.sha256").read_text().splitlines():
        p = l.split()
        if len(p) == 2 and len(p[0]) == 64: seal[p[1]] = p[0]
    for f in [top / n for n in HERE] + list(OUTSIDE):
        k = f.name if f.parent == top else str(f)
        if seal.get(k) != sha(f): raise SystemExit(f"NOT SEALED: {k} is absent from SEAL.sha256 or changed")
def read_lot(grid, path, nw=16):
    """16 first-half windows of 2,048-token WikiText-2 TRAIN chunks, hash checked. grid: chunks x 2,048"""
    rec = json.loads(Path(path).read_text()); assert rec["split"] == "train"; x = grid[np.array(rec["chunks"])][:, :1024].astype(np.int64); assert hashlib.sha256(x.tobytes()).hexdigest() == rec["sha256"], "lot changed"; return x[:nw]
def skew(D_, seed, k):
    """D x D, S' = -S, S S = -I, Haar. The isotropic branch of N/dose.py, same generator: seeds 0 and 1 are N's s0 and s1"""
    g = np.random.default_rng([20261230, seed, k]); Q, r = np.linalg.qr(g.standard_normal((D_, D_))); Q = Q * np.sign(np.diag(r)); J = np.zeros((D_, D_)); h = D_ // 2; J[:h, h:] = np.eye(h); J[h:, :h] = -np.eye(h); return Q @ J @ Q.T
