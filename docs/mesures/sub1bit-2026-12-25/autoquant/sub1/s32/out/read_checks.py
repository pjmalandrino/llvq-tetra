"""Reads the CPU checks. Lot F values: stored results of arms already read, to judge the instrument only."""
import json, numpy as np
from pathlib import Path
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; B = H.parents[1]; g = json.loads((H / "smoke/gate.json").read_text())
m = {"uniform": B / "build/eval/HAND_s0.json", "alloc_X": B / "build/eval/X_s0.json", "alloc_S2": B / "build/eval/S2_s0.json", "S3_ROBUST": B / "build/eval/S3ROB_s0.json", "alloc_S3": B / "build/eval/S3_s0.json", "S2vo": B / "s3x/pilot/eval/S2vo.json", "PAIRvo": B / "s3x/pilot/eval/PAIRvo.json"}
R = []; n = [k for k in m if k in g]
for k in n: f = json.loads(m[k].read_text())["F"]; R.append((np.mean(g[k]["kl"]), f["kl"], np.mean(g[k]["top1"]), f["top1"]))
R = np.array(R); print("table          rehearsed KL (change)   F KL (change)   rehearsed top-1   F top-1")
for k, r in zip(n, R): print(f"{k:12s} {r[0]:.4f} ({r[0] - R[0, 0]:+.4f})   {r[1]:.4f} ({r[1] - R[0, 1]:+.4f})   {100 * r[2]:.2f}   {100 * r[3]:.2f}")
print("Spearman KL %.3f, top-1 %.3f; Pearson of KL changes %.3f; slope F change / rehearsed change %.2f" % (spearmanr(R[:, 0], R[:, 1])[0], spearmanr(R[:, 2], R[:, 3])[0], np.corrcoef(R[:, 0], R[:, 1])[0, 1], ((R[:, 0] - R[0, 0]) @ (R[:, 1] - R[0, 1])) / ((R[:, 0] - R[0, 0]) ** 2).sum()))
w = np.array([g[k]["kl"] for k in n]); print("KL change against uniform, window by window:"); [print(f"  {k:12s}", np.round(x - w[0], 3)) for k, x in zip(n, w)]
f = H / "smoke/restore.npz"
if f.exists():
    v = np.load(f)["restore"].mean(1); d = np.load(Path.home() / "llvq-sub1bit-runs/theory10/derive2/X/inplace.npz"); t = (d["base"].astype(float).mean(-1)[:, :1] - d["kl"].astype(float).mean(-1)[:, 0]).mean(0); s1 = np.load(B / "prices/s1.npz")["kl"][:, 1].mean(-1); Ls = np.load(B / "prices/L.npz")["L"].mean(2).ravel(); Rr = np.load(B / "prices/R.npz")["R"].mean(2).ravel(); k = np.arange(84) % 3
    print("RESTORE against TRUE: sums %.3f and %.3f" % (v.sum(), t.sum())); gi = np.random.default_rng(1).integers(0, 84, (4000, 84))
    for n, q in (("rehearsed", v), ("S1", s1), ("L of S3", Ls), ("R of HAND", Rr)): print(f"  {n:10s} Spearman %.3f [%.3f, %.3f] groups drawn; q+k %.2f, v+o %.2f, MLP %.2f" % (spearmanr(q, t)[0], *np.quantile([spearmanr(q[i], t[i])[0] for i in gi], [.025, .975]), *[spearmanr(q[k == j], t[k == j])[0] for j in range(3)]))
    print("  by block, MLP rehearsed", np.round(v[2::3], 3), "\n  by block, MLP TRUE     ", np.round(t[2::3], 3), "\n  by block, v+o rehearsed", np.round(v[1::3], 3), "\n  by block, v+o TRUE     ", np.round(t[1::3], 3))
