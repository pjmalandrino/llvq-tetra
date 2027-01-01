"""Reader of the trained S3ROB arm (lines T1 to T5 of LINES.md). Reads only per-window arrays written by eval_lots.py.
Bootstrap 20,000 draws paired by window, fixed seed. Written and hashed before the arm's evaluation exists."""
import numpy as np, math, os
S = os.path.expanduser("~/llvq-sub1bit-runs/autoquant/sub1/")
P = {"HANDT": S + "train/eval/HANDT_s0.npz", "HANDT_g": S + "train/eval/HANDT_s0_g2048.npz", "S3ROBT": S + "train/eval/S3ROB_s0.npz",
     "S3ROBT_g": S + "train/eval/S3ROB_s0_g2048.npz", "HANDL4_g": S + "train/eval-l4/HANDL4_s0_g2048.npz", "S2L4_g": S + "train/eval-l4/S2L4_s0_g2048.npz",
     "HANDL4": S + "train/eval-l4/HANDL4_s0.npz", "S2L4": S + "train/eval-l4/S2L4_s0.npz",
     "HAND0": S + "build/eval/HAND_s0.npz", "S20": S + "build/eval/S2_s0.npz", "S3ROB0": S + "build/eval/S3ROB_s0.npz"}
Z = {k: np.load(p) for k, p in P.items() if os.path.exists(p)}
rng = np.random.default_rng(20270101)
def boot(d, n=20000):
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1); return d.mean(), np.quantile(m, .025), np.quantile(m, .975)
print("arm        V20_ppl |  F_kl    F_ppl   F_top1 |  C4_kl   C4_top1 | arc_kl  arc_acc")
for k, z in Z.items():
    print(f"{k:9s} {math.exp(z['V20_ce'].mean()):8.4f} | {z['F_kl'].mean():.5f} {math.exp(z['F_ce'].mean()):7.3f} {100*z['F_top1'].mean():6.2f} | "
          f"{z['C4_kl'].mean():.5f} {100*z['C4_top1'].mean():6.2f} | {z['arc_kl'].mean():.4f} {z['arc_correct'].mean():.3f}")
def diff(a, b, key, sc=1):
    d = (Z[a][key] - Z[b][key]) * sc; m, lo, hi = boot(d); print(f"{a}-{b} {key:7s} {m:+.5f} [{lo:+.5f}, {hi:+.5f}] lower on {int((d<0).sum())}/{len(d)}"); return m, lo, hi
if "S3ROBT_g" in Z and "HANDT_g" in Z:
    v = lambda ok: "HOLDS" if ok else "FAILS"
    m, lo, hi = diff("S3ROBT_g", "HANDT_g", "F_kl"); print("T1", v(hi < 0))
    k = Z["S3ROBT_g"]["F_kl"].mean(); print(f"T2 {v(k <= .5718)}  F KL {k:.5f} against .5718")
    m3, lo, hi = diff("S3ROBT_g", "S2L4_g", "F_kl"); print("T3", v(hi < 0))
    m, lo, hi = diff("S3ROBT_g", "HANDT_g", "C4_kl"); print("T4", v(hi < 0))
    m, lo, hi = diff("S3ROBT_g", "HANDT_g", "F_top1", 100); print("T5", v(lo > 0))
    for a, b, key, sc in (("S3ROBT_g", "S2L4_g", "F_top1", 100), ("S3ROBT_g", "S2L4_g", "C4_kl", 1), ("S3ROBT_g", "S2L4_g", "C4_top1", 100), ("S3ROBT_g", "HANDT_g", "V20_kl", 1),
                          ("S3ROBT_g", "S2L4_g", "V20_kl", 1), ("HANDT_g", "HANDL4_g", "F_kl", 1), ("S3ROBT", "HANDT", "F_kl", 1), ("S3ROBT", "S2L4", "F_kl", 1)): diff(a, b, key, sc)
    kept = (Z["HANDT_g"]["F_kl"].mean() - k) / (Z["HAND0"]["F_kl"].mean() - Z["S3ROB0"]["F_kl"].mean())
    keptS2 = (Z["HANDL4_g"]["F_kl"].mean() - Z["S2L4_g"]["F_kl"].mean()) / (Z["HAND0"]["F_kl"].mean() - Z["S20"]["F_kl"].mean())
    print(f"share of the untrained gain kept: S3ROB (Mac) {kept:.3f}, S2 (L4) {keptS2:.3f}")
