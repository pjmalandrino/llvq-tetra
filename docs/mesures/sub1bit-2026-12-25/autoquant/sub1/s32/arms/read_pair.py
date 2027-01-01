"""Reader of one arm against references, by file path. usage: read_pair.py LABEL=FILE.npz REFLABEL=FILE.npz [REFLABEL=FILE.npz ...]
Reads only the per-window arrays written by eval_lots.py. Bootstrap 20,000 draws paired by window, fixed seed; t interval beside it."""
import numpy as np, math, sys
Z = {a.split("=")[0]: np.load(a.split("=")[1]) for a in sys.argv[1:]}; name = list(Z)[0]; rng = np.random.default_rng(20270101)
print("arm          V20_ppl |  F_kl    F_ppl   F_top1 |  C4_kl   C4_top1 | arc_kl  arc_acc")
for k, z in Z.items():
    print(f"{k:12s} {math.exp(z['V20_ce'].mean()):7.3f} | {z['F_kl'].mean():.5f} {math.exp(z['F_ce'].mean()):7.3f} {100*z['F_top1'].mean():6.2f} | "
          f"{z['C4_kl'].mean():.5f} {100*z['C4_top1'].mean():6.2f} | {z['arc_kl'].mean():.4f} {z['arc_correct'].mean():.3f}")
for r in list(Z)[1:]:
    for key, sc in (("F_kl", 1), ("F_top1", 100), ("C4_kl", 1), ("C4_top1", 100), ("V20_kl", 1)):
        d = (Z[name][key] - Z[r][key]) * sc; n = len(d); m = d[rng.integers(0, n, (20000, n))].mean(1); se = d.std(ddof=1) / math.sqrt(n); q = 2.0167 if n == 44 else 2.093
        print(f"{name}-{r:10s} {key:8s} {d.mean():+.5f} boot [{np.quantile(m,.025):+.5f}, {np.quantile(m,.975):+.5f}] t [{d.mean()-q*se:+.5f}, {d.mean()+q*se:+.5f}] lower on {int((d<0).sum())}/{n}")
