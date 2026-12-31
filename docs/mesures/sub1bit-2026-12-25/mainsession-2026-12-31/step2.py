"""Main session's reading of step 2 (prereg sub1bit-step2-2026-12-31): HAND against S2, both trained on one L4, read on the Mac. Paired bootstrap over windows, 5,000 draws."""
import numpy as np, json
E = "/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/train/eval-l4/"; Z0 = "/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/build/eval/"
ld = lambda p: np.load(p); g = np.random.default_rng(20261231)
def br(d): i = g.integers(0, len(d), (5000, len(d))); m = d[i].mean(1); return d.mean(), *np.percentile(m, [2.5, 97.5])
A = {"zero (Mac)": (ld(Z0 + "HAND_s0.npz"), ld(Z0 + "S2_s0.npz")), "block (L4)": (ld(E + "HANDL4_s0.npz"), ld(E + "S2L4_s0.npz")), "global (L4)": (ld(E + "HANDL4_s0_g2048.npz"), ld(E + "S2L4_s0_g2048.npz"))}
G = {}
for lot in ("F", "V20", "C4"):
    print("==", lot)
    for st, (h, s) in A.items():
        d = h[lot + "_ce"] - s[lot + "_ce"]; m, lo, hi = br(d); G[lot, st] = (m, lo, hi, d)
        k = h[lot + "_kl"] - s[lot + "_kl"]; km, klo, khi = br(k); t = s[lot + "_top1"] - h[lot + "_top1"]; tm, tlo, thi = br(t)
        print(f"  {st:12} ppl HAND {np.exp(h[lot+'_ce'].mean()):7.3f} S2 {np.exp(s[lot+'_ce'].mean()):7.3f} | g = NLL(HAND) - NLL(S2) {m:+.4f} [{lo:+.4f}, {hi:+.4f}], S2 better on {(d>0).sum()}/{len(d)} | KL {h[lot+'_kl'].mean():.4f} / {s[lot+'_kl'].mean():.4f}, gain {km:+.4f} [{klo:+.4f}, {khi:+.4f}] | top-1 {100*h[lot+'_top1'].mean():.2f} / {100*s[lot+'_top1'].mean():.2f} %, {100*tm:+.2f} [{100*tlo:+.2f}, {100*thi:+.2f}]")
g0 = G["F", "zero (Mac)"][0]
for st in ("block (L4)", "global (L4)"):
    m, lo, hi, _ = G["F", st]; print(f"T3 fraction kept on F, {st}: {m/g0:.3f} [{lo/g0:.3f}, {hi/g0:.3f}] with g_0 = {g0:.4f} fixed (Mac)")
for st, (h, s) in A.items():
    ex = lambda z: z["F_ce"].mean() - z["F_ce0"].mean(); print(f"excess loss on F, {st}: HAND {ex(h):.4f} S2 {ex(s):.4f}")
hz, hg = A["zero (Mac)"][0], A["global (L4)"][0]; r = (hg["F_ce"].mean() - hg["F_ce0"].mean()) / (hz["F_ce"].mean() - hz["F_ce0"].mean()); print(f"HAND's own ratio final / zero-step excess on F: {r:.3f} (the proportional law's fraction)")
print("== ARC")
for st, (h, s) in A.items():
    d = s["arc_kl"] - h["arc_kl"]; m, lo, hi = br(d); print(f"  {st:12} letter KL HAND {h['arc_kl'].mean():.4f} S2 {s['arc_kl'].mean():.4f}, S2 - HAND {m:+.4f} [{lo:+.4f}, {hi:+.4f}] | accuracy {100*h['arc_correct'].mean():.1f} / {100*s['arc_correct'].mean():.1f} %")
