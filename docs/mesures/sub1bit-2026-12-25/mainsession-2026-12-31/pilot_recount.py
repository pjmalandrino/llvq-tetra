"""Independent recount of the S3.x v+o pilot (journal point 424). Reads only the per-window arrays the sealed
evaluation wrote; no model, no lot. Different code from read_pilot.py: own bootstrap, own seed, plus a t interval
and a sign count."""
import numpy as np, math
R = "/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/"
P = {"S2vo": R + "s3x/pilot/eval/S2vo.npz", "PAIRvo": R + "s3x/pilot/eval/PAIRvo.npz",
     "HAND": R + "build/eval/HAND_s0.npz", "S2": R + "build/eval/S2_s0.npz"}
Z = {k: np.load(v) for k, v in P.items()}
rng = np.random.default_rng(20261231)
def boot(d, n=20000):
    i = rng.integers(0, len(d), (n, len(d))); m = d[i].mean(1)
    return d.mean(), np.quantile(m, .025), np.quantile(m, .975)
def tint(d):
    s = d.std(ddof=1) / math.sqrt(len(d)); return d.mean() - 2.0167 * s, d.mean() + 2.0167 * s  # t(43, .975)
print("arm       F_kl     F_top1   F_ce     F_ppl    V20_kl   V20_ppl")
for k, z in Z.items():
    v = [z["F_kl"].mean(), z["F_top1"].mean(), z["F_ce"].mean(), math.exp(z["F_ce"].mean())]
    v += [z["V20_kl"].mean(), math.exp(z["V20_ce"].mean())] if "V20_kl" in z.files else [float("nan")] * 2
    print(f"{k:8s} " + " ".join(f"{x:8.4f}" for x in v))
for a, b in (("PAIRvo", "S2vo"), ("PAIRvo", "HAND"), ("S2vo", "HAND"), ("PAIRvo", "S2"), ("S2vo", "S2")):
    for key in ("F_kl", "F_top1", "F_ce"):
        d = Z[a][key] - Z[b][key]; m, lo, hi = boot(d); tl, th = tint(d)
        print(f"{a}-{b} {key:7s} {m:+.4f} boot [{lo:+.4f}, {hi:+.4f}] t [{tl:+.4f}, {th:+.4f}] neg {int((d<0).sum())}/44")
if "V20_kl" in Z["S2vo"].files:
    d = Z["PAIRvo"]["V20_kl"] - Z["S2vo"]["V20_kl"]; m, lo, hi = boot(d)
    print(f"PAIRvo-S2vo V20_kl {m:+.4f} boot [{lo:+.4f}, {hi:+.4f}] neg {int((d<0).sum())}/20  (V20 is the builder's gate lot, reported only)")
g_vo = (Z["S2vo"]["F_kl"] - Z["HAND"]["F_kl"]).mean(); g_all = (Z["S2"]["F_kl"] - Z["HAND"]["F_kl"]).mean()
print(f"share of S2's gain over HAND that the v+o menu alone gives: {g_vo/g_all:.3f}  ({g_vo:+.4f} of {g_all:+.4f})")
