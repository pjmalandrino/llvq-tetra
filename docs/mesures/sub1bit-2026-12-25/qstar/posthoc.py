"""Post hoc, not frozen: optimum of a parabola of ln KL in ln q through s1.6, s2x, s2.33, s3; bootstrap over the 16 windows. And the equal-bits correction."""
import numpy as np, contextlib, io
with contextlib.redirect_stdout(io.StringIO()): from table2 import D, BL
q = np.log([1.6, 2, 2.33, 3]); A = ["s1.6", "s2x", "s2.33", "s3"]; rng = np.random.default_rng(0)
def opt(k):
    a, b, _ = np.polyfit(q, np.log(k), 2); return np.exp(-b / 2 / a) if a > 0 else np.nan
for L in BL:
    o = []
    for b in ("0.5", "1.0", "1.5"):
        X = np.stack([D[L, f"{b}:{a}"] for a in A]); bs = [opt(X[:, rng.integers(0, 16, 16)].mean(1)) for _ in range(2000)]
        o.append(f"{b}: {opt(X.mean(1)):.2f} [{np.nanpercentile(bs, 5):.2f}, {np.nanpercentile(bs, 95):.2f}]")
    t, k7 = (D[L, f"0.5:{a}"].mean() for a in ("tetra", "tetrak7")); el = np.log(t / D[L, "1.0:tetra"].mean()) / np.log(.9825 / .4605)
    print(f"block {L}: q* {'; '.join(o)} | tetra over tetrak7 at 0.5: {t / k7 - 1:+.1%}, at equal bits {t * (.4605 / .4643) ** el / k7 - 1:+.1%}")
