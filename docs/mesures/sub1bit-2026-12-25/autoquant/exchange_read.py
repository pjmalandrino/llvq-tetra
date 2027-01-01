"""AFTER the pilot: the law against the assembled measure on the exchanges themselves. KL change = additive delta + residual; the additive part is common, so residuals alone correlate by construction"""
import sys; sys.argv = ["x", "dev"]
from bench import *
L = json.load(open("d/run0/DECISIONS.json"))["log"]; z = np.load(D_ / "run0/prices.npz")["s3"]; P = np.stack([0 * z[0].T, z[0].T], -1)
for c in ("free", "prod"):
    pr, size, ok = view({"r": P}, "r", c); B = BUD[c]["mid"]; base, fo = opt.forced(pr, size, B - A.FIXED, ok, B // 1000); g = {(e["row"]): e["delta"] for e in fo}
    for rule in "AB":
        a, b = L[f"{c}/{rule}/law"], L[f"{c}/{rule}/measured"]; assert a["rows"] == b["rows"]; d = np.array([g[r] for r in a["rows"]]); u, v = d + a["residual"], d + b["residual"]; k = lambda x: np.argsort(np.argsort(x)); ex = np.argmax(abs(v))
        print(f"{c} {rule}: {len(d)} exchanges, measured KL change mean {v.mean():+.4f}, range {v.min():+.4f} to {v.max():+.4f}; correlation of law with measure {np.corrcoef(u,v)[0,1]:.2f}, rank {np.corrcoef(k(u),k(v))[0,1]:.2f}, same sign {np.mean(np.sign(u)==np.sign(v)):.2f}; additive price with measure {np.corrcoef(d,v)[0,1]:.2f}; without the largest, law {np.corrcoef(np.delete(u,ex),np.delete(v,ex))[0,1]:.2f}; mean |law - measure| {abs(u-v).mean():.4f}, mean |measure| {abs(v).mean():.4f}")
