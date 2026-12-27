"""Pre-run look at G4, on a state that is NOT an arm: K1's U after its global stage (CR_b1.0_s0_g512), CPU, 4 validation
windows. Its gate and up errors E (kept rows, times the norm gains) are given the ROT and SIGc shapes of recipe_geom2.py;
R does not depend on the scale, so no distortion match is needed. SIGc's covariance is read on that run's own stream
(input of post_attention_layernorm, centred, position 0 out), as the coder would see it. Same h and d as g4.py."""
import sys
from pathlib import Path
sys.argv = [sys.argv[0], "--u", str(Path.home() / "llvq-sub1bit-runs/CR_b1.0_s0_g512"), "--arm", "x=x", "--out", "/dev/null"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g4
import numpy as np, torch
from safetensors.torch import load_file
torch.set_num_threads(4)
run = Path.home() / "llvq-sub1bit-runs/CR_b1.0_s0_g512"
windows = g4.sb.grid(g4.sb.split_ids(g4.MODEL, g4.REV, "validation", Path.home() / "llvq-sub1bit-runs/cache"), 2048)[:4]
orig = g4.load()
W0 = {(L, t): getattr(b.mlp, f"{t}_proj").weight.detach().double() for L, b in enumerate(orig.layers) for t in ("gate", "up")}
h = g4.mids(orig, windows)
del orig
u = g4.load(run)
s = g4.mids(u, windows)
del u
Q = torch.from_numpy(g4.g1.rotation(1024))
rows = []
for L in range(1, len(h)):
    p = load_file(str(run / "recon" / f"block_{L:02d}.safetensors"))
    gain = p[f"layers.{L}.post_attention_layernorm.weight"].double()
    H, X = h[L].double(), s[L].double()
    D = X - H
    hh, dd = H.square().sum(-1), D.square().sum(-1)
    # SIGc basis on this run's stream, in the coordinates the coder sees: the normed input is x * rsqrt(mean x^2) * gain;
    # the covariance of the normed input.
    Z = X * torch.rsqrt(X.square().mean(-1, keepdim=True) + 1e-6) * gain
    mu = Z.mean(0)
    C = (Z - mu).T @ (Z - mu) / len(Z)
    ev, U = torch.linalg.eigh(C)
    ev, U = ev.flip(0), U.flip(1)
    k = int(np.searchsorted((ev.cumsum(0) / ev.sum()).numpy(), 0.5)) + 1
    uu = mu / mu.norm()
    V, sv, _ = torch.linalg.svd(U[:, :k] - torch.outer(uu, uu @ U[:, :k]), full_matrices=False)
    V = V[:, sv > 1e-8]
    mean_share = float((H @ (uu / gain) / (uu / gain).norm()).square().sum() / hh.sum())
    for t in ("gate", "up"):
        W = p[f"layers.{L}.mlp.{t}_proj.weight"].double()
        kept = W.abs().sum(1) > 0
        e = (W - W0[L, t])[kept]                 # error in the coder's coordinates (input = normed stream)
        r = {}
        for arm, ee in (("U", e), ("ROT", e @ Q), ("SIGc", e @ V @ V.T)):
            E = ee * gain
            lh, ld = (H @ E.T).square().sum(-1) / hh, (D @ E.T).square().sum(-1) / dd
            r[arm] = float((ld / lh).median())
        rows.append((L, t, k, r["U"], r["ROT"], r["SIGc"]))
    if L % 9 == 0:
        print(L, rows[-1], f"k {k}", flush=True)
R = np.array([x[3:] for x in rows])
print("median R over 54 cells, U ROT SIGc:", np.round(np.median(R, 0), 4), "quartiles", np.round(np.quantile(R, [.25, .75], 0), 3).tolist())
print("cells with SIGc < ROT < U:", int(((R[:, 2] < R[:, 1]) & (R[:, 1] < R[:, 0])).sum()), "of", len(R),
      "; ROT in [.8, 1.25]:", int(((R[:, 1] >= .8) & (R[:, 1] <= 1.25)).sum()))
print("SIGc k by block (gate):", [x[2] for x in rows if x[1] == "gate"])
