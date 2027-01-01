"""compare_recon.py A B [BLOCKS]: saved tensors of two builds, one by one (recon, sink, channels, gauge) for blocks 0 to BLOCKS-1. CPU.
Exit 0 bit-identical, 3 largest relative difference below 1e-5, 1 above."""
import sys, numpy as np, torch
from pathlib import Path
from safetensors.torch import load_file
A, B, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 28
def rows(d):
    out = {}
    for L in range(n):
        out |= {f"recon/{k}": v for k, v in load_file(str(d / f"recon/block_{L:02d}.safetensors")).items()}
        for s in ("sink", "channels", "gauge"):
            f = d / s / f"{s}_{L:02d}.npz"
            if f.exists():
                z = np.load(f); out |= {f"{s}/{L:02d}.{k}": torch.from_numpy(np.asarray(z[k])) for k in z.files}
    return out
a, b = rows(A), rows(B); assert set(a) == set(b), sorted(set(a) ^ set(b)); worst, same = 0., 0
for k in a:
    if a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]): same += 1; continue
    r = float((a[k].double() - b[k].double()).abs().max() / b[k].double().abs().max().clamp_min(1e-300)); worst = max(worst, r); print(f"differs {k} {tuple(a[k].shape)} max relative {r:.3e}")
kinds = {s: sum(k.startswith(s) for k in a) for s in ("recon", "sink", "channels", "gauge")}
print(f"{same} of {len(a)} tensors bit-identical over blocks 0 to {n-1}, {kinds}; largest relative difference {worst:.3e}")
sys.exit(0 if same == len(a) else 3 if worst < 1e-5 else 1)
