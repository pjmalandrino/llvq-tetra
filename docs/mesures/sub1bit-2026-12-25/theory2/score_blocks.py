"""Reads pair_{q,s}.npy (single-source readability on the ORIGINAL stream) and prints, by source and depth, the KL one source adds and the share its
own next closed form takes back. No model needed."""
import sys
from pathlib import Path
import numpy as np
D = Path(__file__).parent
for w in sys.argv[1:] or ["q", "s"]:
    f = D / f"pair_{w}.npy"
    if not f.exists():
        continue
    r = np.load(f); n = len(r); c0 = r[:, 0]; k0 = r[:, 1:7].mean(1); tot = {}
    for nm, o in (("attn", 7), ("prev mlp", 21)):
        cb, ca, kb, ka = r[:, o], r[:, o + 1], r[:, o + 2:o + 8].mean(1), r[:, o + 8:o + 14].mean(1)
        for lab, i in [("block 0", slice(0, 1))] + [(f"{a}-{b - 1}", slice(a, b)) for a, b in ((1, n // 4), (n // 4, n // 2), (n // 2, 3 * n // 4), (3 * n // 4, n), (1, n))]:
            if nm != "attn" and lab == "block 0":
                continue
            add, rem = (kb - k0)[i].sum(), (kb - ka)[i].sum()
            print(w, f"{nm:8s} blocks {lab:7s} KL added {add:.4f} taken back {rem:.4f} ({rem / add:+.3f}) | L2 taken back {(cb - ca)[i].sum() / (cb - c0)[i].sum():.3f}")
