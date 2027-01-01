"""Every arm of work/gap/*/map.csv against the reference container of the same block (neurons coded for the MLP,
product coded for attention), paired over the 16 windows: difference in % of the reference and in standard errors."""
import csv
import math
from pathlib import Path

G = Path("/Users/pjmalandrino/llvq-sub1bit-runs/design2/A/work/gap")
rows = []
for f in sorted(G.glob("*/map.csv")):
    rows += [dict(r, src=f.parent.name) for r in csv.DictReader(open(f))]
by = {}
for r in rows:
    by.setdefault((r["src"][:3] == "q17", int(r["block"]), r["group"]), {})[(r["candidate"], r["kind"])] = r
for (big, L, g), d in sorted(by.items()):
    ref = d.get(("neurons" if g == "mlp" else "product", "coded"))
    if not ref:
        continue
    kr = [float(x) for x in ref["kl_windows"].split()]
    print(f"{"1.7B " if big else ""}block {L} {g}: reference KL {float(ref['kl']):.5f}, E {float(ref['E']):.4f}")
    for (c, k), r in sorted(d.items()):
        kw = [float(x) for x in r["kl_windows"].split()]
        dd = [a - b for a, b in zip(kw, kr)]
        m = sum(dd) / len(dd)
        se = math.sqrt(sum((x - m) ** 2 for x in dd) / (len(dd) - 1) / len(dd)) if any(dd) else 0
        print(f"   {c:8s} {k:6s} KL {float(r['kl']):.5f}  E {float(r['E']):.4f}  bpw {float(r['bpw']):.4f}  kept {r['kept']:>5s}  "
              f"vs ref {m / float(ref['kl']):+6.1%}  ({m / se if se else 0:+.1f} se)")
