"""table2.py : the frozen lines read on the 16 validation windows. Source: grid/map.csv."""
import csv, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; D = {}; K = {}
for r in csv.DictReader(open(H / "grid/map.csv")):
    k = np.array([float(x) for x in r["kl_windows"].split()]); D[int(r["block"]), r["candidate"]] = k[-16:]; K[int(r["block"]), r["candidate"]] = int(r["kept"])
BL = [L for L in (3, 9, 20, 26, 27) if (L, "full:s3") in D]; B = ("0.5", "1.0", "1.5")
P = {"s1": 1, "tetrak3": .958, "tetrak7": 1.458, "s1.6": 1.6, "s2": 2, "s2x": 2, "tetra": 2, "s2.33": 2.33, "s2.67": 2.67, "s3": 3, "s4": 4}
LA, SC = ["tetrak7", "tetra"], ["s1", "s1.6", "s2x", "s2.33", "s3"]
m = lambda L, c: D[L, c].mean() if (L, c) in D else np.nan
def tab(head, rows): print(f"\n### {head[0]}\n| " + " | ".join(head[1:]) + " |\n" + "|---" * (len(head) - 1) + "|"); [print("| " + " | ".join(map(str, r)) + " |") for r in rows]
A = LA + ["s1", "s1.6", "s2", "s2x", "s2.33", "s2.67", "s3", "s4"]
tab(["KL, 16 validation windows", "block", "b/w"] + A, [[L, b] + [f"{m(L, f'{b}:{a}'):.4f}" for a in A] for L in BL for b in B])
def line1(arms, title):
    rows, nf = [], 0
    for L in BL:
        k = lambda b, a: D[L, f"{b}:{a}"]; lo = min(k("1.0", a).mean() for a in arms); T = [a for a in arms if k("1.0", a).mean() <= 1.03 * lo]; row = [L, ", ".join(sorted(T, key=lambda a: k("1.0", a).mean()))]; fail = []
        for b in ("0.5", "1.5"):
            q = min(arms, key=lambda a: k(b, a).mean()); t = min(T, key=lambda a: k(b, a).mean()); d = k(b, t) - k(b, q); g = d.mean() / k(b, q).mean()
            if P[q] not in {P[a] for a in T} and g > .03: fail.append(b)
            row += [", ".join(sorted((a for a in arms if k(b, a).mean() <= 1.03 * k(b, q).mean()), key=lambda a: k(b, a).mean())), "in T" if q in T else f"{t} +{g:.1%} ({d.mean() / (d.std(ddof=1) / 4):.1f} se)"]
        nf += bool(fail); rows.append(row + ["FAILS at " + ", ".join(fail) if fail else "holds"])
    tab([f"Line 1, {title}: {nf} of {len(BL)} fail", "block", "T(1.0)", "tie set at 0.5 (best first)", "best of T against the best", "tie set at 1.5", "best of T against the best", "verdict"], rows)
line1(LA + SC, "all arms (primary)"); line1(SC, "scalar arms"); line1(LA, "lattice arms")
f = lambda v: ", ".join(f"{x:.3f}" for x in v); R = lambda L, a, c: np.array([m(L, f"{b}:{a}") / m(L, f"{b}:{c}") for b in B])
tab(["Lines 2 and 3: KL ratios at 0.5, 1.0, 1.5", "block", "s1.6/s2x", "tetrak7/tetra", "s2.33/s2x", "s1/s2x", "s3/s2x", "excess of s1, 0.5 over 1.0", "excess of s3, 0.5 and 1.5 over 1.0"],
    [[L, *(f(R(L, *p)) for p in (("s1.6", "s2x"), ("tetrak7", "tetra"), ("s2.33", "s2x"), ("s1", "s2x"), ("s3", "s2x"))),
      f"{(R(L, 's1', 's2x')[0] - 1) / (R(L, 's1', 's2x')[1] - 1):.2f}", ", ".join(f"{(R(L, 's3', 's2x')[i] - 1) / (R(L, 's3', 's2x')[1] - 1):.2f}" for i in (0, 2))] for L in BL])
def se(L, b, a, c):
    d = D[L, f"{b}:{a}"] - D[L, f"{b}:{c}"]; return f"{d.mean() / D[L, f'{b}:{c}'].mean():+.1%} ({d.mean() / (d.std(ddof=1) / 4):+.1f} se)"
tab(["Paired differences", "block", "b/w", "tetrak7 - tetra", "s1.6 - s2x", "s2.33 - s2x"], [[L, b, se(L, b, "tetrak7", "tetra"), se(L, b, "s1.6", "s2x"), se(L, b, "s2.33", "s2x")] for L in BL for b in B])
tab(["Deletion alone and quantization alone", "block", "cut 696", "cut 1488", "cut 2280", "all neurons tetra", "s2", "s3", "s1", "tetrak7"],
    [[L] + [f"{m(L, c):.4f}" for c in ("cut696", "cut1488", "cut2280", "full:tetra", "full:s2", "full:s3", "1.5:s1", "1.5:tetrak7")] for L in BL])
