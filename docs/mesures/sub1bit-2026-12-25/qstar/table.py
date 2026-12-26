"""table.py gate | all : reads grid/map.csv and the journal's maps."""
import csv, sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; J = H.parent / "ideas2/floor"
def load(p):
    if not p.exists(): return {}
    return {(int(r["block"]), r["candidate"]): (np.array([float(x) for x in r["kl_windows"].split()]), int(r["kept"]), float(r["bpw"])) for r in csv.DictReader(open(p))}
D = load(H / "grid/map.csv"); BL = [3, 9, 20, 26, 27]; TR, VA = slice(0, 16), slice(16, 32)
P = {"s1": 1, "tetrak3": .958, "tetrak7": 1.458, "s1.6": 1.6, "s2": 2, "s2x": 2, "tetra": 2, "s2.33": 2.33, "s2.67": 2.67, "s3": 3, "s4": 4}
SC = ["s1", "s1.6", "s2x", "s2.33", "s2.67", "s3", "s4"]; LA = ["tetrak3", "tetrak7", "tetra"]
def gate(budgets):
    bad = 0
    for b in budgets:
        for (L, c), (k, kept, _) in load(J / f"b{b}/map.csv").items():
            n = c if c.startswith("cut") else f"{b}:{c}"
            if (L, n) not in D or len(D[L, n][0]) != 32: continue   # validation-only rows have no train reading
            v = D[L, n]; assert v[1] == kept; r = v[0][TR].mean() / k.mean() - 1; bad += abs(r) > .03
            print(f"{b} block {L:2d} {c:8s} journal {k.mean():.5f} here {v[0][TR].mean():.5f} {r:+.2%}{'  OUT' if abs(r) > .03 else ''}")
    print("arms out of 3 %:", bad)
def line1(sl, arms, title):
    print(f"\n### Line 1, {title}\n| block | tie set at 1.0 | best at 0.5 | against T(1.0) | best at 1.5 | against T(1.0) | verdict |\n|---|---|---|---|---|---|---|"); nf = 0
    for L in BL:
        k = {(b, a): D[L, f"{b}:{a}"][0][sl] for b in ("0.5", "1.0", "1.5") for a in arms}; m = {q: v.mean() for q, v in k.items()}
        lo = min(m["1.0", a] for a in arms); T = [a for a in arms if m["1.0", a] <= 1.03 * lo]; out = []; fail = []
        for b in ("0.5", "1.5"):
            B = min(arms, key=lambda a: m[b, a]); t = min(T, key=lambda a: m[b, a]); g = m[b, t] / m[b, B] - 1; d = k[b, t] - k[b, B]
            same = P[B] in {P[a] for a in T}; f = not same and g > .03; se = d.std(ddof=1) / 4
            fail += [b] * f; ties = [a for a in arms if m[b, a] <= 1.03 * m[b, B]]
            out += [f"{B} (ties {', '.join(ties)})", "in" if B in T else f"best of T {t} +{g:.1%}, {d.mean() / se:.1f} se"]
        nf += bool(fail); print(f"| {L} | {', '.join(T)} | {' | '.join(out)} | {'FAILS at ' + ', '.join(fail) if fail else 'holds'} |")
    print(f"\nBlocks failing: {nf} of 5")
if sys.argv[1] == "gate": gate(["1.0"]); sys.exit()
for sl, nm in ((VA, "validation"), (TR, "train (journal's windows)")):
    print(f"\n## KL on 16 {nm} windows\n| block | b/w | " + " | ".join(LA + ["s1", "s1.6", "s2", "s2x"] + SC[3:]) + " |\n" + "|---" * 13 + "|")
    for L in BL:
        for b in ("0.5", "1.0", "1.5"): print(f"| {L} | {b} | " + " | ".join(f"{D[L, f'{b}:{a}'][0][sl].mean():.4f}" for a in LA + ["s1", "s1.6", "s2", "s2x"] + SC[3:]) + " |")
    line1(sl, LA + SC, f"all arms, {nm}"); line1(sl, SC, f"scalar arms, {nm}")
    line1(sl, ["s1", "s1.6", "s2"] + SC[3:], f"scalar arms with s2 for s2x, {nm}")
    print(f"\n### Lines 2 and 3, {nm}: ratios of KL\n| block | s1.6/s2x at .5, 1, 1.5 | tetrak7/tetra | s1/s2x | s3/s2x | excess s1: .5 over 1 | excess s3: .5 over 1, 1.5 over 1 |\n|---|---|---|---|---|---|---|")
    for L in BL:
        R = lambda a, c: [D[L, f"{b}:{a}"][0][sl].mean() / D[L, f"{b}:{c}"][0][sl].mean() for b in ("0.5", "1.0", "1.5")]
        r1, r3 = R("s1", "s2x"), R("s3", "s2x"); f = lambda v: ", ".join(f"{x:.3f}" for x in v)
        print(f"| {L} | {f(R('s1.6', 's2x'))} | {f(R('tetrak7', 'tetra'))} | {f(r1)} | {f(r3)} | {(r1[0] - 1) / (r1[1] - 1):.2f} | {(r3[0] - 1) / (r3[1] - 1):.2f}, {(r3[2] - 1) / (r3[1] - 1):.2f} |")
    print(f"\n### Quantization alone (every neuron), {nm}\n| block | s1 | " + " | ".join(F := ["s1.6", "s2", "s2.33", "s3", "s4", "tetra"]) + " | tetrak7 | tetrak3 |\n" + "|---" * 10 + "|")
    for L in BL: print(f"| {L} | " + " | ".join(f"{D[L, c][0][sl].mean():.4f}" for c in ["1.5:s1"] + [f"full:{a}" for a in F] + ["1.5:tetrak7", "1.5:tetrak3"]) + " |")
    print(f"\n### Deletion alone (kept: KL), {nm}")
    for L in BL: print(f"block {L}: " + ", ".join(f"{D[L, c][1]}: {D[L, c][0][sl].mean():.4f}" for c in sorted((c for l, c in D if l == L and c.startswith('cut')), key=lambda c: int(c[3:]))))
