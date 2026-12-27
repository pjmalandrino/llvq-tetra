"""Descriptive readings from blocks/*.json, chosen AFTER the results were seen. No verdict rests on them."""
import json, numpy as np
from pathlib import Path
B = [json.loads(p.read_text()) for p in sorted((Path(__file__).parent / "blocks").glob("b*.json"))]
Q = [[], [], [], []]; it = []; real = []; ex = []; first = []
for b in B:
    s = np.array(b["switch"]); a = b["arms"]; o = np.argsort(s[:, 1]); 
    for j, c in enumerate(np.array_split(o, 4)): Q[j] += list(s[c, 2] < 0)
    A = a["A"]["held"]; it.append(s[:, 2].sum() / A); real.append(a["S"]["held"] / A - 1)
    d = np.array(b["dist"]["gate"]) / 2 + np.array(b["dist"]["up"]) / 2; y = np.array([a[k]["held_windows"] for k in ("A", "D1", "D10")]) / a["A"]["held_windows"]
    ex.append(-np.polyfit(d, y, 1)[0] * d[0]); 
print("S3 rate by quarter of the fit gain within a block, largest first:", [round(float(np.mean(q)), 3) for q in Q])
print("sum of the single held-out changes / A: median", np.median(it), "; the joint selection:", np.median(real))
print("straight line of the held-out loss against distortion (A, D1, D10), read at distortion 0, change against A: median", np.median(ex), "range", min(ex), max(ex))
print("distortion D1, D10 over A, median of gate and up:", [np.median([b["dist"][t][i] for b in B for t in ("gate", "up")]) for i in (1, 2)])
for b in B[:2]: a = b["arms"]; print("block", b["L"], "token term only, change against A:", {k: round(a[k]["held_windows"] / a["A"]["held_windows"] - 1, 5) for k in ("S", "P", "D1", "D10", "R")}, "A", a["A"]["held_windows"])
print("S3 without blocks 0 and 1:", np.mean([j[2] < 0 for b in B[2:] for j in b["switch"]]), "| recipe ridge by block, A:", [b["arms"]["A"]["ridge"] for b in B])
print("share of S's fit gain seen held out, medians:", np.median([1 - b["arms"]["S"]["held_windows"] / b["arms"]["A"]["held_windows"] for b in B]) / np.median([1 - b["arms"]["S"]["cal"] / b["arms"]["A"]["cal"] for b in B]))
print("rows of my .01 call equal to the state's, min gate, up:", min(b["same01"]["gate"] for b in B), min(b["same01"]["up"] for b in B), "| largest sweep drift", max(b["sweep_drift"] for b in B), "| cond", min(b["cond"] for b in B), max(b["cond"] for b in B))
