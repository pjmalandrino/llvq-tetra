"""Tables of RESULTS.md from blocks/*.json. Writes per_block.csv, prints the medians, the lines and the markdown table."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, binomtest
H = Path(__file__).resolve().parent; B = [json.loads(p.read_text()) for p in sorted((H / "blocks").glob("b*.json"))]; n = len(B)
arms = ["A", "S", "D1", "D10", "P", "R", "Sr"]; keys = ["held", "cal", "held_windows", "held_recipe", "cal_recipe", "held_before", "cal_before"]
v = {k: {a: np.array([b["arms"][a][k] for b in B]) for a in arms} for k in keys}
rows = []
for b in B:
    s = np.array(b["sel"]); sw = np.array([j[2] for j in b["switch"]]); r = {"block": b["L"], "differ": (s != 0).mean()}
    r |= {f"S_picks_{d}": int((s == i).sum()) for i, d in enumerate(("0.01", "1", "10"))} | {f"P_picks_{d}": b["arms"]["P"]["counts"][i] for i, d in enumerate(("0.01", "1", "10"))}
    r |= {"S3_rate": (sw < 0).mean(), "S3_n": len(sw), "S3_sum_of_single_changes": sw.sum(), "damage": b["damage"], "stream_drift": b["drift_stream"], "cond": b["cond"],
          "dist_gate_1": b["dist"]["gate"][1], "dist_gate_10": b["dist"]["gate"][2], "dist_up_1": b["dist"]["up"][1], "dist_up_10": b["dist"]["up"][2]}
    for k in keys:
        for a in arms: r[f"{k}_{a}"] = b["arms"][a][k]
    for a in arms: r[f"ridge_{a}"] = b["arms"][a]["ridge"]
    rows.append(r)
w = csv.DictWriter(open(H / "per_block.csv", "w", newline=""), rows[0].keys()); w.writeheader(); w.writerows(rows)
q = lambda x: f"median {np.median(x):+.4f} (min {x.min():+.4f}, max {x.max():+.4f}; below 0 in {(x < 0).sum()} of {n})"
print(n, "blocks"); d = np.array([r["differ"] for r in rows]); print("S1 share differing: median", np.median(d), d.min(), d.max())
print("S picks, total", [sum(r[f"S_picks_{x}"] for r in rows) for x in ("0.01", "1", "10")], "P picks", [sum(r[f"P_picks_{x}"] for r in rows) for x in ("0.01", "1", "10")])
for k in keys:
    for a in arms[1:]: print(f"{k:13s} {a:3s} against A: {q(v[k][a] / v[k]['A'] - 1)}; mean {np.mean(v[k][a] / v[k]['A'] - 1):+.4f}")
    print(f"{k:13s} S against P: {q(v[k]['S'] / v[k]['P'] - 1)}"); print(f"{k:13s} S against best D: {q(v[k]['S'] / np.minimum(v[k]['D1'], v[k]['D10']) - 1)}")
    print(f"{k:13s} S against R: {q(v[k]['S'] / v[k]['R'] - 1)} | P against R: {q(v[k]['P'] / v[k]['R'] - 1)}")
allsw = np.concatenate([[j[2] for j in b["switch"]] for b in B]); ok = int((allsw < 0).sum()); ci = binomtest(ok, len(allsw)).proportion_ci(method="wilson")
rt = np.array([r["S3_rate"] for r in rows]); print(f"S3 pooled {ok}/{len(allsw)} = {ok / len(allsw):.4f} [{ci.low:.4f}, {ci.high:.4f}]; by block median {np.median(rt):.3f} min {rt.min():.3f} max {rt.max():.3f}")
adv = 1 - v["held"]["S"] / v["held"]["P"]
print("Spearman advantage of S over P against damage", spearmanr(adv, [r["damage"] for r in rows]), "against stream drift", spearmanr(adv, [r["stream_drift"] for r in rows]))
print("overfit held/cal after plain refit", {a: round(float(np.median(v["held_windows"][a] / v["cal"][a])), 4) for a in arms}, "blocks 2+:", {a: round(float(np.median((v["held_windows"][a] / v["cal"][a])[2:])), 4) for a in arms})
# windows: S - A and S - P, paired over the 16 held-out windows
for x, y in (("S", "A"), ("S", "P"), ("P", "A"), ("D1", "A")):
    t = []
    for b in B: e = np.array(b["arms"][x]["by_window"]) - np.array(b["arms"][y]["by_window"]); t.append(e.mean() / (e.std(ddof=1) / 4))
    t = np.array(t); print(f"paired over windows {x} - {y}: beyond 2 se below 0 in {(t < -2).sum()}, above in {(t > 2).sum()} of {n}")
print("\n| block | differ | S picks .01 / 1 / 10 | A | S | D1 | D10 | P | R | S vs A | S vs P | S3 rate (n) | before: A, S | fit loss: A, S |\n" + "|---" * 14 + "|")
for r in rows:
    h = lambda a, k="held": f"{r[f'{k}_{a}']:.4f}"
    print(f"| {r['block']} | {r['differ']:.2f} | {r['S_picks_0.01']} / {r['S_picks_1']} / {r['S_picks_10']} | " + " | ".join(h(a) for a in ("A", "S", "D1", "D10", "P", "R")) +
          f" | {100 * (r['held_S'] / r['held_A'] - 1):+.2f} % | {100 * (r['held_S'] / r['held_P'] - 1):+.2f} % | {r['S3_rate']:.2f} ({r['S3_n']}) | {h('A', 'held_before')}, {h('S', 'held_before')} | {h('A', 'cal')}, {h('S', 'cal')} |")
