"""Rank and level checks on what is already on disk. No model."""
import numpy as np, json
from scipy.stats import spearmanr
from pathlib import Path
import re
K = {"q06": dict(val=.2429, c4=.5830, gsm8k=.3425, french=1.3903, python=2.1680), "q17": dict(val=.0969, c4=.3170, gsm8k=.1355, french=.7978, python=1.1488), "smol": {}}
def grab(f):
    for l in Path(f).read_text().splitlines():
        if re.match(r"\w+ text ", l): return {a: float(b) for a, b in re.findall(r"(\w+) ([\d.e-]+)\+-", l)}
    return {}
for k, f in (("q06", "k_q06_new.log"), ("q17", "k_q17_new.log"), ("smol", "k_smol.log")):
    if Path(f).exists(): K[k].update({d: v for d, v in grab(f).items() if d not in K[k]})
LX, LY = [], []
for k, q in K.items():
    s = json.load(open(f"s1_{k}.json")); ds = [d for d in s if d in q]; kl = np.array([q[d] for d in ds]); print(k, len(ds), "corpora; Spearman with KL:", " ".join(f"{c} {spearmanr([s[d][c] for d in ds], kl)[0]:.2f}" for c in ("v_5w", "v_rest", "o_shuf", "all_stream_shuf", "all_stream_text", "unseen")))
    a = np.log([s[d]["all_stream_shuf"] / s["val"]["all_stream_shuf"] for d in ds]); v = np.log([s[d]["v_5w"] / s["val"]["v_5w"] for d in ds]); y = np.log(kl / q["val"]); print("   exponent on D", round(float(a @ y / (a @ a)), 2), "on the v error", round(float(v @ y / (v @ v)), 2), "| predicted (3.34 law) over measured", {d: round(float(q["val"] * np.exp(3.34 * x) / q[d]), 2) for d, x in zip(ds, a)} if k != "smol" else "")
    t = np.load(f"cache/table_{k}.npz"); r = t["e_v"] / t["n_v"]; p = t["p"]; print("   per token: Spearman of the v error with calibration frequency, seen tokens", round(spearmanr(p[p > 0], r[p > 0])[0], 3), "all", round(spearmanr(p, r)[0], 3)); g = [abs(v["all_stream_shuf"] / v["all_stream_text"] - 1) for v in s.values()]; print("   counts-only D against D on the real text: off by", round(min(g), 3), "to", round(max(g), 3), "mean", round(np.mean(g), 3))
pr = {"q06": {.0: (.2429, .5830, .3425, 1.3903, 2.1680), .1: (.2388, .4705, .1903, .9347, 1.1523), .2: (.2494, .3983, .1472, .7710, .7294), .3: (.2578, .3979, .1475, .7096, .5500), .5: (.2810, .4240, .1552, .6449, .4101)},
      "q17": {.0: (.0969, .3170, .1355, .7978, 1.1488), .1: (.0905, .1736, .0714, .4038, .3614), .2: (.0953, .1654, .0620, .3259, .2113), .3: (.0976, .1676, .0595, .2899, .1645), .5: (.1072, .1781, .0589, .2573, .1319)}}
for k, q in pr.items():
    D = json.load(open(f"s2_{k}.json"))["D"]; A = [0, .05, .1, .15, .2, .3, .4, .5, .7, 1.]
    for i, d in enumerate("val c4 gsm8k french python".split()):
        dd = [D[f"merge|{a}"][d] for a in A]; on = [D[f"merge|{a if a else 0}"][d] for a in q]; kl = [q[a][i] for a in q]; b = np.polyfit(np.log(np.array(on)), np.log(kl), 1)[0]; print(k, d, "best weight by counts alone", A[int(np.argmin(dd))], "restricted to the grid read", list(q)[int(np.argmin(on))], "by KL", list(q)[int(np.argmin(kl))], "| KL lost by taking the counts' choice", round(kl[int(np.argmin(on))] / min(kl) - 1, 3), "| exponent of KL on D along the weight", round(b, 1))
