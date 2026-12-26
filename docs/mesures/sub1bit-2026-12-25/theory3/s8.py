"""Exploratory, after the fact: does KL of a single compressed group follow D_l = E_l * share_l (output error over the STREAM's energy) over all blocks,
both groups, three models? Maps read only; shares measured on 3 validation windows, position 0 left out."""
from t3 import *
import csv
from scipy.stats import spearmanr
MP = {"q06": R / "carto/Qwen3-0.6B-Base@da87bfb6/map.csv", "q17": R / "carto/Qwen3-1.7B-Base@ea980cb0/map.csv", "smol": R / "cuda_port/maps/smol/full/map.csv"}; P = {}
for k in MP:
    m = load(k); t = m.model; r = {}; c = {}
    for l, b in enumerate(t.layers):
        def pre(_, i, l=l): c["h"] = i[0][0, 1:]
        def ha(_, i, o, l=l): s = c["h"] + o[0, 1:]; r["attn", l] = r.get(("attn", l), 0) + np.array([float(o[0, 1:].square().sum()), float(s.square().sum())]); c["h"] = s
        def hm(_, i, o, l=l): s = c["h"] + o[0, 1:]; r["mlp", l] = r.get(("mlp", l), 0) + np.array([float(o[0, 1:].square().sum()), float(s.square().sum())])
        b.register_forward_pre_hook(pre); b.self_attn.o_proj.register_forward_hook(ha); b.mlp.down_proj.register_forward_hook(hm)
    for x in win(k, "val", 3): hid(t, x)
    for q in csv.DictReader(open(MP[k])):
        if q["kind"] in ("float", "coded") and ((q["group"] == "attn" and q["candidate"] == "product") or (q["group"] == "mlp" and "neur" in q["candidate"])): a, b = r[q["group"], int(q["block"])]; P.setdefault((k, q["group"], q["kind"]), []).append((int(q["block"]), float(q["E"]), a / b, float(np.median([float(v) for v in q["kl_windows"].split()]))))
    print(k, "MLP share", " ".join(f"{l}:{r['mlp', l][0]/r['mlp', l][1]:.3f}" for l in range(len(t.layers))))
def rep(n, v):
    v = np.array(v); E, s, y = np.log(v[:, 1]), np.log(v[:, 2]), np.log(v[:, 3]); d = E + s; print(f"{n:24s} n {len(v)} | Spearman of KL with E {spearmanr(E, y)[0]:.2f}, share {spearmanr(s, y)[0]:.2f}, E*share {spearmanr(d, y)[0]:.2f} | KL/(E*share): median {np.exp(np.median(y-d)):.2f}, log-sd {np.std(y-d):.2f} (KL/E {np.std(y-E):.2f}) | slope {np.polyfit(d, y, 1)[0]:.2f}")
for q, v in P.items(): rep(" ".join(q), v)
for g in ("attn", "mlp"): rep(g + " float, all models", sum((v for q, v in P.items() if q[1] == g and q[2] == "float"), []))
rep("everything float", sum((v for q, v in P.items() if q[2] == "float"), []))
rep("float, last 4 blocks out", [x for q, v in P.items() if q[2] == "float" for x in v if x[0] < max(a[0] for a in v) - 3])
