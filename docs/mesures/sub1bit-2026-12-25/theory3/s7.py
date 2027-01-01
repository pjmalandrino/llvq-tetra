from t3 import *
for k in ("q06", "smol", "q17"):
    m = load(k); t = m.model; r = {}; c = {}
    for l, b in enumerate(t.layers):
        b.register_forward_pre_hook(lambda _, i, l=l: c.__setitem__("h", i[0][0]))
        b.self_attn.o_proj.register_forward_hook(lambda _, i, o, l=l: r.__setitem__(("a", l), r.get(("a", l), 0) + np.array([float(o[0, 1:].square().sum()), float((c["h"] + o[0])[1:].square().sum()), float(((o[0, 1:]).square().sum(1) / (c["h"] + o[0])[1:].square().sum(1)).mean())])))
    for x in win(k, "val", 3): hid(t, x)
    print(k, "attention output energy over stream energy:", " ".join(f"{l}:{r['a', l][0]/r['a', l][1]:.4f}" for l in range(len(t.layers))), "| per-token mean", " ".join(f"{l}:{r['a', l][2]/3:.3f}" for l in (0, 1, 2, 3, 9)), flush=True)
