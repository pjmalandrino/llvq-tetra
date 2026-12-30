"""CPU gates on non-evaluation data: Python int4 = served record; cache = direct encoding; functional forward on an assembled mix = transformers model"""
from harness import *; import encode as E; torch.set_num_threads(4)
f = readq.Bin(str(Path.home() / "q06b-tetra-2026-11-07/v2/qwen3-0p6b-sealed.bin")); si = next(Path.home().glob(".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*")); g = safe_open(str(si / "model.safetensors"), "pt"); n = 0
for name, r in f.rec.items():
    if r["kind"] == 2:
        p, s, b = E.w_round(g.get_tensor(name if name.endswith(".weight") else name + ".weight").float()); assert (p == r["packed"]).all() and (s.view(np.uint16) == r["scales"].view(np.uint16)).all() and (b.view(np.uint16) == r["biases"].view(np.uint16)).all(), name; n += 1
assert n >= 4; print("int4 rounding = served record, packed codes, scales and biases bit for bit, on", n, "matrices of the sealed instruct file")
net = Net("cpu"); l = 5; H = nload(str(D_ / f"H0/{l:02d}.safetensors")); c = nload(str(optfile(0, l)))
for k, ts in E.GRP:
    got, _ = E.matquant({t: (net.W[l][t].numpy(), H[k]) for t in ts}, "gate"); Fa = E.factor(torch.from_numpy(H[k]))
    for t in ts:
        assert (got[t] == c[f"T.{t}"]).all(), t
        for w, d in (("r", E.w_round(net.W[l][t])), ("g", E.w_gptq(net.W[l][t], Fa))): assert all((d[i] == c[f"{w}.{t}.{q}"]).all() for i, q in enumerate(("packed", "scales", "biases"))), (w, t)
print("block", l, "encoded again: the three options of 7 matrices equal the cache bit for bit")
O = load_options(0, "cpu"); x = np.random.default_rng(3).integers(0, 2, M); W = assemble(O, x, "g"); X = torch.from_numpy(lot("DEV")[:1])
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(str(SN), dtype=torch.float32).eval()
with torch.no_grad():
    for (l, t) in MATS: m.model.layers[l].get_submodule(PT[t]).weight.copy_(W[l][t])
    a = m(X).logits[0, net.ix].log_softmax(-1); b = net.logp(net.tail(net.embed(X), W))[0]
print("assembled mix, functional against transformers: max |log p difference|", float((a - b).abs().max())); assert float((a - b).abs().max()) < 2e-3
print("mixed model bytes", __import__("account").total(x)); print("GATE build PASS", date())
