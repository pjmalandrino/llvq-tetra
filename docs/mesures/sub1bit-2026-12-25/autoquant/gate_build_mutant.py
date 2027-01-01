"""is the exact 0.0 of gate_build able to fail? one matrix of the transformers model gets the other option"""
from harness import *; torch.set_num_threads(2)
net = Net("cpu"); O = load_options(0, "cpu"); x = np.random.default_rng(3).integers(0, 2, M); W = assemble(O, x, "g"); X = torch.from_numpy(lot("DEV")[:1])
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(str(SN), dtype=torch.float32).eval()
with torch.no_grad():
    f = lambda: m(X).logits[0, net.ix].log_softmax(-1); b = net.logp(net.tail(net.embed(X), W))[0]; o = f(); print("original weights:", float((o - b).abs().max()))
    for (l, t) in MATS: m.model.layers[l].get_submodule(PT[t]).weight.copy_(W[l][t])
    print("assembled mix:", float((f() - b).abs().max())); l, t = MATS[100]; y = x.copy(); y[100] ^= 1; m.model.layers[l].get_submodule(PT[t]).weight.copy_(assemble(O, y, "g")[l][t]); d = float((f() - b).abs().max()); print("one matrix with the wrong option", (l, t), d); assert d > 2e-3; print("MUTANT KILLED", date())
