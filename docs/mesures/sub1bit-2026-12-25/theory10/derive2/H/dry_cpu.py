"""CPU plumbing check of derived.py on a TINY RANDOM Qwen3 and random tokens: gate, fit, run, reader, end to end in a temporary folder. The fake 'lib' is the one of ../F/dry_cpu.py. No real weights, no text, so its losses may be printed. usage: dry_cpu.py > dry_cpu.txt"""
import os, sys, types, time, copy, tempfile; os.environ["DEV"] = "cpu"; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
torch.manual_seed(0); from transformers import Qwen3Config, Qwen3Model
cfg = Qwen3Config(hidden_size=32, num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64, vocab_size=211, max_position_embeddings=2048, attn_implementation="sdpa"); base = Qwen3Model(cfg).float().eval()
with torch.no_grad():
    for n, p in base.named_parameters():
        if n.endswith("_proj.weight"): p.normal_(0, p.shape[1] ** -.5 * (.5 if "o_proj" not in n and "down" not in n else .8))
    base.embed_tokens.weight.normal_(0, .35)
Q = types.ModuleType("lib"); t_ = time.perf_counter(); Q.__dict__.update(torch=torch, np=np, F=F, start=lambda w: copy.deepcopy(base), DEV="cpu", sb=None, MODELS={"q": ("x", "0" * 40)}, R=Path("/nonexistent"), load_file=None, Path=Path, time=time, pe_=lambda m, T: m.rotary_emb(torch.zeros(1, 1, m.config.hidden_size), torch.arange(T)[None]), say=lambda *a: print(f"[{time.perf_counter() - t_:5.0f}]", *a, flush=True)); sys.modules["lib"] = Q
HD = Path(__file__).resolve().parent; sys.path[:0] = [str(HD), str(HD.parent / "G"), str(HD.parent / "F"), str(HD.parent / "L")]; import derived as d, gain, fixed, level as L; fixed.L, fixed.torch, fixed.np, gain.L, d.L = L, torch, np, L, L
torch.set_num_threads(4); L.empty = lambda: None; TMP = Path(tempfile.mkdtemp()); TG = TMP / "G"; TG.mkdir(); [(TG / f).write_text((HD.parent / "G" / f).read_text()) for f in ("fit_lot.json", "gain.py")]; (TMP / "derived.py").write_text((HD / "derived.py").read_text()); gain.GD = d.GD = TG; d.HD = TMP; gain.FNPZ = d.FNPZ = TMP / "fixed.npz"; d.GNPZ, d.GFIT = TG / "gain.npz", TG / "fit.npz"; say = L.say
for l in range(28):
    for t, pth in L.PATHS.items():
        if l == 0 and t in "qkvo": continue
        w = L.cod.layers[l].get_submodule(pth).weight; w.data = .85 * w + .15 * w.sign() * w.abs().mean()
X = torch.randint(0, 211, (6, L.T)); X[:, 0] = X[0, 0]; good = True
def show(G): [say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})") for k, (v, tol) in G.items()]; return all(v < tol for v, tol in G.values())
Y = X[3:].numpy(); K = np.zeros((3, 2, L.NPOS))
for w in range(3): c, net, src = fixed.setup(X[3 + w:4 + w]); K[w] = [fixed.metrics(net, c, fixed.forward(net, c["H"], gain.modes(v), src))[0] for v in ("REAL", "FS")]
np.savez(gain.FNPZ, var=["REAL", "FS"], kl=K); gain.do_fit(X[1:3].numpy()); gain.run(Y)
good &= show(d.gate(X[:1], X[1:2]))
f0 = d.forward; d.forward = lambda net, H, src, rule, on: f0(net, H, src, rule, on - {max(on)} if on else on); r = show(d.gate(X[:1], X[1:2])); say("planted fault, the last group of the set forgotten: the gate must fail ->", "PASS" if r else "FAIL"); good &= not r; d.forward = f0
d.do_fit(X[:3].numpy()); d.run(Y); import read_derived; ld = lambda p: dict(np.load(p)); V = read_derived.read(ld(TMP / "derived.npz"), ld(d.FNPZ), ld(d.GNPZ), ld(TMP / "fit.npz")); good &= V["V0"] == "HOLDS"
(TMP / "derived.npz").unlink(); g = ld(d.GNPZ); g["kl"][1, 4] += .001; np.savez(d.GNPZ, **g)
try: d.run(Y); good = False
except SystemExit as e: say("G/gain.npz moved by .001 nat on window 1:", e)
good &= not (TMP / "derived.npz").exists()
try: d.check_seal(); good = False
except SystemExit as e: say("no seal:", e)
print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
