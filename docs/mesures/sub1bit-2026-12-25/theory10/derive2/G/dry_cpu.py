"""CPU plumbing check of gain.py on a TINY RANDOM Qwen3 and random tokens: gate, fit, run, reader, end to end in a temporary folder. The fake 'lib' is the one of ../F/dry_cpu.py. No real weights, no text, so its losses may be printed. usage: dry_cpu.py > dry_cpu.txt"""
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
HD = Path(__file__).resolve().parent; sys.path[:0] = [str(HD), str(HD.parent / "F"), str(HD.parent / "L")]; import gain, fixed, level as L; fixed.L, fixed.torch, fixed.np, gain.L = L, torch, np, L
torch.set_num_threads(4); L.empty = lambda: None; TMP = Path(tempfile.mkdtemp()); (TMP / "fit_lot.json").write_text((HD / "fit_lot.json").read_text()); (TMP / "gain.py").write_text((HD / "gain.py").read_text()); gain.GD = TMP; gain.FNPZ = TMP / "fixed.npz"; say = L.say
for l in range(28):
    for t, pth in L.PATHS.items():
        if l == 0 and t in "qkvo": continue
        w = L.cod.layers[l].get_submodule(pth).weight; w.data = .85 * w + .15 * w.sign() * w.abs().mean()
X = torch.randint(0, 211, (5, L.T)); X[:, 0] = X[0, 0]; good = True
def show(G): [say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})") for k, (v, tol) in G.items()]; return all(v < tol for v, tol in G.values())
good &= show(gain.gate(X[:1])); t0 = gain.tangent
gain.tangent = lambda net, w, k, h, x: t0(net, w, k, h, x * (1.01 if w else 1.)); r = show(gain.gate(X[:1])); say("planted fault, coded tangent 1 % too large: the gate must fail ->", "PASS" if r else "FAIL"); good &= not r; gain.tangent = t0
Y = X[2:].numpy(); K = np.zeros((3, 2, L.NPOS))
for w in range(3): c, net, src = fixed.setup(X[2 + w:3 + w]); K[w] = [fixed.metrics(net, c, fixed.forward(net, c["H"], gain.modes(v), src))[0] for v in ("REAL", "FS")]
np.savez(gain.FNPZ, var=["REAL", "FS"], kl=K); gain.do_fit(X[:2].numpy()); gain.run(Y); z = dict(np.load(TMP / "gain.npz")); import read_gain; V = read_gain.read(z, dict(np.load(gain.FNPZ)), dict(np.load(TMP / "fit.npz"))); good &= V["V0"] == "HOLDS"
(TMP / "gain.npz").unlink(); np.savez(gain.FNPZ, var=["REAL", "FS"], kl=K + np.array([0, .001, 0])[:, None, None])
try: gain.run(Y); good = False
except SystemExit as e: say("fixed.npz moved by .001 nat on window 1:", e)
good &= not (TMP / "gain.npz").exists(); print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
