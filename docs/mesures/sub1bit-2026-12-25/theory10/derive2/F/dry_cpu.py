"""CPU plumbing check of fixed.py on a TINY RANDOM Qwen3 and random tokens: gate, run, reader, end to end in a temporary folder. The fake 'lib' is the one of ../L/dry_cpu.py. No real weights, no text, so its losses may be printed. usage: dry_cpu.py > dry_cpu.txt"""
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
HD = Path(__file__).resolve().parent; sys.path[:0] = [str(HD), str(HD.parent / "L")]; import fixed, level as L; fixed.L, fixed.torch, fixed.np = L, torch, np
torch.set_num_threads(4); L.empty = lambda: None; L.LD = fixed.FD = Path(tempfile.mkdtemp()); fixed.SOLO = L.LD / "solo.npz"; say = L.say
for l in range(28):
    for t, pth in L.PATHS.items():
        if l == 0 and t in "qkvo": continue
        w = L.cod.layers[l].get_submodule(pth).weight; w.data = .85 * w + .15 * w.sign() * w.abs().mean()
X = torch.randint(0, 211, (3, L.T)); X[:, 0] = X[0, 0]; good = True
def show(G): [say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})") for k, (v, tol) in G.items()]; return all(v < tol for v, tol in G.values())
good &= show(fixed.gate(X[:1])); real_src = fixed.source
def bad(net, k, Hk): return real_src(net, k, Hk * (1.02 if k == 20 else 1.) + (.02 * Hk.roll(1, -1) if k == 20 else 0.))
fixed.source = bad; r = show(fixed.gate(X[:1])); say("planted fault, source of ONE group read on a stream moved by 2 %: the gate must fail ->", "PASS" if r else "FAIL"); good &= not r; fixed.source = real_src
L.stage("solo", X.numpy()); fixed.run(X.numpy()); z = dict(np.load(fixed.FD / "fixed.npz")); so = dict(np.load(fixed.SOLO)); import read_fixed; V = read_fixed.read(z, so); good &= V["V0"] == "HOLDS"
c = L.clean_pass(X[:1]); f = L.org.norm(L.org.embed_tokens(X[:1])); say("top-1 and cross-entropy of the REAL model against curv.kl3:", d := float(np.abs(L.kl3(c, L.stream(c, {}, [{1: 1.}], "o")[0])[0] - [z[k][0, 0].mean() for k in ("kl", "top1", "ce")]).max())); good &= d < 1e-5
(fixed.FD / "fixed.npz").unlink(); np.savez(fixed.SOLO, **(so | dict(L1=so["L1"] + [0, .01, 0])))
try: fixed.run(X.numpy()); good = False
except SystemExit as e: say("solo.npz moved by .01 nat on window 1:", e)
good &= not (fixed.FD / "fixed.npz").exists(); print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
