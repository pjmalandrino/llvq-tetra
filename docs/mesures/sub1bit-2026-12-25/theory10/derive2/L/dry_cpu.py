"""CPU plumbing check of level.py on a TINY RANDOM Qwen3 (width 32) and random tokens: every stage end to end in a temporary folder, resume included. A fake 'lib' stands in for theory5/lib.py, as in P/dry.py. No real weights, no text. usage: dry_cpu.py > dry_cpu.txt"""
import os, sys, types, time, copy, tempfile; os.environ["DEV"] = "cpu"; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
torch.manual_seed(0); from transformers import Qwen3Config, Qwen3Model
cfg = Qwen3Config(hidden_size=32, num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64, vocab_size=211, max_position_embeddings=2048, attn_implementation="sdpa"); base = Qwen3Model(cfg).float().eval()
with torch.no_grad():
    for n, p in base.named_parameters():
        if n.endswith("_proj.weight"): p.normal_(0, p.shape[1] ** -.5 * (.5 if "o_proj" not in n and "down" not in n else .8))
    base.embed_tokens.weight.normal_(0, .35)
L = types.ModuleType("lib"); t_ = time.perf_counter(); L.__dict__.update(torch=torch, np=np, F=F, start=lambda w: copy.deepcopy(base), DEV="cpu", sb=None, MODELS={"q": ("x", "0" * 40)}, R=Path("/nonexistent"), load_file=None, Path=Path, time=time, pe_=lambda m, T: m.rotary_emb(torch.zeros(1, 1, m.config.hidden_size), torch.arange(T)[None]), say=lambda *a: print(f"[{time.perf_counter() - t_:5.0f}]", *a, flush=True)); sys.modules["lib"] = L
sys.path.insert(0, str(Path(__file__).parent)); import level, frozen, curv; from level import *; import quad
torch.set_num_threads(4); level.empty = lambda: None; level.LD = Path(tempfile.mkdtemp())
for l in range(28):
    for t, pth in PATHS.items():
        if l == 0 and t in "qkvo": continue
        w = cod.layers[l].get_submodule(pth).weight; w.data = .85 * w + .15 * w.sign() * w.abs().mean()
level.NS, level.AXS, level.NMAX = 2, [1, 21, 54], 41
X = torch.randint(0, 211, (4, T)); X[:, 0] = X[0, 0]
for k, (v, tol) in level.gate(X[:1]).items(): say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})")
level.times(X[:1]); X = X[:3]
for st in ("solo", "diag", "step", "axes", "axlite", "axstep"): level.stage(st, X.numpy())
z = {s: dict(np.load(level.LD / f"{s}.npz")) for s in ("solo", "diag", "step", "axes", "axlite", "axstep")}
for s, a in z.items(): say(s, {k: v.shape for k, v in a.items() if v.ndim > 1 or k == "L1"})
(level.LD / "diag.npz").rename(level.LD / "diag0.npz"); n_ = [0]; real = quad.adapt = level.quad.adapt                 # resume: stop in the second window, start again, same numbers
def stop(*a, **k):
    n_[0] += 1
    if n_[0] == 2: raise KeyboardInterrupt
    return real(*a, **k)
quad.adapt = stop
try: level.stage("diag", X.numpy())
except KeyboardInterrupt: pass
quad.adapt = real; level.stage("diag", X.numpy()); say("resume gives the same array:", bool((z["diag"]["I"] == np.load(level.LD / "diag.npz")["I"]).all()))
I = z["axes"]["I"]; say("closure of the level (nat)", float(np.abs(z["diag"]["I"].sum(1) - z["solo"]["L1"]).max()), "| solo closure, summed", float(np.abs(I.sum((1, 2)) - z["solo"]["Ls"].sum(1)).max()), "| lite against full, G and K_head", float(np.abs(z["axlite"]["I"][..., [0, 2]] - I[..., [0, 2]]).max()), "| axstep against axes", float(np.abs(z["axstep"]["I"] - I[:2][:, [0, 20, 53]]).max()), "| step against diag", float(np.abs(z["step"]["I"] - z["diag"]["I"][:2]).max()))
import read_level; say("reader on these arrays:"); read_level.read(z)
