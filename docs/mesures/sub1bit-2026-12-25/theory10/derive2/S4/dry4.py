"""CPU dry check of swap4.py on P/dry.py's kind of toy: a TINY RANDOM Qwen3 (28 layers, D 32) and random tokens. No real weights, no text.
Planted truths: writer-only errors (I + M) W give J_E = A J_F exactly, so all seven columns are equal. One group is then spoiled (its other matrices are sign-coded, so A is wrong there) and only the columns that read this group as predicted may move."""
import os, sys, types, time, copy, tempfile, shutil; os.environ["DEV"] = "cpu"; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
torch.manual_seed(0); from transformers import Qwen3Config, Qwen3Model
cfg = Qwen3Config(hidden_size=32, num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64, vocab_size=211, max_position_embeddings=2048, attn_implementation="sdpa")
base = Qwen3Model(cfg).float().eval()
with torch.no_grad():
    for n, p in base.named_parameters():
        if n.endswith("_proj.weight"): p.normal_(0, p.shape[1] ** -.5 * (1. if "o_proj" not in n and "down" not in n else 1.6))
    base.embed_tokens.weight.normal_(0, .35)
L = types.ModuleType("lib"); t_ = time.perf_counter(); L.__dict__.update(torch=torch, np=np, F=F, start=lambda w: copy.deepcopy(base), DEV="cpu", sb=None, MODELS={"q": ("x", "0" * 40)}, R=Path("/nonexistent"), load_file=None, Path=Path, time=time,
    pe_=lambda m, T: m.rotary_emb(torch.zeros(1, 1, m.config.hidden_size), torch.arange(T)[None]), say=lambda *a: print(f"[{time.perf_counter() - t_:5.0f}]", *a, flush=True)); sys.modules["lib"] = L
sys.path.insert(0, str(Path(__file__).parent)); import swap4, curv as _cv, frozen, swap; from swap4 import *; torch.set_num_threads(4)
for m_ in (_cv, frozen, swap, swap4): m_.empty = lambda: None
ORG = {k: v.clone() for k, v in org.state_dict().items()}; g = torch.Generator().manual_seed(3); EX = torch.zeros(55, D, D); W = {}
for k in range(1, N):
    M_ = torch.randn(D, D, generator=g) * .05 - .1 * torch.eye(D); EX[k - 1] = M_.T; W[k] = M_
def code(spoiled=()):
    for k in range(1, N):
        for t in ("qkvo" if k % 2 == 0 else ("gate", "up", "down")):
            o = org.layers[k // 2].get_submodule(PATHS[t]).weight.data; w = cod.layers[k // 2].get_submodule(PATHS[t]).weight
            if t in ("o", "down"): w.data = o + W[k] @ o
            else: w.data = .7 * o + .3 * o.sign() * o.abs().mean() if k in spoiled else o.clone()
X = torch.randint(0, 211, (4, T)); Q = dict(a=10, d=12, b=30, c=32); Tc = [15, 33, 40]; u, v = NODES[1]; ok = True
print("quadruplet", Q, "restored", Tc)
def moved(Y, i, j): return float(np.abs(Y[..., i] - Y[..., j]).max() / np.sqrt((Y[..., 0] ** 2).mean()))
want = {"nothing": "", "between, group 20": "PR PP SS MM", "after both, group 45": "RP PP SS MM", "a downstream group, 32": "RR PR RP PP SS MM", "the first source, group 10": "SS MM", "before all, group 5": "MM"}; sp = {"nothing": (), "between, group 20": (20,), "after both, group 45": (45,), "a downstream group, 32": (32,), "the first source, group 10": (10,), "before all, group 5": (5,)}
for n, bad in sp.items():
    code(bad); c = with_maps(clean_pass(X), EX); Y = panel_node(c, Q, Tc, u, v, EX)[0]; mv = [moved(Y, i, 0) for i in range(1, 7)]; print(f"spoiled: {n:24} largest gap to E over rms E:", " ".join(f"{a} {x:.1e}" for a, x in zip(COLS[1:], mv)), end=" ")
    got = " ".join(a for a, x in zip(COLS[1:], mv) if x > 1e-2)
    if n == "a downstream group, 32": pr = [tuple(sorted((Q[x], Q[y])))[1] for x, y, _ in PAIRS]; z = Y[[i for i, k in enumerate(pr) if k == 30]]; print("| among the four versions, pairs with k = 32:", f"{max(moved(Y[[i for i, k in enumerate(pr) if k == 32]], i, 1) for i in (2, 3, 4)):.1e}", end=" ")
    r = got == want[n] and all(x < 1e-3 or x > 1e-2 for x in mv); ok &= r; print("| moved:", got or "none", "| as planted" if r else f"| WRONG, wanted {want[n]}")
code((20, 45)); c = with_maps(clean_pass(X), EX); Y = panel_node(c, Q, Tc, u, v, EX)[0]; print("spoiled 20 and 45: PR + RP - RR against PP, over rms", f"{np.abs(Y[..., 2] + Y[..., 3] - Y[..., 1] - Y[..., 4]).max() / np.sqrt((Y[..., 1] ** 2).mean()):.1e}", "(the interaction, need not be 0)")
Q55 = dict(a=10, d=12, b=55, c=54); code(range(1, N)); c = with_maps(clean_pass(X), EX); Y = panel_node(c, Q55, [20], u, v, EX)[0]; prs = [tuple(sorted((Q55[x], Q55[y]))) for x, y, _ in PAIRS]; i55 = [i for i, p in enumerate(prs) if p[1] == 55]; r = np.array_equal(Y[i55][..., 1], Y[i55][..., 3]) and moved(Y, 2, 1) > 1e-2; ok &= r; print("k = 55, nothing downstream: RP equals RR bit for bit", r)
for nm, nd in (("node", Node(c, Q, Tc, u, v, EX)), ("map node", MapNode(c, Q, Tc, u, v))):
    z = duality(nd, ETA); r = max(z.values()) < .01; ok &= r; print("backward against forward,", nm, {k: f"{x:.1e}" for k, x in z.items()})
P_ = Panel(c, Q, Tc, "map"); f, Z, _, _ = node_split(P_, u, v, .05, modes=("T",)); f, Z1, _, _ = node_split(P_, u, v, .1, modes=("T",)); st_ = lambda Z: np.array([inner(weight(c, w, f)[0], Z["full"] - Z["T"], w).mean() for w in range(4)]); s_ = (4 * st_(Z) - st_(Z1)) / 3; Y = signed(panel_node(c, Q, Tc, u, v, EX)[0]); r = rel(Y[:, 6], s_) < .05; ok &= r; print("MM by pairs against frozen.py's stencil of the map model, extrapolated, over rms", f"{rel(Y[:, 6], s_):.1e}")
# end to end: the stages under a mock corpus; one.npz made by swap.py itself
tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))); swap4.OUT = swap.OUT = _cv.TOP = tmp; swap.Q8 = ["q08s", "q12s"]; Xs = torch.randint(0, 211, (8, T)); swap.stage("one", Xs, EX, torch.zeros(55)); one = dict(np.load(tmp / "one.npz"));
stage("old", [(["q12s", "q08s"], Xs)], EX, one=one); stage("new", [(["n01", "n22"], Xs)], EX); stage("step", [(["q12s"], Xs), (["n22"], Xs)], EX, eta=.05); o, s2 = np.load(tmp / "old.npz"), np.load(tmp / "step.npz"); r = float(o["worst"]) < RTOL and np.isfinite(np.load(tmp / "new.npz")["Y"]).all(); ok &= r; print("stages run; gap of E and RR to swap.py's own one.npz", f"{float(o['worst']):.1e}", "| step, q12s, eta .05 against .1, over rms E", f"{np.abs(s2['Y'][0] - o['Y'][0]).max() / np.sqrt((o['Y'][0][..., 0] ** 2).mean()):.1e}")
(tmp / "old.npz").unlink(); one["Y"] = one["Y"].copy(); one["Y"][0, 2, 1, 5, 1] *= 1.05
try: stage("old", [(["q08s"], Xs)], EX, one=one); ok = False; print("one altered number in one.npz: NOT CAUGHT")
except SystemExit as e: print("one altered number in one.npz:", e)
try: check_seal4(tmp); ok = False; print("unsealed: ACCEPTED")
except SystemExit as e: print("unsealed:", e)
shutil.rmtree(tmp); print("DRY", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
