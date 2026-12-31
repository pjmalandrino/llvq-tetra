"""CPU dry check of rest.py on S4/dry4.py's toy: a TINY RANDOM Qwen3 (28 layers, D 32), random tokens. No real weights, no text."""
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
sys.path[:0] = [str(Path(__file__).parent), "/Users/pjmalandrino/llvq-sub1bit-runs/agent2-2026-12-31/kit"]; import control; import rest, curv as _cv, frozen, swap; from rest import *; torch.set_num_threads(4)
for m_ in (_cv, frozen, swap, rest): m_.empty = lambda: None
ok = True; S = signs(211); X = torch.randint(0, 211, (4, T)); Q = dict(a=10, d=12, b=31, c=32); Tc = [15, 33, 40]; ORG = {k: v.clone() for k, v in org.state_dict().items()}; g_ = torch.Generator().manual_seed(4); u, v = NODES[1]
def chk(n, x, lim, above=False):
    global ok; r = x > lim if above else x <= lim; ok &= bool(r); print("ok  " if r else "FAIL", n, f"{x:.1e}", "(must be above" if above else "(limit", f"{lim})")
rl = lambda a, b: float(np.abs(a - b).max() / np.sqrt((np.asarray(b) ** 2).mean()))
def code(f):
    """f(k, type, matrix) -> coded matrix"""
    for k in range(1, N):
        for t in ("qkvo" if k % 2 == 0 else ("gate", "up", "down")): cod.layers[k // 2].get_submodule(PATHS[t]).weight.data = f(k, t, org.layers[k // 2].get_submodule(PATHS[t]).weight.data)
C = {n: i for i, n in enumerate(CR)}
# 1. a generic coder: the forward road against swap.py's backward one
code(lambda k, t, w: .7 * w + .3 * w.sign() * w.abs().mean()); sv = -.3 + .1 * torch.rand(55, generator=g_); c = clean_pass(X); EX = -.1 * torch.eye(D).repeat(55, 1, 1)
for nq, (q, T_) in {"mixed": (Q, Tc), "k = 55": (dict(a=10, d=14, b=55, c=21), [2, 30, 54]), "group 1": (dict(a=1, d=5, b=20, c=24), Tc)}.items():
    gn = gains(c, q, T_, sv); Y = panel_node(c, q, T_, u, v, gn, S); Z = swap.pair_rows(Node(c, q, T_, u, v), operators(q.values(), EX, sv.numpy()), ETA)[0]; w = Z[..., [COL.index(n) for n in REF]]
    for i, n in enumerate(REF): chk(f"{nq}: {n} forward against swap.py's backward pass", rl(Y[..., i], w[..., i]), 1e-3)
    chk(f"{nq}: own + up + rest = E", rl(Y[..., 1:4].sum(-1), Y[..., 0]), 1e-3)
Y = panel_node(c, Q, Tc, u, v, gains(c, Q, Tc, sv), S); nd = Node(c, Q, Tc, u, v)
# mutant of the forward road. (The reset of position 0 inside push is a no-op by causality once the source is 0 there: no mutant can see it)
p0 = rest.push
def p1(nd, k, x):
    g = nd.g; nd.g = dict.fromkeys(g, 1.); r = p0(nd, k, x); nd.g = g; return r
rest.push = p1; Ym = panel_node(c, Q, Tc, u, v, gains(c, Q, Tc, sv), S); rest.push = p0; chk("mutant: a crossed gated group pushed at gate 1, E moves by", rl(Ym[..., 0], Y[..., 0]), 1e-3, True)
# 2. gain network at s = 0, then a coder that IS one gain a group
chk("gain network at s = 0 is the clean model", float((Gain(c, Q, Tc, torch.zeros(55)).states(nd.g, pairs_of(Q))[2] - c["f"]).norm() / c["f"].norm()), 1e-5)
code(lambda k, t, w: w * (1 + float(sv[k - 1])) if t in ("o", "down") else w.clone()); c = clean_pass(X); gn = gains(c, Q, Tc, sv); Y = panel_node(c, Q, Tc, u, v, gn, S)
chk("planted gains: RG = R", rl(Y[..., C["RG"]], Y[..., C["R"]]), 1e-3); chk("planted gains: |bg|2 = |b|2", rl(Y[..., C["gg"]], Y[..., C["bb"]]), 1e-3); chk("planted gains: <b, bg> = |b|2", rl(Y[..., C["bg"]], Y[..., C["bb"]]), 1e-3); chk("planted gains: the same KL", rl(Y[..., C["KLG"]], Y[..., C["KL"]]), 1e-3); chk("planted gains: one gain a type moves RC away from R by", rl(Y[..., C["RC"]], Y[..., C["R"]]), 1e-2, True)
nd = Node(c, Q, Tc, u, v); prs = pairs_of(Q); j, k = prs[0]; f = gn[0].states(nd.g, prs); real = nd.off((j, k)); chk("planted gains: final state of the gain network against the real one with j and k off", float((f[0] - real).norm() / (real - c["f"]).norm()), 1e-4)
keep = Gain.states; Gain.states = lambda s, node, prs: keep(s, node, [() for _ in prs]); bad = panel_node(c, Q, Tc, u, v, gains(c, Q, Tc, sv), S); Gain.states = keep; chk("mutant: j and k left at their gates in the gain network, RG leaves R by", rl(bad[..., C["RG"]], Y[..., C["R"]]), 1e-2, True)
# 3. contractions against agent 2's function, and its counterexample
rng = np.random.default_rng(3); t64 = lambda x: torch.from_numpy(np.asarray(x, float)); I6 = torch.eye(6, dtype=torch.float64); mx = 0.
for _ in range(20):
    p, qk, qjk, qg, qn = rng.dirichlet(np.ones(6), size=(5, 17)); vv = rng.normal(size=(17, 6)); s6 = t64(rng.choice([-1., 1.], (6, NSG))); y = contract(I6, s6, *map(t64, (p, qn, qk, qjk, qg, qg, vv))); d = control.projection(p, qk, qjk, vv); mx = max(mx, abs(y[C["U"]] - d["up"]), abs(y[C["R"]] - d["rest"]), abs(y[C["ab"]] / y[C["aa"]] - d["gamma"]))
    mu = (p + qk + qjk) / 3; b = qjk - p; w_ = b / np.sqrt(mu)
    for i in range(NSG):
        z = s6[:, i].numpy() * w_; z = z - (z * np.sqrt(mu)).sum(-1, keepdims=True) * np.sqrt(mu); z *= np.linalg.norm(w_, axis=-1, keepdims=True) / np.linalg.norm(z, axis=-1, keepdims=True); mx = max(mx, abs((z * np.sqrt(mu) * vv).sum(-1).mean() - y[C[f"SB{i}"]]))
chk("U, R, gamma against agent 2's projection(), and surrogates against an explicit one (sum 0, same norm)", mx, 1e-12)
qjk = np.array([[.33, .33, .34]]); qk = qjk + [[.01, -.01, 0]]; p = qjk - [[.01, 0, -.01]]; y = contract(torch.eye(3, dtype=torch.float64), torch.ones(3, NSG, dtype=torch.float64), *map(t64, (p, qk, qk, qjk, p, p, [[0., 1., -1.]]))); print("agent 2's counterexample: gamma", round(y[C["ab"]] / y[C["aa"]], 3), "U", round(y[C["U"]], 3), "R", round(y[C["R"]], 3)); chk("counterexample", abs(y[C["U"]] + .01) + abs(y[C["R"]] - .01) + abs(y[C["ab"]] / y[C["aa"]] - .497), 1e-3)
# 4. stages, stop on an altered reference, seal
code(lambda k, t, w: .7 * w + .3 * w.sign() * w.abs().mean()); tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))); rest.OUT = swap.OUT = _cv.TOP = tmp; swap.Q8 = ["q08s", "q12s"]; Xs = torch.randint(0, 211, (8, T)); swap.stage("one", Xs, EX, torch.zeros(55)); one = dict(np.load(tmp / "one.npz")); bad = gate(Xs[:4], sv, one, S, (("q08s", 0), ("q12s", 3)), first=None); ok &= not bad; print("gate function on the toy:", bad or "PASS")
stage("old", [(i, PP[i]["q"], ctx(PP[i])) for i in ("q12s", "q08s")], Xs, sv, S, one); stage("new", [(p["id"], p["q"], p["T"]) for p in NEWQ if p["id"] in ("n01", "n22")], Xs, sv, S); chk("stage old, worst gap to its reference", float(np.load(tmp / "old.npz")["worst"]), RTOL); (tmp / "old.npz").unlink(); one["Y"] = one["Y"].copy(); one["Y"][0, 2, 1, 5, COL.index("E_rest")] *= 1.05
try: stage("old", [("q08s", PP["q08s"]["q"], ctx(PP["q08s"]))], Xs, sv, S, one); ok = False; print("altered E_rest: NOT CAUGHT")
except SystemExit as e: print("one altered E_rest in one.npz:", e)
try: check_seal_r(tmp); ok = False; print("unsealed: ACCEPTED")
except SystemExit as e: print("unsealed:", e)
shutil.rmtree(tmp); print("DRY", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
