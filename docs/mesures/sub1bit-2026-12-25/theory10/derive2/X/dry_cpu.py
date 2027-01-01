"""CPU checks on a tiny random Qwen3 of 28 blocks with planted containers in the recipe's file format. No real weight, no text, no GPU; its losses may be printed. usage: dry_cpu.py > dry_cpu.txt"""
import os, sys, types, time, copy, tempfile, json, shutil; os.environ["DEV"] = "cpu"; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
XD = Path(__file__).resolve().parent; D2 = XD.parent; sys.path[:0] = [str(XD)] + [str(D2 / x) for x in "WSHGFL"]
import inplace as ip, second as sc, numpy as np, torch
torch.set_num_threads(4); good = True; t_ = time.perf_counter(); say = lambda *a: print(f"[{time.perf_counter() - t_:5.0f}]", *a, flush=True)
def ok(nm, x): global good; good &= bool(x); say("ok  " if x else "FAIL", nm)
def show(G): [say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})") for k, (v, tol) in G.items()]; return all(v < tol for v, tol in G.values())
def fails(G): return [k for k, (v, tol) in G.items() if not v < tol]
print("---- tiny random Qwen3, planted container"); import torch.nn.functional as F; torch.manual_seed(0); from transformers import Qwen3Config, Qwen3Model; sys.path.insert(0, str(sc.RECIPE)); import sandbox as sb, sink
cfg = Qwen3Config(hidden_size=96, num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2, head_dim=48, intermediate_size=288, vocab_size=211, max_position_embeddings=2048, attn_implementation="sdpa"); base = Qwen3Model(cfg).float().eval()
with torch.no_grad():
    for n, p in base.named_parameters():
        if n.endswith("_proj.weight"): p.normal_(0, p.shape[1] ** -.5 * (.5 if "o_proj" not in n and "down" not in n else .8))
        if "down_proj" in n: p *= 3.5 * (1 + torch.randperm(288).float()) ** -.5
        p.requires_grad_(False)
    base.embed_tokens.weight.normal_(0, .35)
Q = types.ModuleType("lib"); Q.__dict__.update(torch=torch, np=np, F=F, start=lambda w: copy.deepcopy(base), DEV="cpu", sb=sb, MODELS={"q": ("x", "0" * 40)}, R=Path("/nonexistent"), load_file=None, Path=Path, time=time, pe_=lambda m, T: m.rotary_emb(torch.zeros(1, 1, m.config.hidden_size), torch.arange(T)[None]), say=say); sys.modules["lib"] = Q
import structure as s, derived as dv, gain, fixed, level as L; from safetensors.torch import save_file
fixed.L, fixed.torch, fixed.np, gain.L, dv.L, s.L, sc.L = L, torch, np, L, L, L, L; ip.L = L; L.empty = lambda: None; TMP = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))); sc.NEUR, sc.CHAN, sc.RANK = 136, 44, dict(q=24, k=16)
def plant(d, noise):          # copied from ../W/dry_cpu.py
    """a container in the recipe's file format. noise 0: the coded matrices are the cut ones, q and k included"""
    for x in ("recon", "sink", "channels"): (d / x).mkdir(parents=True)
    g = torch.Generator().manual_seed(1); N_ = lambda x: x + noise * x.abs().mean() * torch.randn(x.shape, generator=g, dtype=x.dtype) * (x != 0)
    C = sink.constants(base, np.random.default_rng([0, 2]).choice(IDS["train"], 2048), L.pe_(base, 1))
    for l, b in enumerate(base.layers):
        w = {t: b.get_submodule(p).weight.data.double() for t, p in L.PATHS.items()}; T = torch.linalg.qr(torch.randn(2, 48, 48, generator=g, dtype=torch.float64))[0] * (.5 + 2 * torch.rand(2, 48, 1, generator=g, dtype=torch.float64)); rows = torch.randperm(96, generator=g)[:44].sort()[0]; m = torch.zeros(96, dtype=torch.float64); m[rows] = 1; I = torch.zeros(288, dtype=torch.float64); I[torch.argsort(-w["down"].square().sum(0))[:136]] = 1; r = {}
        r["v"] = N_(torch.einsum("gij,gjb->gib", T, w["v"].view(2, 48, 96)).reshape(96, 96) * m[:, None]); r["o"] = N_((torch.einsum("aghi,gij->aghj", w["o"].view(96, 2, 2, 48), torch.linalg.inv(T)) * m.view(2, 1, 48)).reshape(96, 192)); r["gate"], r["up"], r["down"] = N_(w["gate"] * I[:, None]), N_(w["up"] * I[:, None]), N_(w["down"] * I)
        for t, k in (("q", 24), ("k", 16)): U, S_, V = torch.linalg.svd(w[t], full_matrices=False); A, B = U[:, :k], U[:, :k].T @ w[t]; r[t] = N_(A) @ N_(B)
        x = {f"layers.{l}.{n}": p.detach().clone() for n, p in b.named_parameters()} | {f"layers.{l}.{L.PATHS[t]}.weight": v.float().contiguous() for t, v in r.items()}
        if l >= 3: x |= {f"layers.{l}.sink.{t}_norm.weight": torch.ones(96) for t in "kv"}
        if l >= 2: np.savez(d / f"sink/sink_{l:02d}.npz", h=C[l][2].numpy(), **({} if l < 3 else dict(k=C[l][0].numpy(), v=(torch.einsum("gij,gj->gi", T, C[l][1].double().view(2, 48)).reshape(-1) * m).float().numpy())))
        save_file(x, str(d / f"recon/block_{l:02d}.safetensors")); np.savez(d / f"channels/channels_{l:02d}.npz", rows=rows.numpy(), T=T.numpy())
def use(d):
    sc.CON = d; sc.WD = Path(str(d) + "_out"); sc.WD.mkdir(exist_ok=True); L.org, L.cod = copy.deepcopy(base), copy.deepcopy(base); sc.CODE = ip.CODE = lambda: "toy"
    if not (sc.WD / "container.json").exists(): (d / "result.json").write_text("{}"); sc.manifest()
    ip.PARTS = sc.PARTS = sc.read_container(); sc.attach(ip.PARTS); ip.build(); ip.XD = sc.WD
def aqref(X):
    """AutoQuant's R by its own steps (prices/rl.py), written with the recipe's hooks and the recipe's own model: Put, then the original's stored value for v+o"""
    m = sc.recipe(None); C = sink.constants(base, np.random.default_rng([0, 2]).choice(IDS["train"], 2048), L.pe_(base, 1)); pe = L.pe_(base, X.shape[1]); out = np.zeros((len(X), 28, 3)); att = lambda b, h: b.self_attn(hidden_states=b.input_layernorm(h), attention_mask=None, position_embeddings=pe)[0]; mlp = lambda b, h: b.mlp(b.post_attention_layernorm(h))
    for i, x in enumerate(torch.from_numpy(X)):
        ref = base(input_ids=x[None], use_cache=False).last_hidden_state[0, :-1]
        with torch.enable_grad():
            h = base.embed_tokens(x[None]).requires_grad_(True); ys, ins = [], []
            for b in m.layers: a = att(b, h); u = h + a; z = mlp(b, u); ys += [a, z]; ins += [h.detach(), u.detach()]; h = u + z; h = sink.first(h, b.sink.h) if getattr(b, "sink", None) is not None else h
            E = base.embed_tokens.weight; f = m.norm(h)[0, :-1]; lt = (ref @ E.T).log_softmax(-1); k = (lt.exp() * (lt - (f @ E.T).log_softmax(-1))).sum(-1).mean(); G = torch.autograd.grad(k, ys)
        for l, b in enumerate(m.layers):
            for q, g in enumerate(ip.KINDS):
                w = {t: b.get_submodule(L.PATHS[t]).weight for t in dict(qk="qk", vo="vo", mlp=("gate", "up", "down"))[g]}; keep = {t: p.data for t, p in w.items()}
                for t, p in w.items(): p.data = base.layers[l].get_submodule(L.PATHS[t]).weight.data
                v = b.sink.v if g == "vo" and l >= 3 else None
                if v is not None: b.sink.v = C[l][1]
                s = 2 * l + (g == "mlp"); out[i, l, q] = float((G[s] * (ys[s].detach() - (mlp if g == "mlp" else att)(b, ins[s]))).sum())
                for t, p in w.items(): p.data = keep[t]
                if v is not None: b.sink.v = v
    return out, C
IDS = dict(train=np.random.default_rng(0).integers(0, 211, 130 * 2048)); L.ids = lambda s_: IDS[s_]; plant(TMP / "a", .25); use(TMP / "a"); X = torch.randint(0, 211, (3, L.T)); Y = np.random.default_rng(3).integers(0, 211, (2, 2048)); Rs, C = aqref(Y); G = ip.gate(X[:1], Y, Rs, C); ok("gate passes (the reference R is formed by AutoQuant's steps with the recipe's hooks)", show(G))
o0 = ip.Window.out; ip.Window.out = lambda s_, n, k, h, r: o0(s_, n, k, h, r) * (1.001 if n == "CUT" and k == 30 else 1); ok("planted fault, one answer of CUT 0.1 % too large: the gate must fail", fails(ip.gate(X[:1], Y[:1], Rs[:1], C))); ip.Window.out = o0
p0 = ip.pull; ip.pull = lambda *a: np.roll(p0(*a), 1); b = fails(ip.gate(X[:1], Y[:1], Rs[:1], C)); ok(f"planted fault, gradients given to the next group: the gate must fail ({len(b)} checks)", len(b) >= 3); ip.pull = p0
# the stage run and the reader. ../W/second.npz on the toy, by ../W/'s own networks
def second(X):
    k = np.zeros((len(X), 1, 5, 256))
    for i in range(len(X)): c, net, src, val = sc.setup(X[i:i + 1]); k[i, 0] = [fixed.metrics(net, c, h)[0] for h in sc.nets(net, c["H"], src, val, sc.members("full"))]
    return dict(nets=np.array(sc.NETS), kl=k)
ip.VD = sc.WD; (sc.WD / "lot2.json").write_text("{}"); W2 = second(X); ip.run(X.numpy(), W2); z = dict(np.load(ip.XD / "inplace.npz")); import read_inplace as rd; one = {n: np.arange(84.) for n in ("S1", "R", "L")}; ok("reader: X0 holds end to end", rd.read(z, one)["X0"] == "HOLDS")
ok("base REAL is not ../W/'s REAL: block 0's attention is coded here", np.abs(z["base"][:, 0].mean(-1) - W2["kl"][:, 0, 0].mean(-1)).max() > 1e-4); (ip.XD / "inplace.npz").unlink(); W2["kl"][1, 0, 2] += 1e-3
try: ip.run(X.numpy(), W2); ok("../W/ off by 1e-3 nat: run must stop", False)
except SystemExit as e: say(str(e)[:120]); ok("../W/ off by 1e-3 nat: run stops and writes nothing", not (ip.XD / "inplace.npz").exists())
print("---- planted: a container that IS the original but for the groups named. One first token everywhere, so that the stored first position is exact")
def exact(d, eps):
    """coded = original x (1 + eps x noise) for the groups of eps, the original for the others; T = 1, every channel, every neuron"""
    for x in ("recon", "sink", "channels"): (d / x).mkdir(parents=True)
    g = torch.Generator().manual_seed(2); h = base.embed_tokens(torch.zeros(1, 1, dtype=torch.long)); pe = L.pe_(base, 1)
    for l, b in enumerate(base.layers):
        x = {f"layers.{l}.{n}": p.detach().clone() for n, p in b.named_parameters()}; n = b.input_layernorm(h); k0, v0 = b.self_attn.k_proj(n)[0, 0], b.self_attn.v_proj(n)[0, 0]; h = b(h, attention_mask=None, position_embeddings=pe); h = h[0] if isinstance(h, tuple) else h
        for q, ts in dict(qk="qk", vo="vo", mlp=("gate", "up", "down")).items():
            if (l, q) in eps: x |= {f"layers.{l}.{L.PATHS[t]}.weight": x[f"layers.{l}.{L.PATHS[t]}.weight"] * (1 + eps[l, q] * torch.randn(x[f"layers.{l}.{L.PATHS[t]}.weight"].shape, generator=g)) for t in ts}
        if l >= 3: x |= {f"layers.{l}.sink.{t}_norm.weight": torch.ones(96) for t in "kv"}
        if l >= 2: np.savez(d / f"sink/sink_{l:02d}.npz", h=h[0, 0].numpy(), **({} if l < 3 else dict(k=k0.numpy(), v=v0.numpy())))
        save_file(x, str(d / f"recon/block_{l:02d}.safetensors")); np.savez(d / f"channels/channels_{l:02d}.npz", rows=np.arange(96), T=np.stack([np.eye(48)] * 2))
sc.RANK = dict(q=95, k=95); X[:, 0] = 0; gi = ip.GROUPS.index
def prices(eps, nm): exact(TMP / nm, eps); use(TMP / nm); w = ip.Window(X[:1]); B, K, R = ip.one(w); B, K = B.mean(-1), K.mean(-1); return B, B[0] - K[0], R, K[4], B[3] - K[3]
big = {(l, q): .3 for l in range(28) for q in ip.KINDS if (l, q) not in ((4, "qk"), (11, "vo"), (17, "mlp"), (20, "qk"))} | {(20, "qk"): .003}
B, T, R, So, O = prices(big, "b"); e = max(abs(v[gi(g)]) for v in (T, R, So, O) for g in ((4, "qk"), (11, "vo"), (17, "mlp"))); ok(f"three groups whose coded weights are the original's have TRUE, GRAD and SOLO 0, worst {e:.1e} nat, in a network at {B[0]:.2f} nat", e < 2e-6 and B[0] > .1)
i = gi((20, "qk")); ok(f"a group with a small error inside that damaged network: GRAD {R[i]:+.2e}, TRUE {T[i]:+.2e}, SOLO {So[i]:+.2e}", abs(R[i] / T[i] - 1) < .05)
B, T, R, So, O = prices({g: .02 for g in ip.GROUPS}, "c"); r = lambda p: 1 - ((T - p) ** 2).sum() / (T ** 2).sum(); ok(f"every error small, L is quadratic: GRAD - SOLO gives TRUE, R1 {r(R - So):.4f}; GRAD alone {r(R):.3f}, SOLO alone {r(So):.3f}. Loss {B[0]:.1e} nat", r(R - So) > .98)
shutil.rmtree(TMP); print("ALL OK" if good else "SOME CHECK FAILED", flush=True); sys.exit(not good)
