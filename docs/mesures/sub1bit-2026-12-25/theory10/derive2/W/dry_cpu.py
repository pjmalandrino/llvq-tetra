"""CPU checks: no GPU, no text, no window of a lot. usage: dry_cpu.py real | toy   (two processes: the folder's modules hold one model)
real  the REAL container on RANDOM tokens: the loader against the recipe's own loader, the structure of CUT, the gate on the set full. Gaps only are printed, never a loss.
toy   a tiny random Qwen3 of 28 blocks with a planted container in the same file format: ref, gate, run and reader end to end, planted truths and faults. Its losses may be printed."""
import os, sys, types, time, copy, tempfile, json, shutil; os.environ["DEV"] = "cpu"; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
WD = Path(__file__).resolve().parent; D2 = WD.parent; sys.path[:0] = [str(WD)] + [str(D2 / x) for x in "SHGFL"]
import second as sc, numpy as np, torch
torch.set_num_threads(4); good = True; t_ = time.perf_counter(); say = lambda *a: print(f"[{time.perf_counter() - t_:5.0f}]", *a, flush=True)
def ok(nm, x): global good; good &= bool(x); say("ok  " if x else "FAIL", nm)
def show(G): [say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})") for k, (v, tol) in G.items()]; return all(v < tol for v, tol in G.values())
def fails(G): return [k for k, (v, tol) in G.items() if not v < tol]
def end(): print("ALL OK" if good else "SOME CHECK FAILED", flush=True); sys.exit(not good)

if sys.argv[1:] == ["real"]:
    sc.note = lambda m: None; L = sc.load(); P = sc.read_container(); sc.PARTS = P; sc.attach(P); say("container loaded, 83 files checked"); g = torch.Generator().manual_seed(7); X = torch.randint(0, 151000, (1, L.T), generator=g)
    a = sc.against_recipe(P, X); ok(f"1,024 random tokens: this loader against the recipe's own model, 28 block exits, worst position, relative {a:.1e}", a < 1e-3); a = sc.against_recipe(P, torch.randint(0, 151000, (1, 2048), generator=g)); ok(f"the same on 2,048 other tokens {a:.1e}", a < 1e-3)
    ks = [float((P[l]["w"]["v"] != 0).any(1).sum()) for l in P]; ok("480 value rows in every block of the files", set(ks) == {480.})
    sc.CONF = ("full",); G, R = sc.gate(X, P); ok("gate, set full, random tokens", show(G)); [say("gate", x) for x in R]
    h = copy.deepcopy(P); h[9]["v0"] = h[9]["v0"] * 1.01; k = L.cod.layers[9].self_attn.v_proj; k._forward_hooks.clear(); ok(f"planted fault, the stored value of block 9 not used: seen, {sc.against_recipe(P, X):.1e}", sc.against_recipe(P, X) > 1e-3); end()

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
fixed.L, fixed.torch, fixed.np, gain.L, dv.L, s.L, sc.L = L, torch, np, L, L, L, L; L.empty = lambda: None; TMP = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))); sc.NEUR, sc.CHAN, sc.RANK = 136, 44, dict(q=24, k=16)
def plant(d, noise):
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
    """d becomes the container: result.json with the stream errors of the RECIPE's own model, container.json, and the two models of second.py"""
    sc.CON = d; sc.WD = Path(str(d) + "_out"); sc.WD.mkdir(exist_ok=True); L.org, L.cod = copy.deepcopy(base), copy.deepcopy(base); sc.CODE = lambda: "toy"; L.ids = lambda split: IDS[split]
    if not (d / "result.json").exists():
        m = sc.recipe(None); C = sink.constants(base, np.random.default_rng([0, 2]).choice(IDS["train"], 2048), L.pe_(base, 1)); tea = copy.deepcopy(base)                          # the teacher as the build makes it: sink.py's own hooks on the original
        for l, b in enumerate(tea.layers):
            if l >= 2: b.sink = sink.Store(*((C[l][0], C[l][1]) if l >= 3 else (None, None)), C[l][2]); sink.install(b)
        pe = L.pe_(m, 2048); S = np.zeros((28, 2))
        for x in IDS["train"].reshape(-1, 2048)[CAL]:
            h = y = base.embed_tokens(torch.from_numpy(x[None]))
            for l, (a, b) in enumerate(zip(m.layers, tea.layers)): h, y = a(h, attention_mask=None, position_embeddings=pe), b(y, attention_mask=None, position_embeddings=pe); S[l] += [float((h - y).double().square().sum()), float(y.double().square().sum())]
        (d / "result.json").write_text(json.dumps(dict(args=dict(seq_len=2048, seed=0, firsts=2048, firsts_vocab=False), calib_window_indices=CAL.tolist(), drift=(S[:, 0] / S[:, 1]).tolist()))); sc.manifest()
    sc.PARTS = sc.read_container(); sc.attach(sc.PARTS)
IDS = dict(train=np.random.default_rng(0).integers(0, 211, 130 * 2048)); CAL = np.random.default_rng(1).permutation(130)[:128]; plant(TMP / "a", .25); use(TMP / "a"); X = torch.randint(0, 211, (4, L.T)); X[:, 0] = X[0, 0]; Y = X[1:].numpy()
def stop(f, *a):
    try: f(*a); return False
    except (SystemExit, AssertionError) as e: say("stopped:", str(e)[:110]); return True
sc.do_ref(sc.PARTS); ok("ref passes: the stream errors of the recipe's model come back on 128 windows", True); w = L.cod.layers[4].self_attn.o_proj.weight; w.data = w.data * 1.02; ok("planted fault, one matrix of block 4 times 1.02: ref must fail", stop(sc.do_ref, sc.PARTS)); w.data = w.data / 1.02
G, R = sc.gate(X[:1], sc.PARTS); ok("gate passes", show(G)); [say("gate", x) for x in R]
f0 = sc.answer; sc.answer = lambda net, H, R, base, on, see=None: f0(net, H, R, base, on - {max(on)}, see); ok("planted fault, the last group of the set forgotten: the gate must fail", len(fails(sc.gate(X[:1], sc.PARTS)[0]))); sc.answer = f0
f1 = sc.turned; sc.turned = lambda l, p, keep=None: f1(l, p | dict(T=np.linalg.inv(p["T"])), keep); sc.attach(sc.PARTS); sc.turned = f1; b = fails(sc.structure(sc.PARTS)); ok(f"planted fault, T read as its inverse: the gate must fail ({len(b)} checks)", b); use(TMP / "a")
p = copy.deepcopy(sc.PARTS); p[5]["rows"][0] = next(i for i in range(96) if i not in p[5]["rows"]); sc.PARTS, keep = p, sc.PARTS; ok("planted fault, one value channel wrong in one block: the gate must fail", fails(sc.structure(p))); sc.PARTS = keep
L.cod.layers[7].self_attn.k_proj._forward_hooks.clear(); ok("planted fault, the stored key of block 7 not used: the gate must fail", fails(sc.gate(X[:1], sc.PARTS)[0])); use(TMP / "a")
import read_second as rs
def stages(out=print):
    (sc.WD / "ref.json").write_text(json.dumps(dict(gap=[0.] * 28))); (sc.WD / "second.npz").unlink(missing_ok=True); sc.run(Y); z = dict(np.load(sc.WD / "second.npz")); v = {k: z[k][:, :, :4] for k in ("kl", "klR", "top1", "top1R", "ce")} | dict(conf=z["conf"], nets=z["nets"][:4]); return rs.read(z, v, z["size"], out), z
V, z = stages(); ok("V0 holds end to end", V["V0"] == "HOLDS"); ok("against itself the paired ratio does not move (W2 undecided)", V["W2"] == "UNDECIDED"); M = z["kl"].mean(-1); ok("CUT, RECON, NORESP are not REAL nor FS when the coded groups carry noise", min(np.abs(M[:, 0, i] - M[:, 0, j]).max() for i in (2, 3, 4) for j in (0, 1)) > 1e-4)
c, net, src, val = sc.setup(X[1:2]); s_ = np.array([sc.solo(net, c, k).mean() for k in range(1, 56)]); ok(f"the solo losses are stored a group at a time, worst gap {np.abs(s_ - z['solo'][0, 1:].mean(-1)).max():.1e}", np.abs(s_ - z["solo"][0, 1:].mean(-1)).max() < 1e-9); ok("group 0 has none", (z["solo"][:, 0] == 0).all()); ok("the first group's input is clean on both roads: size 0", (z["size"][:, :, :, 1, 0] == 0).all())
sys.path.insert(0, str(D2 / "T")); import dose; on = sc.members("full"); h = dose.forward(net, c["H"], src, val[0], 1., -1.)[-1]; e = float((h - sc.noresp(net, c["H"], src, on)).norm() / h.norm()); ok(f"NORESP on full against T/dose.py at a = -1, relative {e:.1e}", e < 1e-5)
f2 = fixed.forward; fixed.forward = lambda *x, **k: f2(*x, **k).roll(1, -1); (sc.WD / "second.npz").unlink(); ok("an identity off: run must stop", stop(sc.run, Y)); ok("and nothing is written", not (sc.WD / "second.npz").exists()); fixed.forward = f2
print("---- planted: the container is its own CUT, no noise"); plant(TMP / "b", 0.); use(TMP / "b"); V, z = stages(lambda x: None); M = z["kl"].mean(-1); a = np.abs(M[:, :, 2] - M[:, :, 0]).max(), np.abs(M[:, :, 3] - M[:, :, 1]).max(); ok(f"every piece of CUT is the coded one (v and o through T, q and k through the span): CUT = REAL {a[0]:.1e}, RECON = FS {a[1]:.1e} nat, five sets", max(a) < 1e-4); ok(f"reader: W3 {V['W3']}", V["W3"] == "PREDICTS")
(TMP / "b/channels/channels_03.npz").write_bytes((TMP / "a/channels/channels_04.npz").read_bytes()); ok("a file of the container changed: the loader must stop", stop(sc.read_container)); sc.WD = WD; ok("no seal: refused", (WD / "SEAL.sha256").exists() or stop(sc.check_seal)); shutil.rmtree(TMP); end()
