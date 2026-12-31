"""CPU plumbing check: no real weights, no text, no GPU; its losses may be printed. usage: dry_cpu.py > dry_cpu.txt
I.  A float64 toy (12 MLP groups, a coder that keeps the high-energy neurons and adds noise) drives the same functions: planted truths to 1e-10.
II. A TINY RANDOM Qwen3 of 28 blocks, coded by the REAL builder (carto.py and the matquant binary): ../S/build_float.py, then the build, gate, fit, run and reader of this folder, end to end."""
import os, sys, types, time, copy, tempfile, json, shutil; os.environ["DEV"] = "cpu"; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
VD = Path(__file__).resolve().parent; D2 = VD.parent; sys.path[:0] = [str(VD), str(D2 / "S"), str(D2 / "H"), str(D2 / "G"), str(D2 / "F"), str(D2 / "L")]
import confirm as cf, build_float as b; ca = b.ca
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4); good = True; t_ = time.perf_counter(); say = lambda *a: print(f"[{time.perf_counter() - t_:5.0f}]", *a, flush=True)
def ok(nm, x): global good; good &= bool(x); say("ok  " if x else "FAIL", nm)
def show(G): [say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})") for k, (v, tol) in G.items()]; return all(v < tol for v, tol in G.values())

print("---- I. float64 toy"); N0, D0, W0, KEEP0, T0, V0 = 13, 24, 96, 24, 48, 200; dt = torch.float64
class Toy:
    """groups 1 to 12: down (silu(gate x) * up x), x = h over its rms. Energy of the neurons falls as a power: the coder keeps the 24 largest of 96"""
    def __init__(s, seed):
        g = torch.Generator().manual_seed(seed); R = lambda *a: torch.randn(*a, generator=g, dtype=dt); s.N, s.E, s.ix = N0, R(V0, D0) * .5, torch.arange(16, T0 - 1); s.P = {}; scale = (1 + torch.arange(W0, dtype=dt)) ** -.7
        for k in range(1, N0): p = torch.randperm(W0, generator=g); s.P[0, k] = [R(W0, D0) / D0 ** .5 * 1.5, R(W0, D0) / D0 ** .5 * 1.5, R(D0, W0) * scale[p]]
        for k in range(1, N0):
            G, U, W = s.P[0, k]; o = torch.argsort(-W.pow(2).sum(0)); I = dict(zip((2, 3, 4), (o[:KEEP0], torch.randperm(W0, generator=g)[:KEEP0], o[KEEP0:2 * KEEP0])))
            for j, i in I.items(): m = torch.zeros(W0, dtype=dt); m[i] = 1; s.P[j, k] = [G * m[:, None], U * m[:, None], W * m]
            s.P[1, k] = [x + .25 * x.abs().mean() * R(*x.shape) * (x != 0) for x in s.P[2, k]]
        H = [None, R(1, T0, D0)]
        for k in range(1, N0): H.append(H[k] + s.raw(0, k, H[k]))
        s.H = H; s.c = dict(H=H, lp=[cf.logq(s, H[-1])], nxt=[torch.zeros(len(s.ix), dtype=torch.long)])
    def raw(s, j, k, h): G, U, W = s.P[j, k]; x = h * (h.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt(); return (F.silu(x @ G.T) * (x @ U.T)) @ W.T
    def fix(s, h, k): return torch.cat([s.H[k + 1][:, :1], h[:, 1:]], 1) if hasattr(s, "H") else h
    def zero(s, x): return torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:]], 1)
    def head(s, h): return h * (h.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
    def pick(s, h): return h[:, s.ix]
def losses(t, on):
    val = {j: {k: t.raw(j, k, t.H[k]) for k in range(1, N0)} for j in range(5)}; src = {k: val[1][k] - val[0][k] for k in val[0]}; hs = list(cf.nets(t, t.H, src, val, on)); lr = cf.logq(t, hs[0]); M = np.stack([cf.metrics(t.c, cf.logq(t, h), lr) for h in hs]); return hs, M[:, 0].mean(-1), M[:, 3].mean(-1), M
sets = {c: cf.members(c, N0) for c in cf.CONF}; worse, lossw, gaps, clos = [], [], [], []
for seed in range(8):
    t = Toy(seed); hs, Lx, Dx, M = losses(t, sets["full"]); A, B = cf.addition(t, t.c, {v: t.pick(t.head(h))[0] for v, h in zip(cf.FOUR, hs)}, 5); J, a, c = cf.split(M[:4, 0], A[0]); worse.append(Dx[4] / Dx[2]); lossw.append(abs(Lx[4] / Lx[0] - 1) - abs(Lx[2] / Lx[0] - 1)); clos.append(np.abs(np.r_[B - M[:4, 0], (cf.split(B, A[0])[1] + cf.split(B, A[0])[2] - J)[None]]).max())
    if not seed: say("toy 0: L of", dict(zip(cf.NETS, np.round(Lx, 4))), "J", round(float(J.mean()), 4), "after the head", round(float(a.mean()), 4), "before", round(float(c.mean()), 4), "logit defect", round(float(A[2].mean()), 3))
    q = copy.copy(t); q.P = dict(t.P) | {(1, k): t.P[2, k] for k in range(1, N0)}; e = []
    for on in sets.values(): h, l, d, m = losses(q, on); e += [abs(l[2] - l[0]), abs(l[3] - l[1]), abs(cf.split(l[:4], 0.)[0])]
    h, l, d, m = losses(q, sets["full"]); A, B = cf.addition(q, q.c, {v: q.pick(q.head(x))[0] for v, x in zip(cf.FOUR, h)}); e += [np.abs(A[0] - B[0]).max(), np.abs(A[1]).max(), A[2].max()]; gaps.append(max(e))
ok(f"planted, coded = CUT, 8 toys x 5 sets: CUT = REAL, RECON = FS, J = 0, z_add = z_REAL, worst {max(gaps):.1e}", max(gaps) < 1e-10)
ok(f"the split of J closes a position, slices of 5 against the losses of the networks, worst of 8 toys {max(clos):.1e} nat", max(clos) < 1e-10)
ok(f"the coder keeps the high-energy neurons: CUT_perm is farther from REAL than CUT in every toy, D ratio {min(worse):.2f} to {max(worse):.2f}", min(worse) > 1); ok(f"the same on the loss, |rel(CUT_perm)| - |rel(CUT)| {min(lossw):+.3f} to {max(lossw):+.3f}", min(lossw) > 0)

print("---- II. tiny random Qwen3, coded by the real builder"); torch.manual_seed(0); from transformers import Qwen3Config, Qwen3Model
cfg = Qwen3Config(hidden_size=96, num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2, head_dim=48, intermediate_size=288, vocab_size=211, max_position_embeddings=2048, attn_implementation="sdpa"); base = Qwen3Model(cfg).float().eval()
with torch.no_grad():
    for n, p in base.named_parameters():
        if n.endswith("_proj.weight"): p.normal_(0, p.shape[1] ** -.5 * (.5 if "o_proj" not in n and "down" not in n else .8))
        if "down_proj" in n: p *= 3.5 * (1 + torch.randperm(288).float()) ** -.5                                                                     # a few neurons hold most of the energy
        p.requires_grad_(False)
    base.embed_tokens.weight.normal_(0, .35)
Q = types.ModuleType("lib"); Q.__dict__.update(torch=torch, np=np, F=F, start=lambda w: copy.deepcopy(base), DEV="cpu", sb=None, MODELS={"q": ("x", "0" * 40)}, R=Path("/nonexistent"), load_file=None, Path=Path, time=time, pe_=lambda m, T: m.rotary_emb(torch.zeros(1, 1, m.config.hidden_size), torch.arange(T)[None]), say=say); sys.modules["lib"] = Q
import structure as s, derived as dv, gain, fixed, level as L; from safetensors.torch import save_file, load_file
fixed.L, fixed.torch, fixed.np, gain.L, dv.L, s.L, cf.L = L, torch, np, L, L, L, L; L.empty = lambda: None; TMP = Path(tempfile.mkdtemp())
T = 256; a = ca.parse_args(["--model", "x", "--revision", "0", "--device", "cpu", "--threads", "4", "--calib", "8", "--seq-len", str(T), "--kl-windows", "2", "--bpw", "1.0", "--candidates", "product,neurons", "--out", str(TMP)])
def toy(cls, out, seed=3):
    """as ../S/dry_cpu.py: Map.__init__ reads the Hub, so its fields are set by hand"""
    m = cls.__new__(cls); m.a, m.t0, m.out, m.tmp = a, time.perf_counter(), out, out / "tmp"; out.mkdir(parents=True); ca.sb.pin_matquant(m.tmp); m.logfile = open(out / "map.log", "a"); m.model = copy.deepcopy(base); m.cfg, m.head = cfg, m.model.embed_tokens.weight; m.heads = ca.Heads(a, cfg, 48); X = np.random.default_rng(seed).integers(0, 211, (10, T)); m.W, m.V = X[:8], X[8:]; m.pe = m.model.rotary_emb(torch.zeros(1, 1, 96), torch.arange(T)[None]); m.res = {}; return m
class Con(ca.Map):
    """mask/build_sub1.py's class B, copied"""
    def read(s_, L_, group, V, Yv, final, built):
        for (c, kind), (x, bits, info, sec) in built.items(): save_file({t: torch.as_tensor(y).float().cpu().contiguous().clone() for t, y in x.items()}, str(s_.out / f"{L_:02d}.{group}.{c}.safetensors"))
    def attn(s_, L_, S, Ys, V, Yv, f, want): super().attn(L_, S, Ys, V, Yv, f, [x for x in want if x[0] == "product" and x[1] == "coded"])
    def mlp(s_, L_, S, Y, V, Yv, f, want): super().mlp(L_, S, Y, V, Yv, f, [x for x in want if x[0] == "neurons" and x[1] == "coded"])
ca.Map.say = lambda s_, x: None; C = TMP / "con"; toy(Con, C).run(); m = toy(b.Float, TMP / "S"); m.con, m.parts = C, TMP / "S/parts"; m.run(); say("container coded and S's parts written by the real builder")
def build(name, seed=3):
    m = toy(cf.builder(b), TMP / name, seed); m.con, m.parts, m.old = C, TMP / name / "parts", TMP / "S/parts"; m.run(); return m, {k: (max(v for v, _ in x), x[0][1]) for k, x in m.res.items()}
m, G = build("V"); ranks = m.ranks; ok("stage build: CUT comes back, score and decomposition are the coder's", show(G)); ok("another calibration text: the build must fail", not all(v < tol for v, tol in build("other", 4)[1].values()))
rd = lambda d: {int(p.name[:2]): load_file(str(p)) for p in sorted((TMP / d / "parts").glob("*.safetensors"))}; ps, pv = rd("S"), rd("V"); kept = len(ps[0]["I"]); say("ranks", ranks, "neurons", kept, "of 288; score held by CUT / CUT_perm / CUT_next, MLP, mean", np.round(np.mean([p["share_mlp"].numpy() for p in pv.values()], 0), 3)); cf.attach(ps, pv)
def code(get):
    for l in range(28):
        for t, pth in L.PATHS.items():
            if l or t not in "qkvo": L.cod.layers[l].get_submodule(pth).weight.data = get(l, t).clone()
con = {l: {t: x for g in ("attn.product", "mlp.neurons") if l or g[0] == "m" for t, x in load_file(str(C / f"{l:02d}.{g}.safetensors")).items()} for l in range(28)}; code(lambda l, t: con[l][t])
SF = TMP / "sfit"; SF.mkdir(); cf.VD = TMP / "out"; cf.VD.mkdir(); (cf.VD / "build.json").write_text("{}"); (cf.VD / "lot2.json").write_text("{}"); (SF / "build.json").write_text("{}"); cf.SD = SF; cf.CODE = lambda: "toy"; X = torch.randint(0, 211, (6, L.T)); X[:, 0] = X[0, 0]; Y = X[3:].numpy(); cf.PS = ps; j = dict(ranks=ranks, cut_gap=max(v for k, (v, _) in G.items() if "S/w/parts, relative" in k))
def sfit():
    """S/fit.npz on the toy, by S's own function"""
    S = []
    for w in range(3): c, net, src, val = cf.setup(X[w:w + 1]); val = {i: val[min(i, 2)] for i in range(4)}; n = copy.copy(net); n.M = net.M[:3] + (net.M[2],); S.append(s.measure(n, c["H"], val, dv.clean(X[(w + 1) % 3:(w + 1) % 3 + 1]), w))
    np.savez(SF / "fit.npz", S=np.stack(S))
def gate(): G, R = cf.gate(X[:1], X[1:2], ps, pv, ranks, j["cut_gap"]); r = show(G); [say("gate", x) for x in R]; return r
ok("gate passes", gate()); f0 = cf.answer; cf.answer = lambda net, H, R, base, on, see=None: f0(net, H, R, base, on - {max(on)}, see); ok("planted fault, the last group of the set forgotten: the gate must fail", not gate()); cf.answer = f0
w = cf.PERM.layers[5].mlp.gate_proj.weight.data; q = w.clone(); w[int(pv[5]["I_perm"][0])] = 0; ok("planted fault, one neuron of CUT_perm half lost (its gate row at 0): the gate must fail", not all(v < tol for v, tol in cf.structure(ps, pv, ranks).values())); cf.PERM.layers[5].mlp.gate_proj.weight.data = q
import read_confirm as rc; rc.KEPT, rc.RANKS = kept, [ranks[t] for t in "qkvo"]; ld = lambda p: dict(np.load(p))
def stages(out=print):
    for f in cf.VD.glob("*.npz"): f.unlink()
    sfit(); cf.do_fit(X[:3].numpy()); cf.run(Y, pv, j); z = ld(cf.VD / "confirm.npz"); return rc.read(z, ld(cf.VD / "fit.npz"), out), z
V, z = stages(); ok("V0 holds end to end", V["V0"] == "HOLDS"); S_ = ld(cf.VD / "fit.npz")["S"].sum(0)[2]; q = np.sqrt([S_[2:, j, j] for j in (2, 3, 4)]); ok("c times the size of each stand-in is the size of CUT under NAT_0.5, groups 2 to 55", np.allclose(z["c"][:, 2:] * q[1:], q[0], rtol=1e-12)); M = z["kl"].mean(-1); ok("CUT is not REAL when the coded group is not the cut group", np.abs(M[:, :, 2] - M[:, :, 0]).max() > 1e-3); ok(f"the coder keeps the high-energy neurons: CUT_perm farther from REAL than CUT, sets mlp and full (B2 {V['B2']})", all(z["klR"][:, i, 4].mean() > z["klR"][:, i, 2].mean() for i in (0, 2)))
o = ld(SF / "fit.npz"); o["S"][1, 1, 7, 1, 0] *= 1.5; (cf.VD / "fit.npz").unlink(); np.savez(SF / "fit.npz", **o)
try: cf.do_fit(X[:3].numpy()); ok("S/fit.npz moved: fit must stop", False)
except SystemExit as e: say(e); ok("S/fit.npz moved: fit stops and writes nothing", not (cf.VD / "fit.npz").exists())
print("---- II b. planted: coded = CUT exactly"); W_ = lambda M: (lambda l, t: M.layers[l].get_submodule(L.PATHS[t]).weight.data); code(W_(cf.CUT)); V, z = stages(lambda x: None); M = z["kl"].mean(-1); J = M[:, :, 2] + M[:, :, 3] - M[:, :, 1] - M[:, :, 0]
ok(f"CUT = REAL {np.abs(M[:, :, 2] - M[:, :, 0]).max():.1e}, RECON = FS {np.abs(M[:, :, 3] - M[:, :, 1]).max():.1e}, J = 0 {np.abs(J).max():.1e} nat, five sets, worst window; L_add = L_REAL {np.abs(z['Ladd'].mean(-1) - M[:, 0, 0]).max():.1e}", max(np.abs(M[:, :, 2] - M[:, :, 0]).max(), np.abs(M[:, :, 3] - M[:, :, 1]).max(), np.abs(J).max(), np.abs(z["Ladd"].mean(-1) - M[:, 0, 0]).max()) < 1e-5); ok(f"reader: A2 {V['A2']}, A2c {V['A2c']}, B2 {V['B2']}, B2n {V['B2n']}", V["A2"] == "PREDICTS" and V["A2c"] == "COMPOSES")
print("---- II c. planted: CUT_perm and CUT_next are CUT with the last matrix times .5 and .25, so c must be 2 and 4 and the scaled stand-ins must be CUT"); code(lambda l, t: con[l][t]); keep = {}
for M_, f_ in ((cf.PERM, .5), (cf.NEXT, .25)):
    for l in range(28):
        for t, pth in L.PATHS.items(): q = M_.layers[l].get_submodule(pth).weight; q.data = W_(cf.CUT)(l, t) * (f_ if t in ("o", "down") else 1)
V, z = stages(lambda x: None); M = z["kl"].mean(-1); e = np.abs(z["c"][:, 2:] / np.array([[2.], [4.]]) - 1).max(), np.abs(M[:, :, 6:] - M[:, :, 2:3]).max(), np.abs(M[:, :, 4:6] - M[:, :, 2:3]).max(); ok(f"c = 2 and 4, worst relative gap {e[0]:.1e}; scaled stand-ins against CUT, five sets, worst {e[1]:.1e} nat; unscaled ones {e[2]:.1e} nat", e[0] < 1e-5 and e[1] < 1e-5 and e[2] > 1e-3 and (z["c"][:, :2] == 1).all())
f1 = fixed.forward; fixed.forward = lambda *x: f1(*x).roll(1, -1); (cf.VD / "confirm.npz").unlink()
try: cf.run(Y, pv, j); ok("an identity off: run must stop", False)
except SystemExit as e: ok("an identity off: run stops and writes nothing", not (cf.VD / "confirm.npz").exists())
fixed.forward = f1; cf.VD = VD
try: (ok("no seal", True) if (VD / "SEAL.sha256").exists() else cf.check_seal())
except SystemExit as e: say(e); ok("no seal: refused", True)
shutil.rmtree(TMP); print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
