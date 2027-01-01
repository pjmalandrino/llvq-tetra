"""CPU plumbing check on a TINY RANDOM Qwen3 and random tokens, in a temporary folder: the REAL builder (carto.py and the matquant binary) codes the toy, build_float.py rebuilds its float twin, then gate, fit, run and reader of structure.py. No real weights, no text, so its losses may be printed.
Then two planted containers: coded = CUT exactly (CUT must be REAL in the five sets) and coded = the builder's own (it must not). usage: dry_cpu.py > dry_cpu.txt"""
import os, sys, types, time, copy, tempfile, json, shutil; os.environ["DEV"] = "cpu"; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
SD = Path(__file__).resolve().parent; D2 = SD.parent; sys.path[:0] = [str(SD), str(D2 / "H"), str(D2 / "G"), str(D2 / "F"), str(D2 / "L")]
import build_float as b; ca = b.ca
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4); torch.manual_seed(0); from transformers import Qwen3Config, Qwen3Model
cfg = Qwen3Config(hidden_size=96, num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2, head_dim=48, intermediate_size=288, vocab_size=211, max_position_embeddings=2048, attn_implementation="sdpa"); base = Qwen3Model(cfg).float().eval()
with torch.no_grad():
    for n, p in base.named_parameters():
        if n.endswith("_proj.weight"): p.normal_(0, p.shape[1] ** -.5 * (.5 if "o_proj" not in n and "down" not in n else .8))
        p.requires_grad_(False)
    base.embed_tokens.weight.normal_(0, .35)
Q = types.ModuleType("lib"); t_ = time.perf_counter(); Q.__dict__.update(torch=torch, np=np, F=F, start=lambda w: copy.deepcopy(base), DEV="cpu", sb=None, MODELS={"q": ("x", "0" * 40)}, R=Path("/nonexistent"), load_file=None, Path=Path, time=time, pe_=lambda m, T: m.rotary_emb(torch.zeros(1, 1, m.config.hidden_size), torch.arange(T)[None]), say=lambda *a: print(f"[{time.perf_counter() - t_:5.0f}]", *a, flush=True)); sys.modules["lib"] = Q
import structure as s, derived as dv, gain, fixed, level as L; from safetensors.torch import save_file, load_file
fixed.L, fixed.torch, fixed.np, gain.L, dv.L, s.L = L, torch, np, L, L, L; L.empty = lambda: None; say = L.say; good = True; TMP = Path(tempfile.mkdtemp())
def ok(nm, x): global good; good &= bool(x); say("ok  " if x else "FAIL", nm)
def show(G): [say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})") for k, (v, tol) in G.items()]; return all(v < tol for v, tol in G.values())
# ---- the builder on the toy
T = 256; a = ca.parse_args(["--model", "x", "--revision", "0", "--device", "cpu", "--threads", "4", "--calib", "8", "--seq-len", str(T), "--kl-windows", "2", "--bpw", "1.0", "--candidates", "product,neurons", "--out", str(TMP)]); rng = np.random.default_rng(3)
def toy(cls, out, seed=3):
    """Map.__init__ reads the Hub: its fields are set by hand. Everything after it is the builder's own"""
    m = cls.__new__(cls); m.a, m.t0, m.out, m.tmp = a, time.perf_counter(), out, out / "tmp"; out.mkdir(parents=True); ca.sb.pin_matquant(m.tmp); m.logfile = open(out / "map.log", "a"); m.model = copy.deepcopy(base); m.cfg, m.head = cfg, m.model.embed_tokens.weight; m.heads = ca.Heads(a, cfg, 48); X = np.random.default_rng(seed).integers(0, 211, (10, T)); m.W, m.V = X[:8], X[8:]; m.pe = m.model.rotary_emb(torch.zeros(1, 1, 96), torch.arange(T)[None]); m.res = {}; return m
class Con(ca.Map):
    """mask/build_sub1.py's class B, copied"""
    def read(s_, L_, group, V, Yv, final, built):
        for (c, kind), (x, bits, info, sec) in built.items(): save_file({t: torch.as_tensor(y).float().cpu().contiguous().clone() for t, y in x.items()}, str(s_.out / f"{L_:02d}.{group}.{c}.safetensors"))
    def attn(s_, L_, S, Ys, V, Yv, f, want): super().attn(L_, S, Ys, V, Yv, f, [x for x in want if x[0] == "product" and x[1] == "coded"])
    def mlp(s_, L_, S, Y, V, Yv, f, want): super().mlp(L_, S, Y, V, Yv, f, [x for x in want if x[0] == "neurons" and x[1] == "coded"])
ca.Map.say = lambda s_, x: None; C = TMP / "con"; toy(Con, C).run(); say("toy container coded by the real builder,", len(list(C.glob("*.safetensors"))), "files")
def build(name, con, seed=3): m = toy(b.Float, TMP / name, seed); m.con, m.parts = con, TMP / name / "parts"; m.run(); b.finish(m, TMP / name / "build.json", {}, {}); return m
m = build("float", C); j = json.loads((TMP / "float/build.json").read_text()); say("ranks", j["ranks"], "neurons kept", set(j["kept"].values()), "of 288"); ok("the block coded again is the container's, bit for bit", all(v == 0 for k, x in m.res.items() if "coded again" in k for v, _ in x))
try: build("other", C, seed=4); ok("another calibration text: the build must fail", False)
except SystemExit: ok("another calibration text: the build must fail", True)
P = {int(f[:2]): load_file(str(TMP / "float/parts" / f)) for f in j["parts"]}; s.attach(P)
# ---- the stages
def code(get):
    """weights of the coded model"""
    for l in range(28):
        for t, pth in L.PATHS.items():
            if l or t not in "qkvo": L.cod.layers[l].get_submodule(pth).weight.data = get(l, t).clone()
con = {l: {t: x for g in ("attn.product", "mlp.neurons") if l or g[0] == "m" for t, x in load_file(str(C / f"{l:02d}.{g}.safetensors")).items()} for l in range(28)}; code(lambda l, t: con[l][t])
TH_ = TMP / "H"; TH_.mkdir(); dv.HD = TH_; dv.GFIT, dv.GNPZ, dv.FNPZ, gain.FNPZ, gain.GD = (TMP / x for x in ("gfit.npz", "ggain.npz", "fixed.npz", "fixed.npz", "G")); dv.CODE = lambda: "toy"; (TMP / "G").mkdir(); s.SD, s.HNPZ, s.HFIT, s.CODE = TMP / "S", TH_ / "derived.npz", TH_ / "fit.npz", lambda: "toy"; s.SD.mkdir(); (s.SD / "build.json").write_text("{}"); gain.CODE = lambda: "toy"
X = torch.randint(0, 211, (6, L.T)); X[:, 0] = X[0, 0]; Y = X[3:].numpy(); import read_struct
def previous():
    """the arrays of ../H/ on the toy, by H's own stages"""
    for f in list(TH_.glob("*.npz")) + list(s.SD.glob("*.npz")) + list((TMP / "G").glob("*.npz")) + list(TMP.glob("*.npz")): f.unlink()
    K = np.zeros((3, 2, L.NPOS))
    for w in range(3): c, net, src = fixed.setup(X[3 + w:4 + w]); K[w] = [fixed.metrics(net, c, fixed.forward(net, c["H"], gain.modes(v), src))[0] for v in ("REAL", "FS")]
    np.savez(gain.FNPZ, var=["REAL", "FS"], kl=K); np.savez(dv.GFIT, G_scalar=np.zeros(56)); np.savez(dv.GNPZ, nets=["G_scalar"], kl=K[:, 1:2]); dv.do_fit(X[:3].numpy()); dv.run(Y)
ld = lambda p: dict(np.load(p))
def stages(name, reader=print):
    previous(); s.do_fit(X[:3].numpy()); s.run(Y); z = ld(s.SD / "struct.npz"); V = read_struct.read(z, ld(s.HNPZ), ld(s.SD / "fit.npz"), ld(s.HFIT), reader); Lm = z["kl"].mean((0, 3)); say(name, "| rel by set, FS, CUT, REFIT, CUT_g, RECON:", {c: [round(float(x), 4) for x in Lm[i, 1:] / Lm[i, 0] - 1] for i, c in enumerate(s.CONF)}); return V, z
print("---- A. coded = the real builder on the toy"); ok("gate passes", show(s.gate(X[:1], X[1:2], P, j["ranks"])))
f0 = s.answer; s.answer = lambda net, H, R, base, on, see=None: f0(net, H, R, base, on - {max(on)}, see); ok("planted fault, the last group of the set forgotten: the gate must fail", not show(s.gate(X[:1], X[1:2], P, j["ranks"]))); s.answer = f0
w = s.CUT.layers[5].mlp.gate_proj.weight.data; q = w.clone(); i = int(P[5]["I"][0]); w[i] *= 1.01; ok("planted fault, one kept neuron of CUT moved by 1 %: the gate must fail", not show({k: v for k, v in s.structure(P, j["ranks"]).items() if v[0] >= v[1]})); s.CUT.layers[5].mlp.gate_proj.weight.data = q; s.REF.layers[5].mlp.gate_proj.weight.data = q
V, z = stages("coded = builder"); ok("V0 holds", V["V0"] == "HOLDS"); gap = np.abs(z["kl"][:, :, 2].mean(-1) - z["kl"][:, :, 0].mean(-1)).max(1); ok(f"CUT is not REAL when the coded group is not the cut group (worst set {gap.max():.1e} nat)", gap.max() > 1e-3)
(s.SD / "struct.npz").unlink(); g = ld(s.HNPZ); g["kl"][1, 2, 1] += .001; np.savez(s.HNPZ, **g)
try: s.run(Y); ok("H/derived.npz moved: run must stop", False)
except SystemExit as e: say(e); ok("H/derived.npz moved by .001 nat on window 1, set mlp: run stops and writes nothing", not (s.SD / "struct.npz").exists())
print("---- B. planted: coded = CUT exactly. CUT must be REAL in the five sets, with c = 0, share 1 and the coded gains"); W_ = lambda M: (lambda l, t: M.layers[l].get_submodule(L.PATHS[t]).weight.data); code(W_(s.CUT)); V, z = stages("coded = CUT", lambda x: None); f = ld(s.SD / "fit.npz")
ok(f"CUT = REAL in the five sets, every window, worst {np.abs(z['kl'][:, :, 2].mean(-1) - z['kl'][:, :, 0].mean(-1)).max():.1e} nat", np.abs(z["kl"][:, :, 2].mean(-1) - z["kl"][:, :, 0].mean(-1)).max() < 1e-5); ok(f"KL(REAL || CUT), worst set {z['klR'][:, :, 2].mean((0, 2)).max():.1e} nat", z["klR"][:, :, 2].mean((0, 2)).max() < 1e-5)
ok(f"c = 0, worst {np.abs(f['c']).max():.1e}; share of CUT = 1, worst gap {np.abs(f['share'][:, 1:, 0] - 1).max():.1e}; gain of CUT = coded gain, worst gap {np.abs(f['gains'][:, 1:, 1] - f['gains'][:, 1:, 0]).max():.1e}", max(np.abs(f["c"]).max(), np.abs(f["share"][:, 1:, 0] - 1).max(), np.abs(f["gains"][:, 1:, 1] - f["gains"][:, 1:, 0]).max()) < 1e-5); ok(f"RECON = FS in the five sets, worst {np.abs(z['kl'][:, :, 5].mean(-1) - z['kl'][:, :, 1].mean(-1)).max():.1e} nat", np.abs(z["kl"][:, :, 5].mean(-1) - z["kl"][:, :, 1].mean(-1)).max() < 1e-5); q = z["road"]; ok("along REAL: the whole lost answer is structural, dQ = dCUT", np.array_equal(q[..., 1, :], q[..., 2, :]) and q[:, 0, 2:, 0, 0].min() > 0); ok("reader: S1, S2 and S3 as planted", (V["S1"], V["S2"], V["S3"]) == ("PREDICTS", "COMPOSES", "REPRODUCES"))
print("---- B2. planted: cut = original, coded = the builder's. RECON must be REAL in the five sets, CUT must be FS, and nothing lost is structural"); code(lambda l, t: con[l][t]); keep = s.CUT; s.CUT = types.SimpleNamespace(layers=copy.deepcopy(L.org.layers)); V, z = stages("cut = original", lambda x: None); M = z["kl"].mean(-1); e = np.abs(M[:, :, 5] - M[:, :, 0]).max(), np.abs(M[:, :, 2] - M[:, :, 1]).max(); ok(f"RECON = REAL, worst {e[0]:.1e} nat; CUT = FS, worst {e[1]:.1e} nat", max(e) < 1e-5); q = z["road"]; ok("along REAL: dCUT = dF", np.array_equal(q[..., 0, :], q[..., 2, :])); s.CUT = keep
print("---- C. planted: coded = 1.3 x CUT in its answer. CUT_g must be REAL, CUT must not"); code(lambda l, t: W_(s.CUT)(l, t) * (1.3 if t in ("o", "down") else 1)); V, z = stages("coded = 1.3 CUT", lambda x: None); f = ld(s.SD / "fit.npz"); d = np.abs(z["kl"].mean(-1) - z["kl"][:, :, :1].mean(-1)).max((0, 1)); ok(f"c = .3, worst gap {np.abs(f['c'][2:] - .3).max():.1e}; CUT_g against REAL {d[4]:.1e} nat, CUT {d[2]:.1e} nat", np.abs(f["c"][2:] - .3).max() < 1e-5 and d[4] < 1e-5 and d[2] > 1e-3)
try: s.SD = SD; (ok("no seal", True) if (SD / "SEAL.sha256").exists() else s.check_seal())
except SystemExit as e: say(e); ok("no seal: refused", True)
shutil.rmtree(TMP); print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
