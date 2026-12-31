"""CPU check of shape.py. usage: dry_cpu.py > dry_cpu.txt
1. toys in float64 where the answer is known. 2. a TINY RANDOM Qwen3 and random tokens: gate, planted faults, run, reader, end to end in a temporary folder. The fake 'lib' is the one of ../T/dry_cpu.py. No real weights, no text, so losses may be printed."""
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
HD = Path(__file__).resolve().parent; sys.path.insert(0, str(HD)); import shape, dose, gain, fixed, read_shape, level as L; fixed.L, fixed.torch, fixed.np, gain.L, dose.L, shape.L = L, torch, np, L, L, L
torch.set_num_threads(4); L.empty = lambda: None; TMP = Path(tempfile.mkdtemp()); (TMP / "shape.py").write_text((HD / "shape.py").read_text()); shape.UD = TMP; shape.DNPZ = TMP / "dose.npz"; say = L.say; good = True
def line(ok, *a): global good; good &= bool(ok); say("ok  " if ok else "FAIL", *a)
# ---- 1. toy. F_k(h) = h A: every block multiplies a first subspace by 1 - c and a second one by 1 + c. The coder's error is a random map of the clean stream
class Toy:
    N = 56
    def __init__(s, A, B): s.A, s.B = A, B
    def raw(s, w, k, h): return h @ s.A + (torch.tanh(h @ s.B[k]) if w else 0.)
    def fix(s, h, k): return h
    def zero(s, x): return x
def toy(c=.03, D=16):
    g = torch.Generator().manual_seed(3); f = dict(generator=g, dtype=torch.float64); V = torch.linalg.qr(torch.randn(D, D, **f))[0]; P1 = V[:, :8] @ V[:, :8].T; P2 = V[:, 8:] @ V[:, 8:].T; n = Toy(c * (P2 - P1), [.01 * torch.randn(D, D, **f) for _ in range(56)]); out = []
    for _ in range(2):
        H = [torch.randn(1, 40, D, **f)]
        for k in range(56): H.append(H[k] + n.raw(0, k, H[k]))
        oH = {k: n.raw(0, k, H[k]) for k in range(1, 56)}; out += [H, {k: n.raw(1, k, H[k]) - oH[k] for k in oH}, oH]
    return n, out, P1, P2, torch.randn(D, 30, **f)
def loss(H, W, h): lp, lq = (H[-1] @ W).log_softmax(-1), (h @ W).log_softmax(-1); return float((lp.exp() * (lp - lq)).sum(-1).mean())
c = .03; n, (H, src, oH, H2, src2, _), P1, P2, W = toy(c); S, lost = shape.sources(n, H, src, oH, H2, src2, 0); g = max(shape.norm_gap(src, S[s]) for s in shape.SRC); line(g < 1e-12 and lost.sum() == 0, f"toy: the five sources have the norm of the coder's error, worst {g:.1e}")
def ratios(s):
    o = []
    for t in shape.DOSES: (x, _), (y, r) = shape.forward(n, H, s, oH, t, -1.), shape.forward(n, H, s, oH, t, 0., True); e = lambda h: np.median(shape.herr(H, h, 56)[-1]); o.append((loss(H, W, y[-1]) / loss(H, W, x[-1]), e(y) / e(x), r))
    return o
for nm, P, sg in (("contracted", P1, -1), ("expanded", P2, 1)):
    s = {k: src[k] @ P for k in src}; s = {k: s[k] * src[k].norm(dim=-1, keepdim=True) / s[k].norm(dim=-1, keepdim=True) for k in s}; o = ratios(s); r = np.stack([x[2][2:] for x in o]); a, b = [x[0] for x in o], [x[1] for x in o]
    x = [sum((1 + sg * c) ** (55 - k) * s[k] for k in s), sum(s.values())]; want = float(np.median((x[0].norm(dim=-1) / H[-1].norm(dim=-1))[0, 1:]) / np.median((x[1].norm(dim=-1) / H[-1].norm(dim=-1))[0, 1:]))
    line(all((v < 1) == (sg < 0) for v in a + b) and np.abs(np.array(b) / want - 1).max() < 1e-9, f"toy, sources in the {nm} subspace: A by dose {np.round(a, 3)}, A_h {np.round(b, 3)}, closed form {want:.3f}"); line(np.abs(r[..., 0] - sg).max() < 1e-9 and np.abs(r[..., 1] - (1 + sg * c)).max() < 1e-9, f"toy, the same: every block's response has cosine {sg:+d} with the error it reads and multiplies it by {1 + sg * c:.2f}")
o = {s: ratios(S[s]) for s in shape.SRC}; say("     toy, for information, A_h at dose .03 of the five sources:", {s: round(float(o[s][0][1]), 3) for s in o}); e = max(max(dose.ident(n, H, Z, shape.forward(n, H, S[s], oH, t, -1.)[0], t)) for s in S for Z in [dose.running(n, S[s])] for t in shape.DOSES); line(e < 1e-12, f"toy: a = -1 identity, five sources {e:.1e}")
e = max(fixed.rel(p, q) for t in shape.DOSES for a in shape.GAINS for p, q in zip(shape.forward(n, H, S["COD"], oH, t, a)[0], dose.forward(n, H, src, oH, t, a))); line(e < 1e-12, f"toy: COD against T/dose.py, six networks {e:.1e}")
s = {k: P1[:1] * 0 + src[1] for k in src}; e = abs(shape.coherence(s, dose.running(n, s)[-1]) - 55 ** .5); line(e < 1e-12, f"toy: coherence of 55 equal sources is sqrt(55), gap {e:.1e}")
H3 = [h.clone() for h in H2]
for k in range(56): H3[k][:, 5] = H[k][:, 5]
S3, lost = shape.sources(n, H, src, oH, H3, src2, 0); e = shape.norm_gap(src, S3["NAT"]); line(lost.tolist() == [0, 55] and e < 1e-12 and max(fixed.rel(S3["NAT"][k][:, 5], S["ISO"][k][:, 5]) for k in src) < 1e-12, f"toy: a position with the partner's own prefix is counted ({lost.tolist()}), takes the ISO draw, norm kept {e:.1e}")
# ---- 2. tiny random Qwen3
for l in range(28):
    for t, pth in L.PATHS.items():
        if l == 0 and t in "qkvo": continue
        w = L.cod.layers[l].get_submodule(pth).weight; w.data = .85 * w + .15 * w.sign() * w.abs().mean()
X = torch.randint(0, 211, (5, L.T)); X[:, 0] = X[0, 0]; X[3, 1] = X[2, 1]
def show(G, p=True): [say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})") for k, (v, tol) in G.items() if p or not v < tol]; return all(v < tol for v, tol in G.values())
line(show(shape.gate(X[:1], X[1:2])[0]), "gate on the tiny model"); f0, s0 = shape.forward, shape.sources
def bent(fun):
    def f(*a): S, l = s0(*a); return {s: {k: fun(s, k, v, a) for k, v in S[s].items()} for s in S}, l
    return f
for nm, f, s in (("dose 1 % too large", lambda n, H, s, o, t, a, rec=False: f0(n, H, s, o, 1.01 * t, a, rec), s0), ("gain -1 is -.99", lambda n, H, s, o, t, a, rec=False: f0(n, H, s, o, t, .99 * a, rec), s0), ("ISO 1 % too long", f0, bent(lambda s, k, v, a: 1.01 * v if s == "ISO" else v)), ("OUT with a plus sign", f0, bent(lambda s, k, v, a: -v if s == "OUT" else v)), ("NAT with the partner's stream of the next group", f0, lambda n, H, src, oH, H2, src2, w: s0(n, H, src, oH, H2[1:] + H2[-1:], src2, w)), ("PERM is this window's own error", f0, lambda n, H, src, oH, H2, src2, w: s0(n, H, src, oH, H2, src, w))):
    shape.forward, shape.sources = f, s; line(not show(shape.gate(X[:1], X[1:2])[0], False), f"planted fault, {nm}: the gate must fail"); shape.forward, shape.sources = f0, s0
Y = X[1:].numpy(); names = [f"t{t:g}_a{a:g}" for t, a in dose.FAM]; K = np.zeros((4, 24, L.NPOS)); E = np.zeros((4, 24, 4, L.T - 1), np.float32)
for w in range(4):
    c_, net, src, oH = gain.setup(X[1 + w:2 + w])
    for j, (t, a) in enumerate(dose.FAM):
        if t in shape.DOSES and a in shape.GAINS: hs = dose.forward(net, c_["H"], src, oH, t, a); K[w, j] = fixed.metrics(net, c_, hs[-1])[0]; E[w, j] = dose.herr(c_["H"], hs, net.N)
put = lambda k: np.savez(shape.DNPZ, nets=names, kl=k, herr=E, lot_sha=fixed.sha(shape.ND / "lot.json")); put(K); shape.run(Y); z = dict(np.load(TMP / "shape.npz")); V = read_shape.read(z, dict(np.load(shape.DNPZ))); line(V["V0"] == "HOLDS" and z["replaced"].sum(0)[1] >= 1, "run and reader end to end; shapes", {k: z[k].shape for k in ("kl", "herr", "resp", "looks", "ident")})
(TMP / "shape.npz").unlink(); put(K + np.array([0, .001, 0, 0])[:, None, None])
try: shape.run(Y); line(False, "a moved dose.npz must stop the run")
except SystemExit as e: line(not (TMP / "shape.npz").exists(), "dose.npz moved by .001 nat on window 1:", e)
try: shape.check_seal(); line(False, "no seal: must refuse")
except SystemExit as e: line(True, "check_seal without a seal:", e)
print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
