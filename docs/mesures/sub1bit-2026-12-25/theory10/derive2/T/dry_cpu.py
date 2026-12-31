"""CPU check of dose.py. usage: dry_cpu.py > dry_cpu.txt
1. toys in float64 where the family has a closed form. 2. a TINY RANDOM Qwen3 and random tokens: gate, planted faults, run, reader, end to end in a temporary folder. The fake 'lib' is the one of ../G/dry_cpu.py. No real weights, no text, so losses may be printed."""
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
HD = Path(__file__).resolve().parent; sys.path.insert(0, str(HD)); import dose, gain, fixed, read_dose, level as L; fixed.L, fixed.torch, fixed.np, gain.L, dose.L = L, torch, np, L, L
torch.set_num_threads(4); L.empty = lambda: None; TMP = Path(tempfile.mkdtemp()); (TMP / "dose.py").write_text((HD / "dose.py").read_text()); dose.TD = TMP; dose.FNPZ = TMP / "fixed.npz"; say = L.say; good = True
def line(ok, *a): global good; good &= bool(ok); say("ok  " if ok else "FAIL", *a)
# ---- 1. toys. F_k(h) = h A_k, E_k = a fixed random map of the clean stream. Damage: x_{k+1} = x_k (1 + (1 + a) A_k) + t E_k
class Toy:
    N = 56
    def __init__(s, A, B): s.A, s.B = A, B
    def raw(s, w, k, h): return h @ s.A[k] + (torch.tanh(h @ s.B[k]) if w else 0.)
    def fix(s, h, k): return h
    def zero(s, x): return x
def toy(A):
    g = torch.Generator().manual_seed(3); D = 12; B = [.1 * torch.randn(D, D, generator=g, dtype=torch.float64) for _ in range(56)]; n = Toy(A(D, g), B); h = torch.randn(1, 40, D, generator=g, dtype=torch.float64); H = [h]
    for k in range(56): H.append(H[k] + n.raw(0, k, H[k]))
    oH = {k: n.raw(0, k, H[k]) for k in range(1, 56)}; return n, H, {k: n.raw(1, k, H[k]) - oH[k] for k in oH}, oH, torch.randn(D, 30, generator=g, dtype=torch.float64)
def loss(H, W, h): lp, lq = (H[-1] @ W).log_softmax(-1), (h @ W).log_softmax(-1); return float((lp.exp() * (lp - lq)).sum(-1).mean())
n, H, src, oH, W = toy(lambda D, g: [torch.zeros(D, D, dtype=torch.float64)] * 56); Y = np.array([[loss(H, W, dose.forward(n, H, src, oH, t, a)[-1]) for a in dose.GAINS] for t in dose.DOSES]); line(np.abs(Y / Y[:, :1] - 1).max() < 1e-12 and Y.min() > 0, f"toy, zero maps: the loss is the same function of t for the six a, largest relative spread {np.abs(Y / Y[:, :1] - 1).max():.1e}; L by dose {np.round(Y[:, 0], 6)}")
n, H, src, oH, W = toy(lambda D, g: [.05 * torch.randn(D, D, generator=g, dtype=torch.float64) for _ in range(56)]); gap = 0.
for t, a in dose.FAM:
    x = torch.zeros_like(H[1])
    for k in range(1, 56): x = x + (1 + a) * x @ n.A[k] + t * src[k]
    gap = max(gap, fixed.rel(dose.forward(n, H, src, oH, t, a)[-1] - H[-1], x))
line(gap < 1e-10, f"toy, linear blocks: the damage against its closed recursion, 24 networks, worst relative {gap:.1e}"); S = dose.running(n, src); e = max(max(dose.ident(n, H, S, dose.forward(n, H, src, oH, t, -1.), t)) for t in dose.DOSES); line(e < 1e-12, f"toy, linear blocks: a = -1 identity {e:.1e}")
for c, nm in ((-.05, "helps"), (.05, "hurts")):
    n, H, src, oH, W = toy(lambda D, g: [c * torch.eye(D, dtype=torch.float64)] * 56); r = [np.median(dose.herr(H, dose.forward(n, H, src, oH, t, 0.), 56)[-1]) - np.median(dose.herr(H, dose.forward(n, H, src, oH, t, -1.), 56)[-1]) for t in dose.DOSES]; line(all((x < 0) == (c < 0) for x in r) and np.ptp(np.array(r) / dose.DOSES) < 1e-10, f"toy, F_k(h) = {c:+.2f} h: the response {nm} at every dose, R(t) / t of the hidden error constant ({r[0] / .03:+.4f})")
# ---- 2. tiny random Qwen3
for l in range(28):
    for t, pth in L.PATHS.items():
        if l == 0 and t in "qkvo": continue
        w = L.cod.layers[l].get_submodule(pth).weight; w.data = .85 * w + .15 * w.sign() * w.abs().mean()
X = torch.randint(0, 211, (4, L.T)); X[:, 0] = X[0, 0]
def show(G, p=True): [say("gate", "ok  " if v < tol else "FAIL", k, f"{v:.2e} (tolerance {tol:.0e})") for k, (v, tol) in G.items() if p or not v < tol]; return all(v < tol for v, tol in G.values())
line(show(dose.gate(X[:1])[0]), "gate on the tiny model"); f0 = dose.forward
for nm, f in (("dose 1 % too large", lambda n, H, s, o, t, a, taps=dose.TAPS: f0(n, H, s, o, 1.01 * t, a, taps)), ("gain -1 is -.99", lambda n, H, s, o, t, a, taps=dose.TAPS: f0(n, H, s, o, t, .99 * a, taps)), ("the dose also scales the response", lambda n, H, s, o, t, a, taps=dose.TAPS: f0(n, H, s, o, t, t * a, taps)), ("places one block late", lambda n, H, s, o, t, a, taps=dose.TAPS: f0(n, H, s, o, t, a, tuple(k + 2 for k in taps)))):
    dose.forward = f; line(not show(dose.gate(X[:1])[0], False), f"planted fault, {nm}: the gate must fail"); dose.forward = f0
Y = X[1:].numpy(); K = np.zeros((3, 2, L.NPOS))
for w in range(3): c, net, src = fixed.setup(X[1 + w:2 + w]); K[w] = [fixed.metrics(net, c, fixed.forward(net, c["H"], fixed.modes(v), src))[0] for v in ("REAL", "FS")]
np.savez(dose.FNPZ, var=["REAL", "FS"], kl=K); dose.run(Y); z = dict(np.load(TMP / "dose.npz")); V = read_dose.read(z, dict(np.load(dose.FNPZ))); line(V["V0"] == "HOLDS", "run and reader end to end; shapes", {k: z[k].shape for k in ("kl", "herr", "ident")})
u = np.median(z["herr"][:, 1:, 3].astype(float), -1).mean(0).reshape(4, 6)[:, 0] / np.array(dose.DOSES); line(np.ptp(u) / u.mean() < 1e-3, f"a = -1: hidden error over t is the same at the four doses, spread {np.ptp(u) / u.mean():.1e}")
(TMP / "dose.npz").unlink(); np.savez(dose.FNPZ, var=["REAL", "FS"], kl=K + np.array([0, .001, 0])[:, None, None])
try: dose.run(Y); line(False, "a moved fixed.npz must stop the run")
except SystemExit as e: line(not (TMP / "dose.npz").exists(), "fixed.npz moved by .001 nat on window 1:", e)
try: dose.check_seal(); line(False, "no seal: must refuse")
except SystemExit as e: line(True, "check_seal without a seal:", e)
print("ALL OK" if good else "SOME CHECK FAILED"); sys.exit(not good)
