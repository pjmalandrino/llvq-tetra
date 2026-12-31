"""CPU dry check of dose.py on a TINY RANDOM Qwen3 (28 layers, D 32, vocabulary 211) and random tokens. No real weights, no text. A fake 'lib' stands in for theory5/lib.py, so curv.py, frozen.py and dose.py run unchanged."""
import os, sys, types, time; os.environ["DEV"] = "cpu"; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(2); torch.manual_seed(0); from transformers import Qwen3Config, Qwen3Model
cfg = Qwen3Config(hidden_size=32, num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64, vocab_size=211, max_position_embeddings=2048, attn_implementation="sdpa")
base = Qwen3Model(cfg).float().eval()
with torch.no_grad():
    for n, p in base.named_parameters():
        if n.endswith("_proj.weight"): p.normal_(0, p.shape[1] ** -.5 * (1. if "o_proj" not in n and "down" not in n else 1.6))
    base.embed_tokens.weight.normal_(0, .35)
MAIN_ = sys.argv[1] == 'main'; EPS_ = .1 if MAIN_ else float(sys.argv[1]); sys.argv = sys.argv[:1]
import copy; L = types.ModuleType("lib"); t_ = time.perf_counter(); L.__dict__.update(torch=torch, np=np, F=F, start=lambda w: copy.deepcopy(base), DEV="cpu", sb=None, MODELS={"q": ("x", "0" * 40)}, R=Path("/nonexistent"), load_file=None, Path=Path, time=time,
    pe_=lambda m, T: m.rotary_emb(torch.zeros(1, 1, m.config.hidden_size), torch.arange(T)[None]), say=lambda *a: print(f"[{time.perf_counter() - t_:5.0f}]", *a, flush=True)); sys.modules["lib"] = L
sys.path.insert(0, str(Path(__file__).parent)); import dose; from dose import *
for l in range(28):
    for t, pth in PATHS.items():
        if l == 0 and t in "qkvo": continue
        w = cod.layers[l].get_submodule(pth).weight; w.data = (1 - EPS_) * w.data + EPS_ * w.data.sign() * w.data.abs().mean()
dose._cv.empty = frozen.empty = dose.empty = lambda: None

if len(sys.argv) > 1 or MAIN_:
    # the sealed entry point itself, end to end, on 2 panels and one batch, in a scratch folder
    import tempfile, shutil; tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))); dose.TOP = tmp; _c = dose._cv; _c.TOP = tmp; dose.Q8 = ["q12s", "q08s"]; dose.NW = dose.NF = 4
    toks = np.random.default_rng(0).integers(0, 211, (40, 2048)); dose.sb = types.SimpleNamespace(grid=lambda x, n: toks); dose.ids = lambda sp: None; dose.load_anchor = lambda a: None; dose.windows = lambda n, w: torch.from_numpy(toks[30:30 + w, :T].copy())
    ch = [3, 5, 7, 9]; x = toks[np.array(ch)][:, :T].astype(np.int64); (tmp / "lot.json").write_text(json.dumps(dict(split="train", chunks=ch, sha256=hashlib.sha256(x.tobytes()).hexdigest()))); (tmp / "LINES.md").write_text("x")
    for f in ("dose.py", "run_dose.sh"): shutil.copy(dose.NN / f, tmp / f)
    (tmp / "SEAL.sha256").write_text("\n".join(sha(f) for f in [tmp / a for a in ("dose.py", "run_dose.sh", "lot.json", "LINES.md")] + [dose.NN.parents[1] / "frozen/frozen.py", dose.NN.parents[1] / "curv/curv.py", IT / "panels.json"]))
    for st in ("gate", "tan", "src", "fin"): dose.main(st)
    for st in ("tan", "src", "fin"): z = np.load(tmp / f"{st}.npz"); say(st, {k: z[k].shape for k in z.files}, "NaN left", {k: int(np.isnan(z[k]).sum()) for k in z.files if z[k].dtype.kind == "f"})
    t, s_, f_ = (np.load(tmp / f"{a}.npz") for a in ("tan", "src", "fin")); say("tan and src share their base columns, gap", float(np.abs(t["O"][..., :4] - s_["O"][..., :4]).max()))
    K = f_["K"].mean((3, 4)); C = K[:, :, 0] - K[:, :, 1] - K[:, :, 2] + K[:, :, 3]; g = t["O"][..., :3].sum(-1).mean((1, 2, 3)); say("fin, setting 'real': C against GN + F + D of tan (1e-6)", (1e6 * C[:, 0]).round(1).tolist(), (1e6 * g).round(1).tolist()); y = f_["O"][..., :3].sum(-1).mean((2, 3, 4)); say("fin, FJ 90 cuts against their corners (1e-6)", (1e6 * y).round(1).tolist(), [[round(1e6 * float(C[p, dose.FIN.index(a)]), 1) for a in dose.FCUT] for p in range(2)])
    shutil.rmtree(tmp); sys.exit()
X = torch.randint(0, 211, (4, T)); c = clean_pass(X); M = moments(X, range(1, 56)); id_ = "q13s"; p = PP[id_]; q, T_ = p["q"], ctx(p)
G = gate(c, id_, M)
S = skew(D, 0, 9, M[9]); C9 = torch.from_numpy(M[9]).float(); say("band S: skew", float((S + S.T).abs().max()), "S S = -I", float((S @ S + torch.eye(D)).abs().max()))
def D3(P, tj=()): return np.stack([cut(P, u, v, HH, tj) for u, v in NODES]).mean((0, 2))                           # B x cols
def Cc(P): k = corner(P).mean(-1); return k[0] - k[1] - k[2] + k[3]
ref = centre(c, q, T_); b = D3(Dose(c, q, T_), [rots(q, s, 90, M) for s in SEEDS]); say("real: closure GN + F + D - C a window (1e-6)", (1e6 * (b[:, :3].sum(1) - Cc(Dose(c, q, T_)))).round(2).tolist(), "C (1e-6)", (1e6 * Cc(Dose(c, q, T_))).round(2).tolist()); say("columns GN F D KL Dr_s0 Dr_s1 Dr_b0 (1e-6)", (1e6 * b.mean(0)).round(2).tolist())
for x in FCUT + [("FW", "s0", 90)]: P = dose_panel(c, q, T_, x, M, ref); y = D3(P); say(x, "closure (1e-6)", (1e6 * (y[:, :3].sum(1) - Cc(P))).round(2).tolist(), "C (1e-6)", (1e6 * Cc(P)).round(2).tolist())
y = np.stack([cut(Dose(c, q, T_), u, v, HH, ts=[rots(q, "s0", 90, M)]) for u, v in NODES]).mean((0, 2)); say("source dial runs, columns", y.shape)
say("window-forwards a window and panel", {s: forwards(s) for s in ("tan", "src", "fin")})
