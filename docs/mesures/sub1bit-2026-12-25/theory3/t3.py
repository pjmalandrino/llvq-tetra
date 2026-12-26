"""theory3 shared readers. CPU only, float32 forward, double algebra. Never the test split. Same windows as ideas2/usable/xmodel.py."""
import os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "4")
W_ = "/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit"; sys.path.insert(0, W_ + "/ops/sub1bit")
import sandbox as sb, numpy as np, torch, torch.nn.functional as F, transformers
from pathlib import Path
torch.set_num_threads(4); torch.set_grad_enabled(False)
R = Path(os.path.expanduser("~/llvq-sub1bit-runs")); DOM = R / "deep/domain"; HERE = R / "theory3"; cache = R / "cache"
M6 = "Qwen/Qwen3-0.6B-Base"; REV = {"q06": (M6, "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"), "q17": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
       "smol": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49")}
ALL = "val c4 dclm gsm8k arc docs_en french python rust".split(); FIVE = "val c4 gsm8k french python".split(); B = 2048
def load(k): return transformers.AutoModelForCausalLM.from_pretrained(REV[k][0], revision=REV[k][1], dtype=torch.float32, attn_implementation="sdpa").eval()
def q3win(name, n, a=0):
    if name == "wt_seen":
        g = sb.grid(sb.split_ids(M6, REV["q06"][1], "train", cache), B); o = np.random.default_rng(0).permutation(len(g)); return g[o[:n]]
    ids = sb.split_ids(M6, REV["q06"][1], "validation", cache) if name == "val" else np.load(DOM / f"ids_{name}.npy")
    return sb.grid(ids, B)[a:a+n]
_tk = {}
def win(k, d, n, a=0):
    """windows of corpus d in model k's own tokens; SmolLM2: the same text, decoded and re-encoded, as xmodel.py does"""
    if k != "smol": return q3win(d, n, a)
    f = HERE / f"cache/smol_{d}_{n}_{a}.npy"
    if not f.exists():
        for m in ("q06", "smol"): _tk.setdefault(m, transformers.AutoTokenizer.from_pretrained(REV[m][0], revision=REV[m][1]))
        ids = np.concatenate([_tk["smol"](_tk["q06"].decode(x), add_special_tokens=False)["input_ids"] for x in q3win(d, n, a)]); f.parent.mkdir(exist_ok=True); np.save(f, sb.grid(ids, B))
    return np.load(f)
def V(k): return 49152 if k == "smol" else 151643
def T(x): return torch.from_numpy(np.asarray(x).astype(np.int64))
def rank(n, m): return sb.budget_rank(1.0, 44 / 24, n, m, 24)
def attn(t): A = t.layers[0].self_attn; return {x: getattr(A, x + "_proj") for x in "qkvo"}
def block0(t, x):
    z = t.embed_tokens(T(x)[None]); return t.layers[0](z, attention_mask=None, position_embeddings=t.rotary_emb(z, torch.arange(len(x))[None]))
def moments(t, ws, keys="qo"):
    """second moments of the block-0 inputs (q side, o side), position 0 left out, trace normalised to one a dimension"""
    acc, mod = {}, attn(t); hk = [mod[x].register_forward_pre_hook(lambda _, i, x=x: acc.__setitem__(x, acc.get(x, 0) + (i[0][0, 1:].T @ i[0][0, 1:]).double())) for x in keys]
    for x in ws: block0(t, x)
    for h in hk: h.remove()
    return {x: h / h.diagonal().mean() for x, h in acc.items()}
def cut(w, h, r=None, eps=1e-4):
    n, m = w.shape; r = r or rank(n, m); G = w @ torch.linalg.cholesky(h + eps * torch.eye(m, dtype=h.dtype)); ev, U = torch.linalg.eigh(G @ G.T); U = U[:, -r:]; return U @ (U.T @ w), ev.flip(0)
def hid(t, x): return t(input_ids=T(x)[None], use_cache=False).last_hidden_state[0]
def kl(ht, hs, head):
    s = []
    for a in range(0, len(ht) - 1, 256):
        b = min(a + 256, len(ht) - 1); lt = F.log_softmax(ht[a:b] @ head.T, -1); ls = F.log_softmax(hs[a:b] @ head.T, -1); s.append((lt.exp() * (lt - ls)).sum(-1))
    return torch.cat(s)
