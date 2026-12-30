"""Tetra AutoQuant, 0.6B-Base: model, lots, options, functional forward. This module knows names and graph order and takes NO decision.
Test split: refused by ids(). Confirmation lot: refused by lot() in this mission."""
import os, sys, json, time, glob, hashlib, subprocess, math
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from safetensors import safe_open
from safetensors.numpy import load_file as nload, save_file as nsave
RR = Path("/Users/pjmalandrino/llvq-sub1bit-runs"); AQ = RR / "autoquant"; D_ = AQ / "d"
sys.path.insert(0, str(RR / "tetra4b/code")); import readq
REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"; MQ = RR / "schur/matquant_pinned"
MQSHA = "9cd44618900b0c3344e80d0246fdc38465c1ecb6ab221d5d42b70b7318dbc72b"
SN = Path.home() / f".cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/{REV}"
NL, HD, NH, NKV, EPS, DM = 28, 128, 16, 8, 1e-6, 1024
PT = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj", gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj"); TY = list(PT)
SHAPE = dict(q=(2048, 1024), k=(1024, 1024), v=(1024, 1024), o=(1024, 2048), gate=(3072, 1024), up=(3072, 1024), down=(1024, 3072))
MATS = [(l, t) for l in range(NL) for t in TY]; MI = {m: i for i, m in enumerate(MATS)}; M = len(MATS)
OPTS = ("T", "I4")                      # served formats; the int4 writer (r = rounding, g = GPTQ) is a switch
T, NPOS = 1024, 256
t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:7.1f}]", *a, flush=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def date(): return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()

# ------------------------------------------------------------------ lots
class Closed(Exception): pass
def ids(split):
    if split not in ("train", "validation"): raise Closed(f"split {split!r} is closed: train and validation only")
    return np.load(RR / f"cache/ids_{REV[:12]}_{split}.npy")
def _grid(a): n = len(a) // 2048; return a[:n * 2048].reshape(n, 2048)
def _free():
    n = len(_grid(ids("train"))); p11 = np.random.default_rng(11).permutation(n); p0 = np.random.default_rng(0).permutation(n)
    used = set(p11[:240].tolist()) | set(p0[:32].tolist()) | set(p0[-2:].tolist()); return [int(c) for c in p11 if int(c) not in used]
def lot(name):
    """windows x 1024. validation: SECOND halves of the 2,048-token chunks (the first halves were read by earlier sealed lots)"""
    if name == "CONFIRM": raise Closed("the confirmation lot is closed in this mission")
    fr = _free()
    tr = dict(FIT=fr[100:116], SELECT=fr[116:148], CHECK=fr[148:180], DEV=fr[180:184])
    if name in tr: return _grid(ids("train"))[np.array(tr[name])][:, :T].astype(np.int64)
    if name == "PILOT": return _grid(ids("validation"))[np.arange(0, 64)][:, 1024:].astype(np.int64)
    raise Closed(f"no lot {name!r}")
def lot_record():
    fr = _free(); r = {}
    for k in ("FIT", "SELECT", "CHECK", "DEV", "PILOT"): r[k] = hashlib.sha256(lot(k).tobytes()).hexdigest()
    r["definition"] = "train: 2,048-chunk grid, permutation seed 11, unused list positions 100-115 FIT, 116-147 SELECT, 148-179 CHECK, 180-183 DEV, first halves; validation: second halves of chunks 0-63 PILOT, 64-127 CONFIRM (closed)"
    r["train_chunks"] = dict(FIT=fr[100:116], SELECT=fr[116:148], CHECK=fr[148:180], DEV=fr[180:184]); return r
def dclm(draw, n=64, L=2048):
    """calibration draw 0, 1, 2: disjoint contiguous blocks of n x L tokens of dclm-edu, shard 0, documents joined by a blank line"""
    f = D_ / f"dclm_{draw}.npy"
    if f.exists(): return np.load(f)
    import pyarrow.parquet as pq; from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(SN / "tokenizer.json")); p = pq.ParquetFile(glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--HuggingFaceTB--dclm-edu/snapshots/*/data/000_00000.parquet"))[0]); out = []; need = 3 * n * L
    for b in p.iter_batches(batch_size=64, columns=["text"]):
        out += tok.encode("\n\n".join(b.column(0).to_pylist()) + "\n\n").ids
        if len(out) >= need: break
    a = np.array(out[:need], np.int64).reshape(3, n, L)
    for d in range(3): np.save(D_ / f"dclm_{d}.npy", a[d])
    return a[draw]

# ------------------------------------------------------------------ model
class Net:
    def __init__(s, dev):
        s.dev = dev; f = safe_open(str(SN / "model.safetensors"), "pt"); g = lambda n: f.get_tensor(n).float().to(dev)
        c = json.loads((SN / "config.json").read_text()); assert (c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["rms_norm_eps"], c["num_hidden_layers"]) == (NH, NKV, HD, EPS, NL)
        th = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]; s.E = g("model.embed_tokens.weight"); s.FN = g("model.norm.weight")
        s.W = [{t: g(f"model.layers.{l}.{p}.weight") for t, p in PT.items()} for l in range(NL)]
        s.NO = [[g(f"model.layers.{l}.{p}.weight") for p in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")] for l in range(NL)]
        fr = torch.outer(torch.arange(2048).float(), 1 / th ** (torch.arange(0, HD, 2).float() / HD)); fr = torch.cat((fr, fr), -1); s.C, s.S = fr.cos().to(dev), fr.sin().to(dev)
        s.ix = torch.arange(1, T - 1, 4, device=dev); assert len(s.ix) == NPOS
    def rms(s, x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w
    def attn(s, l, h, w, grab=None):
        x = s.rms(h, s.NO[l][0]); b, n, _ = x.shape; rot = lambda y: torch.cat((-y[..., HD // 2:], y[..., :HD // 2]), -1)
        if grab is not None: grab["qkv"] = x
        q = s.rms(F.linear(x, w["q"]).view(b, n, NH, HD), s.NO[l][2]).transpose(1, 2); k = s.rms(F.linear(x, w["k"]).view(b, n, NKV, HD), s.NO[l][3]).transpose(1, 2); v = F.linear(x, w["v"]).view(b, n, NKV, HD).transpose(1, 2)
        q = q * s.C[:n] + rot(q) * s.S[:n]; k = k * s.C[:n] + rot(k) * s.S[:n]
        a = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True).transpose(1, 2).reshape(b, n, NH * HD)
        if grab is not None: grab["o"] = a
        return F.linear(a, w["o"])
    def mlp(s, l, h, w, grab=None):
        x = s.rms(h, s.NO[l][1]); z = F.silu(F.linear(x, w["gate"])) * F.linear(x, w["up"])
        if grab is not None: grab["gu"] = x; grab["down"] = z
        return F.linear(z, w["down"])
    def group(s, k, h, w): return s.attn(k // 2, h, w) if k % 2 == 0 else s.mlp(k // 2, h, w)
    def embed(s, X): return F.embedding(X, s.E)
    def tail(s, h, W, l0=0):
        for l in range(l0, NL): h = h + s.attn(l, h, W[l]); h = h + s.mlp(l, h, W[l])
        return h
    def logp(s, h): return (s.rms(h, s.FN)[:, s.ix] @ s.E.T).log_softmax(-1)
    def read(s, h, lp, X):
        """per window: KL(orig || coded), top-1 agreement, cross-entropy, means over the scored positions"""
        lq = s.logp(h); kl = (lp.exp() * (lp - lq)).sum(-1); return torch.stack([kl.mean(-1), (lp.argmax(-1) == lq.argmax(-1)).float().mean(-1), -lq.gather(-1, X[:, s.ix + 1][..., None])[..., 0].mean(-1)], -1)

# ------------------------------------------------------------------ options
def optfile(draw, l): return D_ / f"opt{draw}/{l:02d}.safetensors"
def load_options(draw, dev, writers=("r", "g")):
    """{'T': [28 dicts], 'r': ..., 'g': ...} dense f32; int4 are decoded from the served record's three arrays"""
    O = {k: [] for k in ("T",) + tuple(writers)}
    for l in range(NL):
        x = nload(str(optfile(draw, l))); O["T"].append({t: torch.from_numpy(x[f"T.{t}"]).to(dev) for t in TY})
        for w in writers:
            O[w].append({t: readq.decode(dict(kind=2, d_out=SHAPE[t][0], d_in=SHAPE[t][1], packed=x[f"{w}.{t}.packed"], scales=x[f"{w}.{t}.scales"], biases=x[f"{w}.{t}.biases"]), dev) for t in TY})
    return O
def assemble(O, x, w):
    """x: M option indices in OPTS order; w: int4 writer"""
    return [{t: (O["T"] if x[MI[(l, t)]] == 0 else O[w])[l][t] for t in TY} for l in range(NL)]
