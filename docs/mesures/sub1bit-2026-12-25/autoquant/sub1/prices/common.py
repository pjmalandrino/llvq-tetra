"""Shared set-up of the price runs (seed 0). Reads WikiText-2 TRAIN ids only. The recipe's own box, imported read-only from the worktree."""
import os, sys, json, hashlib, time, contextlib, fcntl
os.environ["HF_HUB_OFFLINE"] = "1"
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[_v] = "4"
sys.dont_write_bytecode = True
from pathlib import Path
SRC = Path("/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"); sys.path.insert(0, str(SRC))
import recipe, recipe_ch                                    # recipe first: it imports sandbox before numpy
import numpy as np, torch, torch.nn.functional as F
import channels as vc, sink as sk, neurons as nr, global_tune as gt
sb, fd, ml = recipe.sb, recipe.sb.fd, recipe.ml
P = Path.home() / "llvq-sub1bit-runs/autoquant/sub1/prices"; SUB = P.parent; HAND = SUB / "hand/Z0_hand_s0"
MODEL, REV, SEED, START, NB, T, DEV = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", 0, 3, 28, 2048, os.environ.get("PRICE_DEV", "mps")
TEST = int(os.environ.get("PRICE_TEST", 0))                 # n > 0: dry run on n calibration and 2 price windows, in a scratch directory
OPT = json.loads((SUB / "design/options.json").read_text())
LEV = {g: [tuple(c["level"]) if g == "qk" else c["level"] for c in OPT["levels"][g]] for g in ("qk", "vo", "mlp")}
HL = {g: next(j for j, c in enumerate(OPT["levels"][g]) if c["hand"]) for g in LEV}
if TEST and "PRICE_HAND" in os.environ: HAND = Path(os.environ["PRICE_HAND"])
if TEST: P = Path(os.environ["PRICE_OUT"]); [(P / d).mkdir(parents=True, exist_ok=True) for d in ("cells", "blocks", "tmp")]
KINDS = ("qk", "vo", "mlp"); PATHS = sb.ch.PATHS
bits_of = lambda L, g, j: OPT["levels"][g][j]["bits_blocks_0_2" if L < 3 else "bits_blocks_3_27"]
sha = lambda b: hashlib.sha256(b).hexdigest()
torch.set_num_threads(4); T0 = time.perf_counter()
def say(*a): print(f"[{time.perf_counter() - T0:7.1f}]", *a, flush=True)

def windows():
    """(the build's 128 calibration windows, the 16 price windows, all train ids), by sandbox.run's own draw."""
    ids = np.load(SUB / f"hand/cache/ids_{REV[:12]}_train.npy"); g = sb.grid(ids, T)
    order = np.random.default_rng(SEED).permutation(len(g)); cal, pr = order[:128], order[128:144]
    assert len(pr) == 16 and not set(pr.tolist()) & set(cal.tolist())
    rec = dict(split="train", grid=len(g), positions=[128, 143], price_indices=pr.tolist(), calib_indices=cal.tolist(),
               price_sha256=sha(g[pr].astype(np.int64).tobytes()), calib_sha256=sha(g[cal].astype(np.int64).tobytes()))
    f = P / "windows.json"
    if f.exists(): assert json.loads(f.read_text()) == rec
    else: f.write_text(json.dumps(rec, indent=1))
    return (g[cal[:TEST]], g[pr[:2]], ids) if TEST else (g[cal], g[pr], ids)

def load():
    m = sb.ch.load_model(MODEL, REV).to(DEV)
    for p in m.parameters(): p.requires_grad_(False)
    return m

class Count:
    """attention and MLP calls, one per window; / 56 = full-model forward passes of one 2,048-token window"""
    def __init__(s, model):
        s.n = 0
        for b in model.layers:
            b.input_layernorm.register_forward_pre_hook(lambda _m, a: s.add(a[0])); b.post_attention_layernorm.register_forward_pre_hook(lambda _m, a: s.add(a[0]))
    def add(s, x): s.n += len(x) if x.dim() == 3 and x.shape[1] == T else 0
    def passes(s): return s.n / (2 * NB)

def make_box(model, out, log):
    own, rest = recipe.parse_own(["--model", MODEL, "--revision", REV, "--bpw", "0.973", "--product-word", "48", "--metric", "--ls-down", "--dose", "--out", str(out)])
    recipe_ch.use_channels(own)
    a = sb.parse_args([*recipe.DEFAULTS, *rest, "--model", MODEL, "--spec", recipe.make_spec(own), "--device", DEV, "--threads", "4", "--seed", str(SEED), "--steps0", "0", "--steps", "0", *(["--calib", str(TEST), "--holdout", "2"] if TEST else [])])
    Base = recipe.box_class(own)
    class Box(Base):
        base = energy = None                # caches of one block: both are functions of the original block and stream only
        def metrics(s, block):              # Channels.metrics, with the metric itself computed once a block
            if s.base is None: s.base = super(vc.Channels, s).metrics(block)
            A, d, G, note = s.base; cut = s.cut(block, G.numpy(), A["v"])
            return A, d, torch.eye(G.shape[1], dtype=G.dtype).repeat(len(G), 1, 1), f"{note}; {cut}"
        def channel_energy(s, block):
            if s.energy is None: s.energy = super().channel_energy(block)
            return s.energy
    b = Box(model, a.spec, out, a.seed, a.intra, a.threads, log, False, a, None)
    b.start_block, b.dose = START, False    # S frozen; no dose: the price codes the closed form itself, once
    return b

@contextlib.contextmanager
def coder():
    """one coder at a time over the two processes, so that the coder threads stay at 4 in all"""
    with open(P / "tmp/coder.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(f, fcntl.LOCK_UN)

def start(box, cal, ids):
    """sandbox.run's own start: windows, then the 2,048 one-token sequences of the seed; places the stored first position"""
    box.start(cal); box.start_firsts(np.random.default_rng([SEED, 2]).choice(ids, 2048))

@torch.no_grad()
def kl_read(ref, finals, head, chunk=256):
    """{cell: [16, T, D] final normed states} -> {cell: KL(original || cell) of each window}, positions 0 to T - 2, all of them"""
    out = {c: np.zeros(len(ref)) for c in finals}
    for i in range(len(ref)):
        for s in range(0, T - 1, chunk):
            q = slice(s, min(s + chunk, T - 1)); lt = F.log_softmax(ref[i, q] @ head.T, -1); pt = lt.exp()
            v = torch.stack([(pt * (lt - F.log_softmax(f[i, q] @ head.T, -1))).sum() for f in finals.values()]).cpu().double().numpy()
            for c, x in zip(finals, v): out[c][i] += x / (T - 1)
    return out

@torch.no_grad()
def finals_of(model, pe, h, L, bs=4):
    """the stream h entering block L, through blocks L.. as they stand, normed"""
    o = []
    for i in range(0, len(h), bs):
        x = h[i:i + bs]
        for b in model.layers[L:]: x = b(x, attention_mask=None, position_embeddings=pe)
        o.append(model.norm(x))
    return torch.cat(o)
