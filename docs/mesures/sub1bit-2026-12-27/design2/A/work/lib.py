"""Shared helpers for the design2/A gap study: the 0.6B (or another model of the map), its windows, one block's MLP or
attention inputs and outputs. CPU only, 2 threads. Data exactly as carto.py: train split cut in windows of 2,048,
permuted with seed 0; the first n windows give the fits, the last 16 the held-out reads (the map's KL windows)."""
import os
import sys
import json
os.environ["HF_HUB_OFFLINE"] = "1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "2"
S = "/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"
sys.path.insert(0, S)
sys.dont_write_bytecode = True
import carto as ct  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(2)
sb = ct.sb
RUNS = ct.RUNS
MAPS = {"q06": RUNS / "carto/Qwen3-0.6B-Base@da87bfb6/run.json", "q17": RUNS / "carto/Qwen3-1.7B-Base@ea980cb0/run.json"}


class Model:
    def __init__(self, which="q06", T=2048):
        conf = json.load(open(MAPS[which]))
        self.conf, self.T = conf, T
        self.m = sb.ch.load_model(conf["model"], conf["revision"]).float()
        for p in self.m.parameters():
            p.requires_grad_(False)
        cfg = self.m.config if hasattr(self.m, "config") else None
        self.pe = self.m.rotary_emb(torch.zeros(1, 1, self.m.embed_tokens.weight.shape[1]), torch.arange(T)[None])
        cal = sb.grid(sb.split_ids(conf["model"], conf["revision"], "train", RUNS / "cache"), T)
        order = np.random.default_rng(0).permutation(len(cal))
        self.cal, self.order = cal, order
        self.head = self.m.embed_tokens.weight

    def windows(self, which, n):
        """'fit': the first n of the permutation; 'kl': the map's last 16 (n of them)."""
        idx = self.order[:n] if which == "fit" else self.order[-16:][:n]
        return [self.m.embed_tokens(torch.from_numpy(self.cal[i])[None]) for i in idx]

    def block(self, L, h):
        return self.m.layers[L](h, attention_mask=None, position_embeddings=self.pe)

    @torch.no_grad()
    def advance(self, hs, a, b):
        for L in range(a, b):
            hs = [self.block(L, h) for h in hs]
        return hs

    @torch.no_grad()
    def tail_logp(self, L, h):
        for l in range(L + 1, len(self.m.layers)):
            h = self.block(l, h)
        return self.m.norm(h)[0]

    @torch.no_grad()
    def kl(self, t, f):
        """KL(teacher || student) per position averaged, positions 0..T-2 as carto.read."""
        tot = 0.0
        for p in range(0, len(t) - 1, 256):
            q = slice(p, min(p + 256, len(t) - 1))
            lt = F.log_softmax(t[q] @ self.head.T, -1)
            tot += float((lt.exp() * (lt - F.log_softmax(f[q] @ self.head.T, -1))).sum())
        return tot / (len(t) - 1)


@torch.no_grad()
def mlp_io(M, L, hs):
    """For each window: x (MLP input), a (hidden), y (MLP output), s (1/|block output|), block out."""
    bl = M.m.layers[L]
    out = []
    for h in hs:
        mid = h + bl.self_attn(hidden_states=bl.input_layernorm(h), attention_mask=None, position_embeddings=M.pe)[0]
        x = bl.post_attention_layernorm(mid)[0]
        a = bl.mlp.act_fn(bl.mlp.gate_proj(x)) * bl.mlp.up_proj(x)
        y = bl.mlp.down_proj(a)
        yb = mid[0] + y
        s = yb.square().sum(-1).rsqrt()
        out.append((x, a, y, s, mid[0]))
    return out
