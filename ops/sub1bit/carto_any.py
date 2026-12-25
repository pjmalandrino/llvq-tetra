#!/usr/bin/env python3
"""carto.py for models of more than one family. Exploratory.

    carto_any.py --model <id> --revision <sha> --check          is this model read correctly? no splice, a few minutes
    carto_any.py --model <id> --revision <sha> [any option of carto.py]       the container map

carto.py reads a model through a fixed set of names (`block.self_attn.q_proj`, `block.post_attention_layernorm`, ...) and
through one formula for the block. This file states both in one place, `Arch`, one entry a family. When a model is loaded:

  1. every part named by its entry is made available under the name carto.py uses; a part the family does not have (the
     q and k norms of a Llama model) becomes the identity;
  2. `wiring` recomputes the model with the formula carto.py and metric.py assume and refuses the model if the numbers
     differ from the model's own forward pass. The entry is a claim, this is its test.

To add a family: write its entry, run --check. The formula is a pre-norm block with a gated MLP and rotary attention:

    a = h + o( softmax(rot(q_norm(q x)) . rot(k_norm(k x)) * scaling) v x )      x = norm_attn(h)
    y = a + down( act(gate z) * up z )                                           z = norm_mlp(a)

with no bias, an even number of query heads for each key-value head, full causal attention in every block, and an output
head tied to the token table. A model outside this formula (parallel or post-norm blocks, sliding windows, an untied
head) is refused: it needs more than a new entry.

--check prints, on the first 20 WikiText-2 validation windows of 2,048 tokens, the perplexity of the block-by-block path
and that of transformers' own causal model, and for every block the size of the first position's state against the other
positions, which is where the map's exceptions were found on Qwen3. The test split is never opened.
"""
import argparse
import os
import sys
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Arch:
    """Where the parts of a model are. Paths of the first group start at the model, the others at a block."""
    embed: str = "embed_tokens"             # token table, also the output head
    blocks: str = "layers"
    final_norm: str = "norm"
    rotary: str = "rotary_emb"              # called as rotary(any state, positions), gives (cos, sin)

    norm_attn: str = "input_layernorm"
    norm_mlp: str = "post_attention_layernorm"
    attn: str = "self_attn"
    mlp: str = "mlp"
    act: str = "mlp.act_fn"
    q_norm: str | None = None               # norm of the queries and of the keys, head by head; None: the family has none
    k_norm: str | None = None
    proj: dict = field(default_factory=lambda: {
        "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"})


# by `model_type` of the model's config.json
ARCHS = {
    "llama": Arch(),
    "qwen3": Arch(q_norm="self_attn.q_norm", k_norm="self_attn.k_norm"),
}
READ = Arch(q_norm="self_attn.q_norm", k_norm="self_attn.k_norm")       # the names carto.py and metric.py read
TOL = 1e-4                                                              # relative, in float32


if __name__ == "__main__":
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    P.add_argument("--check", action="store_true", help="perplexity by both paths and the first position's state, then exit")
    P.add_argument("--threads", type=int, default=4)
    OWN, REST = P.parse_known_args()
    REST += ["--threads", str(OWN.threads)]
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):      # before numpy and torch
        os.environ[_v] = str(OWN.threads)
    os.environ["HF_HUB_OFFLINE"] = "1"

import carto as ct  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

rotate = ct.mt.apply_rotary_pos_emb         # the one metric.py uses
plain_load = ct.ch.load_model


def put(root, name, module):
    parent, _, leaf = name.rpartition(".")
    setattr(root.get_submodule(parent), leaf, module)


def expose(model, arch):
    """Every part of `arch` under the name carto.py reads. Names that already agree are left alone."""
    def rename(root, pairs):
        found = [(read, root.get_submodule(have) if have else torch.nn.Identity()) for have, read in pairs if have != read]
        for read, module in found:
            put(root, read, module)

    pairs = lambda *parts: [(getattr(arch, p), getattr(READ, p)) for p in parts]
    rename(model, pairs("embed", "blocks", "final_norm", "rotary"))
    for block in model.layers:
        rename(block, pairs("attn", "mlp", "norm_attn", "norm_mlp"))
        rename(block, pairs("act", "q_norm", "k_norm") + [(arch.proj[t], READ.proj[t]) for t in READ.proj])


def by_hand(block, h, pe):
    """One block from its parts, as carto.py and metric.py compute it: (input of o, input of down, output)."""
    att, mlp = block.self_attn, block.mlp
    T, hd = h.shape[1], att.head_dim
    x = block.input_layernorm(h)
    q = att.q_norm(att.q_proj(x).view(1, T, -1, hd)).transpose(1, 2)
    k = att.k_norm(att.k_proj(x).view(1, T, -1, hd)).transpose(1, 2)
    v = att.v_proj(x).view(1, T, -1, hd).transpose(1, 2)
    q, k = rotate(q, k, *pe)
    rep = q.shape[1] // k.shape[1]
    a = q @ k.repeat_interleave(rep, 1).transpose(2, 3) * att.scaling
    a = a.masked_fill(torch.ones(T, T, dtype=torch.bool, device=h.device).triu(1), -torch.inf).softmax(-1)
    zo = (a @ v.repeat_interleave(rep, 1)).transpose(1, 2).reshape(1, T, -1)
    mid = h + att.o_proj(zo)
    z = block.post_attention_layernorm(mid)
    zd = mlp.act_fn(mlp.gate_proj(z)) * mlp.up_proj(z)
    return zo, zd, mid + mlp.down_proj(zd)


@torch.no_grad()
def own_pass(model, T=64):
    """Some token ids and the model's own final state on them. Taken before `expose` touches the model."""
    ids = torch.from_numpy(np.random.default_rng(0).integers(0, model.config.vocab_size, T))[None]
    return ids, model(input_ids=ids, use_cache=False).last_hidden_state


@torch.no_grad()
def wiring(model, name, ids, final):
    """Refuses a model whose own forward pass is not the formula at the top of this file. Returns the largest error."""
    worst = 0.0

    def same(a, b, what):
        nonlocal worst
        e = float((a - b).norm() / b.norm())
        worst = max(worst, e)
        if not e < TOL:
            raise SystemExit(f"{name}: {what} differs by {e:.1e} from the model's own. This model is not read correctly. Refused.")

    h = model.embed_tokens(ids)
    pe = model.rotary_emb(h, torch.arange(ids.shape[1])[None])
    for L, block in enumerate(model.layers):
        got = {}
        hooks = [block.get_submodule(READ.proj[t]).register_forward_pre_hook(lambda _m, z, t=t: got.__setitem__(t, z[0]))
                 for t in ("o", "down")]
        y = block(h, attention_mask=None, position_embeddings=pe)
        for k in hooks:
            k.remove()
        for a, b, what in zip(by_hand(block, h, pe), (got["o"], got["down"], y), ("input of o", "input of down", "output")):
            same(a, b, f"block {L}, {what}")
        h = y
    same(model.norm(h), final, "the final state, block by block,")
    return worst


def load_model(model_id, revision):
    """What carto.py calls to get a model."""
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(model_id, revision=revision)
    arch = ARCHS.get(cfg.model_type)
    if arch is None:
        raise SystemExit(f"{model_id}: no entry for model_type {cfg.model_type!r}; known: {sorted(ARCHS)}")
    if set(getattr(cfg, "layer_types", None) or ["full_attention"]) != {"full_attention"}:
        raise SystemExit(f"{model_id}: some blocks do not have full attention. Refused.")
    model = plain_load(model_id, revision)
    ids, final = own_pass(model)
    expose(model, arch)
    print(f"{model_id}: read as {cfg.model_type}, q and k norms {'present' if arch.q_norm else 'absent (identity)'}; formula "
          f"against the model's own forward pass on {len(model.layers)} blocks, largest relative difference {wiring(model, model_id, ids, final):.1e}",
          flush=True)
    return model


@torch.no_grad()
def check(a, windows=20):
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(a.model, revision=a.revision)
    ct.check_head(a.model, a.revision, cfg)
    model = load_model(a.model, a.revision).to(a.device)
    own = transformers.AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=torch.float32).eval().to(a.device)
    W = ct.sb.grid(ct.sb.split_ids(a.model, a.revision, "validation", a.cache), a.seq_len)[:windows]
    pe = model.rotary_emb(torch.zeros(1, 1, cfg.hidden_size, device=a.device), torch.arange(a.seq_len, device=a.device)[None])
    nll, count, far = np.zeros(2), 0, 0.0
    size, first = np.zeros(len(model.layers)), [[] for _ in model.layers]
    for i, w in enumerate(W):
        ids = torch.from_numpy(w).to(a.device)
        h = model.embed_tokens(ids[None])
        for L, block in enumerate(model.layers):
            h = block(h, attention_mask=None, position_embeddings=pe)
            n = h[0].norm(dim=-1)
            size[L] += float(n[0] / n[1:].median()) / len(W)
            first[L].append(h[0, 0].cpu().double())
        h = model.norm(h)[0]
        ref = own(input_ids=ids[None], use_cache=False).logits[0]
        for p in range(0, len(w) - 1, 256):
            q = slice(p, min(p + 256, len(w) - 1))
            x = h[q] @ model.embed_tokens.weight.T
            far = max(far, float((x - ref[q]).abs().max()))
            for j, logits in enumerate((x, ref[q])):
                nll[j] += float(F.cross_entropy(logits, ids[1:][q], reduction="none").cpu().double().sum())
        count += len(w) - 1
    ppl = np.exp(nll / count)
    print(f"WikiText-2 validation, {len(W)} windows of {a.seq_len}: block by block {ppl[0]:.6f}, transformers {ppl[1]:.6f}, "
          f"largest logit difference {far:.1e}")
    print("\nfirst position after each block: norm over the median norm of the others; share of its energy that changes "
          "from window to window\nblock  norm  changes")
    for L, x in enumerate(first):
        x = torch.stack(x)
        print(f"{L:5d} {size[L]:7.2f}  {float((x - x.mean(0)).square().sum() / x.square().sum()):.4f}")


if __name__ == "__main__":
    A = ct.parse_args(REST)
    if A.report:
        ct.report(A.out / (A.tag or f"{A.model.split('/')[-1]}@{A.revision[:8]}"), A.join)
    else:
        torch.set_num_threads(A.threads)
        ct.ch.load_model = load_model       # the one place where carto.py is told about the family
        check(A) if OWN.check else ct.main(A)
