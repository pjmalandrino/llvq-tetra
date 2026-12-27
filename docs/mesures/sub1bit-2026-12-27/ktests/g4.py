#!/usr/bin/env python3
"""G4 of wgptq/LINES-GEOMETRY.md: R = lambda_d / lambda_h on gate and up, the same h and d for every arm. CPU, validation.

    g4.py --u <ID run dir> --arm NAME=<run dir> [--arm ...] --out <file.json> [--windows 4] [--threads 4]

Each run dir is a BLOCK-STAGE output (before the global stage): <dir>/recon/block_NN.safetensors and <dir>/sink/.
  h  the input of post_attention_layernorm (the raw residual stream in the middle of block L) in the ORIGINAL model;
  d  the same input in the U model (the ID arm's block-stage weights and stored first position) minus h.
  E  = (W_arm - W_original) times the gains of the arm's post_attention_layernorm, kept rows only (nonzero rows of the
       arm's matrix: the deletion is not part of E).
  lambda_x = |E x|^2 / |x|^2, token by token, position 0 out. R = lambda_d / lambda_h.
Per (block, matrix): median of R over tokens. Per arm: median of those over blocks 1 to 27 and gate, up (54 numbers).
The first --windows validation windows of 2,048 are read; the WikiText-2 test split is never read.
"""
import argparse
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    _p = argparse.ArgumentParser(add_help=False)
    _p.add_argument("--threads", type=int, default=4)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(_p.parse_known_args()[0].threads)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_geom as g1  # noqa: E402  (puts the worktree's ops/sub1bit first on the path, sandbox before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoModel  # noqa: E402

sb, sink = g1.sb, g1.recipe.sink
MODEL, REV = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


def load(recon=None):
    m = AutoModel.from_pretrained(MODEL, revision=REV, dtype=torch.float32).eval()
    if recon is not None:      # as sink_global.py: the stored first position first, its trained factors are in the recon
        if (recon / "sink").is_dir():
            sink.load_sink(m, recon / "sink")
        n = sb.load_recon(m, recon / "recon")
        assert n == sum(len(load_file(str(f))) for f in sorted((recon / "recon").glob("block_*.safetensors"))), recon
    return m


@torch.no_grad()
def mids(model, windows):
    """[block] -> (tokens, hidden): input of post_attention_layernorm, position 0 out, windows stacked."""
    got = {L: [] for L in range(len(model.layers))}
    hs = [b.post_attention_layernorm.register_forward_pre_hook(lambda _m, a, L=L: got[L].append(a[0][0, 1:].clone()))
          for L, b in enumerate(model.layers)]
    try:
        for w in windows:
            model(input_ids=torch.from_numpy(np.asarray(w)).long()[None], use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return {L: torch.cat(x) for L, x in got.items()}


def main(a):
    torch.set_num_threads(a.threads)
    cache = Path.home() / "llvq-sub1bit-runs/cache"
    windows = sb.grid(sb.split_ids(MODEL, REV, "validation", cache), 2048)[: a.windows]
    orig = load()
    W0 = {(L, t): getattr(b.mlp, f"{t}_proj").weight.detach().double() for L, b in enumerate(orig.layers) for t in ("gate", "up")}
    h = mids(orig, windows)
    del orig
    u = load(Path(a.u))
    d = {L: x - h[L] for L, x in mids(u, windows).items()}
    del u
    out = {"u": a.u, "windows": a.windows, "tokens": int(len(h[0])), "arms": {}}
    for spec in a.arm:
        name, path = spec.split("=", 1)
        cells = {}
        for L in range(1, len(h)):
            p = load_file(str(Path(path) / "recon" / f"block_{L:02d}.safetensors"))
            gain = p[f"layers.{L}.post_attention_layernorm.weight"].double()
            H, D = h[L].double(), d[L].double()
            hh, dd = H.square().sum(-1), D.square().sum(-1)
            for t in ("gate", "up"):
                W = p[f"layers.{L}.mlp.{t}_proj.weight"].double()
                kept = W.abs().sum(1) > 0
                E = (W - W0[L, t])[kept] * gain
                lh, ld = (H @ E.T).square().sum(-1) / hh, (D @ E.T).square().sum(-1) / dd
                cells[f"{L}.{t}"] = {"R_median": float((ld / lh).median()), "kept": int(kept.sum()),
                                     "lambda_h_median": float(lh.median()), "lambda_d_median": float(ld.median())}
        R = np.array([c["R_median"] for c in cells.values()])
        out["arms"][name] = {"run": path, "R_median_of_cells": float(np.median(R)), "R_q25": float(np.quantile(R, .25)),
                             "R_q75": float(np.quantile(R, .75)), "cells": cells}
        print(f"{name}: median R {np.median(R):.4f} (quartiles {np.quantile(R, .25):.4f} to {np.quantile(R, .75):.4f}), "
              f"{len(R)} cells", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--u", required=True)
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    main(a)
