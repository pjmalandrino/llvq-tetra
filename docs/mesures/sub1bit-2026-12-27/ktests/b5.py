#!/usr/bin/env python3
"""B5 of wgptq/LINES-STACK-DAMP.md, and the local readings of part B. CPU, saved block-stage weights, no training.

    b5.py --out <file.json> NAME=<run dir> [NAME=<run dir> ...]

For each run (its block-stage recon and stored first position), on the run's OWN student stream:
  H_calib  the second moment of the MLP input (post_attention_layernorm output) on the 64 calibration windows the
           recipe drew (result.json, calib_window_indices): the windows the coder's H was built on;
  H_held   the same on 8 train windows the run never saw (the next 8 of the same permutation, seed 0);
  position 0 out from block 2 on, as the recipe's stored first position takes it out (blocks 0 and 1 keep it).
  e        = (W - W_original) on the kept rows of gate and up, in the coder's coordinates (normed input).
  ratio    = [tr(e H_held e^T) / tr(W H_held W^T)] / [tr(e H_calib e^T) / tr(W H_calib W^T)], W the kept original rows;
           the raw ratio tr(e H_held e^T) / tr(e H_calib e^T) is reported beside it.
  t        = E|x_run - x_orig|^2 / E|x_orig|^2 at the input of each group (attention: the block input; MLP: the input of
           post_attention_layernorm), on the 8 held-out windows, position 0 out.
The validation and test splits are not read.
"""
import argparse
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = "6"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g4  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

sb = g4.sb
R = Path.home() / "llvq-sub1bit-runs"
CUT = 2      # from this block on, position 0 is out of the MLP's H (sink: S = 3, block S - 1 after q, k, v)


@torch.no_grad()
def pass_(model, windows, want_states):
    """Per block: H (normed MLP input, second moment) and, if asked, the raw group inputs of each window."""
    n = len(model.layers)
    H = [torch.zeros(1024, 1024, dtype=torch.float64) for _ in range(n)]
    cnt = [0] * n
    states = []
    cur = {}

    def mlp_in(L):
        def f(_m, _a, o):
            z = o[0] if L < CUT else o[0, 1:]
            H[L] += (z.T @ z).double()
            cnt[L] += len(z)
        return f

    def keep(key):
        def f(_m, a):
            cur[key] = a[0][0, 1:].clone()
        return f

    hs = [b.post_attention_layernorm.register_forward_hook(mlp_in(L)) for L, b in enumerate(model.layers)]
    if want_states:
        hs += [b.post_attention_layernorm.register_forward_pre_hook(keep((L, "mlp"))) for L, b in enumerate(model.layers)]
        hs += [b.input_layernorm.register_forward_pre_hook(keep((L, "att"))) for L, b in enumerate(model.layers)]
    try:
        for w in windows:
            cur.clear()
            model(input_ids=torch.from_numpy(np.asarray(w)).long()[None], use_cache=False)
            if want_states:
                states.append(dict(cur))
    finally:
        for h in hs:
            h.remove()
    return [h / c for h, c in zip(H, cnt)], states


def main(a):
    torch.set_num_threads(6)
    grid = sb.grid(sb.split_ids(g4.MODEL, g4.REV, "train", R / "cache"), 2048)
    orig = g4.load()
    W0 = {(L, t): getattr(b.mlp, f"{t}_proj").weight.detach().double() for L, b in enumerate(orig.layers) for t in ("gate", "up")}
    out = {}
    base = None
    for spec in a.runs:
        name, path = spec.split("=", 1)
        path = Path(path)
        res = json.loads((path / "result.json").read_text())
        idx = res["calib_window_indices"]
        perm = np.random.default_rng(res["args"]["seed"]).permutation(len(grid))
        assert list(perm[: len(idx)]) == idx, "the calibration draw is not reproduced"
        held = perm[len(idx): len(idx) + 8]
        if base is None:
            base = pass_(orig, grid[held], True)[1]
        model = g4.load(path)
        Hc, _ = pass_(model, grid[idx], False)
        Hh, st = pass_(model, grid[held], True)
        cells = {}
        for L in range(len(model.layers)):
            p = load_file(str(path / "recon" / f"block_{L:02d}.safetensors"))
            for t in ("gate", "up"):
                W = p[f"layers.{L}.mlp.{t}_proj.weight"].double()
                k = W.abs().sum(1) > 0
                e, w = W[k] - W0[L, t][k], W0[L, t][k]
                tr = lambda M, X: float(((X @ M) * X).sum())
                c, h = tr(Hc[L], e), tr(Hh[L], e)
                cells[f"{L}.{t}"] = {"dist_calib": c, "dist_held": h, "raw_ratio": h / c,
                                     "rel_calib": c / tr(Hc[L], w), "rel_held": h / tr(Hh[L], w),
                                     "ratio": (h / tr(Hh[L], w)) / (c / tr(Hc[L], w))}
        t = {}
        for L in range(len(model.layers)):
            for g in ("att", "mlp"):
                num = sum(float((s[L, g] - b[L, g]).double().square().sum()) for s, b in zip(st, base))
                den = sum(float(b[L, g].double().square().sum()) for b in base)
                t[f"{L}.{g}"] = num / den
        r = np.array([c["ratio"] for c in cells.values()])
        rr = np.array([c["raw_ratio"] for c in cells.values()])
        out[name] = {"run": str(path), "held_windows": held.tolist(), "cells": cells, "t": t,
                     "median_ratio": float(np.median(r)), "median_raw_ratio": float(np.median(rr))}
        print(f"{name}: held over calib, relative distortion, median over 56 cells {np.median(r):.4f} "
              f"(quartiles {np.quantile(r, .25):.4f} to {np.quantile(r, .75):.4f}); raw {np.median(rr):.4f}; "
              f"t median att {np.median([v for k, v in t.items() if k.endswith('att')]):.4f} "
              f"mlp {np.median([v for k, v in t.items() if k.endswith('mlp')]):.4f}", flush=True)
        del model
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    main(a)
