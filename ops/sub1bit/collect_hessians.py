#!/usr/bin/env python3
"""Collect input second-moment matrices and weights of a few layers, on the CPU.

For each requested transformer layer this saves H = X^T X / tokens for four
groups of linear inputs, on two disjoint sets of calibration windows (fit and
eval), and the seven projection weights. `--check <dir>` verifies an output
directory instead of collecting.
"""

import argparse
import json
import multiprocessing
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# Plain HTTP downloads from the Hub: the Xet storage host is not reachable on every network.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# Threads that spin at barriers slow every process down when the cores are shared.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np
import torch
import transformers

GROUPS = ("attn_in", "o_in", "mlp_in", "down_in")
TYPE_TO_GROUP = {"q": "attn_in", "k": "attn_in", "v": "attn_in", "o": "o_in",
                 "gate": "mlp_in", "up": "mlp_in", "down": "down_in"}
# The module whose input stands for the group.
GROUP_MODULE = {"attn_in": "q", "o_in": "o", "mlp_in": "gate", "down_in": "down"}
PATHS = {t: f"self_attn.{t}_proj" for t in ("q", "k", "v", "o")}
PATHS |= {t: f"mlp.{t}_proj" for t in ("gate", "up", "down")}
# Observed shapes are compared with these for Qwen3-1.7B, as (out, in).
EXPECTED = {"Qwen/Qwen3-1.7B": {"q": (2048, 2048), "k": (1024, 2048), "v": (1024, 2048),
                                "o": (2048, 2048), "gate": (6144, 2048),
                                "up": (6144, 2048), "down": (2048, 6144)}}


def log(msg):
    print(msg, flush=True)


def peak_rss_gb():
    # ru_maxrss is in kilobytes on Linux and in bytes on macOS.
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e9


def token_windows(model_id, revision, seq_len):
    """WikiText-2 raw train, tokenized once and cut on a fixed grid."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet",
                           repo_type="dataset")
    text = "\n\n".join(pq.read_table(path, columns=["text"])["text"].to_pylist())
    tok = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    ids = np.asarray(tok(text, add_special_tokens=False)["input_ids"], dtype=np.int64)
    n = len(ids) // seq_len
    return ids[: n * seq_len].reshape(n, seq_len)


def shards(model_id, revision):
    from huggingface_hub import snapshot_download

    d = snapshot_download(model_id, revision=revision, allow_patterns=["*.safetensors", "*.json"])
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".safetensors")]


def load_model(model_id, revision):
    """The base model in float32, filled one checkpoint tensor at a time.

    from_pretrained maps the whole checkpoint beside the float32 copy, which
    peaked at 11.8 GB of RSS on Qwen3-1.7B. Reading each tensor with a plain
    file read keeps the peak at the float32 model plus one tensor.
    """
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    config = transformers.AutoConfig.from_pretrained(model_id, revision=revision)
    model = transformers.AutoModel.from_config(config, dtype=torch.float32)
    params = dict(model.named_parameters())
    missing, extra = set(params), []
    for path in shards(model_id, revision):
        with open(path, "rb") as f, torch.no_grad():
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
            for key, e in header.items():
                name = key.removeprefix("model.")
                if key == "__metadata__":
                    continue
                if name not in params:
                    extra.append(key)
                    continue
                if tuple(e["shape"]) != tuple(params[name].shape):
                    raise SystemExit(f"{key}: checkpoint {e['shape']}, model {tuple(params[name].shape)}")
                begin, end = e["data_offsets"]
                f.seek(8 + n + begin)
                buf = bytearray(end - begin)
                if f.readinto(buf) != len(buf):
                    raise SystemExit(f"{path}: truncated at {key}")
                raw = torch.frombuffer(buf, dtype=dtypes[e["dtype"]])
                params[name].copy_(raw.view(e["shape"]))
                missing.discard(name)
    if missing or set(extra) - {"lm_head.weight"}:
        raise SystemExit(f"checkpoint mismatch: missing {sorted(missing)}, unused {extra}")
    return model.eval()


def projections(model, model_id, layers):
    """{(layer, type): Linear}, with names, class and shapes checked on the loaded model."""
    named = dict(model.named_modules())
    out, bad = {}, []
    for layer in layers:
        for t, path in PATHS.items():
            name = f"layers.{layer}.{path}"
            mod = named.get(name)
            if not isinstance(mod, torch.nn.Linear):
                raise SystemExit(f"{name}: expected a Linear, found {type(mod).__name__}")
            shape = tuple(mod.weight.shape)
            want = EXPECTED.get(model_id, {}).get(t, shape)
            if shape != want:
                bad.append(f"{name}: observed {shape}, expected {want}")
            out[layer, t] = mod
    if bad:
        raise SystemExit("unexpected shapes:\n" + "\n".join(bad))
    return out


def run(model, window):
    model(input_ids=torch.from_numpy(window)[None], use_cache=False)


def assert_shared_inputs(model, proj, layers, window):
    """k, v must see q's input and up must see gate's, value for value."""
    seen, handles = {}, []
    for key, mod in proj.items():
        handles.append(mod.register_forward_pre_hook(
            lambda _m, args, key=key: seen.__setitem__(key, args[0].clone())))
    run(model, window)
    for h in handles:
        h.remove()
    for layer in layers:
        for a, b in (("q", "k"), ("q", "v"), ("gate", "up")):
            if not torch.equal(seen[layer, a], seen[layer, b]):
                raise SystemExit(f"layer {layer}: {a} and {b} do not receive the same input")
    log("shared inputs verified: q = k = v, gate = up")


def collect(model, proj, layers, windows, label, t0):
    """Accumulate X^T X over the windows, one window per forward."""
    acc, handles = {}, []
    for layer in layers:
        for g in GROUPS:
            mod = proj[layer, GROUP_MODULE[g]]
            m = mod.in_features
            acc[layer, g] = torch.zeros(m, m, dtype=torch.float64)

            def hook(_m, args, h=acc[layer, g]):
                x = args[0].reshape(-1, args[0].shape[-1])
                h.add_(x.T @ x)

            handles.append(mod.register_forward_pre_hook(hook))
    for i, w in enumerate(windows):
        t = time.time()
        run(model, w)
        log(f"{label} window {i + 1}/{len(windows)}: {time.time() - t:.1f} s, elapsed {time.time() - t0:.1f} s")
    for h in handles:
        h.remove()
    tokens = windows.size
    for (layer, g), h in acc.items():
        h /= tokens
    return acc


def main_collect(a):
    from huggingface_hub import HfApi

    t0 = time.time()
    torch.set_num_threads(a.threads)
    layers = [int(x) for x in a.layers.split(",")]
    revision = HfApi().model_info(a.model).sha
    # In a child process: tokenizing the corpus leaves about 2 GB of heap behind.
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        windows = pool.submit(token_windows, a.model, revision, a.seq_len).result()
    if a.fit < 1 or a.eval < 0 or a.fit + a.eval > len(windows):
        raise SystemExit(f"--fit {a.fit} --eval {a.eval}: only {len(windows)} windows available")
    order = np.random.default_rng(a.seed).permutation(len(windows))
    sets = {"fit": order[: a.fit], "eval": order[a.fit: a.fit + a.eval]}
    log(f"{len(windows)} windows of {a.seq_len} tokens, elapsed {time.time() - t0:.1f} s")

    model = load_model(a.model, revision)
    proj = projections(model, a.model, layers)
    log(f"model loaded at {revision}, elapsed {time.time() - t0:.1f} s, peak RSS {peak_rss_gb():.2f} GB")
    os.makedirs(a.out, exist_ok=True)
    with torch.no_grad():
        assert_shared_inputs(model, proj, layers, windows[sets["fit"][0]][:16])
        for (layer, t), mod in proj.items():
            np.save(os.path.join(a.out, f"W_L{layer}_{t}.npy"), mod.weight.numpy())
        for label, idx in sets.items():
            if len(idx) == 0:
                continue
            acc = collect(model, proj, layers, windows[idx], label, t0)
            for layer, g in list(acc):
                np.save(os.path.join(a.out, f"H_{label}_L{layer}_{g}.npy"), acc.pop((layer, g)).numpy())
            log(f"{label} files written, elapsed {time.time() - t0:.1f} s")
    meta = {
        "model": a.model, "revision": revision, "layers": layers,
        "fit_windows": a.fit, "eval_windows": a.eval, "seq_len": a.seq_len, "seed": a.seed,
        "fit_tokens": a.fit * a.seq_len, "eval_tokens": a.eval * a.seq_len,
        "fit_window_indices": sets["fit"].tolist(), "eval_window_indices": sets["eval"].tolist(),
        "total_windows": len(windows),
        "type_to_group": TYPE_TO_GROUP,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "wall_seconds": round(time.time() - t0, 1), "peak_rss_gb": round(peak_rss_gb(), 2),
    }
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"done in {meta['wall_seconds']} s, peak RSS {peak_rss_gb():.2f} GB")


def main_check(d, threads):
    """Files, symmetry, spectrum, and one trace recomputed from a stored X."""
    torch.set_num_threads(threads)
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    ok = True

    def verdict(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        log(("PASS " if cond else "FAIL ") + msg)

    model = load_model(meta["model"], meta["revision"])
    proj = projections(model, meta["model"], meta["layers"])
    # Weights against the checkpoint read by the safetensors library, not by load_model.
    from safetensors import safe_open

    files = [safe_open(p, framework="pt") for p in shards(meta["model"], meta["revision"])]
    where = {k: f for f in files for k in f.keys()}
    for (layer, t), mod in proj.items():
        w = np.load(os.path.join(d, f"W_L{layer}_{t}.npy"))
        key = f"model.layers.{layer}.{PATHS[t]}.weight"
        same = w.dtype == np.float32 and w.shape == tuple(mod.weight.shape)
        verdict(same and np.array_equal(w, where[key].get_tensor(key).float().numpy()),
                f"W_L{layer}_{t} {w.shape} {w.dtype} equals the checkpoint")
    del files, where

    # Independent trace: a plain hook that stores X, over the fit windows.
    layer, group = meta["layers"][len(meta["layers"]) // 2], "down_in"
    if meta["fit_windows"] == 1:
        windows = token_windows(meta["model"], meta["revision"], meta["seq_len"])
        kept = []
        handle = proj[layer, GROUP_MODULE[group]].register_forward_pre_hook(
            lambda _m, args: kept.append(args[0].clone()))
        with torch.no_grad():
            run(model, windows[meta["fit_window_indices"][0]])
        handle.remove()
        want = float((kept[0][0].double() ** 2).sum(-1).mean())
        got = float(np.trace(np.load(os.path.join(d, f"H_fit_L{layer}_{group}.npy"))))
        verdict(abs(got / want - 1) < 1e-5, f"trace H_fit_L{layer}_{group}: {got:.8g}, recomputed {want:.8g}")
    else:
        log("SKIP trace recomputation: it needs a one-window fit set")
    dims = {k: proj[k[0], GROUP_MODULE[k[1]]].in_features for k in
            ((la, g) for la in meta["layers"] for g in GROUPS)}
    del model, proj

    for (layer, g), m in dims.items():
        hs = {}
        for label in ("fit", "eval"):
            if meta[f"{label}_windows"] == 0:
                continue
            h = np.load(os.path.join(d, f"H_{label}_L{layer}_{g}.npy"))
            hs[label] = h
            asym = float(np.abs(h - h.T).max() / np.abs(h).max())
            ev = torch.linalg.eigvalsh(torch.from_numpy(h))
            lo, hi = float(ev[0]), float(ev[-1])
            verdict(h.shape == (m, m) and h.dtype == np.float64 and asym <= 1e-6 and lo >= -1e-6 * hi,
                    f"H_{label}_L{layer}_{g} {h.shape} {h.dtype} asym {asym:.1e} "
                    f"trace {np.trace(h):.5g} eig min/max {lo / hi:.1e}")
        if len(hs) == 2:
            rel = float(np.linalg.norm(hs["fit"] - hs["eval"]) / np.linalg.norm(hs["fit"]))
            verdict(rel > 1e-6, f"L{layer}_{g} fit and eval differ, relative Frobenius {rel:.3f}")
    log("ALL PASS" if ok else "CHECK FAILED")
    raise SystemExit(0 if ok else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--layers", default="0,13,27")
    p.add_argument("--fit", type=int, default=16)
    p.add_argument("--eval", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--check", metavar="DIR", help="verify an output directory and exit")
    a = p.parse_args()
    if a.check:
        main_check(a.check, a.threads)
    if not a.out:
        p.error("--out is required")
    main_collect(a)


if __name__ == "__main__":
    main()
