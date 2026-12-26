#!/usr/bin/env python3
"""Global tuning of the scales of a compressed model against the original one, on the CPU by default.

    global_tune.py --recon <run>/recon --cache <cache> --out <dir> [--save-recon]

Block-wise training (sandbox.py --train) cannot see the drift accumulated across blocks. This is the
"model reconstruction" stage of NanoQuant (arXiv 2602.06694): the codes stay frozen and only scales
move, under KL(teacher || student) on the logits of every position.

Trainable, for each coded block (one that has a recon/block_NN.safetensors):
    a     one factor an output row of each projection
    b     one factor an input column, SHARED by q,k,v and by gate,up, so that it folds into the norm
          weight and stays free under sandbox.TRAIN_BITS; one of its own for o and for down
    the block's four RMSNorm weights (input, post attention, q, k), stored at 16 bits already
A block without a file stays in full precision and is not trained. The stored result is the folded
diag(a) W_recon diag(b).

The teacher is run once: its final hidden states (after the last norm) are cached in f16 and its
logits are rebuilt through the frozen head. Training windows are cut from the calibration windows of
sandbox.py (WikiText-2 train, same seed); the last --holdout of them never enter a gradient.

--device mps or cuda runs the model and the training on the GPU in float32. The teacher states stay in CPU memory,
one window moves at a time, and their cache file has a name of its own, so that no GPU figure enters a CPU run.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recon", required=True, help="directory of block_NN.safetensors, from --save-recon")
    p.add_argument("--out", required=True)
    p.add_argument("--cache", help="as sandbox.py; default <out>/../cache")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calib-len", type=int, default=2048, help="the --seq-len of the sandbox run")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--windows", type=int, default=64, help="training windows, held-out ones included")
    p.add_argument("--holdout", type=int, default=8)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-weight", type=float, default=0.0,
                   help="weight of the token-normalised squared error of the final hidden state")
    p.add_argument("--log-every", type=int, default=16)
    p.add_argument("--eval-ctx", type=int, default=2048)
    p.add_argument("--eval-windows", default="40")
    p.add_argument("--eval-split", choices=("test", "validation"), default="test")
    p.add_argument("--save-recon", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--revision", help="commit sha of --model; default: what the cache calls main")
    a = p.parse_args(argv)
    if not 0 < a.holdout < a.windows:
        p.error("--holdout must leave at least one training window")
    return a


if __name__ == "__main__":
    ARGS = parse_args()
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(ARGS.threads)
    os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandbox as sb  # noqa: E402  (first: it imports factor_duel before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

CHUNK = 128  # positions a logits product


def training_windows(ids, a):
    calib = sb.grid(ids, a.calib_len)
    per = a.calib_len // a.seq_len
    order = np.random.default_rng(a.seed).permutation(len(calib))
    pieces = calib[order[: -(-a.windows // per)]][:, : per * a.seq_len].reshape(-1, a.seq_len)
    if len(pieces) < a.windows:
        raise SystemExit(f"--windows {a.windows}: only {len(pieces)} available")
    return pieces[: a.windows]


def hidden(model, w):
    return model(input_ids=torch.from_numpy(w).to(sb.device_of(model))[None], use_cache=False).last_hidden_state[0]


@torch.no_grad()
def teacher_states(model, windows, path, log):
    if path.exists():
        return torch.load(path)
    t0 = time.perf_counter()
    out = torch.stack([hidden(model, w).cpu().half() for w in windows])
    assert torch.isfinite(out).all(), "a final hidden state does not fit in f16"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(out, tmp)
    os.replace(tmp, path)
    log(f"teacher states of {len(windows)} windows in {time.perf_counter() - t0:.1f} s")
    return out


def kl_grad(h, ht, head, grad):
    """Mean KL(teacher || student) over the positions, and its gradient in h. The logits live one
    chunk at a time: 512 positions of 151,936 floats would cost 311 MB a copy."""
    ht = ht.to(h.device)
    total, g = 0.0, torch.zeros_like(h) if grad else None
    for s in range(0, len(h), CHUNK):
        with torch.no_grad():
            lt = F.log_softmax(ht[s:s + CHUNK] @ head.T, -1)
            ls = F.log_softmax(h[s:s + CHUNK] @ head.T, -1)
            p = lt.exp()
            total += float((p * (lt - ls)).sum(-1).cpu().double().sum())
            if grad:                      # d KL / d logits = softmax(student) - softmax(teacher)
                g[s:s + CHUNK] = (ls.exp_().sub_(p) @ head) / len(h)
    return total / len(h), g


def tune(model, coded, windows, teacher, a, log):
    head, fit = model.embed_tokens.weight.detach(), len(windows) - a.holdout
    for p in model.parameters():
        p.requires_grad_(False)
    layers, scales, norms = {}, [], []
    for L in coded:
        block = model.layers[L]
        for types in sb.STAGES:
            b = None
            for t in types:
                parent = block.self_attn if t in "qkvo" else block.mlp
                old = getattr(parent, f"{t}_proj")
                b = torch.ones(old.in_features, device=head.device) if b is None else b
                new = sb.ScaledLinear(old.weight.detach(), b)
                setattr(parent, f"{t}_proj", new)
                layers[L, t] = (parent, old, new)
                scales.append(new.s1)
            scales.append(b)
        norms += [p for n, p in block.named_parameters() if n.endswith("norm.weight")]
    params = scales + norms
    for p in params:
        p.requires_grad_(True)
    log(f"{len(coded)} coded blocks, {sum(p.numel() for p in scales)} scale values, "
        f"{sum(p.numel() for p in norms)} norm values")

    @torch.no_grad()
    def held():
        return float(np.mean([kl_grad(hidden(model, windows[i]), teacher[i].float(), head, False)[0]
                              for i in range(fit, len(windows))]))

    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + np.cos(np.pi * t / max(a.steps, 1))))
    rng, order, recent = np.random.default_rng([a.seed, 1]), [], []
    curve, spent = [{"step": 0, "held_kl": held(), "train_kl": None}], 0.0
    log(f"step 0: held-out KL {curve[0]['held_kl']:.5f}")
    for step in range(1, a.steps + 1):
        t0 = time.perf_counter()
        if not order:
            order = rng.permutation(fit).tolist()
        i = order.pop()
        ht = teacher[i].to(head.device).float()
        h = hidden(model, windows[i])
        kl, g = kl_grad(h.detach(), ht, head, True)
        if a.hidden_weight:
            aux = a.hidden_weight * ((h - ht).square().mean(-1) / ht.square().mean(-1)).mean()
            torch.autograd.backward([h, aux], [g, None])
        else:
            h.backward(g)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if sb.backend(head.device):
            sb.backend(head.device).synchronize()
        spent += time.perf_counter() - t0
        recent.append(kl)
        if step % a.log_every == 0 or step == a.steps:
            curve.append({"step": step, "held_kl": held(), "train_kl": float(np.mean(recent))})
            log(f"step {step}: train KL {curve[-1]['train_kl']:.5f} (mean of the last {len(recent)} steps), "
                f"held-out KL {curve[-1]['held_kl']:.5f}, {spent / step:.2f} s a step, {sb.memory(head.device)}")
            recent = []
    with torch.no_grad():
        for (L, t), (parent, old, new) in layers.items():
            old.weight.copy_(new.fold())
            setattr(parent, f"{t}_proj", old)
    for p in params:
        p.requires_grad_(False)
    return {"curve": curve, "held_kl_before": curve[0]["held_kl"], "held_kl_after": curve[-1]["held_kl"],
            "scale_values": sum(p.numel() for p in scales), "norm_values": sum(p.numel() for p in norms),
            "seconds_per_step": round(spent / max(a.steps, 1), 3)}


def rates(recon, model, coded):
    """The source run's rates with the scales billed under sandbox.TRAIN_BITS, or None without its file."""
    path = Path(recon).resolve().parent / "result.json"
    if not path.exists():
        return None
    src = json.loads(path.read_text())
    if sorted({r["block"] for r in src.get("matrices_detail", [])}) != coded:
        return None
    rows, before = src["matrices_detail"], sum(r["bits"]["total"] for r in src["matrices_detail"])
    already = src["args"].get("train", "none") != "none"
    if not already:
        for r in rows:
            sb.charge_scales(r)
    out = sb.summary(rows, model, len(coded))
    return {"source_spec": src["spec"], "source_train": src["args"].get("train", "none"),
            "scales_already_billed": already, "bits_added": sum(r["bits"]["total"] for r in rows) - before,
            "convention": sb.TRAIN_BITS, **{k: v for k, v in out.items() if "bpw_" in k or "bpp" in k}}


def main(a):
    t_start = time.perf_counter()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache) if a.cache else out.parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "a")

    def log(s):
        for f in (sys.stdout, log_f):
            print(f"[{time.perf_counter() - t_start:7.1f}] {s}", file=f, flush=True)

    coded = sorted(int(f.stem.split("_")[1]) for f in Path(a.recon).glob("block_*.safetensors"))
    if not coded:
        raise SystemExit(f"{a.recon}: no block_*.safetensors")
    rev = sb.local_revision(a.model, a.revision)
    windows = training_windows(sb.split_ids(a.model, rev, "train", cache), a)
    test = sb.grid(sb.split_ids(a.model, rev, a.eval_split, cache), a.eval_ctx)
    if a.eval_windows != "all":
        test = test[: int(a.eval_windows)]
    model = sb.ch.load_model(a.model, rev).to(a.device)
    path = cache / (f"teacher_{rev[:12]}_wt2train_c{a.calib_len}_s{a.seq_len}_n{a.windows}_seed{a.seed}{sb.tag(a.device)}.pt")
    teacher = teacher_states(model, windows, path, log)
    n = sb.load_recon(model, a.recon)
    log(f"{n} tensors of {len(coded)} blocks loaded from {a.recon}")
    res = {"args": vars(a), "revision": rev, "coded_blocks": coded}
    fp = cache / f"fp_{rev[:12]}_wt2{a.eval_split}_ctx{a.eval_ctx}_n{len(test)}{sb.tag(a.device)}.json"
    if fp.exists():
        res["fp"] = json.loads(fp.read_text())
    res["before"] = sb.perplexity(model, test, log, "before")
    log(f"perplexity before {res['before']['ppl']:.6f}")
    res.update(tune(model, coded, windows, teacher, a, log))
    if a.save_recon:
        d = out / "recon"
        d.mkdir(exist_ok=True)
        for L in coded:
            save_file({f"layers.{L}.{k}": p.detach().contiguous().cpu() for k, p in model.layers[L].named_parameters()},
                      str(d / f"block_{L:02d}.safetensors"))
    res["rates"] = rates(a.recon, model, coded)
    res["after"] = sb.perplexity(model, test, log, "after")
    res["seconds_total"] = round(time.perf_counter() - t_start, 1)
    res["peak_rss_gb"] = round(sb.fd.rss_gb(), 2)
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"perplexity {res['before']['ppl']:.6f} -> {res['after']['ppl']:.6f} on {len(test)} windows" +
        (f" (FP {res['fp']['ppl']:.6f})" if "fp" in res else "") +
        f"; held-out KL {res['held_kl_before']:.5f} -> {res['held_kl_after']:.5f}")
    log(f"rates {json.dumps(res['rates'])}")
    log(f"{res['seconds_per_step']} s a step, total {res['seconds_total']} s, peak RSS {res['peak_rss_gb']} GB")


if __name__ == "__main__":
    main(ARGS)
