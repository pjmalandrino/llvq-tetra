"""Rollout-aware row-scale correction of one quantized LeWM (prereg LEWM-R §4).

    rollout_tune.py --build-cache                       # once: train and validation windows, f32 teacher
    rollout_tune.py --state-dict <bare/state_dict.pt> --lr 1e-3 --out <dir>

For every one of the 96 quantized trunk matrices `What` (out x in) a vector
`theta` of length `out` is learned, and the corrected matrix is
`W' = diag(exp theta) . What`. `theta` starts at 0, so step 0 is the bare model
exactly. Codes are frozen; nothing else moves: biases, norms, BatchNorm
buffers and the exact path stay as stored. The model stays in eval() (the
projector heads hold BatchNorm running statistics).

Loss: distillation on the whole rollout against the f32 model on the same
window, `sum_t w_t mean ||p'_t - p_f32_t||^2`, `w_t = t / 15`, t = 1..5.

Gradient path: upstream `LeWM.rollout` detaches the context embedding when it
encodes it itself. Here the context frame is encoded with gradients and the
embedding is passed in as `info["emb"]`, which `rollout` then uses as is, so
the encoder's scales learn too.

Windows come from the calib episodes of split.json only: sorted by
`sha256('lewm-r-tune-2026-12-16:<episode_idx>')` hex, the first 200 are
validation, the other 1,800 train. 8,192 training windows (seed 11) and
1,024 validation windows (seed 12), context 1, horizon 5.

Output: `<out>/state_dict.pt` (the bare state dict with the 96 matrices
folded), `<out>/theta.pt`, `<out>/manifest.json` (losses, timings, control 2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CONTEXT, HORIZON = 1, 5
TUNE_SALT = "lewm-r-tune-2026-12-16"
N_VAL_EPISODES = 200
TRAIN_WINDOWS, TRAIN_SEED = 8192, 11
VAL_WINDOWS, VAL_SEED = 1024, 12
CACHE_DIR = Path.home() / "lewm-work" / "tune-cache"


# ---------------------------------------------------------------- pure parts

def tune_split(calib_episodes) -> tuple[list[int], list[int]]:
    """(train, val) episode ids of the calib set, by the hash rule above."""
    key = lambda e: hashlib.sha256(f"{TUNE_SALT}:{int(e)}".encode()).hexdigest()  # noqa: E731
    order = sorted((int(e) for e in calib_episodes), key=key)
    return sorted(order[N_VAL_EPISODES:]), sorted(order[:N_VAL_EPISODES])


def step_weights(horizon: int = HORIZON):
    import torch

    t = torch.arange(1, horizon + 1, dtype=torch.float32)
    return t / t.sum()


def rollout_loss(pred, teacher, w):
    """pred, teacher (B, H, D); w (H,). sum_t w_t mean_b ||pred - teacher||^2."""
    per = (pred - teacher).pow(2).sum(-1).mean(0)  # (H,)
    return (w.to(per.device) * per).sum()


def attach_row_scales(model, names: list[str]) -> dict:
    """Parametrize each named nn.Linear weight as What * exp(theta)[:, None].
    Returns {name: theta}. Only theta requires grad."""
    import torch
    from torch import nn
    from torch.nn.utils import parametrize

    class _Scale(nn.Module):
        def __init__(self, out_features: int, device):
            super().__init__()
            self.theta = nn.Parameter(torch.zeros(out_features, device=device))

        def forward(self, w):
            return w * torch.exp(self.theta)[:, None]

    model.requires_grad_(False)
    thetas = {}
    for n in names:
        lin = model.get_submodule(n)
        assert isinstance(lin, nn.Linear), n
        p = _Scale(lin.weight.shape[0], lin.weight.device)
        parametrize.register_parametrization(lin, "weight", p)
        lin.parametrizations.weight.original.requires_grad_(False)
        thetas[n] = p.theta
    model.eval()  # the parametrization modules are created in train mode
    return thetas


def fold(bare_sd: dict, thetas: dict) -> dict:
    """The bare state dict with each matrix `<name>.weight` replaced by
    What * exp(theta)[:, None], in its stored dtype; every other entry is the
    same tensor object."""
    import torch

    out = dict(bare_sd)
    for n, th in thetas.items():
        k = f"{n}.weight"
        w = bare_sd[k]
        s = torch.exp(th.detach().to("cpu", torch.float32))
        out[k] = (w.to(torch.float32) * s[:, None]).to(w.dtype)
    return out


def check_fold(bare_sd: dict, new_sd: dict, thetas: dict, atol_rel: float = 1e-6) -> dict:
    """Control 2: every other key bit-identical, each matrix equal to the fold,
    every theta moved from 0."""
    import torch

    mats = {f"{n}.weight" for n in thetas}
    others_equal = all(torch.equal(bare_sd[k], new_sd[k]) for k in bare_sd if k not in mats)
    same_keys = set(bare_sd) == set(new_sd)
    fold_err = 0.0
    for n, th in thetas.items():
        k = f"{n}.weight"
        ref = bare_sd[k].double() * torch.exp(th.detach().cpu().double())[:, None]
        rel = float((new_sd[k].double() - ref).norm() / ref.norm().clamp_min(1e-30))
        fold_err = max(fold_err, rel)
    moved = {n: bool((th.detach() != 0).any()) for n, th in thetas.items()}
    return {
        "same_keys": same_keys,
        "others_bit_identical": bool(others_equal),
        "fold_max_rel_err": fold_err,
        "fold_ok": fold_err <= atol_rel,
        "theta_moved": sum(moved.values()),
        "theta_total": len(moved),
        "theta_not_moved": sorted(n for n, m in moved.items() if not m),
        "pass": bool(same_keys and others_equal and fold_err <= atol_rel and all(moved.values())),
    }


def train_scales(thetas: dict, loss_fn, n_items: int, batch: int, steps: int, lr: float, seed: int,
                 log_every: int = 50, on_log=None) -> list[dict]:
    """Adam on the thetas. `loss_fn(idx)` returns the loss on items `idx`
    (a sorted int array). Batches: a fresh permutation of the items per pass,
    by default_rng(seed). Returns the log."""
    import numpy as np
    import torch

    torch.manual_seed(seed)
    params = list(thetas.values())
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    rng = np.random.default_rng(seed)
    perm, pos, log = rng.permutation(n_items), 0, []
    for step in range(1, steps + 1):
        if pos + batch > n_items:
            perm, pos = rng.permutation(n_items), 0
        idx = np.sort(perm[pos : pos + batch])
        pos += batch
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(idx)
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == steps:
            rec = {"step": step, "loss": float(loss.detach())}
            log.append(rec)
            if on_log:
                on_log(rec)
    return log


# ---------------------------------------------------------------- model parts

def rollout_pred_grad(model, px_ctx, act, context: int = CONTEXT, horizon: int = HORIZON):
    """Predictions h = 1..horizon (B, horizon, D), with gradients through the
    encoder too. px_ctx (B, context, 3, H, W), act (B, context + horizon - 1, 10)."""
    emb = model.encode({"pixels": px_ctx})["emb"]  # (B, context, D), not detached
    info = {"pixels": px_ctx[:, None], "emb": emb[:, None]}
    info = model.rollout(info, act[:, None])
    return info["predicted_emb"][:, 0, context : context + horizon]


def quantized_names() -> list[str]:
    import lewm_data as D

    cats = D.trunk_linears()
    names = cats["encoder_trunk"] + cats["predictor_trunk"]
    assert len(names) == 96, len(names)
    return names


def build_cache(cache: Path, device: str, batch: int = 64) -> None:
    import numpy as np
    import torch

    import lewm_data as D
    from latent_error import rollout_pred

    cache.mkdir(parents=True, exist_ok=True)
    pf = D.PushTFile()
    pf.check_episode_ids()
    split = D.load_split()
    train_eps, val_eps = tune_split(split["calib"])
    assert not (set(train_eps) | set(val_eps)) & set(split["latent"])
    f32, _ = D.load_lewm(None, device)
    transform = D.planner_transform()
    n_frames = CONTEXT + HORIZON
    for tag, eps, n, seed in (("train", train_eps, TRAIN_WINDOWS, TRAIN_SEED), ("val", val_eps, VAL_WINDOWS, VAL_SEED)):
        win = pf.windows(eps, num_steps=n_frames, n=n, seed=seed)
        frames = pf.window_frames(win, num_steps=n_frames, frames=range(CONTEXT))  # (n, C, 224, 224, 3)
        acts = pf.window_actions(win, num_steps=n_frames)[:, : CONTEXT + HORIZON - 1]
        teacher = np.empty((n, HORIZON, 192), dtype=np.float32)
        for i in range(0, n, batch):
            px = D.preprocess(frames[i : i + batch], transform).to(device)
            act = torch.from_numpy(acts[i : i + batch]).to(device)
            teacher[i : i + batch] = rollout_pred(f32, px, act, CONTEXT, HORIZON).float().cpu().numpy()
        np.save(cache / f"{tag}-win.npy", win)
        np.save(cache / f"{tag}-frames.npy", frames)
        np.save(cache / f"{tag}-act.npy", acts.astype(np.float32))
        np.save(cache / f"{tag}-teacher.npy", teacher)
        print(f"{tag}: {n} windows from {len(np.unique(win[:, 0]))} episodes, hash {D.window_hash(win)[:16]}")
    meta = {"train_episodes": len(train_eps), "val_episodes": len(val_eps), "salt": TUNE_SALT,
            "train_windows": TRAIN_WINDOWS, "train_seed": TRAIN_SEED, "val_windows": VAL_WINDOWS,
            "val_seed": VAL_SEED, "context": CONTEXT, "horizon": HORIZON,
            "checkpoint_sha256": D.CKPT_SHA256, "split_sha256": D.sha256_bytes(D.SPLIT_PATH.read_bytes())}
    (cache / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


def load_cache(cache: Path, tag: str) -> dict:
    import numpy as np

    return {k: np.load(cache / f"{tag}-{k}.npy", mmap_mode="r") for k in ("win", "frames", "act", "teacher")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--cache", type=Path, default=CACHE_DIR)
    ap.add_argument("--state-dict", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import numpy as np
    import torch

    import lewm_data as D

    torch.set_num_threads(args.threads)
    if args.build_cache:
        build_cache(args.cache, args.device)
        return
    if args.state_dict is None or args.out is None or args.lr is None:
        raise SystemExit("--state-dict, --out and --lr are required")

    t0 = time.perf_counter()
    split = D.load_split()
    train_eps, val_eps = tune_split(split["calib"])
    tr, va = load_cache(args.cache, "train"), load_cache(args.cache, "val")
    # control 6: training data disjoint from the latent episodes
    latent = set(split["latent"])
    disjoint = not (set(np.unique(tr["win"][:, 0]).tolist()) | set(np.unique(va["win"][:, 0]).tolist())) & latent
    in_split = set(np.unique(tr["win"][:, 0]).tolist()) <= set(train_eps) and \
        set(np.unique(va["win"][:, 0]).tolist()) <= set(val_eps)
    if not (disjoint and in_split):
        raise SystemExit("control 6: cached windows are not inside the tune split, or touch latent episodes")

    bare_sd = torch.load(args.state_dict, map_location="cpu", weights_only=True)
    model, _ = D.load_lewm(args.state_dict, args.device)
    names = quantized_names()
    thetas = attach_row_scales(model, names)
    assert not any(m.training for m in model.modules())
    transform = D.planner_transform()
    w = step_weights()

    def batch_loss(data, idx):
        px = D.preprocess(np.asarray(data["frames"][idx]), transform).to(args.device)
        act = torch.from_numpy(np.asarray(data["act"][idx])).to(args.device)
        teach = torch.from_numpy(np.asarray(data["teacher"][idx])).to(args.device)
        return rollout_loss(rollout_pred_grad(model, px, act), teach, w)

    def val_loss() -> float:
        tot, n = 0.0, len(va["win"])
        with torch.no_grad():
            for i in range(0, n, 64):
                idx = np.arange(i, min(i + 64, n))
                tot += float(batch_loss(va, idx)) * len(idx)
        return tot / n

    v0 = val_loss()
    t_train = time.perf_counter()
    log = train_scales(thetas, lambda idx: batch_loss(tr, idx), len(tr["win"]), args.batch, args.steps,
                       args.lr, args.seed, on_log=lambda r: print(json.dumps(r), flush=True))
    sec_train = time.perf_counter() - t_train
    v1 = val_loss()
    assert not any(m.training for m in model.modules())

    new_sd = fold(bare_sd, thetas)
    ctl2 = check_fold(bare_sd, new_sd, thetas) if args.steps > 0 else None
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(new_sd, args.out / "state_dict.pt")
    torch.save({n: t.detach().cpu() for n, t in thetas.items()}, args.out / "theta.pt")
    th_all = torch.cat([t.detach().cpu() for t in thetas.values()])
    manifest = {
        "bare_state_dict": str(args.state_dict),
        "bare_sha256": D.sha256_bytes(args.state_dict.read_bytes()),
        "state_dict_sha256": D.sha256_bytes((args.out / "state_dict.pt").read_bytes()),
        "lr": args.lr, "steps": args.steps, "batch": args.batch, "seed": args.seed, "device": args.device,
        "matrices": len(names), "free_parameters": int(th_all.numel()),
        "theta_abs_mean": float(th_all.abs().mean()), "theta_abs_max": float(th_all.abs().max()),
        "val_loss_bare": v0, "val_loss_corrected": v1, "val_gain": 1 - v1 / v0,
        "train_log": log, "seconds_train": sec_train,
        "seconds_per_step": sec_train / max(args.steps, 1), "seconds_total": time.perf_counter() - t0,
        "control2": ctl2, "control6": {"disjoint_from_latent": disjoint, "inside_tune_split": in_split},
        "cache_meta": json.loads((args.cache / "meta.json").read_text()),
        "versions": {"python": platform.python_version(), "torch": torch.__version__},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("val_loss_bare", "val_loss_corrected", "val_gain",
                                                 "seconds_per_step", "theta_abs_mean")}))
    if ctl2 is not None and not ctl2["pass"]:
        raise SystemExit(f"control 2 failed: {ctl2}")


if __name__ == "__main__":
    main()
