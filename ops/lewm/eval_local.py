"""Local PushT planning evaluation of LeWM, paired episode by episode.

A thin wrapper over the upstream evaluation (lucas-maes/le-wm `eval.py`,
stable-worldmodel `World.evaluate`). It changes four things and nothing else:

1. Device. The model and the CEM solver run on `--device` (MPS by default on a
   Mac) instead of the hard-coded "cuda". `MUJOCO_GL=egl` is not set: PushT is
   simulated by pymunk and drawn by pygame on an off-screen surface, no MuJoCo.
2. Start states. Episodes are drawn from the `eval` set of `ops/lewm/split.json`
   only, by a prefix-stable permutation: episode i is the same start state for
   any N and any checkpoint.
3. Planner randomness. The CEM generator is reseeded before every plan from
   (planner seed, episode index, plan index), so an episode's random numbers do
   not depend on its chunk, on the other episodes, or on the checkpoint
   (common random numbers across arms).
4. Output. One JSON line per episode, plus a `.meta.json` sidecar.

Run with the venv of ops/lewm/README.md, never inside the repository's venv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # pygame: never open a window
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

HOME = Path.home()
os.environ.setdefault("STABLEWM_HOME", str(HOME / "lewm-work" / "stablewm"))
DEFAULT_LEWM_DIR = HOME / "lewm-work" / "le-wm"
DEFAULT_SPLIT = Path(__file__).resolve().parent / "split.json"
SPLIT_SALT = "lewm-g-split-2026-12-15"


# ---------------------------------------------------------------- categories


def linear_category(name: str) -> str:
    """Role of an nn.Linear in LeWM, by its module name."""
    if name.startswith("encoder."):
        return "encoder_trunk"
    if name.startswith("predictor.") and "adaLN_modulation" in name:
        return "conditioning"  # reads the action embedding c
    if name.startswith("action_encoder."):
        return "conditioning"  # reads the raw action
    if name.startswith("predictor."):
        return "predictor_trunk"
    if name.startswith("projector."):
        return "projector"
    if name.startswith("pred_proj."):
        return "pred_proj"
    return "other_linear"


# ---------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def derived_seed(*parts) -> int:
    """A 63-bit seed derived from its parts by SHA-256, stable across runs."""
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def array_digest(h, arr) -> None:
    import numpy as np

    a = np.ascontiguousarray(np.asarray(arr))
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())


def pick_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_ckpt(spec: str) -> Path:
    """A local directory (config.json + one .pt), or `user/repo@revision`."""
    p = Path(spec).expanduser()
    if p.is_dir():
        return p.resolve()
    if "@" not in spec:
        raise SystemExit(
            f"--ckpt {spec!r}: not a directory; a Hub id must be pinned as user/repo@<sha>"
        )
    repo, rev = spec.split("@", 1)
    from huggingface_hub import hf_hub_download

    out = HOME / "lewm-work" / "ckpt" / f"{repo.replace('/', '--')}@{rev}"
    for fname in ("config.json", "weights.pt"):
        hf_hub_download(repo, fname, revision=rev, local_dir=out)
    return out


def load_model(ckpt_dir: Path, state_dict_path: Path | None, device: str):
    """The upstream model, optionally with a dense state dict on top.

    The state dict must hold exactly the original keys and shapes. Each tensor
    is cast to the dtype of the original tensor, so held-out tensors keep their
    dtype; the per-tensor change against the original is returned.
    """
    import torch
    import stable_worldmodel as swm

    model = swm.wm.utils.load_pretrained(str(ckpt_dir))
    report = {"tensors_changed": [], "tensors_unchanged": 0}
    if state_dict_path is not None:
        orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
        sd = torch.load(state_dict_path, map_location="cpu", weights_only=True)
        missing = sorted(set(orig) - set(sd))
        unexpected = sorted(set(sd) - set(orig))
        if missing or unexpected:
            raise SystemExit(
                f"--load-state-dict: key mismatch, missing={missing[:5]} "
                f"({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)})"
            )
        cast = {}
        for k, v in sd.items():
            if v.shape != orig[k].shape:
                raise SystemExit(
                    f"--load-state-dict: shape of {k} is {tuple(v.shape)}, "
                    f"expected {tuple(orig[k].shape)}"
                )
            cast[k] = v.to(orig[k].dtype)
            if torch.equal(cast[k], orig[k]):
                report["tensors_unchanged"] += 1
            else:
                rel = (cast[k].double() - orig[k].double()).norm() / orig[k].double().norm().clamp_min(1e-30)
                report["tensors_changed"].append({"key": k, "rel_err": float(rel)})
        model.load_state_dict(cast, strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)
    # eval mode everywhere: BatchNorm of projector/pred_proj reads its frozen
    # running stats, the predictor's dropout (p=0.1) is off
    assert not any(m.training for m in model.modules())
    model.interpolate_pos_encoding = True
    return model, report


# ---------------------------------------------------------------- split


def make_split(dataset, n_calib: int, n_latent: int) -> dict:
    """Disjoint calib / latent / eval sets of dataset episode ids, by hash order."""
    import numpy as np

    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_ids = np.unique(dataset.get_col_data(col)).tolist()
    order = sorted(ep_ids, key=lambda e: hashlib.sha256(f"{SPLIT_SALT}:{e}".encode()).hexdigest())
    if len(order) < n_calib + n_latent + 1:
        raise SystemExit(f"only {len(order)} episodes")
    calib = sorted(order[:n_calib])
    latent = sorted(order[n_calib : n_calib + n_latent])
    ev = sorted(order[n_calib + n_latent :])
    return {
        "rule": (
            f"episode ids of the dataset sorted by sha256('{SPLIT_SALT}:<id>') hex; "
            f"first {n_calib} -> calib, next {n_latent} -> latent, rest -> eval"
        ),
        "episode_id_column": col,
        "n_episodes": len(order),
        "calib": calib,
        "latent": latent,
        "eval": ev,
    }


# ---------------------------------------------------------------- inventory


def write_inventory(model, out: Path, ckpt_desc: str) -> None:
    import torch

    lines = [f"# LeWM PushT model inventory, {ckpt_desc}", ""]
    total = sum(p.numel() for p in model.parameters())
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    lines.append(f"total parameters: {total:,}  (stored dtype: {', '.join(dtypes)})")
    lines.append("")
    lines.append("## every nn.Linear: name, out x in, bias, category, reads action, d_in % 24")
    cat_w = {}
    cat_n = {}
    lin_bias = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            cat = linear_category(name)
            reads_action = cat == "conditioning"
            w = mod.weight.numel()
            b = mod.bias.numel() if mod.bias is not None else 0
            lin_bias += b
            cat_w[cat] = cat_w.get(cat, 0) + w
            cat_n[cat] = cat_n.get(cat, 0) + 1
            rem = mod.in_features % 24
            flag = "ok" if rem == 0 else f"NOT a multiple of 24 (rem {rem})"
            lines.append(
                f"{name:58s} {mod.out_features:5d} x {mod.in_features:5d}  "
                f"bias={'y' if b else 'n'}  {cat:16s} action={'YES' if reads_action else 'no '}  {flag}"
            )
    lines.append("")
    lines.append("## non-Linear parameters")
    other = {}
    lin_param_ids = set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            for p in mod.parameters(recurse=False):
                lin_param_ids.add(id(p))
    for name, p in model.named_parameters():
        if id(p) in lin_param_ids:
            continue
        key = re.sub(r"\.\d+\.", ".*.", name)
        other.setdefault(key, [0, tuple(p.shape), 0])
        other[key][0] += p.numel()
        other[key][2] += 1
    for key, (n, shape, cnt) in other.items():
        lines.append(f"{key:70s} x{cnt:<3d} shape {shape}  params {n:,}")
    buffers = sum(b.numel() for _, b in model.named_buffers())
    lines.append(f"(buffers, not parameters: {buffers:,}, BatchNorm running stats)")
    lines.append("")
    lines.append("## shares of total parameters (weights of Linear only; Linear biases counted apart)")
    order = ["encoder_trunk", "predictor_trunk", "conditioning", "projector", "pred_proj"]
    for cat in order:
        w = cat_w.get(cat, 0)
        lines.append(f"{cat:18s} {cat_n.get(cat, 0):3d} linears  {w:>11,}  {100 * w / total:6.2f} %")
    rest = total - sum(cat_w.values())
    lines.append(f"{'linear biases':18s}              {lin_bias:>11,}  {100 * lin_bias / total:6.2f} %")
    non_lin = rest - lin_bias
    lines.append(f"{'non-linear params':18s}              {non_lin:>11,}  {100 * non_lin / total:6.2f} %")
    lines.append(f"{'everything else':18s}              {rest:>11,}  {100 * rest / total:6.2f} %  (= biases + non-linear)")
    lines.append("")
    lines.append("## Hessian rows from 512 calibration windows (computed, not measured)")
    lines.append(
        "A training window is history_size 3 + num_preds 1 = 4 frames (le-wm config/train). "
        "The encoder sees 4 frames x 257 tokens (16x16 patches of 14 px at 224, + CLS); "
        "the projector sees one CLS row per frame; the predictor and pred_proj see one row per "
        "context frame, 3 per window."
    )
    rows = {
        "encoder_trunk": 512 * 4 * 257,
        "projector": 512 * 4,
        "predictor_trunk": 512 * 3,
        "pred_proj": 512 * 3,
        "conditioning": 512 * 3,
    }
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and (
            name.startswith("predictor.") or name.startswith("pred_proj.") or name.startswith("projector.")
        ):
            if re.search(r"layers\.[1-5]\.", name):
                continue
            cat = linear_category(name)
            r = rows[cat]
            lines.append(
                f"{name:58s} d_in {mod.in_features:5d}  rows {r:7,}  rows/d_in {r / mod.in_features:6.2f}"
                + ("  RANK-DEFICIENT" if r < mod.in_features else "")
            )
    lines.append("(predictor layers 1-5 are identical in shape to layer 0)")
    lines.append(
        f"encoder trunk: rows {rows['encoder_trunk']:,} against d_in 192 or 768, "
        f"rows/d_in >= {rows['encoder_trunk'] / 768:.0f}"
    )
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- planner


def make_solver_class():
    """CEMSolver whose generator is reseeded per (episode, plan)."""
    import torch
    from stable_worldmodel.solver import CEMSolver

    class PairedCEMSolver(CEMSolver):
        planner_seed: int = 0

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.plan_count: dict[int, int] = {}
            self.plan_seconds: dict[int, float] = {}
            self.plan_log: list[tuple[int, int, float]] = []
            self.action_hash: dict[int, "hashlib._Hash"] = {}

        def solve(self, info_dict, init_action=None):
            uids = info_dict.pop("_ep_uid")
            uids = [int(u) for u in (uids.reshape(len(uids), -1)[:, 0].tolist())]
            outs = []
            for j, uid in enumerate(uids):
                k = self.plan_count.get(uid, 0)
                self.torch_gen.manual_seed(derived_seed("cem", self.planner_seed, uid, k))
                one = {}
                for key, v in info_dict.items():
                    if torch.is_tensor(v) or hasattr(v, "shape"):
                        one[key] = v[j : j + 1]
                    elif isinstance(v, list):
                        one[key] = v[j : j + 1]
                    else:
                        one[key] = v
                ia = init_action[j : j + 1] if init_action is not None else None
                t0 = time.perf_counter()
                out = super().solve(one, init_action=ia)
                if str(self.device).startswith("mps"):
                    torch.mps.synchronize()
                dt = time.perf_counter() - t0
                self.plan_count[uid] = k + 1
                self.plan_seconds[uid] = self.plan_seconds.get(uid, 0.0) + dt
                self.plan_log.append((uid, k, dt))
                h = self.action_hash.setdefault(uid, hashlib.sha256())
                array_digest(h, out["actions"].float().numpy())
                outs.append(out)
            return {
                "actions": torch.cat([o["actions"] for o in outs], dim=0),
                "costs": sum((o["costs"] for o in outs), []),
                "mean": [torch.cat([o["mean"][0] for o in outs], dim=0)],
                "var": [torch.cat([o["var"][0] for o in outs], dim=0)],
            }

    return PairedCEMSolver


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="quentinll/lewm-pusht@22b330c28c27ead4bfd1888615af1340e3fe9052")
    ap.add_argument("--load-state-dict", type=Path, default=None)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--episode-seed", type=int, default=0)
    ap.add_argument("--planner-seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--dump", type=Path, default=None)
    ap.add_argument("--device", default="auto", help="auto | mps | cpu | cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    ap.add_argument("--upstream-rows", type=int, default=None, metavar="SEED",
                    help="diagnosis only: the start rows upstream eval.py draws with this seed (all episodes, not the split)")
    ap.add_argument("--make-split", action="store_true", help="write --split from the dataset and exit")
    ap.add_argument("--n-calib", type=int, default=2000)
    ap.add_argument("--n-latent", type=int, default=1000)
    ap.add_argument("--inventory", type=Path, default=None, help="write the model inventory and exit")
    ap.add_argument("--lewm-dir", type=Path, default=DEFAULT_LEWM_DIR)
    ap.add_argument("--only-episodes", type=str, default=None,
                    help="comma-separated episode indices among the first --episodes; seeds unchanged")
    ap.add_argument("--video", type=Path, default=None, help="directory for upstream panel videos (illustration only)")
    args = ap.parse_args()

    import numpy as np
    import torch
    from omegaconf import OmegaConf

    torch.set_num_threads(args.threads)

    # Upstream code: their eval.py for the image transform and episode lengths.
    # Importing it sets MUJOCO_GL=egl, which PushT never reads; it is removed.
    sys.path.insert(0, str(args.lewm_dir))
    import eval as lewm_eval  # noqa: E402

    os.environ.pop("MUJOCO_GL", None)
    import stable_worldmodel as swm

    ckpt_dir = resolve_ckpt(args.ckpt)

    if args.inventory is not None:
        model, _ = load_model(ckpt_dir, None, "cpu")
        write_inventory(model, args.inventory, f"{args.ckpt} (weights.pt sha256 {sha256_file(ckpt_dir / 'weights.pt')[:16]})")
        return

    cfg = OmegaConf.load(args.lewm_dir / "config" / "eval" / "pusht.yaml")
    solver_cfg = OmegaConf.load(args.lewm_dir / "config" / "eval" / "solver" / "cem.yaml")

    dataset = lewm_eval.get_dataset(
        OmegaConf.create({"cache_dir": None, "dataset": {"keys_to_cache": list(cfg.dataset.keys_to_cache)}}),
        cfg.eval.dataset_name,
    )
    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    if args.make_split:
        split = make_split(dataset, args.n_calib, args.n_latent)
        split["dataset"] = cfg.eval.dataset_name
        args.split.write_text(json.dumps(split) + "\n")
        print(f"split: {split['n_episodes']} episodes -> calib {len(split['calib'])}, "
              f"latent {len(split['latent'])}, eval {len(split['eval'])}; written to {args.split}")
        return

    split = json.loads(args.split.read_text())
    eval_eps = np.array(split["eval"])

    device = pick_device(args.device)

    # Normalisers exactly as upstream: fit on the whole dataset.
    process = {}
    for c in cfg.dataset.keys_to_cache:
        if c == "pixels":
            continue
        from sklearn import preprocessing

        proc = preprocessing.StandardScaler()
        data = dataset.get_col_data(c)
        proc.fit(data[~np.isnan(data).any(axis=1)])
        process[c] = proc
        if c != "action":
            process[f"goal_{c}"] = proc

    # Valid start rows as upstream (start + goal_offset inside the episode),
    # restricted to the eval set of episodes.
    ep_col = dataset.get_col_data(col)
    step_col = dataset.get_col_data("step_idx")
    all_eps = np.unique(ep_col)
    ep_len = lewm_eval.get_episodes_length(dataset, all_eps)
    max_start = dict(zip(all_eps.tolist(), (ep_len - cfg.eval.goal_offset_steps - 1).tolist()))
    max_start_row = np.array([max_start[e] for e in ep_col.tolist()])
    valid = np.nonzero((step_col <= max_start_row) & np.isin(ep_col, eval_eps))[0]
    perm = np.random.default_rng(args.episode_seed).permutation(len(valid))
    if args.episodes > len(perm):
        raise SystemExit(f"{args.episodes} episodes asked, {len(perm)} valid start rows")
    rows = valid[perm[: args.episodes]]
    if args.upstream_rows is not None:
        # upstream eval.py, verbatim: every valid row of the file, no split
        up_valid = np.nonzero(step_col <= max_start_row)[0]
        g = np.random.default_rng(args.upstream_rows)
        rows = np.sort(up_valid[g.choice(len(up_valid) - 1, size=args.episodes, replace=False)])
    episodes = [
        {"episode": i, "row": int(r), "dataset_episode": int(ep_col[r]), "start_step": int(step_col[r])}
        for i, r in enumerate(rows)
    ]

    if args.only_episodes is not None:
        keep = {int(x) for x in args.only_episodes.split(",")}
        episodes = [e for e in episodes if e["episode"] in keep]

    model, sd_report = load_model(ckpt_dir, args.load_state_dict, device)
    model_dtype = str(next(model.parameters()).dtype)

    from stable_worldmodel.world.world import _extract_init_goal

    PairedCEM = make_solver_class()
    transform = {"pixels": lewm_eval.img_transform(cfg), "goal": lewm_eval.img_transform(cfg)}
    plan_cfg = swm.PlanConfig(**OmegaConf.to_container(cfg.plan_config))
    callables = OmegaConf.to_container(cfg.eval.callables, resolve=True)

    meta = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "ckpt_dir": str(ckpt_dir),
        "weights_sha256": sha256_file(ckpt_dir / "weights.pt"),
        "state_dict_sha256": sha256_file(args.load_state_dict) if args.load_state_dict else None,
        "state_dict_report": sd_report,
        "device": device,
        "model_dtype": model_dtype,
        "split_sha256": sha256_file(args.split),
        "n_valid_start_rows": int(len(valid)),
        "solver": {k: v for k, v in OmegaConf.to_container(solver_cfg).items() if k not in ("model", "seed", "device")},
        "plan_config": OmegaConf.to_container(cfg.plan_config),
        "eval": {"goal_offset_steps": cfg.eval.goal_offset_steps, "eval_budget": cfg.eval.eval_budget},
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "stable_worldmodel": getattr(swm, "__version__", "?"),
            "numpy": np.__version__,
        },
    }

    dump_f = None
    if args.dump is not None:
        args.dump.parent.mkdir(parents=True, exist_ok=True)
        dump_f = open(args.dump, "w")
        Path(str(args.dump) + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    t_all = time.perf_counter()
    n_succ = 0
    for c0 in range(0, len(episodes), args.chunk):
        chunk = episodes[c0 : c0 + args.chunk]
        # load order sorted by row, as upstream; mapped back to episode indices
        chunk = sorted(chunk, key=lambda e: e["row"])
        ep_ids = [e["dataset_episode"] for e in chunk]
        starts = [e["start_step"] for e in chunk]

        init_state, goal_state, _ = _extract_init_goal(dataset, ep_ids, starts, cfg.eval.goal_offset_steps)
        for i, e in enumerate(chunk):
            hs, hg = hashlib.sha256(), hashlib.sha256()
            hs.update(f"{e['dataset_episode']}:{e['start_step']}".encode())
            for k in ("state", "proprio", "pixels"):
                if k in init_state:
                    array_digest(hs, init_state[k][i])
            hg.update(f"{e['dataset_episode']}:{e['start_step'] + cfg.eval.goal_offset_steps}".encode())
            for k in ("goal_state", "goal_proprio", "goal"):
                if k in goal_state:
                    array_digest(hg, goal_state[k][i])
            e["start_hash"] = hs.hexdigest()[:16]
            e["goal_hash"] = hg.hexdigest()[:16]

        world = swm.World(
            env_name=cfg.world.env_name,
            num_envs=len(chunk),
            max_episode_steps=2 * cfg.eval.eval_budget,
            image_shape=(224, 224),
        )
        solver = PairedCEM(
            model=model,
            batch_size=1,
            num_samples=solver_cfg.num_samples,
            var_scale=solver_cfg.var_scale,
            n_steps=solver_cfg.n_steps,
            topk=solver_cfg.topk,
            device=device,
            seed=0,
        )
        solver.planner_seed = args.planner_seed
        policy = swm.policy.WorldModelPolicy(solver=solver, config=plan_cfg, process=process, transform=transform)
        world.set_policy(policy)
        uids = np.array([e["episode"] for e in chunk], dtype=np.int64)[:, None]
        world._get_actions = lambda w=world, p=policy, u=uids: p.get_action({**w.infos, "_ep_uid": u})

        t0 = time.perf_counter()
        res = world.evaluate(
            dataset=dataset,
            episodes_idx=ep_ids,
            start_steps=starts,
            goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget,
            callables=callables,
            video=args.video,
        )
        chunk_wall = time.perf_counter() - t0
        world.close()

        for i, e in enumerate(chunk):
            ok = bool(res["episode_successes"][i])
            n_succ += ok
            line = {
                "episode": e["episode"],
                "dataset_episode": e["dataset_episode"],
                "start_step": e["start_step"],
                "start_hash": e["start_hash"],
                "goal_hash": e["goal_hash"],
                "episode_seed": args.episode_seed,
                "planner_base_seed": args.planner_seed,
                "planner_seed": derived_seed("cem", args.planner_seed, e["episode"], 0),
                "success": ok,
                "plans": solver.plan_count.get(e["episode"], 0),
                "actions_hash": solver.action_hash[e["episode"]].hexdigest()[:16]
                if e["episode"] in solver.action_hash
                else None,
                "plan_seconds": round(solver.plan_seconds.get(e["episode"], 0.0), 4),
                "wall_seconds": round(chunk_wall / len(chunk), 4),
                "chunk_size": len(chunk),
            }
            print(json.dumps(line), flush=True)
            if dump_f:
                dump_f.write(json.dumps(line) + "\n")
                dump_f.flush()
        plans = [dt for (_, _, dt) in solver.plan_log]
        print(
            f"chunk {c0 // args.chunk}: {len(chunk)} episodes, {chunk_wall:.1f} s wall, "
            f"{len(plans)} plans, median {np.median(plans):.3f} s/plan",
            flush=True,
        )

    total = time.perf_counter() - t_all
    print(f"done: {n_succ}/{len(episodes)} success, {total:.1f} s, device {device}, dtype {model_dtype}")
    if dump_f:
        dump_f.close()


if __name__ == "__main__":
    main()
