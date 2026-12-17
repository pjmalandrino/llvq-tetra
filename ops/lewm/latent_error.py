"""Latent prediction error of one arm of prereg LEWM-G (§5.2).

    latent_error.py --state-dict <state_dict.pt | none> --windows 2000 --horizon 5 --out <file.json>

Windows come from the `latent` episodes of split.json only, drawn by
`lewm_data.PushTFile.windows` with a fixed seed: `context + horizon` frames
at frameskip 5. For each window:

- the arm's model runs upstream `LeWM.rollout` unchanged (stable-worldmodel
  0.1.1): it encodes the `context` frames (encoder, then `projector`), then
  rolls the predictor out autoregressively on the recorded actions, each
  step reading at most `predictor.num_frames` = 3 most recent embeddings
  (true context embeddings first, then its own predictions) and the action
  embeddings of the same frames; each prediction goes through `pred_proj`;
- target at step h: the **f32** model's `projector(CLS)` embedding of the
  true frame `context + h - 1`.

This is the space the CEM cost reads: `LeWM.criterion` compares the last
`pred_proj` output of the rollout with `projector(CLS)` of the goal image,
squared error summed over the 192 dimensions. The squared error written
here is that same sum, per window and per h. With `--context 1` (the
default) and `--horizon 5` the h = 5 error is the planner's cost geometry
exactly: PushT plans with `PlanConfig.history_len = 1` (pusht.yaml does not
set it), `horizon = 5` action blocks of 5 raw steps.

Every output carries the f32 model's own rollout error on the same windows
(`sqerr_f32`), so `X = E_arm / E_f32 - 1` needs one file.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def rollout_pred(model, px, act, context, horizon):
    """The upstream rollout's h = 1..horizon predictions (B, horizon, D).
    px (B, context, 3, H, W), act (B, context + horizon - 1, 10)."""
    import torch

    info = {"pixels": px[:, None]}
    with torch.no_grad():
        info = model.rollout(info, act[:, None])
    return info["predicted_emb"][:, 0, context : context + horizon]


def rollout_sqerr(model, px, act, context, horizon, target):
    """Squared error, summed over dims, of the rollout's predictions against
    `target` (B, horizon, D)."""
    pred = rollout_pred(model, px, act, context, horizon)
    assert pred.shape == target.shape, (pred.shape, target.shape)
    return (pred - target).pow(2).sum(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dict", required=True, help="state_dict.pt of an arm, or 'none' for f32")
    ap.add_argument("--windows", type=int, default=2000)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--context", type=int, default=1, help="frames encoded before the rollout; the planner uses 1")
    ap.add_argument("--window-seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    import numpy as np
    import torch

    import lewm_data as D

    torch.set_num_threads(args.threads)
    t_start = time.perf_counter()
    sd_path = None if args.state_dict.lower() == "none" else Path(args.state_dict).expanduser()
    f32, _ = D.load_lewm(None, args.device)
    if sd_path is None:
        arm, report = f32, None
    else:
        arm, report = D.load_lewm(sd_path, args.device)
    for m in (f32, arm):
        assert not any(x.training for x in m.modules())
    hist = getattr(arm.predictor, "num_frames", None)

    C, Hz = args.context, args.horizon
    n_frames = C + Hz
    pf = D.PushTFile()
    pf.check_episode_ids()
    split = D.load_split()
    win = pf.windows(split["latent"], num_steps=n_frames, n=args.windows, seed=args.window_seed)
    assert set(np.unique(win[:, 0]).tolist()) <= set(split["latent"])
    transform = D.planner_transform()
    acts_all = pf.window_actions(win, num_steps=n_frames)

    rows = []
    for i in range(0, len(win), args.batch):
        w = win[i : i + args.batch]
        frames = pf.window_frames(w, num_steps=n_frames)
        px = D.preprocess(frames, transform).to(args.device)  # (b, C+H, 3, 224, 224)
        act = torch.from_numpy(acts_all[i : i + args.batch, : C + Hz - 1]).to(args.device)
        with torch.no_grad():
            tgt = f32.encode({"pixels": px[:, C:]})["emb"]  # f32 projector(CLS), (b, H, D)
        p_f32 = rollout_pred(f32, px[:, :C], act, C, Hz)
        p_arm = p_f32 if arm is f32 else rollout_pred(arm, px[:, :C], act, C, Hz)
        assert p_f32.shape == tgt.shape, (p_f32.shape, tgt.shape)
        e_f32 = (p_f32 - tgt).pow(2).sum(-1).cpu().double()
        e_arm = (p_arm - tgt).pow(2).sum(-1).cpu().double()
        # LEWM-C: the arm's deviation from the f32 rollout itself, no target
        d_arm = (p_arm - p_f32).pow(2).sum(-1).cpu().double()
        for j in range(len(w)):
            rows.append({
                "window": i + j,
                "episode": int(w[j, 0]),
                "start": int(w[j, 1]),
                "sqerr": e_arm[j].tolist(),
                "sqerr_f32": e_f32[j].tolist(),
                "sqdev": d_arm[j].tolist(),
            })
    E = np.mean([r["sqerr"] for r in rows], axis=0)
    E0 = np.mean([r["sqerr_f32"] for r in rows], axis=0)
    meta = {
        "state_dict": str(sd_path) if sd_path else None,
        "state_dict_sha256": D.sha256_bytes(sd_path.read_bytes()) if sd_path else None,
        "state_dict_report": report,
        "checkpoint_sha256": D.CKPT_SHA256,
        "split_sha256": D.sha256_bytes(D.SPLIT_PATH.read_bytes()),
        "windows": len(win),
        "window_seed": args.window_seed,
        "window_hash": D.window_hash(win),
        "window_episodes": int(len(np.unique(win[:, 0]))),
        "context": C,
        "horizon": Hz,
        "predictor_history": hist,
        "space": "pred_proj(predictor) against the f32 model's projector(CLS) of the true frame; "
                 "squared error summed over the 192 dims, as LeWM.criterion",
        "rollout": "stable_worldmodel LeWM.rollout, unchanged",
        "device": args.device,
        "versions": {"python": platform.python_version(), "torch": torch.__version__},
        "E_by_h": E.tolist(),
        "E_f32_by_h": E0.tolist(),
        "seconds": time.perf_counter() - t_start,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "rows": rows}) + "\n")
    print(json.dumps({k: meta[k] for k in ("windows", "window_episodes", "context", "horizon", "E_by_h", "E_f32_by_h", "seconds")}))


if __name__ == "__main__":
    main()
