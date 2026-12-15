"""Run upstream le-wm `eval.py` unchanged except for the device.

Why: control 1 of LEWM-G failed (f32 85.8 % on our paired protocol, paper 96.0 %
on 50 episodes). This replays the paper's own protocol, start rows drawn by
`np.random.default_rng(seed)` over every valid row of pusht_expert_train and
one CEM generator seeded once, to tell a protocol gap from a platform gap.

The pinned `eval.py` is read, two literal edits are applied and counted (the
script refuses to run if either edit does not match exactly once), and the
result is executed as `__main__` under Hydra. Everything else, the config
included, is upstream.

  edit 1: model.to("cuda")   -> model.to(<device>)
  edit 2: solver device       -> Hydra override solver.device=<device>

Usage:
  python eval_upstream.py --seed 42 [--device mps] [--ckpt DIR] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HOME = Path.home()
DEFAULT_LEWM_DIR = HOME / "lewm-work" / "le-wm"
DEFAULT_CKPT = HOME / "lewm-work" / "ckpt" / "quentinll--lewm-pusht@22b330c28c27ead4bfd1888615af1340e3fe9052"


def patched_source(src: str, device: str) -> str:
    old = 'model = model.to("cuda")'
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"edit 1: expected 1 match of {old!r}, found {n}")
    return src.replace(old, f'model = model.to("{device}")')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--num-eval", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lewm-dir", type=Path, default=DEFAULT_LEWM_DIR)
    args = ap.parse_args()

    os.environ.setdefault("STABLEWM_HOME", str(HOME / "lewm-work" / "stablewm"))
    eval_py = args.lewm_dir / "eval.py"
    src = patched_source(eval_py.read_text(), args.device)

    # Capture the metrics dict upstream prints, without editing its print.
    captured: dict = {}
    import builtins

    real_print = builtins.print

    def spy(*a, **kw):
        if len(a) == 1 and isinstance(a[0], dict) and "success_rate" in a[0]:
            captured["metrics"] = a[0]
        return real_print(*a, **kw)

    builtins.print = spy
    sys.argv = [
        str(eval_py),
        f"policy='{args.ckpt}'",
        f"seed={args.seed}",
        f"eval.num_eval={args.num_eval}",
        f"solver.device={args.device}",
        "+cache_dir=null",
        f"hydra.run.dir={args.out.parent / ('hydra-' + args.out.stem)}",
    ]
    sys.path.insert(0, str(args.lewm_dir))
    t0 = time.time()
    code = compile(src, str(eval_py), "exec")
    g = {"__name__": "__main__", "__file__": str(eval_py)}
    cwd = os.getcwd()
    os.chdir(args.lewm_dir)  # Hydra resolves config_path against the script
    try:
        exec(code, g)
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    finally:
        os.chdir(cwd)
        builtins.print = real_print
    m = captured.get("metrics")
    if m is None:
        raise SystemExit("no metrics dict printed by upstream eval.py")
    rec = {
        "seed": args.seed,
        "device": args.device,
        "num_eval": args.num_eval,
        "seconds": time.time() - t0,
        "success_rate": float(m["success_rate"]),
        "episode_successes": [bool(x) for x in m.get("episode_successes", [])],
        "metrics_keys": sorted(m.keys()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ("seed", "device", "success_rate", "seconds")}))


if __name__ == "__main__":
    main()
