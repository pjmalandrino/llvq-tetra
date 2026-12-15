"""Shared data side of LEWM-G: windows of frames and actions, read from the
PushT HDF5 file, preprocessed exactly as the upstream planner does.

Used by `lewm_quant.py` (calibration windows, `calib` episodes) and
`latent_error.py` (latent windows, `latent` episodes). Run with the venv of
ops/lewm/README.md.

A window is what stable-worldmodel's `Dataset.__getitem__` returns with
`frameskip = 5`: `num_steps` frames at raw steps `s, s+5, ...`, valid when
`s + 5 * num_steps <= episode length`, and the raw actions of the whole span
z-normalised per dimension, NaN set to 0 (as `lejepa_forward`), then
reshaped to `(num_steps, 10)`: frame k carries the five raw actions
`s+5k .. s+5k+4`.

Preprocessing is the planner's, not the trainer's, on both scripts:
pixels through le-wm `eval.img_transform` frame by frame (ToImage, ToDtype
scale, ImageNet Normalize, Resize 224), actions through sklearn
`StandardScaler` fit on every non-NaN action row of the file (as
`eval_local.py`). The trainer's normaliser differs only by the unbiased
std, a factor sqrt(n/(n-1)) with n = 2.3 M rows.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
os.environ.setdefault("STABLEWM_HOME", str(HOME / "lewm-work" / "stablewm"))
H5_PATH = Path(os.environ["STABLEWM_HOME"]) / "datasets" / "pusht_expert_train.h5"
LEWM_DIR = HOME / "lewm-work" / "le-wm"
CKPT_DIR = HOME / "lewm-work" / "ckpt" / "quentinll--lewm-pusht@22b330c28c27ead4bfd1888615af1340e3fe9052"
CKPT_SHA256 = "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"
SPLIT_PATH = Path(__file__).resolve().parent / "split.json"
INVENTORY_PATH = Path(__file__).resolve().parent / "model-inventory.txt"
FRAMESKIP = 5


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_split(path: Path = SPLIT_PATH) -> dict:
    return json.loads(Path(path).read_text())


class PushTFile:
    """The HDF5 file, opened once: episode lengths and offsets, the action
    column and its scaler."""

    def __init__(self, path: Path = H5_PATH):
        import h5py
        import hdf5plugin  # noqa: F401

        self.path = Path(path)
        self.f = h5py.File(self.path, "r", swmr=True, rdcc_nbytes=512 * 1024 * 1024)
        self.ep_len = self.f["ep_len"][:].astype(np.int64)
        self.ep_off = self.f["ep_offset"][:].astype(np.int64)
        self._actions = None
        self._scaler = None

    def check_episode_ids(self) -> None:
        """Episode id k of `split.json` is the k-th (ep_len, ep_offset) entry."""
        ep_col = self.f["episode_idx"][:]
        assert len(self.ep_len) == int(ep_col.max()) + 1
        assert np.array_equal(ep_col[self.ep_off], np.arange(len(self.ep_len)))

    @property
    def actions(self) -> np.ndarray:
        if self._actions is None:
            self._actions = self.f["action"][:]
        return self._actions

    @property
    def scaler(self):
        """sklearn StandardScaler on every non-NaN action row, as eval_local.py."""
        if self._scaler is None:
            from sklearn import preprocessing

            a = self.actions
            s = preprocessing.StandardScaler()
            s.fit(a[~np.isnan(a).any(axis=1)])
            self._scaler = s
        return self._scaler

    def windows(self, episodes, num_steps: int, n: int, seed: int) -> np.ndarray:
        """`n` distinct (episode, start) clips drawn uniformly among every valid
        clip of `episodes`, by `default_rng(seed)`; sorted by (episode, start)."""
        span = num_steps * FRAMESKIP
        eps, starts = [], []
        for e in sorted(int(x) for x in episodes):
            m = int(self.ep_len[e]) - span + 1
            if m > 0:
                eps.append(np.full(m, e, dtype=np.int64))
                starts.append(np.arange(m, dtype=np.int64))
        eps, starts = np.concatenate(eps), np.concatenate(starts)
        if n > len(eps):
            raise SystemExit(f"{n} windows asked, {len(eps)} valid clips")
        pick = np.sort(np.random.default_rng(seed).choice(len(eps), size=n, replace=False))
        return np.stack([eps[pick], starts[pick]], axis=1)

    def window_actions(self, win: np.ndarray, num_steps: int) -> np.ndarray:
        """(n, num_steps, 10) float32, normalised, NaN -> 0."""
        span = num_steps * FRAMESKIP
        out = np.empty((len(win), span, self.actions.shape[1]), dtype=np.float32)
        for i, (e, s) in enumerate(win):
            g = self.ep_off[e] + s
            out[i] = self.actions[g : g + span]
        flat = out.reshape(-1, out.shape[-1])
        flat = self.scaler.transform(flat).astype(np.float32)
        flat = np.nan_to_num(flat, nan=0.0)
        return flat.reshape(len(win), num_steps, -1)

    def window_frames(self, win: np.ndarray, num_steps: int, frames=None) -> np.ndarray:
        """(n, len(frames), 224, 224, 3) uint8: frame k at raw step s + 5k.

        Reads one contiguous slice per episode (the file is chunked by 100
        rows), so `win` should be sorted by episode."""
        frames = list(range(num_steps)) if frames is None else list(frames)
        px = self.f["pixels"]
        out = np.empty((len(win), len(frames), *px.shape[1:]), dtype=np.uint8)
        order = np.argsort(win[:, 0], kind="stable")
        i = 0
        while i < len(order):
            e = win[order[i], 0]
            j = i
            while j < len(order) and win[order[j], 0] == e:
                j += 1
            idx = order[i:j]
            steps = win[idx, 1][:, None] + FRAMESKIP * np.asarray(frames)[None, :]
            lo, hi = int(steps.min()), int(steps.max()) + 1
            block = px[self.ep_off[e] + lo : self.ep_off[e] + hi]
            out[idx] = block[steps - lo]
            i = j
        return out


def window_hash(win: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(win.astype(np.int64)).tobytes())


def planner_transform():
    """le-wm `eval.img_transform` with the PushT eval config (img_size 224)."""
    from omegaconf import OmegaConf

    sys.path.insert(0, str(LEWM_DIR))
    import eval as lewm_eval  # noqa: E402

    os.environ.pop("MUJOCO_GL", None)  # set by le-wm eval.py, never read by PushT
    cfg = OmegaConf.load(LEWM_DIR / "config" / "eval" / "pusht.yaml")
    return lewm_eval.img_transform(cfg)


def preprocess(frames_u8: np.ndarray, transform) -> "torch.Tensor":
    """(..., 224, 224, 3) uint8 -> (..., 3, 224, 224) float32, frame by frame
    as `BasePolicy._prepare_info` does (tv_tensors.Image per frame)."""
    import torch
    from torchvision import tv_tensors

    lead = frames_u8.shape[:-3]
    flat = torch.from_numpy(frames_u8.reshape(-1, *frames_u8.shape[-3:])).permute(0, 3, 1, 2)
    out = torch.stack([transform(tv_tensors.Image(x)) for x in flat])
    return out.reshape(*lead, *out.shape[1:]).as_subclass(torch.Tensor)


def trunk_linears(inventory: Path = INVENTORY_PATH) -> dict[str, list[str]]:
    """Linear names by category, as `model-inventory.txt` lists them."""
    cats: dict[str, list[str]] = {}
    for line in Path(inventory).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 7 and parts[2] == "x" and parts[4].startswith("bias="):
            cats.setdefault(parts[5], []).append(parts[0])
    return cats


def load_lewm(state_dict: Path | None, device: str):
    """The upstream model through eval_local.load_model, checkpoint pinned."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eval_local  # noqa: E402

    got = eval_local.sha256_file(CKPT_DIR / "weights.pt")
    if got != CKPT_SHA256:
        raise SystemExit(f"{CKPT_DIR}/weights.pt sha256 {got}, expected {CKPT_SHA256}")
    return eval_local.load_model(CKPT_DIR, state_dict, device)
