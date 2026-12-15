# LeWM PushT evaluation on the Mac (LEWM-G)

`eval_local.py` runs the upstream PushT planning evaluation of LeWM on Apple MPS, with episodes paired across
checkpoints. It is the evaluation side of `proofs/preregistration-lewm-granularite-2026-12-15.md`. It imports the
upstream code and edits none of it.

## Pinned objects

| object | pin |
|---|---|
| le-wm code | `lucas-maes/le-wm` commit `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` (2026-05-22) |
| checkpoint | `quentinll/lewm-pusht` revision `22b330c28c27ead4bfd1888615af1340e3fe9052`, `weights.pt` sha256 `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607` |
| dataset | `quentinll/lewm-pusht` (dataset repo) revision `655cd446b9929369d7d406001da85c15d1457850`, `pusht_expert_train.h5.zst` |
| Python | 3.10 (uv venv at `~/lewm-work/.venv`) |
| stable-worldmodel | 0.1.1 (PyPI), extras `train` only |
| stable-pretraining | 0.1.7 (PyPI); 0.1.8 needs `huggingface_hub>=1`, which `transformers<5` refuses |
| transformers | 4.57.6; 5.x renames the ViT modules and the checkpoint no longer loads |
| torch | 2.14.1 |

The checkpoint's `config.json` instantiates `stable_worldmodel.wm.lewm.LeWM`, so the model code that runs is the
copy inside stable-worldmodel, not `le-wm/jepa.py`. From le-wm the wrapper takes `eval.py` (image transform, episode
lengths, dataset loader) and the two configs `config/eval/pusht.yaml` and `config/eval/solver/cem.yaml`.

## Setup

```bash
mkdir -p ~/lewm-work && cd ~/lewm-work
git clone https://github.com/lucas-maes/le-wm && git -C le-wm checkout 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac
uv venv --python 3.10 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install "stable-worldmodel[train]==0.1.1" "stable-pretraining==0.1.7" \
  "transformers<5" pymunk pygame shapely opencv-python-headless huggingface_hub h5py hdf5plugin "imageio[ffmpeg]"
# dataset: 13.1 GB compressed
.venv/bin/python -I -c "from huggingface_hub import hf_hub_download as d; print(d('quentinll/lewm-pusht', \
  'pusht_expert_train.h5.zst', repo_type='dataset', revision='655cd446b9929369d7d406001da85c15d1457850', local_dir='dl'))"
mkdir -p stablewm/datasets && zstd -d dl/pusht_expert_train.h5.zst -o stablewm/datasets/pusht_expert_train.h5
```

The `env` extra of stable-worldmodel is not installed: it pulls `decord`, which has no macOS wheel for Python 3.10,
and simulators PushT does not use. PushT needs only pymunk, pygame, shapely and opencv.

`STABLEWM_HOME` defaults to `~/lewm-work/stablewm` inside the wrapper. The dataset is read from
`$STABLEWM_HOME/datasets/pusht_expert_train.h5`.

## Run

```bash
W=ops/lewm/eval_local.py; PY=~/lewm-work/.venv/bin/python
$PY $W --make-split                                   # writes ops/lewm/split.json (committed; do not regenerate)
$PY $W --inventory ops/lewm/model-inventory.txt       # model structure
nice -n 10 $PY $W --ckpt quentinll/lewm-pusht@22b330c28c27ead4bfd1888615af1340e3fe9052 \
  --episodes 3 --episode-seed 0 --planner-seed 0 --dump ~/lewm-f16/episodes.jsonl
nice -n 10 $PY $W --ckpt <same> --load-state-dict ~/lewm-tetra/state_dict.pt --episodes 3 --dump ~/lewm-tetra/episodes.jsonl
```

`--ckpt` takes a local directory holding `config.json` and one `.pt`, or `user/repo@<sha>`.
`--load-state-dict` loads a dense state dict with exactly the original keys and shapes on top of the original
architecture; each tensor is cast to the dtype of the original tensor, and the sidecar reports which tensors changed.

## What differs from upstream `eval.py`

- **Device.** Model and CEM on MPS (`--device`), not `cuda`. `MUJOCO_GL=egl` is removed: PushT is pymunk physics drawn
  by pygame on an off-screen surface (`SDL_VIDEODRIVER=dummy`).
- **Start states.** Upstream draws 50 start rows with `default_rng(42).choice` over every valid row of
  `pusht_expert_train`. Here the valid rows are restricted to the `eval` episodes of `split.json`, and episode i is
  row `perm[i]` of `default_rng(--episode-seed).permutation`: the first N episodes are the same for every N. The
  validity rule (start + `goal_offset_steps` inside the episode) and the normalisers (fit on the whole file) are
  upstream's.
- **Planner randomness.** Upstream seeds one CEM generator once and draws from it for every env in turn, so an
  episode's draws depend on the other episodes and on which ones already succeeded. Here the generator is reseeded
  before each plan from `sha256("cem", planner_seed, episode, plan index)`: the same episode draws the same numbers
  in every arm and in any chunk.
- **Output.** One JSON line per episode (`episode`, `dataset_episode`, `start_step`, `start_hash`, `goal_hash`,
  `planner_seed`, `success`, `plans`, `plan_seconds`, `wall_seconds`), and a `<dump>.meta.json` with the arguments,
  the checkpoint sha256, the device, the dtype and the versions. `wall_seconds` is the chunk's wall time divided by
  its size; `plan_seconds` is the episode's own planning time.

Planning is done one environment at a time, as upstream (`batch_size: 1` in `cem.yaml`); `--chunk` only sets how
many simulators step together.

## Split

`split.json` holds three disjoint sets of dataset episode ids of `pusht_expert_train` (18,685 episodes, 2,336,736
rows): `calib` 2,000, `latent` 1,000, `eval` 15,685, by the hash rule written in the file. The evaluation draws only
from `eval`; calibration and the latent-error metric must read only their own set. The draw stays uniform over valid
start rows, as upstream, on 84 % of the episodes. Upstream itself evaluates on the training file: the model was
trained on a 90 % split of these same episodes (`train_split: 0.9`, seed 3072, le-wm `config/train/lewm.yaml`), so no
set here is unseen by the model.

## Dtype and eval mode

`weights.pt` stores every tensor in float32 (two int64 BatchNorm counters); training ran in bf16 mixed precision.
Upstream evaluates in float32 and so does the wrapper: the arm called "f16" in the prereg is float32 here.
`load_model` asserts that no module is in training mode, so both BatchNorms (projector, pred_proj) read their frozen
running stats and the predictor's dropout is off. A state dict for `--load-state-dict` must carry the buffers
(`running_mean`, `running_var`, `num_batches_tracked`) as `model.state_dict()` does.

## Smoke check (2026-12-15, M3 Max, MPS)

3 episodes, `--episode-seed 0 --planner-seed 0 --chunk 3`, run four times: start hash, goal hash, success and the
hash of every planned action identical across runs. About 1.0 s per CEM plan after the first (2.9 s, warm-up),
1.4 s of wall per episode at chunk 3 (*measured*, dumps in `~/lewm-work/runs/`).
