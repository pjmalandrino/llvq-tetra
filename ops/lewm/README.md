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

## Quantization and latent error

```bash
PY=~/lewm-work/.venv/bin/python
# matquant, built from a clean snapshot of HEAD into the worktree's target dir
WT=$PWD; C=$(git rev-parse --short HEAD); git archive HEAD | tar -x -C <snap> && (cd <snap> && \
  CARGO_TARGET_DIR=$WT/target/snap-$C nice -n 10 cargo build --release -j 4 -p llvq-llm --features fast-linalg --bin matquant)
LLVQ_THREADS=8 nice -n 10 $PY ops/lewm/lewm_quant.py --arm tetra --seed 0 --windows 8192 \
  --binary target/snap-$C/release/matquant --out ~/lewm-work/quant/tetra-s0
nice -n 10 $PY ops/lewm/latent_error.py --state-dict ~/lewm-work/quant/tetra-s0/state_dict.pt --windows 2000 --horizon 5 \
  --out ~/lewm-work/latent/tetra-s0.json
$PY ops/lewm/latent_report.py --arm tetra=<s0>,<s1>,<s2> --arm leech1c12=<s0>,<s1>,<s2> --ratio tetra/leech1c12
cd ops/lewm && $PY -m pytest -q tests && $PY tests/run_mutants.py
```

- `lewm_quant.py` quantizes the 96 trunk linears of `model-inventory.txt` in 72 stages, forward order (per encoder layer:
  q+k+v together, attention output, fc1, fc2; then per predictor layer: to_qkv, to_out, fc1, fc2). Each stage's
  `H = AᵀA/N` is captured in float64 on the CPU with every earlier stage already replaced by its reconstruction. The
  encoder runs layer by layer from a cache of the hidden states entering the current layer; the cache is checked
  against the full model at f32 before the first stage and with the quantized encoder at the end. The predictor reads
  the quantized encoder's embeddings of frames 0 to 2 and their actions, teacher forced as `lejepa_forward`.
  Outputs: `state_dict.pt` (for `eval_local.py --load-state-dict`), `rates.json`, `manifest.json`, `sidecars.json`,
  `windows.npy`, `log.txt`, and every stage's pairs, reconstructions and sidecar under `stages/`.
- The binary is copied into the run directory at start and only that copy runs; `manifest.json` carries its sha256
  and its source path. `target/release/matquant` is shared with other builds of the worktree: on 2026-12-15 it was
  rebuilt 14 s into a run, so a run that names it records a binary it did not use. `--arm` is passed to matquant
  unchanged.
- `--arm f32` writes the checkpoint unchanged; `--arm identity` goes through matquant's identity arm and fails unless
  every matrix comes back within 1e-6 relative, or 2e-4 for the 12 matrices whose tail columns matquant rounds to f16.
- Windows are those of stable-worldmodel's `Dataset` at frameskip 5: frame k at raw step `s + 5k`, its action the five
  raw actions from `s + 5k`, z-normalised, NaN set to 0. Pixels and actions are preprocessed as the planner does
  (`lewm_data.py`).
- `latent_error.py` runs upstream `LeWM.rollout` unchanged and scores it in the space of the CEM cost: `pred_proj`
  outputs against the f32 model's `projector(CLS)` of the true frame, squared error summed over the 192 dims. The
  planner encodes one frame (`PlanConfig.history_len` defaults to 1, `pusht.yaml` does not set it) and the predictor
  reads at most 3 embeddings, its own predictions filling the history; `--context 1` is that default.
