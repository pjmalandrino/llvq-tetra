# Readiness of MODE=nine (2026-12-27, 15:10). Nothing submitted, 0 $.

**Not today as it stands, for either variant. The code and the image are ready. Missing: a stamped and committed prereg (both
variants), and a run of the channels variant on a card (channels only). The launcher itself refuses without the prereg.**

| | products | channels |
|---|---|---|
| dry run on l4x1 (and l40sx1, a100-large) | passes | passes |
| image holds the current code | yes | yes |
| ever run on a card | yes: smoke, 4 blocks | **never** |
| estimate against the timeout | 195 to 219 min for 360 | 209 to 234 min for 360, 386 in the pessimistic case |
| prereg stamped and committed | **no** | **no** |

## Blockers, and the cheapest way to remove each
1. **No stamped, committed prereg** (both variants). Fill the blanks of PREREG-DRAFT.md when the stacked run ends, stamp, commit. 0 $. The
   commit needs the operator's word.
2. **Channels never ran on CUDA** (channels only). `MODE=smoke VARIANT=channels FLAVOR=l4x1`: about 11 min and 0.15 $
   (*estimated* from the products smoke), 0.60 $ at worst. Four blocks reach block 3, where stored first vectors and channels meet. The risk
   looks low: the Mac GPU has no float64, so every double-precision step of `channels.py` already runs on the CPU.
3. **The old command for the test read crashes on this format.** `sandbox.py --load-recon`, which gave 26.19, does not know the
   stored first position: `KeyError: 'layers.3.sink.k_norm.weight'` (*measured* on CR48_s0_g2048). Removed, 0 $, no code change:
   `sink_global.py --steps 0` loads everything and calls the same perplexity function. Checked on 4 validation windows, CPU
   against the running value logged on the Mac GPU: 19.1603 for 19.1615 (products), 20.2518 for 20.2532 (channels).
4. **The variant is not chosen** until the stacked run ends (about 16:40).

Not a blocker, but set it: `TIMEOUT_OVERRIDE=7h` for channels (COST.md). A run has no resume. Killed by the timeout, it keeps
its finished blocks in the bucket and loses the global stage.

## Two points for the operator
- **128 or 512 calibration windows.** The launcher uses 128, as the published methods do. The referee's estimates assume 512, and
  the journal shows overfitting at 128 (point 63, products container). Nine times the steps on 124 windows is 65 passes over
  them. On the first two blocks, 4 times the windows bought only 0.006 nat. 512 windows would not fit the L4 (*estimated*, COST.md) and have never run.
  The draft keeps 128.
- **The test split has been read more than once.** 26.19 is the only reading of the neuron container, but the logs hold three
  others on this model: 32.66 (CM_s0) and 33.00 (CM_v0) on 146 windows, 124.13 (run A) on 20 windows. The draft says so.

## Image
- `cuda_port/image.sha` = 9e11a364993f0b80597e52863ce4df0c20ecb6fc, and the Space is at that commit now. The launcher has no built-in
  value: it takes IMAGE_SHA and refuses if the Space is elsewhere.
- Published 2026-12-25 14:49 UTC from commit f8697ac35f81 with a DIRTY TREE. That name alone does not identify the code, so I compared
  the git hash of its 874 files with the worktree's HEAD (df52737c): every `ops/sub1bit` file it holds is identical, `recipe_ch.py`,
  `channels.py` and `sink_global.py` included, and so are the crates that build the coder. The differences are README, .gitattributes, two test
  fixtures of another project, and files added by publishing. No republication needed.
- The worktree is clean. The code went into commit b386e636 after the image was built; the last commit, df52737c, adds the journal.
- Eleven paid jobs ran on this image, all with exit code 0 and the read-back of the bucket passed. The Space page shows RUNTIME_ERROR;
  the jobs do not depend on it running.

## The smoke on a card
`cuda_port/smoke2` (job 6b2e78c3, L4, 0.14 $) is products only, on the previous image 85dc636b. Card and token gates passed, S = 3, 0.036 s a step, 4.5 GB of
GPU memory. It ended with code 1 because two stored-vector files were not copied to the bucket. That is fixed, and the eleven later jobs confirm it.
No log on the Mac, in the bucket or in the job list shows a channels job.

## What is kept, and where to read it
- Bucket `Pier-Jean/jobs-artifacts`, directory `sub1bit-nine-<variant>-l4x1-c128-s<seed>/`, every 2 minutes and at the end: job.log, gpu.txt,
  token-ids.txt, `blocks/` and `global/` with their weights (about 1.6 GB each), stored first vectors and result.json, SHA256SUMS. Not kept: the coder's
  exchange files and the teacher cache.
- Rate: the `account, whole model, in bits` table, last column of its `sum` line, about 5 min after the start; again as `bpw_all_projections` on the
  `rates` line at the end of the block stage.
- Validation: `perplexity X on 20 windows (FP 11.8176..)` after the blocks, then `perplexity X -> Y on 20 windows` after the global stage. Y is the
  number to keep.
- The job downloads the test file with the dataset but does not tokenize or read it.

## Dry runs on l4x1 (exit code 0)
```
$ DRY_RUN=1 MODE=nine VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=9e11a364993f0b80597e52863ce4df0c20ecb6fc ops/jobs/sub1bit-cuda.sh
sub1bit-nine-channels-l4x1-c128-s0: job script of 14480 bytes
bench --check: sub1bit-nine-channels-l4x1-c128-s0 on l4x1, timeout 6h, at worst 4.80 $, bucket Pier-Jean/jobs-artifacts, 2 shell argument(s); nothing submitted
$ DRY_RUN=1 MODE=nine VARIANT=products FLAVOR=l4x1 SEED=0 IMAGE_SHA=9e11a364993f0b80597e52863ce4df0c20ecb6fc ops/jobs/sub1bit-cuda.sh
sub1bit-nine-products-l4x1-c128-s0: job script of 14465 bytes
bench --check: sub1bit-nine-products-l4x1-c128-s0 on l4x1, timeout 6h, at worst 4.80 $, bucket Pier-Jean/jobs-artifacts, 2 shell argument(s); nothing submitted
```

The two job scripts differ on three lines only (products on the right-hand side):
```
3,4c3,4
< R=/scratch/runs/sub1bit-nine-channels-l4x1-c128-s0
< O=/out/sub1bit-nine-channels-l4x1-c128-s0
---
> R=/scratch/runs/sub1bit-nine-products-l4x1-c128-s0
> O=/out/sub1bit-nine-products-l4x1-c128-s0
11c11
< SCRIPT=recipe_ch.py\ --channels
---
> SCRIPT=recipe.py
```

Job script printed for channels, seed 0:
```bash
set -euo pipefail
APP=/opt/sub1bit/ops/sub1bit
R=/scratch/runs/sub1bit-nine-channels-l4x1-c128-s0
O=/out/sub1bit-nine-channels-l4x1-c128-s0
DEVICE=cuda
CARD=L4
ARCH=sm_89
THREADS=8
SEED=0
CALIB=128
SCRIPT=recipe_ch.py\ --channels
BLOCK=--holdout\ 4\ --steps0\ 1152\ --steps\ 1728\ --eval-windows\ 20
GLOBAL=--windows\ 2048\ --holdout\ 16\ --steps\ 2048\ --log-every\ 256\ --eval-windows\ 20
IMAGE=Pier-Jean/llvq-runner-sub1bit@9e11a364993f0b80597e52863ce4df0c20ecb6fc
MODEL=Qwen/Qwen3-0.6B-Base
REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
MODE=nine
BPW=0.973
FIRST=0-4
TRAIN_IDS=0f4f97c2ba4e827a3487aec3a8464062b4bf5f78812934f6d468b82d0b5a3cf4
VAL_IDS=021b9c01ae300fb1399b1203920782be99f92c76e2d42edc13ca4634871ba482
mkdir -p "$R/cache" "$O"
exec > >(tee "$R/job.log") 2>&1
echo "image $IMAGE"; date -u

# Files written since the last call go to the bucket. tmp/ and the map's tmp_<pid>/ hold the coder's exchange files, cache/ 2 GB of teacher states.
sync_out() {
  touch "$R/.next"
  (cd "$R" && find . \( -name tmp -o -name 'tmp_*' -o -name cache \) -prune -o -type f ! -name '.*' ${1:-} -print) | while read -r f; do
    mkdir -p "$O/$(dirname "$f")" && cp "$R/$f" "$O/$f"
  done
  mv "$R/.next" "$R/.last"
}
sync_out
( while sleep 120; do sync_out "-newer $R/.last" || true; done ) &
SYNC=$!
finish() { rc=$?; kill "$SYNC" 2>/dev/null || true; wait "$SYNC" 2>/dev/null || true; echo "job rc $rc"; date -u; sync_out "-newer $R/.last"; exit "$rc"; }
trap finish EXIT

echo '== gate 1: the card, and a PyTorch build with kernels for it =='
if [ "$DEVICE" = cuda ]; then
  nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader | tee "$R/gpu.txt"
  grep -q "$CARD" "$R/gpu.txt"
fi
nproc; lscpu | grep 'Model name' || true
python - "$DEVICE" "$ARCH" <<'PY'
import sys, torch
device, arch = sys.argv[1:]
print("torch", torch.__version__, "built for CUDA", torch.version.cuda, torch.cuda.get_arch_list())
if device == "cuda":
    assert torch.cuda.is_available(), "the driver is refused by this PyTorch build"
    # A build for sm_MN runs on a card of the same major and an equal or higher minor: sm_86 kernels serve an 8.9 card.
    major, minor = int(arch[3:-1]), int(arch[-1])
    fits = [a for a in torch.cuda.get_arch_list() if a.startswith("sm_") and int(a[3:-1]) == major and int(a[-1]) <= minor]
    assert fits, f"no kernels for {arch} in this build"
    print("kernels used on", arch, ":", fits[-1])
g = torch.Generator().manual_seed(0)
x, y = torch.randn(2048, 1024, generator=g), torch.randn(1024, 3072, generator=g)
z = x @ y
rel = float(((x.to(device) @ y.to(device)).cpu() - z).norm() / z.norm())
print(f"float32 product, card against CPU: rel {rel:.1e}")
assert rel < 1e-5
PY

echo '== gate 2: the same model revision and the same token ids as the Mac runs =='
python "$APP/sandbox.py" --fetch --model "$MODEL" --revision "$REV"
cat > "$R/tokens.py" <<'PY'
import hashlib, sys
from pathlib import Path
app, model, rev, cache, train, validation = sys.argv[1:]
sys.path.insert(0, app)
if __name__ == "__main__":
    import sandbox
    for split, want in (("train", train), ("validation", validation)):
        sandbox.split_ids(model, rev, split, Path(cache))
        got = hashlib.sha256((Path(cache) / f"ids_{rev[:12]}_{split}.npy").read_bytes()).hexdigest()
        print(split, "token ids", got)
        with open(Path(cache).parent / "token-ids.txt", "a") as f:
            f.write(f"{got}  {model}@{rev} {split}\n")
        if want:
            assert got == want, f"{split}: not the token ids of the Mac runs"
        else:
            print(f"RECORDED, NOT CHECKED: no {split} hash from the Mac for {model}@{rev}; kept in token-ids.txt")
PY
python "$R/tokens.py" "$APP" "$MODEL" "$REV" "$R/cache" "$TRAIN_IDS" "$VAL_IDS"      # a file, not stdin: split_ids tokenizes in a child process

COMMON="--model $MODEL --revision $REV --device $DEVICE --threads $THREADS --seed $SEED --cache $R/cache --eval-split validation --save-recon"
RULES="--bpw $BPW --product-word 48 --metric --ls-down --dose --fp-ppl --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0"
case $MODE in
  map)
    KEPT=map        # MAP_EXTRA: only the local rehearsal sets it, to shrink the map
    MAP="--model $MODEL --revision $REV --device $DEVICE --threads $THREADS --seed $SEED --cache $R/cache --out $R/map --bpw $BPW"
    echo '== container map, every block =='; date -u
    python "$APP/carto_any.py" $MAP ${MAP_EXTRA:-}
    echo "== container map, blocks $FIRST, first position restored =="; date -u
    python "$APP/carto_any.py" $MAP ${MAP_EXTRA:-} --blocks "$FIRST" --no-float --restore-first ;;
  point)
    KEPT="blocks global"
    echo '== block stage =='; date -u
    python "$APP/recipe_any.py" blocks $COMMON --out "$R/blocks" $RULES --calib "$CALIB" $BLOCK
    echo '== global stage =='; date -u
    python "$APP/recipe_any.py" global $COMMON --out "$R/global" --recon "$R/blocks/recon" $GLOBAL ;;
  *)
    KEPT="blocks global"
    echo '== block stage =='; date -u
    python "$APP"/$SCRIPT $COMMON --out "$R/blocks" $RULES --calib "$CALIB" $BLOCK
    echo '== global stage =='; date -u
    python "$APP/sink_global.py" $COMMON --out "$R/global" --recon "$R/blocks/recon" $GLOBAL ;;
esac
date -u

echo '== outputs, read back from the bucket =='
# A full pass, not "newer than the last pass": the global stage copies the stored first-token files with their old dates.
sync_out
(cd "$R" && find $KEPT \( -name tmp -o -name 'tmp_*' \) -prune -o -type f -print | sort | xargs sha256sum) > "$R/SHA256SUMS"
(cd "$O" && sha256sum --quiet -c "$R/SHA256SUMS")
wc -l "$R/SHA256SUMS"

```
