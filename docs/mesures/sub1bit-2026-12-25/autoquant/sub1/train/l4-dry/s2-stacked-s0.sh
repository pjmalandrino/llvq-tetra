set -euo pipefail
APP=/opt/sub1bit/ops/sub1bit
ALLOC_TABLE=/opt/sub1bit/ops/sub1bit/tables/alloc_S2.json
TABLE_SHA=9308fc6909868354f34b07d2f7a563674f0b09c0a5fd9a7be2e88b58120ebcea
ALLOC_SHA=8936fd5a8a013992b083fd105de088c12acd8da03fc64291dd6b03695aaf5b6a
R=/scratch/runs/sub1bit-stacked-channels-l4x1-c128-s0-alloc-s2
O=/out/sub1bit-stacked-channels-l4x1-c128-s0-alloc-s2
DEVICE=cuda
CARD=L4
ARCH=sm_89
THREADS=8
SEED=0
CALIB=128
SCRIPT=recipe_alloc.py\ --channels\ --alloc\ /opt/sub1bit/ops/sub1bit/tables/alloc_S2.json
BLOCK=--holdout\ 4\ --steps0\ 128\ --steps\ 192\ --eval-windows\ 20
GLOBAL=--windows\ 2048\ --holdout\ 16\ --steps\ 2048\ --log-every\ 256\ --eval-windows\ 20
IMAGE=Pier-Jean/llvq-runner-sub1bit@NEW_IMAGE_SHA
MODEL=Qwen/Qwen3-0.6B-Base
REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
MODE=stacked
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
    if [ -n "$ALLOC_TABLE" ]; then
      echo '== the allocation table and recipe_alloc.py, against their pins =='
      got=$(sha256sum "$ALLOC_TABLE" | cut -d' ' -f1); echo "allocation table $ALLOC_TABLE sha256 $got"
      [ "$got" = "$TABLE_SHA" ] || { echo "STOP: the table is at $got, its pin is $TABLE_SHA"; exit 1; }
      got=$(sha256sum "$APP/recipe_alloc.py" | cut -d' ' -f1); echo "recipe_alloc.py sha256 $got"
      [ "$got" = "$ALLOC_SHA" ] || { echo "STOP: recipe_alloc.py is at $got, its pin is $ALLOC_SHA"; exit 1; }
      cp "$ALLOC_TABLE" "$R/alloc.json"        # beside the outputs, not in blocks/: the recipe makes its --out itself
    fi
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

