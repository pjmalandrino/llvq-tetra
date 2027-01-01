#!/usr/bin/env bash
# The recipe of ops/sub1bit on one card: block stage, then global stage; or the untrained container map.
#
#   DRY_RUN=1 MODE=smoke FLAVOR=l40sx1 IMAGE_SHA=<sha> ops/jobs/sub1bit-cuda.sh     prints the job, submits nothing
#             MODE=smoke|stacked|nine   FLAVOR=l4x1|l40sx1|a100-large   VARIANT=products|channels   SEED=0   CALIB=128
#   DRY_RUN=1 MODE=point MODEL=<id> REV=<commit sha> BPW=0.75 FLAVOR=l4x1 SEED=0 IMAGE_SHA=<sha> ops/jobs/sub1bit-cuda.sh
#             MODE=map   MODEL=<id> REV=<commit sha> BPW=1.0 [FIRST=0-4]
#             ALLOC=ops/sub1bit/tables/alloc_S2.json   with VARIANT=channels and MODE=smoke|stacked|nine: block stage from that table
#
# smoke, stacked and nine are Qwen3-0.6B-Base at 0.973 b/w. point and map take any model recipe_any.py reads.
#
#   point     one trained point of the quality-against-size curve at the small budget of rcurve_any.sh: 56 steps a block
#             on 64 windows, then 512 global steps on 512 windows. Batches: cuda_port/campaign.sh.
#   map       carto_any.py: every block at one rate, then the blocks FIRST with the first position restored.
#   smoke     4 blocks at 56 steps, then 32 global steps. Four and not two: the first position is stored from block 3 on,
#             and sink_global.py stops on a run that stored nothing. It is also the measurement the estimates below lack.
#   stacked   the Mac's budget: rcompile.sh, or rcompile_ch.sh with VARIANT=channels.
#   nine      nine times the block-stage steps, the global stage unchanged. Refused without PREREG=<stamped prereg>.
#
# The WikiText-2 test split is never read here. The job works on the local disk and copies logs and finished blocks to the
# bucket every two minutes, so a job killed by its timeout keeps them. A run has no resume.
# Times and costs: cuda_port/estimate.py (stacked, nine) and cuda_port/estimate_points.py (point), *estimated* from the smoke.
set -euo pipefail
cd "$(dirname "$0")/../.."
. ops/jobs/lib-card.sh

MODE=${MODE:?MODE=smoke, stacked, nine, point or map}
FLAVOR=${FLAVOR:?FLAVOR=l4x1, l40sx1 or a100-large}
VARIANT=${VARIANT:-products}
SEED=${SEED:-0}
CALIB=${CALIB:-128}
IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<sha of the Space, once built>}
SPACE=Pier-Jean/llvq-runner-sub1bit
BUCKET=Pier-Jean/jobs-artifacts

case $FLAVOR in
  l4x1)       THREADS=8;  CARD=L4;   ARCH=sm_89; ALLOW=(--any-flavor) ;;     # 24 GB, 30 GB of RAM, 0.80 $/h: the card that is free when the L40S queue
  l40sx1)     THREADS=8;  CARD=L40S; ARCH=sm_89; ALLOW=() ;;
  a100-large) THREADS=12; CARD=A100; ARCH=sm_80; ALLOW=(--any-flavor --kernels-cap 80) ;;
  *) echo "refused: FLAVOR=$FLAVOR" >&2; exit 1 ;;
esac
case $VARIANT in
  products) SCRIPT="recipe.py" ;;
  channels) SCRIPT="recipe_ch.py --channels" ;;
  *) echo "refused: VARIANT=$VARIANT" >&2; exit 1 ;;
esac
# ALLOC=ops/sub1bit/tables/<table>.json: the block stage built from that allocation table (recipe_alloc.py --alloc) instead
# of the uniform sizes, every other option unchanged. The image holds ops/sub1bit/tables/ (ops/Dockerfile.sub1bit); the table
# and recipe_alloc.py are pinned here by sha256 and checked on the card before the block stage.
APP=/opt/sub1bit/ops/sub1bit
ALLOC=${ALLOC:-} TABLE_SHA= ALLOC_SHA= ARM=
if [ -n "$ALLOC" ]; then
  [ "$VARIANT" = channels ] || { echo "refused: ALLOC wants VARIANT=channels" >&2; exit 1; }
  case $MODE in smoke | stacked | nine) ;; *) echo "refused: ALLOC with MODE=$MODE" >&2; exit 1 ;; esac
  case $ALLOC in ops/sub1bit/tables/*.json) ;; *) echo "refused: ALLOC=$ALLOC is not under ops/sub1bit/tables/, which the image copies" >&2; exit 1 ;; esac
  [ -f "$ALLOC" ] && [ -f ops/sub1bit/recipe_alloc.py ] || { echo "refused: $ALLOC or ops/sub1bit/recipe_alloc.py missing" >&2; exit 1; }
  TABLE_SHA=$(card_sha "$ALLOC") ALLOC_SHA=$(card_sha ops/sub1bit/recipe_alloc.py)
  ARM=$(basename "$ALLOC" .json); ARM=${ARM#alloc_}; ARM=$(tr '[:upper:]' '[:lower:]' <<< "$ARM" | tr -c 'a-z0-9\n' '-')
  SCRIPT="recipe_alloc.py --channels --alloc $APP/tables/$(basename "$ALLOC")"
  echo "allocation table $ALLOC, sha256 $TABLE_SHA; recipe_alloc.py sha256 $ALLOC_SHA" >&2
fi
# The model. TRAIN_IDS and VAL_IDS: sha256 of the Mac's token id files, empty when the Mac never tokenized for that model.
case $MODE in
  point | map) MODEL=${MODEL:?MODEL=<Hugging Face id>}; REV=${REV:?REV=<commit sha of MODEL>}; BPW=${BPW:?BPW=<bits a weight>} ;;
  *) MODEL=Qwen/Qwen3-0.6B-Base; REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd; BPW=0.973 ;;
esac
[[ $REV =~ ^[0-9a-f]{40}$ ]] || { echo "refused: REV=$REV is not a full commit sha" >&2; exit 1; }
[[ $BPW =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "refused: BPW=$BPW" >&2; exit 1; }
TRAIN_IDS= VAL_IDS=
case $MODEL@$REV in
  Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd | Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1)
    TRAIN_IDS=0f4f97c2ba4e827a3487aec3a8464062b4bf5f78812934f6d468b82d0b5a3cf4        # one tokenizer, both files on the Mac
    VAL_IDS=021b9c01ae300fb1399b1203920782be99f92c76e2d42edc13ca4634871ba482 ;;
  HuggingFaceTB/SmolLM2-360M@f8027fd0eaeea54caa13c31d31b9fdc459c38b49)
    TRAIN_IDS=708d95f2e16b96deae77f662a26844164d13ce21fa1fe4235ef06b08f67b2153
    VAL_IDS=643cdea31078a214296c3a562db6b447faad5ac107fab258df8b6c66617eb056 ;;
esac
# Ceilings in minutes: a point is 1.6 times estimate_points.py, as fixed + slope a bit a weight; a map is about twice its estimate.
CEILING=
case $MODEL in
  Qwen/Qwen3-0.6B-Base) CEILING="25 45 100" ;;
  HuggingFaceTB/SmolLM2-360M) CEILING="17 32 90" ;;
  unsloth/Llama-3.2-1B) CEILING="88 100 200" ;;
  Qwen/Qwen3-1.7B-Base) CEILING="100 150 270" ;;
esac
if [[ $MODE = point || $MODE = map ]] && [ -z "$CEILING${TIMEOUT_OVERRIDE:-}" ]; then
  echo "refused: no ceiling known for $MODEL, set TIMEOUT_OVERRIDE" >&2; exit 1
fi
BLOCK= GLOBAL= FIRST=${FIRST:-0-4}

# The timeout is the cost ceiling: above the high end of estimate.py, for CALIB=128.
case $MODE in
  point)
    CALIB=64 TIMEOUT=$(awk -v b="$BPW" '{ printf "%dm", $1 + $2 * b + 0.999 }' <<< "${CEILING:-0 0 0}")
    BLOCK="--holdout 4 --steps0 8 --steps 12 --eval-windows 20"
    GLOBAL="--windows 512 --holdout 16 --steps 512 --log-every 64 --eval-windows 20" ;;
  map)
    TIMEOUT=${CEILING##* }m ;;
  smoke)
    CALIB=16 TIMEOUT=45m
    BLOCK="--blocks 4 --holdout 2 --steps0 8 --steps 12 --eval-windows 4"
    GLOBAL="--windows 64 --holdout 8 --steps 32 --log-every 8 --eval-windows 4" ;;
  stacked)
    TIMEOUT=3h
    BLOCK="--holdout 4 --steps0 128 --steps 192 --eval-windows 20"
    GLOBAL="--windows 2048 --holdout 16 --steps 2048 --log-every 256 --eval-windows 20" ;;
  nine)
    TIMEOUT=6h
    BLOCK="--holdout 4 --steps0 1152 --steps 1728 --eval-windows 20"
    GLOBAL="--windows 2048 --holdout 16 --steps 2048 --log-every 256 --eval-windows 20" ;;
  *) echo "refused: MODE=$MODE" >&2; exit 1 ;;
esac
TIMEOUT=${TIMEOUT_OVERRIDE:-$TIMEOUT}
case $MODE in
  point | map) SHORT=${MODEL##*/}; SHORT=${SHORT%-Base}; NAME=sub1bit-$MODE-$(tr '[:upper:].' '[:lower:]p' <<< "$SHORT")-b${BPW//./p}-$FLAVOR-s$SEED ;;     # a job label takes letters, digits, - and _ only
  *) NAME=sub1bit-$MODE-$VARIANT-$FLAVOR-c$CALIB-s$SEED${ARM:+-alloc-$ARM} ;;
esac
NAME=$NAME${TRY:+-$TRY}        # TRY=2 for a second attempt: an output directory is never reused

if [ "${DRY_RUN:-0}" != 1 ]; then
  if [ "$MODE" = nine ] || [ -n "${PREREG:-}" ]; then
    card_prereg_committed "${PREREG:?refused: MODE=nine needs PREREG=<stamped and committed prereg>}"
  fi
  card_image_is "$SPACE" "$IMAGE_SHA"
  card_out_is_new "$BUCKET" "$NAME"
fi

PRE=$(printf '%s=%q\n' APP "$APP" ALLOC_TABLE "${ALLOC:+$APP/tables/$(basename "$ALLOC")}" TABLE_SHA "$TABLE_SHA" ALLOC_SHA "$ALLOC_SHA" R "/scratch/runs/$NAME" O "/out/$NAME" DEVICE cuda \
  CARD "$CARD" ARCH "$ARCH" THREADS "$THREADS" SEED "$SEED" CALIB "$CALIB" SCRIPT "$SCRIPT" BLOCK "$BLOCK" GLOBAL "$GLOBAL" \
  IMAGE "$SPACE@$IMAGE_SHA" MODEL "$MODEL" REV "$REV" MODE "$MODE" BPW "$BPW" FIRST "$FIRST" TRAIN_IDS "$TRAIN_IDS" VAL_IDS "$VAL_IDS")

IFS= read -r -d '' BODY <<'JOB' || true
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
JOB

if [ "${DRY_RUN:-0}" = 1 ]; then
  printf 'set -euo pipefail\n%s\n%s\n' "$PRE" "$BODY" > "${JOB_SCRIPT:-/dev/stdout}"
fi
echo "$NAME: job script of $(card_job_size "$PRE" "$BODY") bytes" >&2

card_bench --image "hf.co/spaces/$SPACE" --flavor "$FLAVOR" ${ALLOW[@]+"${ALLOW[@]}"} --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out --name "$NAME" "$PRE" "$BODY"
