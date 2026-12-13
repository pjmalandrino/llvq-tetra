#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: the starting point of the L4, today's server and its kernel census, on one L4
# (proofs/preregistration-inkling-l4-base-2026-12-13.md). Built from ops/jobs/TEMPLATE-inkling-serve.sh. No keep rule:
# the job fixes a baseline and a budget table.
#   Servers: two `llvq serve --local` runs, one after the other, every option named: plain (`--speculative off`) and s
#   (the served default: int8 attention, speculative, the head drafter, TUNED, copy gate, wide rows, pick on the
#   card). Each asks, at temperature 0, the six held-out prompts (200 new tokens, round 0 then 3 timed rounds, a second
#   turn after each round 0 answer: 30 answers) and the TypeScript edit uncapped (2,400 new tokens, round 0 then 3
#   rounds); then, at T 1.0 top_p 1.0, the seven prompts (the edit capped at 600), round 0 then 3 timed rounds, a seed
#   a request. s's 30 greedy answers against plain's (card_identity_gate); each load line against its flags
#   (card_served_guard); the card's memory polled every 250 ms.
#   Stage 0 of the kernel plan, `inkrun` in the served form: the plain step, 64 steps after a 500-token context and
#   after 2,000, once timed and once under the drained kernel census; `--rows-ab` (wide rows 1, 2, 4, 8 at contexts
#   500 and 2,000, `--kernel-times on`); `--spec` for the bench-equals-server cross-check (card_cross_check).
# FLAVOR=l4x1. Duration, estimated (prereg): inputs 4 min, oracle 0.5, plain server 10.6, s server 7.3, four plain
# inkrun runs 7, rows-ab 4.5, spec 3.5: about 37 minutes, 30 to 45; $0.50 at 0.80 $/h. Timeout 55 min (at most $0.73).
#
#   DRY_RUN=1 bash ops/jobs/inkling-l4-base.sh             every preflight that can run off the card, for real:
#       the prereg committed, the bucket's inputs and the output directory, every `inkrun` and `llvq serve` line of
#       the job through the binaries' own parsers (`--check-args`, debug builds of this tree), the job script
#       parsed; launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-l4-base.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-l4-base-2026-12-13.md)
FLAVOR=${FLAVOR:-l4x1}
SPEC_ROUNDS=3
SPEC_PROMPTS_GZ=$(card_pack ops/inkling/spec-prompts-heldout-2026-12-12.json)
SPEC_PROMPTS_SHA=$(card_sha ops/inkling/spec-prompts-heldout-2026-12-12.json)
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
SERVE_PROMPTS_GZ=$(card_pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(card_sha ops/inkling/serve-prompts-perf-2026-12-13.json)
MTP_CONFIG_GZ=$(card_pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(card_sha ops/inkling/mtp-config-2026-12-11.json)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
OUT_NAME=inkling-l4-base-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l4x1 ] || { echo "refused: FLAVOR=$FLAVOR; this job fixes the L4's starting point" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-55m}
CAP_PLAIN=16              # minutes of the plain server's client (greedy, edit, sampled)
CAP_SERVED=12             # minutes of the served server's client
CAP_STEP=5                # minutes of one plain inkrun run
CAP_ROWS=7                # minutes of inkrun --rows-ab
CAP_SPEC=7                # minutes of inkrun --spec
# The card's bandwidth for the floors, an assumption: NVIDIA L4 datasheet, 300 GB/s (GDDR6).
BW_GBS=300
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280
# The forms, every option named. The plain server takes no option of the loop: llvq serve refuses them with
# --speculative off.
PLAIN=(--speculative off --speculative-sampling off --attn-q8 on --attn-window full)
SERVED=(--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full)
card_served_want none "${PLAIN[@]}" > /dev/null
card_served_want head "${SERVED[@]}" > /dev/null
# inkrun in the served form, int8 attention. @L@ is the card's local input directory, put in by ink_argv; the same
# function builds each line here (DRY_RUN checks it) and on the card.
INK=(--device cuda --require-layers 24 --moe four --glue fused --attn fused+scores --attn-q8 on --head int4
  --embed-tables @L@/tables --moe-rows batch --attn-bias device --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128)
IFS= read -r -d '' INKFN <<'FN' || true
# ink_argv L O NAME: ARGV, the whole inkrun line of run NAME, its inputs under L, its report under O.
ink_argv() {
  local l=$1 o=$2 n=$3 x
  case $n in
    step-500) x=(--tokens @L@/w0.json --prompt-key ids --prompt-len 500 --n 65) ;;
    census-500) x=(--tokens @L@/w0.json --prompt-key ids --prompt-len 500 --n 65 --kernel-times on) ;;
    step-2000) x=(--tokens @L@/w0.json --prompt-key ids --prompt-len 2000 --n 65) ;;
    census-2000) x=(--tokens @L@/w0.json --prompt-key ids --prompt-len 2000 --n 65 --kernel-times on) ;;
    rows) x=(--tokens @L@/w0.json --prompt-key ids --rows-ab 3 --rows-kinds w --rows 1,2,4,8 --contexts 500,2000 --reps 3
      --kernel-times on) ;;
    spec) x=(--tokens @L@/tokens.json --mtp @L@/mtp.safetensors --mtp-config @L@/mtp-config.json
      --spec-tokenizer @L@/tokenizer.json --spec-prompts @L@/spec-prompts.json --spec 1 --spec-k auto --spec-moe wide
      --spec-draft copy-gate+head --draft-path fused --device-pick on --spec-per-kind 1 --spec-max-new 200) ;;
    *) echo "ink_argv: no run $n" >&2; return 1 ;;
  esac
  ARGV=(--config @L@/config.json --checkpoint @L@/model.safetensors --layers @L@/layers
    --head-table @L@/tables/unembed.q4g64.llvqraw "${INK[@]}" "${x[@]}" --out "$o/inkrun-$n.json")
  ARGV=("${ARGV[@]//@L@/$l}")
}
INK_RUNS=(step-500 census-500 step-2000 census-2000 rows spec)
FN
eval "$INKFN"
for r in "${INK_RUNS[@]}"; do
  ink_argv /scratch/inkling "$O" "$r"
  card_inkrun_served "${ARGV[@]}"
done
# The L40S figures of today's served form, beside which the L4's are read (tok/s, measured,
# docs/mesures/inkling-rows-2026-12-13.txt, arms plain and s2).
REFS='{"l40s_plain": {"reasoning": 78.60, "code": 78.89, "chat": 78.87, "edit": 73.41}, "l40s_s": {"reasoning": 144.20, "code": 102.61, "chat": 95.42, "edit": 193.93}}'

# The preflights that read the bucket and the repository: run on DRY_RUN too.
card_prereg_committed "${PREREGS[@]}"
LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
for f in config.json model.safetensors tokens.json codes.sha256 tokenizer.json mtp/mtp.safetensors windows/w0.json \
  tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw; do
  printf '%s\n' "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
done
printf '%s\n' "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
  | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
NT=$(printf '%s\n' "$LS" | grep -c '/layers/L[0-9][0-9]\.tar$' || true)
[ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
card_bucket_has "$BUCKET" "${IN#/out/}" config.json tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw mtp/mtp.safetensors
card_out_is_new "$BUCKET" "${O#/out/}"
echo "bucket inputs present, $NT layer archives; ${O#/out/}/ is new" >&2

if [ "$DRY" = 1 ]; then
  # Every command line of the job through the binaries' own parsers, built from this tree. The target directory is
  # shared with other worktrees: the binaries are copied out the moment the build ends, and llvq's commit is checked.
  BIN=$(mktemp -d)
  trap 'rm -rf "$BIN"' EXIT
  CT=${CARGO_TARGET_DIR:-$REPO/target}
  nice -n 10 cargo build -q -p llvq-llm --bin inkrun -p llvq-runtime --bin llvq
  cp "$CT/debug/inkrun" "$CT/debug/llvq" "$BIN/"
  HEAD_SHA=$(git rev-parse --short=12 HEAD)
  V=$("$BIN/llvq" -v)
  case $V in *"$HEAD_SHA"*) ;; *) echo "DRY_RUN: the llvq built is not at $HEAD_SHA: $V" >&2; exit 1 ;; esac
  for r in "${INK_RUNS[@]}"; do
    ink_argv /scratch/inkling "$O" "$r"
    "$BIN/inkrun" --check-args on "${ARGV[@]}" | sed "s/^/DRY_RUN $r: /" >&2
  done
  "$BIN/llvq" serve --check-args cuda --local /scratch/inkling/inkling.json "${PLAIN[@]}" | sed 's/^/DRY_RUN server plain: /' >&2
  "$BIN/llvq" serve --check-args cuda --local /scratch/inkling/inkling.json "${SERVED[@]}" | sed 's/^/DRY_RUN server s: /' >&2
fi

PRE=$(printf 'SPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nCAP_PLAIN=%q\nCAP_SERVED=%q\nCAP_STEP=%q\nCAP_ROWS=%q\nCAP_SPEC=%q\nBW_GBS=%q\nTOKENS_SHA=%q\nW0_SHA=%q\nINK=(%s)\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nREFS=%q\nPLAIN=(%s)\nSERVED=(%s)\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$CAP_PLAIN" "$CAP_SERVED" "$CAP_STEP" "$CAP_ROWS" "$CAP_SPEC" "$BW_GBS" "$TOKENS_SHA" "$W0_SHA" "$(printf '%q ' "${INK[@]}")" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES" "$REFS" "$(printf '%q ' "${PLAIN[@]}")" "$(printf '%q ' "${SERVED[@]}")")
PRE="$PRE
$INKFN"

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq inkrun oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
L=${SCRATCH:-/scratch}/inkling
# Every command line through the binaries' own parsers before anything is paid for: a wrong line stops here.
for r in "${INK_RUNS[@]}"; do
  ink_argv "$L" "$O" "$r"
  inkrun --check-args on "${ARGV[@]}" | tee -a "$O/check-args.txt"
done
llvq serve --check-args cuda --local "$L/inkling.json" "${PLAIN[@]}" | tee -a "$O/check-args.txt"
llvq serve --check-args cuda --local "$L/inkling.json" "${SERVED[@]}" | tee -a "$O/check-args.txt"
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q '^NVIDIA L4,' "$O/gpu-before.txt" || { echo 'STOP: not an L4' >&2; exit 1; }
date -u | tee -a "$O/clock.txt"
echo '== control 1: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"
echo '== control 2: inputs to local disk, at their pins =='
mkdir -p "$L/layers" "$L/tables"
cp "$IN/config.json" "$IN/model.safetensors" "$IN/tokens.json" "$IN/codes.sha256" "$IN/tokenizer.json" "$L/"
cp "$IN/windows/w0.json" "$L/w0.json"
test "$(card_sha "$L/tokens.json")" = "$TOKENS_SHA"
test "$(card_sha "$L/w0.json")" = "$W0_SHA"
test "$(stat -c %s "$L/model.safetensors")" = "$TEXTONLY_BYTES"
for i in $(seq 0 $((LAYERS - 1))); do tar -xf "$IN/layers/L$(printf %02d "$i").tar" -C "$L/layers"; done
test "$(card_sha "$L/config.json")" = "$CONFIG_SHA"
test "$(card_sha "$L/model.safetensors")" = "$TEXTONLY_SHA"
test "$(card_sha "$L/codes.sha256")" = "$MANIFEST_SHA"
test "$(card_sha "$L/tokenizer.json")" = "$TOKENIZER_SHA"
(cd "$L/layers" && sha256sum --quiet -c ../codes.sha256) 2>&1 | tee "$O/codes-check.txt"
cp "$IN/tables/unembed.q4g64.llvqraw" "$IN/tables/embed.q4g64.llvqraw" "$L/tables/"
test "$(card_sha "$L/tables/unembed.q4g64.llvqraw")" = "$UNEMBED_TABLE_SHA"
test "$(card_sha "$L/tables/embed.q4g64.llvqraw")" = "$EMBED_TABLE_SHA"
cp "$IN/mtp/mtp.safetensors" "$L/mtp.safetensors"
test "$(stat -c %s "$L/mtp.safetensors")" = "$MTP_BYTES"
test "$(card_sha "$L/mtp.safetensors")" = "$MTP_SHA"
card_unpack "$SERVE_PROMPTS_GZ" "$L/serve-prompts.json" "$SERVE_PROMPTS_SHA"
card_unpack "$MTP_CONFIG_GZ" "$L/mtp-config.json" "$MTP_CONFIG_SHA"
card_unpack "$SPEC_PROMPTS_GZ" "$L/spec-prompts.json" "$SPEC_PROMPTS_SHA"
python3 - "$L" <<'PY'
import json, sys
d = sys.argv[1]
f = {"name": "inkling2-mini:job", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
     "layers": "layers", "tokenizer": "tokenizer.json", "tables": "tables", "context": 32768,
     "mtp": "mtp.safetensors", "mtp_config": "mtp-config.json", "drafter": "head"}
json.dump(f, open(f"{d}/inkling.json", "w"), indent=1)
PY
cp "$L/inkling.json" "$O/inkling.json"
cp "$L/config.json" "$O/config.json"
stat -c %s "$L/tables/unembed.q4g64.llvqraw" > "$O/head-table-bytes.txt"
date -u | tee -a "$O/clock.txt"
RC=0
note() { echo "$*" | tee -a "$O/summary.txt"; }
cat > "$O/client.py" <<'PY'
"""client.py HOST MODEL PROMPTS ROUNDS OUT SETS: the sets named in SETS (comma-separated) on /api/chat, in this order.
greedy: the six held-out prompts at temperature 0, round 0 then ROUNDS rounds, a second turn after each round 0
answer (30 answers); edit: the edit prompt at temperature 0, its 2,400 tokens, round 0 then ROUNDS rounds; sampled:
the seven prompts at T 1.0 top_p 1.0, the edit capped at 600, a seed a request, round 0 then ROUNDS rounds."""
import json, sys, time, urllib.request
host, model, prompts, rounds, out, sets = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5], sys.argv[6].split(",")
def chat(messages, n, temp=0.0, top_p=None, seed=None):
    opts = {"temperature": temp, "num_predict": n}
    if top_p is not None:
        opts["top_p"] = top_p
    if seed is not None:
        opts["seed"] = seed
    body = {"model": model, "messages": messages, "think": True, "stream": False, "keep_alive": -1, "options": opts}
    rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(rq, timeout=900) as r:
        a = json.load(r)
    a["wall_s"] = time.time() - t0
    return a
res = []
def rec(a, r, p, what, temp=0.0, seed=None):
    m = a.get("message") or {}
    res.append({"round": r, "id": p["id"], "kind": p["kind"], "what": what, "temp": temp, "seed": seed,
                "content": m.get("content", ""), "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"),
                "eval_duration": a.get("eval_duration"), "done_reason": a.get("done_reason"), "wall_s": a["wall_s"]})
    json.dump({"answers": res}, open(out, "w"), indent=1)
    return res[-1]
held = [p for p in prompts if p["kind"] != "edit"]
edit = [p for p in prompts if p["kind"] == "edit"]
assert len(held) == 6 and len(edit) == 1, [(p["id"], p["kind"]) for p in prompts]
if "greedy" in sets:
    for r in range(rounds + 1):
        for p in held:
            x = rec(chat([{"role": "user", "content": p["text"]}], p["max_new"]), r, p, "greedy")
            print(f"greedy round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
            if r == 0:
                two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": x["content"]},
                       {"role": "user", "content": "Say it again in fewer words."}]
                rec(chat(two, 200), 0, p, "greedy second turn")
if "edit" in sets:
    for r in range(rounds + 1):
        x = rec(chat([{"role": "user", "content": edit[0]["text"]}], edit[0]["max_new"]), r, edit[0], "timed edit")
        print(f"edit round {r}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
if "sampled" in sets:
    for r in range(rounds + 1):
        for pi, p in enumerate(prompts):
            n = 600 if p["kind"] == "edit" else p["max_new"]
            x = rec(chat([{"role": "user", "content": p["text"]}], n, 1.0, 1.0, 100 * r + pi), r, p, "sampled", 1.0, 100 * r + pi)
            print(f"T 1.0 round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
json.dump({"answers": res}, open(out, "w"), indent=1)
PY
# serve NAME DRAFTER CAP FLAG...: one server, its memory polled, its client run on every set, its load line guarded,
# then stopped.
serve() {
  local name=$1 drafter=$2 cap=$3
  shift 3
  card_mem_poll "$O/smi-$name.txt"
  card_server_start "$O/server-$name.log" "$L/inkling.json" "$L/home-$name" "$@"
  if card_server_wait 120; then
    set +e
    timeout "${cap}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:job "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" greedy,edit,sampled > "$O/client-$name.txt" 2>&1
    local r=$?
    set -e
    note "server $name: client exit $r ($(date -u +%H:%M:%S))"
    [ "$r" = 0 ] || RC=$r
  else
    note "server $name: did not answer /api/version within 120 s"
    RC=1
  fi
  card_server_stop
  card_served_guard "$O/server-$name.log" "$drafter" "$@" > "$O/guard-$name.txt" 2>&1 || RC=1
  note "$(cat "$O/guard-$name.txt")"
  note "server $name: peak $(card_mem_peak "$O/smi-$name.txt") GiB (nvidia-smi, 250 ms)"
}
serve plain none "$CAP_PLAIN" "${PLAIN[@]}"
serve s head "$CAP_SERVED" "${SERVED[@]}"
card_identity_gate "$O/serve-plain.json" "$O/serve-s.json" 30 > "$O/identity.txt" 2>&1 || RC=1
note "s: $(cat "$O/identity.txt")"
date -u | tee -a "$O/clock.txt"
# ---------------------------------------------------------------- stage 0: inkrun in the served form, a run at a time
for r in "${INK_RUNS[@]}"; do
  case $r in
    step-*|census-*) cap=$CAP_STEP ;;
    rows) cap=$CAP_ROWS ;;
    spec) cap=$CAP_SPEC ;;
  esac
  ink_argv "$L" "$O" "$r"
  set +e
  timeout "${cap}m" inkrun "${ARGV[@]}" > "$O/inkrun-$r.txt" 2>&1
  rr=$?
  set -e
  note "inkrun $r: exit $rr ($(date -u +%H:%M:%S))"
  [ "$rr" = 0 ] || RC=$rr
done
card_cross_check "$O/inkrun-spec.json" "$O/serve-plain.json" > "$O/cross-check.txt" 2>&1 || RC=1
note "$(tail -1 "$O/cross-check.txt")"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
printf '%s' "$REFS" > "$O/references.json"
# The readings, by the quantities of the prereg.
python3 - "$O" "$BW_GBS" <<'PY' > "$O/readings.txt" 2>&1 || true
import json, os, statistics, sys
o, bw = sys.argv[1], float(sys.argv[2]) * 1e9
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
S = {n: (load(f"serve-{n}.json") or {}).get("answers", []) for n in ("plain", "s")}
ref = json.load(open(os.path.join(o, "references.json")))
kinds = ("reasoning", "code", "chat", "edit")
def rate(n, kind, r, temp):
    what = ("timed edit" if kind == "edit" else "greedy") if temp == 0 else "sampled"
    xs = [x for x in S[n] if x["what"] == what and x["kind"] == kind and x["round"] == r]
    t = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / t if t > 0 else 0.0
fmt = lambda v: f"{med(v):7.2f} [{min(v):.2f}, {max(v):.2f}]"
def peak(n):
    p = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(p) if l.strip().isdigit()] if os.path.exists(p) else []
    return max(v) / 1024 if v else 0.0
for temp, title in ((0, "temperature 0"), (1, "T 1.0 top_p 1.0 (texts differ per seed across jobs: not comparable with another job)")):
    print(f"== servers, {title} (measured): eval_count / eval_duration summed over a kind's prompts, a round; median of rounds 1 to 3 [range]")
    for k in kinds:
        R = {n: [rate(n, k, r, temp) for r in (1, 2, 3)] for n in S}
        q = [a / b for a, b in zip(R["s"], R["plain"])] if all(R["plain"]) else [0.0]
        line = f"   {k:9s} plain {fmt(R['plain'])}  s {fmt(R['s'])}  s over plain x{med(q):.3f} [{min(q):.3f}, {max(q):.3f}]"
        if temp == 0:
            line += f"  (L40S: x{ref['l40s_s'][k] / ref['l40s_plain'][k]:.3f})"
        print(line)
for n in S:
    print(f"   memory used at the peak, server {n}: {peak(n):.2f} GiB (nvidia-smi, 250 ms)")
cfg = load("config.json") or {}
topk = cfg.get("num_experts_per_tok", 0)
head_bytes = int(open(os.path.join(o, "head-table-bytes.txt")).read()) if os.path.exists(os.path.join(o, "head-table-bytes.txt")) else 0
def family(k):
    if "commit" in k:
        return "commits"
    if "pack" in k:
        return "packs"
    if k.startswith("glue"):
        return k
    if k.startswith("moe"):
        for part, f in (("rot", "experts rotations"), ("act", "experts act"), ("wsum", "experts weighted sum"),
                        ("union", "experts union"), ("gu", "experts gate/up"), ("down", "experts down")):
            if part in k:
                return f
        return "experts other: " + k
    for pre, f in (("attn-dense-products", "attention products"), ("attn-dense-widen", "attention products"),
                   ("attn_row", "attention scores"), ("attn-dense-out", "attention out"),
                   ("attn-dense-finish", "attention finish"), ("tv_emb", "head")):
        if k.startswith(pre):
            return f
    return "other: " + k
def census(kernels, per, upload, q8, one_row=True):
    fam = {}
    for x in kernels:
        f = family(x["kernel"])
        a = fam.setdefault(f, [0, 0.0])
        a[0] += x["launches"]
        a[1] += x["seconds"]
    visits = fam.get("experts gate/up", [0])[0] / per
    # A pass of several rows reads the union of its rows' experts, which the report does not count: no expert floor.
    eb = sum(u["matrix_bytes"] / u["experts"] for u in upload) / max(len(upload), 1) * topk * visits if upload and one_row else 0
    by = {"experts gate/up": eb * 2 / 3, "experts down": eb / 3, "head": head_bytes,
          "attention products": (q8 or [0, 0])[0], "attention out": (q8 or [0, 0])[1]}
    tot = sum(a[1] for a in fam.values())
    print(f"     {'family':28s} {'launches':>9s} {'ms':>8s} {'MB read':>9s} {'floor ms':>9s}")
    for f, (n, s) in sorted(fam.items(), key=lambda kv: -kv[1][1]):
        b = by.get(f)
        extra = f" {b / 1e6:9.1f} {1e3 * b / bw:9.3f}" if b else ""
        print(f"     {f:28s} {n / per:9.1f} {1e3 * s / per:8.3f}{extra}")
    print(f"     {'sum of the kernels':28s} {sum(a[0] for a in fam.values()) / per:9.1f} {1e3 * tot / per:8.3f}")
UP = (load("inkrun-census-500.json") or load("inkrun-step-500.json") or {}).get("upload") or []
print(f"== stage 0, the plain step (measured; floors computed at {bw / 1e9:.0f} GB/s, the L4 datasheet's figure, an assumption;")
print("   bytes: the int8 attention's from the report, the experts' estimated as the mean matrix bytes of an expert x top-k x")
print("   visits, gate/up 2/3 and down 1/3, the head the int4 table's file size)")
for ctx in (500, 2000):
    T, C = load(f"inkrun-step-{ctx}.json"), load(f"inkrun-census-{ctx}.json")
    if T:
        st = T["step_seconds"][1:]
        iss = T["issue_seconds"][1:]
        kl = T.get("kernel_launches_per_step") or [0]
        print(f"   context {ctx}: wall a step {1e3 * med(st):.2f} ms [{1e3 * min(st):.2f}, {1e3 * max(st):.2f}] over {len(st)} steps after the first;"
              f" host issue {1e3 * med(iss):.2f} ms; {med(kl):.0f} launches counted a step; prefill {T['seconds_prefill']:.2f} s")
    if C:
        per = max(len(C["step_seconds"]), 1)
        print(f"   context {ctx}, drained census, per step ({per} steps):")
        census(C["kernel_times"], per, UP, (C.get("provenance") or {}).get("attention_q8_bytes_per_token"))
R = load("inkrun-rows.json")
for c in (R or {}).get("contexts", []):
    cc = c.get("ft_commit_check", [])
    print(f"== rows-ab context {c['context']} (measured): commit check {sum(1 for r in cc if r.get('bit_identical'))} of {len(cc)} bit identical")
    for a in c.get("arms", []):
        print(f"   {a['arm']:6s} {1e3 * a['median_seconds']:8.2f} ms a call, x{a['ratio_over_dseq']['median']:.3f} of a dseq step")
    for arm, x in (c.get("census") or {}).items():
        per = 8 if arm == "dseq" else 1
        print(f"   census {arm} (per {'step of 8' if per == 8 else 'call'}), {x['counted_launches'] / per:.0f} launches counted:")
        census(x["kernels"], per, UP, (R.get("provenance") or {}).get("attention_q8_bytes_per_token"), arm == "dseq")
I = load("inkrun-spec.json")
if I:
    print(f"== spec (measured, read only beside the cross-check): gate {'PASSES' if I.get('gate_identical') else 'FAILS'}")
PY
note "$(cat "$O/readings.txt")"
date -u | tee -a "$O/clock.txt"
ls -la "$O"
exit $RC
JOB

N=$(card_job_size "$PRE" "$BODY")
JOBSCRIPT="set -euo pipefail
$PRE
$(card_job_lib)
$BODY"
printf '%s\n' "$JOBSCRIPT" | bash -n && echo "job script parses, $N bytes" >&2
if [ "$DRY" = 1 ]; then
  if [ "${PRINT_JOB:-0}" = 1 ]; then printf '%s\n' "$JOBSCRIPT"; exit 0; fi
  printf '%s' "$REFS" | python3 -I -c 'import json, sys; json.load(sys.stdin)' || { echo "DRY_RUN: REFS is not JSON" >&2; exit 1; }
  for b in llvq inkrun; do
    grep -q -- "--bin $b\b" ops/Dockerfile.cuda && grep -q "/src/target/release/$b\b" ops/Dockerfile.cuda \
      || { echo "DRY_RUN: $b is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  done
  python3 -I ops/check_image_lists.py
  echo "DRY_RUN: every preflight passed; nothing launched" >&2
  exit 0
fi
IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of this branch>}
card_image_is "$SPACE" "$IMAGE_SHA"
echo "image $IMAGE_SHA" >&2

# l4x1 is not in ops/run.py's bench flavors: --any-flavor, as inkling-phase1.sh.
uv run ops/run.py bench \
  --image hf.co/spaces/$SPACE \
  --flavor "$FLAVOR" --any-flavor --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-l4-base-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$(card_job_lib)" "$BODY"
