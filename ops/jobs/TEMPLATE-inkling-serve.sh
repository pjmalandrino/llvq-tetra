#!/usr/bin/env bash
# TEMPLATE, never launched: copy it to ops/jobs/<name>.sh and fill in the marked places. Inkling 2 Mini on CUDA through
# `llvq serve`, on one L40S: a plain server and a served one, each answering a client on /api/chat, the served one's
# greedy answers checked against the plain one's, each server's load line checked against the form its flags state.
# Every check comes from ops/jobs/lib-card.sh (tested by ops/jobs/test_lib_card.py): the host checks before launch, and
# on the card the job-side functions `card_job_lib` puts before BODY.
#
# What a copy must keep:
#   - the prereg named in PREREGS, stamped and committed before the launch (card_prereg_committed);
#   - every form option on each server's command line (card_served_want refuses a server that leans on the image's
#     defaults), and card_served_guard on each server's log;
#   - the identity gate of the served server's greedy answers against the plain server's (card_identity_gate);
#   - a timeout, and caps, from an estimate written in this header with its cost at 1.80 $/h.
#
#   DRY_RUN=1 bash ops/jobs/TEMPLATE-inkling-serve.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/TEMPLATE-inkling-serve.sh  refused: a template is never launched
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=()  # FILL IN: the stamped prereg of the copy
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
SERVE_PROMPTS_GZ=$(card_pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(card_sha ops/inkling/serve-prompts-perf-2026-12-13.json)
MTP_CONFIG_GZ=$(card_pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(card_sha ops/inkling/mtp-config-2026-12-11.json)
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
OUT_NAME=TEMPLATE-$FLAVOR  # FILL IN
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l40sx1 ] || { echo "refused: FLAVOR=$FLAVOR; the references are L40S figures" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-30m}  # FILL IN
CAP_SERVE=8               # FILL IN: minutes of one server's client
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

if [ "$DRY" != 1 ]; then
  echo "refused: a template is never launched; copy it" >&2
  exit 1
fi

PRE=$(printf 'SERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nCAP_SERVE=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nPLAIN=(%s)\nSERVED=(%s)\nexport HF_HOME=/tmp/hf' \
  "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$CAP_SERVE" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES" "$(printf '%q ' "${PLAIN[@]}")" "$(printf '%q ' "${SERVED[@]}")")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q 'L40S' "$O/gpu-before.txt" || { echo 'STOP: not an L40S' >&2; exit 1; }
echo '== control 1: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"
echo '== control 2: inputs to local disk, at their pins =='
L=${SCRATCH:-/scratch}/inkling
mkdir -p "$L/layers" "$L/tables"
cp "$IN/config.json" "$IN/model.safetensors" "$IN/codes.sha256" "$IN/tokenizer.json" "$L/"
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
python3 - "$L" <<'PY'
import json, sys
d = sys.argv[1]
f = {"name": "inkling2-mini:job", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
     "layers": "layers", "tokenizer": "tokenizer.json", "tables": "tables", "context": 32768,
     "mtp": "mtp.safetensors", "mtp_config": "mtp-config.json", "drafter": "head"}
json.dump(f, open(f"{d}/inkling.json", "w"), indent=1)
PY
cp "$L/inkling.json" "$O/inkling.json"
RC=0
note() { echo "$*" | tee -a "$O/summary.txt"; }
# FILL IN: the client, one JSON file of {"answers": [...]} with round, id, kind, what, content, thinking, eval_count,
# eval_duration, done_reason for each request (inkling-sampling.sh's client.py is one).
cat > "$O/client.py" <<'PY'
import json, sys, urllib.request
host, model, prompts, rounds, out = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5]
res = []
for r in range(rounds + 1):
    for p in prompts:
        body = {"model": model, "messages": [{"role": "user", "content": p["text"]}], "think": True, "stream": False,
                "keep_alive": -1, "options": {"temperature": 0, "num_predict": p["max_new"]}}
        rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        a = json.load(urllib.request.urlopen(rq, timeout=900))
        m = a.get("message") or {}
        res.append({"round": r, "id": p["id"], "kind": p["kind"], "what": "greedy", "content": m.get("content", ""),
                    "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"),
                    "eval_duration": a.get("eval_duration"), "done_reason": a.get("done_reason")})
json.dump({"answers": res}, open(out, "w"), indent=1)
PY
# serve NAME DRAFTER FLAG...: one server, its memory polled, its client run, its load line guarded, then stopped.
serve() {
  local name=$1 drafter=$2
  shift 2
  card_mem_poll "$O/smi-$name.txt"
  card_server_start "$O/server-$name.log" "$L/inkling.json" "$L/home-$name" "$@"
  if card_server_wait 60; then
    set +e
    timeout "${CAP_SERVE}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:job "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" > "$O/client-$name.txt" 2>&1
    local r=$?
    set -e
    note "server $name: client exit $r"
    [ "$r" = 0 ] || RC=$r
  else
    note "server $name: did not answer /api/version within 60 s"
    RC=1
  fi
  card_server_stop
  card_served_guard "$O/server-$name.log" "$drafter" "$@" > "$O/guard-$name.txt" 2>&1 || RC=1
  note "$(cat "$O/guard-$name.txt")"
  note "server $name: peak $(card_mem_peak "$O/smi-$name.txt") GiB (nvidia-smi, 250 ms)"
}
serve plain none "${PLAIN[@]}"
serve served head "${SERVED[@]}"
card_identity_gate "$O/serve-plain.json" "$O/serve-served.json" 28 > "$O/identity.txt" 2>&1 || RC=1  # FILL IN: the count
note "$(cat "$O/identity.txt")"
ls -la "$O"
exit $RC
JOB

N=$(card_job_size "$PRE" "$BODY")
JOBSCRIPT="set -euo pipefail
$PRE
$(card_job_lib)
$BODY"
printf '%s\n' "$JOBSCRIPT" | bash -n && echo "DRY_RUN: job script parses, $N bytes; nothing launched" >&2
grep -q -- '--bin llvq\b' ops/Dockerfile.cuda && grep -q '/src/target/release/llvq\b' ops/Dockerfile.cuda \
  || { echo "DRY_RUN: llvq is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
python3 -I ops/check_image_lists.py
# The submission's arguments go through run.py's own refusals here (card_bench under DRY_RUN=1: flavor whitelist,
# compute capability, timeout). A copy launches with the same array, after card_image_is:
#   card_bench "${BENCH[@]}" "$PRE" "$(card_job_lib)" "$BODY"
# l4x1 or any card off run.py's whitelist needs --any-flavor in BENCH, or this dry run fails.
BENCH=(--image "hf.co/spaces/$SPACE" --flavor "$FLAVOR" --timeout "$TIMEOUT" --bucket "$BUCKET" --out-mount /out
  --name "$OUT_NAME${RETRY:+-r$RETRY}")
card_bench "${BENCH[@]}" "$PRE" "$(card_job_lib)" "$BODY"
exit 0
