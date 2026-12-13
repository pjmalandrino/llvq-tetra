#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: speculative sampling in `llvq serve` against one step a token, on one L40S
# (proofs/preregistration-inkling-sampling-2026-12-13.md, and its deviations
# proofs/preregistration-inkling-sampling-2026-12-13-ECARTS.md, which hold where the two differ).
#   Headline: three `llvq serve --local` runs, one after the other, all with int8 attention (`--attn-q8 on`): plain
#   (`--speculative off`), the head and DFlash2 (`--speculative on`, sampled answers by speculative sampling, the
#   default of `--speculative-sampling`). Every server names every form option on its command line (deviation D5), so
#   no arm depends on the image's defaults: the speculative ones `--spec-rows wide --device-pick on --spec-rule tuned
#   --speculative-sampling on --attn-q8 on --attn-window full`, the plain one `--speculative off --speculative-sampling
#   off --attn-q8 on --attn-window full`, and each local file names its `drafter`. Each answers on /api/chat: the greedy identity set (the six held-out prompts,
#   200 new tokens, round 0 then 3 rounds, and a second turn after each round 0 answer: 30 answers); the sampled timed
#   set at T = 1.0 top_p 1.0 then T = 0.7 top_p 0.9 (the seven prompts, the edit capped at 600 new tokens, round 0
#   then 3 timed rounds, a seed per request), a sampled second turn and a streamed sampled answer; the distribution set
#   (one chat prompt, 5 new tokens, T = 1.0, seeds 0 to 299). The card's memory polled every 250 ms. The server's log
#   line of each sampled answer gives its tokens a pass and its mean ln p.
#   Diagnostics: one inkrun process in the server's form (wide rows, device pick, TUNED), both drafters, arms plain, auto, auto-copy-gate+head and
#   their DFlash2 twins, one held-out prompt a kind, one timed round, greedy. Its plain answers are checked against the
#   plain server's (the cross-check gate).
#   The sampler's cost on the card's own CPU (deviation D2): the plain server's greedy answers against its sampled
#   ones on the six held-out prompts it answers both ways (200 new tokens, rounds 1 to 3), in milliseconds a token.
#   No request is added: the two sets were already in the job.
# FLAVOR=l40sx1. Duration, estimated: inputs 3 min, oracle 0.5, plain server 6.5 (7.3 before the sort-free sampler),
# head 5.5, DFlash2 5, inkrun 3: about 25 minutes, 21 to 36; $0.75 at 1.80 $/h. Caps: about 40 minutes ($1.20) when
# the servers start; timeout 50 min (at most $1.50).
#
# DFlash2's weights are read from the bucket, where the DFlash2 card job put them (its header has the command).
#
#   DRY_RUN=1 bash ops/jobs/inkling-sampling.sh             parses the job script, launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-sampling.sh  launches
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-sampling-2026-12-13.md)
FLAVOR=${FLAVOR:-l40sx1}
SPEC_ROUNDS=3
TUNED=5,0.8,0,0,8,0,0,0
MTP_SHA=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
MTP_BYTES=635801416
DFLASH2_SHA=217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee
DFLASH2_BYTES=989975616
# The job script travels as one argument, which Linux caps at 128 KiB: the embedded files go gzip -9n then base64.
pack() { gzip -9nc < "$1" | base64 | tr -d '\n'; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
SPEC_PROMPTS_GZ=$(pack ops/inkling/spec-prompts-heldout-2026-12-12.json)
SPEC_PROMPTS_SHA=$(sha ops/inkling/spec-prompts-heldout-2026-12-12.json)
SERVE_PROMPTS_GZ=$(pack ops/inkling/serve-prompts-perf-2026-12-13.json)
SERVE_PROMPTS_SHA=$(sha ops/inkling/serve-prompts-perf-2026-12-13.json)
MTP_CONFIG_GZ=$(pack ops/inkling/mtp-config-2026-12-11.json)
MTP_CONFIG_SHA=$(sha ops/inkling/mtp-config-2026-12-11.json)
DFLASH2_CONFIG_GZ=$(pack ops/inkling/dflash2-config-4f9088ea.json)
DFLASH2_CONFIG_SHA=$(sha ops/inkling/dflash2-config-4f9088ea.json)
[ "$DFLASH2_CONFIG_SHA" = d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa ] \
  || { echo "refused: ops/inkling/dflash2-config-4f9088ea.json is not the publisher's config.json at 4f9088ea" >&2; exit 1; }
UNEMBED_TABLE_SHA=cb26ce0c6145d35db52886b378185910b4adaf3de8024cb28e1e6f0062abcbb7
EMBED_TABLE_SHA=b7e9979f589a8a845215eeb8fecf5ed5a22e7685072b7bbdbddd45fee0bc027e
TOKENIZER_SHA=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
OUT_NAME=inkling-sampling-$FLAVOR-2026-12-13
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l40sx1 ] || { echo "refused: FLAVOR=$FLAVOR; the prereg names an L40S" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-50m}
# caps in minutes: the inkrun diagnostics, one server's requests (about 1.2 to 1.6 times the estimate)
CAPS="5 8"
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280

if [ "$DRY" != 1 ]; then
  card_prereg_committed "${PREREGS[@]}"
  LS=$(hf buckets ls -R "hf://buckets/$BUCKET/${IN#/out/}/" 2>/dev/null || true)
  for f in config.json model.safetensors tokens.json codes.sha256 tokenizer.json mtp/mtp.safetensors dflash2/model.safetensors; do
    echo "$LS" | grep -q "/$f\$" || { echo "refused: $f absent from ${IN#/out/}/" >&2; exit 1; }
  done
  echo "$LS" | awk -v n=/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$TEXTONLY_BYTES" || { echo "refused: model.safetensors is not $TEXTONLY_BYTES B in the bucket" >&2; exit 1; }
  echo "$LS" | awk -v n=/dflash2/model.safetensors 'substr($NF, length($NF) - length(n) + 1) == n {print $1}' \
    | grep -qx "$DFLASH2_BYTES" || { echo "refused: dflash2/model.safetensors is not $DFLASH2_BYTES B in the bucket (the upload command is in inkling-dflash2.sh's header)" >&2; exit 1; }
  NT=$(hf buckets ls "hf://buckets/$BUCKET/${IN#/out/}/layers/" 2>/dev/null | grep -c '/L[0-9][0-9]\.tar$' || true)
  [ "$NT" = "$LAYERS" ] || { echo "refused: $NT layer archives in the bucket, $LAYERS expected" >&2; exit 1; }
  card_bucket_has "$BUCKET" "${IN#/out/}" tables/unembed.q4g64.llvqraw tables/embed.q4g64.llvqraw
  card_out_is_new "$BUCKET" "${O#/out/}"
  IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of speculative sampling>}
  card_image_is "$SPACE" "$IMAGE_SHA"
  echo "bucket inputs present; image $IMAGE_SHA"
fi

PRE=$(printf 'SPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nDFLASH2_CONFIG_GZ=%q\nDFLASH2_CONFIG_SHA=%q\nCAPS=%q\nSPEC_ROUNDS=%q\nTUNED=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nDFLASH2_SHA=%q\nDFLASH2_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nTOKENS_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$DFLASH2_CONFIG_GZ" "$DFLASH2_CONFIG_SHA" "$CAPS" "$SPEC_ROUNDS" "$TUNED" "$MTP_SHA" "$MTP_BYTES" "$DFLASH2_SHA" "$DFLASH2_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$TOKENS_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES")

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in inkrun llvq oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
llvq serve --help 2>&1 | grep -q -- '--attn-q8' || { echo 'STOP: this llvq has no --attn-q8' >&2; exit 1; }
grep -a -q 'drafter dflash2' "$(command -v llvq)" || { echo 'STOP: this llvq has no DFlash2 drafter' >&2; exit 1; }
grep -a -q 'DFlash2 weights missing' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no DFlash2 (built before the port)' >&2; exit 1; }
grep -a -q -- '--drafter head|dflash2|head,dflash2' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no --drafter' >&2; exit 1; }
H=$(llvq serve --help 2>&1)
for o in --speculative-sampling --spec-rows --device-pick --spec-rule; do
  echo "$H" | grep -q -- "$o" || { echo "STOP: this llvq has no $o" >&2; exit 1; }
done
grep -a -q 'steady_plain' "$(command -v inkrun)" || { echo 'STOP: this inkrun has no steady_plain (built before 905f27b3)' >&2; exit 1; }
grep -a -q 'speculative sampling: ' "$(command -v llvq)" && grep -a -q 'plain sampling: ' "$(command -v llvq)" \
  || { echo 'STOP: this llvq logs no sampled answer (built before speculative sampling)' >&2; exit 1; }
grep -a -q 'a head value is the weight of a head token' "$(command -v llvq)" \
  || { echo 'STOP: this llvq sorts the whole row to sample (built before llvq-llm/src/nucleus.rs)' >&2; exit 1; }
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version --format=csv,noheader | tee "$O/gpu-before.txt"
grep -q 'L40S' "$O/gpu-before.txt" || { echo 'STOP: not an L40S' >&2; exit 1; }
df -h "${SCRATCH:-/scratch}" /tmp | tee "$O/disk.txt"
echo '== control 1: oracle on this backend =='
timeout 5m oracle Qwen/Qwen3-0.6B 64 cuda 2>&1 | tee "$O/oracle.txt" | tail -2
grep -q MATCH "$O/oracle.txt"
echo '== control 2: inputs to local disk, at their pins =='
L=${SCRATCH:-/scratch}/inkling
mkdir -p "$L/layers" "$L/tables"
date -u | tee "$O/clock.txt"
cp "$IN/config.json" "$IN/model.safetensors" "$IN/tokens.json" "$IN/codes.sha256" "$IN/tokenizer.json" "$L/"
test "$(stat -c %s "$L/model.safetensors")" = "$TEXTONLY_BYTES"
for i in $(seq 0 $((LAYERS - 1))); do tar -xf "$IN/layers/L$(printf %02d "$i").tar" -C "$L/layers"; done
test "$(sha256sum "$L/config.json" | cut -d' ' -f1)" = "$CONFIG_SHA"
test "$(sha256sum "$L/model.safetensors" | cut -d' ' -f1)" = "$TEXTONLY_SHA"
test "$(sha256sum "$L/tokens.json" | cut -d' ' -f1)" = "$TOKENS_SHA"
test "$(sha256sum "$L/codes.sha256" | cut -d' ' -f1)" = "$MANIFEST_SHA"
test "$(sha256sum "$L/tokenizer.json" | cut -d' ' -f1)" = "$TOKENIZER_SHA"
(cd "$L/layers" && sha256sum --quiet -c ../codes.sha256) 2>&1 | tee "$O/codes-check.txt"
test "$(grep -c . "$L/codes.sha256")" = "$((LAYERS * 129))"
cp "$IN/tables/unembed.q4g64.llvqraw" "$IN/tables/embed.q4g64.llvqraw" "$L/tables/"
test "$(sha256sum "$L/tables/unembed.q4g64.llvqraw" | cut -d' ' -f1)" = "$UNEMBED_TABLE_SHA"
test "$(sha256sum "$L/tables/embed.q4g64.llvqraw" | cut -d' ' -f1)" = "$EMBED_TABLE_SHA"
cp "$IN/mtp/mtp.safetensors" "$L/mtp.safetensors"
test "$(stat -c %s "$L/mtp.safetensors")" = "$MTP_BYTES"
test "$(sha256sum "$L/mtp.safetensors" | cut -d' ' -f1)" = "$MTP_SHA"
unpack() { printf '%s' "$1" | base64 -d | gunzip > "$2"; test "$(sha256sum "$2" | cut -d' ' -f1)" = "$3"; }
unpack "$SPEC_PROMPTS_GZ" "$L/spec-prompts.json" "$SPEC_PROMPTS_SHA"
unpack "$SERVE_PROMPTS_GZ" "$L/serve-prompts.json" "$SERVE_PROMPTS_SHA"
mkdir -p "$L/dflash2"
unpack "$DFLASH2_CONFIG_GZ" "$L/dflash2/config.json" "$DFLASH2_CONFIG_SHA"
cp "$IN/dflash2/model.safetensors" "$L/dflash2/model.safetensors"
test "$(stat -c %s "$L/dflash2/model.safetensors")" = "$DFLASH2_BYTES"
test "$(sha256sum "$L/dflash2/model.safetensors" | cut -d' ' -f1)" = "$DFLASH2_SHA"
unpack "$MTP_CONFIG_GZ" "$L/mtp-config.json" "$MTP_CONFIG_SHA"
sha256sum "$L/config.json" "$L/model.safetensors" "$L/tokens.json" "$L/codes.sha256" "$L/tokenizer.json" \
  "$L/tables/unembed.q4g64.llvqraw" "$L/tables/embed.q4g64.llvqraw" "$L/mtp.safetensors" \
  "$L/spec-prompts.json" "$L/serve-prompts.json" "$L/mtp-config.json" "$L/dflash2/config.json" \
  "$L/dflash2/model.safetensors" | tee "$O/files.sha256"
date -u | tee -a "$O/clock.txt"
RC=0
read -r CAP_HELD CAP_SERVE <<< "$CAPS"
note() { echo "$*" | tee -a "$O/summary.txt"; }


# ---------------------------------------------------------------- headline: three servers, plain / head / dflash2, int8 attention
cat > "$O/client.py" <<'PY'
"""client.py HOST MODEL PROMPTS ROUNDS OUT: the greedy identity set, the sampled timed set at two temperatures, a
sampled second turn and stream, the distribution set. Every request at a temperature above zero is listed in order in
OUT's `sampled` field: the server logs one line for each, in the same order."""
import json, sys, time, urllib.request
host, model, prompts, rounds, out = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5]
TEMPS = [(1.0, 1.0), (0.7, 0.9)]
SAMPLED_EDIT_MAX = 600
def chat(messages, n, temp=0.0, top_p=None, seed=None, stream=False):
    opts = {"temperature": temp, "num_predict": n}
    if top_p is not None:
        opts["top_p"] = top_p
    if seed is not None:
        opts["seed"] = seed
    body = {"model": model, "messages": messages, "think": True, "stream": stream, "keep_alive": -1, "options": opts}
    rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(rq, timeout=900) as r:
        if not stream:
            a = json.load(r)
            a["wall_s"] = time.time() - t0
            return a
        chunks, content, thinking, last = 0, "", "", None
        for line in r:
            if not line.strip():
                continue
            x = json.loads(line)
            m = x.get("message") or {}
            if m.get("content") or m.get("thinking"):
                chunks += 1
            content += m.get("content") or ""
            thinking += m.get("thinking") or ""
            last = x
        last["message"] = {"role": "assistant", "content": content, "thinking": thinking}
        last["chunks"] = chunks
        last["wall_s"] = time.time() - t0
        return last
res, sampled = [], []
def rec(a, r, p, what, temp=0.0, top_p=None, seed=None):
    m = a.get("message") or {}
    x = {"round": r, "id": p["id"], "kind": p["kind"], "what": what, "temp": temp, "top_p": top_p, "seed": seed,
         "content": m.get("content", ""), "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"),
         "eval_duration": a.get("eval_duration"), "prompt_eval_count": a.get("prompt_eval_count"),
         "done_reason": a.get("done_reason"), "chunks": a.get("chunks"), "wall_s": a["wall_s"]}
    res.append(x)
    if temp > 0:
        sampled.append(len(res) - 1)
    return x
held = [p for p in prompts if p["kind"] != "edit"]
# 1. The greedy identity set: 6 prompts x 4 rounds, and a second turn after each round 0 answer.
for r in range(rounds + 1):
    for p in held:
        x = rec(chat([{"role": "user", "content": p["text"]}], p["max_new"]), r, p, "greedy")
        print(f"greedy round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
        if r == 0:
            two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": x["content"]},
                   {"role": "user", "content": "Say it again in fewer words."}]
            rec(chat(two, 200), 0, p, "greedy second turn")
# 2. The sampled timed set, a seed per request.
for ti, (temp, top_p) in enumerate(TEMPS):
    for r in range(rounds + 1):
        for pi, p in enumerate(prompts):
            n = SAMPLED_EDIT_MAX if p["kind"] == "edit" else p["max_new"]
            seed = 1000 * ti + 100 * r + pi
            x = rec(chat([{"role": "user", "content": p["text"]}], n, temp, top_p, seed), r, p, "sampled", temp, top_p, seed)
            print(f"T {temp} round {r} {p['id']}: {x['eval_count']} tokens in {(x['eval_duration'] or 0) / 1e9:.3f} s, {x['done_reason']}", flush=True)
p = held[0]
first = next(x for x in res if x["what"] == "sampled" and x["temp"] == 1.0 and x["round"] == 0 and x["id"] == p["id"])
two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": first["content"]}, {"role": "user", "content": "Say it again in fewer words."}]
rec(chat(two, 200, 1.0, 1.0, 7), 0, p, "sampled second turn", 1.0, 1.0, 7)
q = next(x for x in prompts if x["kind"] == "reasoning")
rec(chat([{"role": "user", "content": q["text"]}], q["max_new"], 1.0, 1.0, 8, stream=True), 0, q, "sampled stream", 1.0, 1.0, 8)
# 3. The distribution set: one chat prompt, 5 tokens, 300 seeds.
d = next(x for x in prompts if x["id"] == "mtbench-084")
for seed in range(300):
    rec(chat([{"role": "user", "content": d["text"]}], 5, 1.0, 1.0, seed), 0, d, "distribution", 1.0, 1.0, seed)
print(f"distribution set: 300 answers", flush=True)
json.dump({"answers": res, "sampled": sampled}, open(out, "w"), indent=1)
PY
serve() {
  local name=$1 drafter=$2; shift 2
  local home="$L/home-$name"
  mkdir -p "$home"
  python3 - "$L" "$drafter" <<'PY'
import json, sys
d, drafter = sys.argv[1], sys.argv[2]
f = {"name": "inkling2-mini:sampling", "family": "inkling2", "config": "config.json", "checkpoint": "model.safetensors",
     "layers": "layers", "tokenizer": "tokenizer.json", "tables": "tables", "context": 32768,
     "mtp": "mtp.safetensors", "mtp_config": "mtp-config.json",
     "dflash2": "dflash2/model.safetensors", "dflash2_config": "dflash2/config.json"}
f["drafter"] = drafter
json.dump(f, open(f"{d}/inkling.json", "w"), indent=1)
PY
  cp "$L/inkling.json" "$O/inkling-$name.json"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$O/smi-$name.txt" &
  local smi=$!
  env LLVQ_HOME="$home" LLVQ_HOST=127.0.0.1:11435 LLVQ_KEEP_ALIVE=-1 \
    llvq serve --local "$L/inkling.json" "$@" > "$O/server-$name.log" 2>&1 &
  local srv=$!
  local up=0
  for _ in $(seq 1 60); do
    if curl -sS --max-time 2 http://127.0.0.1:11435/api/version > /dev/null 2>&1; then up=1; break; fi
    kill -0 "$srv" 2>/dev/null || break
    sleep 1
  done
  if [ "$up" = 1 ]; then
    local t0
    t0=$(date +%s.%N)
    curl -sS --max-time 120 -H 'Content-Type: application/json' \
      --data-binary '{"model": "inkling2-mini:sampling", "messages": [], "stream": false, "keep_alive": -1}' \
      http://127.0.0.1:11435/api/chat > "$O/load-$name.json" 2>&1 || true
    echo "server $name: loaded in $(python3 -c "import time; print(round(time.time() - $t0, 1))") s" | tee -a "$O/summary.txt"
    set +e
    timeout "${CAP_SERVE}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:sampling "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" > "$O/client-$name.txt" 2>&1
    local r=$?
    set -e
    tail -3 "$O/client-$name.txt"
    echo "server $name: client exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
    [ "$r" = 0 ] || RC=$r
  else
    echo "server $name: did not answer /api/version within 60 s" | tee -a "$O/summary.txt"
    tail -20 "$O/server-$name.log"
    RC=1
  fi
  kill "$srv" 2>/dev/null || true
  wait "$srv" 2>/dev/null || true
  kill "$smi" 2>/dev/null || true
  wait "$smi" 2>/dev/null || true
}
# Every form option named (deviation D5). The plain server takes no rows option: `llvq serve` refuses them with
# `--speculative off`. The device pick serves the greedy identity set; a sampled answer never runs under it.
ATTN=(--attn-q8 on --attn-window full)
SPEC=(--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned)
serve plain head --speculative off --speculative-sampling off "${ATTN[@]}"
serve head head "${SPEC[@]}" "${ATTN[@]}"
serve dflash2 dflash2 "${SPEC[@]}" "${ATTN[@]}"
# The served-form guard: each speculative server's load line names its form, beside the int8 attention.
WANT='auto rule TUNED (5,0.8,0,0,8,0,0,0), sources copy-gate+head, rows kernels wide, greedy picks on the card (sampled answers on the host)'
for n in head dflash2; do
  if grep -q 'attention: int8 g64' "$O/server-$n.log" \
    && grep -F 'speculative: on for greedy answers and for sampled answers (speculative sampling), drafter ' "$O/server-$n.log" | grep -q -F -- "$WANT"; then
    note "server $n: served-form guard passes"
  else
    note "server $n: served-form guard FAILS (want: $WANT)"; RC=1
  fi
done
grep -q 'attention: int8 g64' "$O/server-plain.log" && note "server plain: int8 attention" \
  || { note "server plain: served-form guard FAILS (no int8 attention)"; RC=1; }
grep -q 'speculative: on' "$O/server-head.log" && ! grep -q 'drafter dflash2' "$O/server-head.log" \
  && note "server head: its log names the head" || { note "server head: NOT the head's speculative line"; RC=1; }
grep -q 'speculative: on.*drafter dflash2' "$O/server-dflash2.log" && note "server dflash2: its log names DFlash2" \
  || { note "server dflash2: NO DFlash2 line in its log"; RC=1; }
grep -q 'speculative: on' "$O/server-plain.log" && { note "server plain: a speculative line in its log"; RC=1; } || true
for n in head dflash2; do
  grep -q 'speculative sampling refuses' "$O/server-$n.log" && { note "server $n: a sampled request was refused the speculative path"; RC=1; } || true
done
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- diagnostics: inkrun in the server's form, greedy
run() {
  local arm=$1 cap=$2; shift 2
  echo "== inkrun $arm ($*) =="
  set +e
  timeout "${cap}m" inkrun --config "$L/config.json" --checkpoint "$L/model.safetensors" --layers "$L/layers" \
    --device cuda --require-layers "$LAYERS" --moe four --glue fused --attn fused+scores --attn-q8 on \
    --head int4 --head-table "$L/tables/unembed.q4g64.llvqraw" --embed-tables "$L/tables" \
    --moe-rows batch --attn-bias device \
    --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128 \
    --tokens "$L/tokens.json" --mtp "$L/mtp.safetensors" --mtp-config "$L/mtp-config.json" \
    --drafter head,dflash2 --dflash2 "$L/dflash2" --spec-tokenizer "$L/tokenizer.json" \
    --spec-moe wide --spec-k auto --spec-auto "$TUNED" --device-pick on --spec-draft copy-gate+head --draft-path fused \
    --spec 1 "$@" \
    --out "$O/inkrun-$arm.json" > "$O/inkrun-$arm.txt" 2>&1
  local r=$?
  set -e
  tail -3 "$O/inkrun-$arm.txt"
  echo "inkrun $arm exit $r ($(date -u +%H:%M:%S))" | tee -a "$O/summary.txt"
  [ "$r" = 0 ] || RC=$r
}
run held "$CAP_HELD" --spec-prompts "$L/spec-prompts.json" --spec-per-kind 1 --spec-max-new 200
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee "$O/gpu-after.txt"
date -u | tee -a "$O/clock.txt"

# ---------------------------------------------------------------- the readings, by the prereg's rules
python3 - "$O" <<'PY' | tee -a "$O/summary.txt"
import json, math, os, re, statistics, sys
o = sys.argv[1]
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
NAMES = ("plain", "head", "dflash2")
S = {n: load(f"serve-{n}.json") for n in NAMES}
A = {n: (S[n] or {}).get("answers", []) for n in NAMES}
def crit(df, z):
    # the chi-square quantile of df degrees of freedom at the upper tail of z (Wilson-Hilferty)
    a = 2.0 / (9.0 * df)
    return df * (1.0 - a + z * math.sqrt(a)) ** 3
Z_1E3 = 3.090232
# The server's log line of every sampled answer, in request order.
LINE = re.compile(r"llvq: (plain|speculative) sampling: (\d+) (?:picks|tokens in (\d+) passes \([\d.]+ a pass\), (\d+) drafts verified, (\d+) accepted, copies (\d+) of (\d+)),.*?mean ln p (-?[\d.]+|NaN|-?inf) over (\d+) tokens")
def lines(n):
    p = os.path.join(o, f"server-{n}.log")
    out = []
    for l in (open(p, errors="replace") if os.path.exists(p) else []):
        m = LINE.search(l)
        if m:
            out.append(m.groups())
    return out
info = {}
ok_lines = True
for n in NAMES:
    if not S[n]:
        continue
    L = lines(n)
    idx = S[n]["sampled"]
    if len(L) != len(idx) or any(g[0] != ("plain" if n == "plain" else "speculative") for g in L):
        print(f"   server {n}: {len(L)} sampled log lines for {len(idx)} sampled requests, or a line of the wrong path: the log is not read")
        ok_lines = False
        continue
    for i, g in zip(idx, L):
        info[(n, i)] = g
gate = ok_lines and all(S[n] for n in NAMES)
print("== quality gate 1: greedy identity, each speculative server against plain (30 answers)")
key = lambda x: (x["round"], x["id"], x["what"])
FIELDS = ("content", "thinking", "eval_count", "done_reason")
greedy = lambda n: {key(x): x for x in A[n] if x["what"].startswith("greedy")}
for n in ("head", "dflash2"):
    P, X = greedy("plain"), greedy(n)
    k = sum(1 for q in P if q in X and all(P[q][f] == X[q][f] for f in FIELDS))
    gate = gate and k == len(P) == 30
    print(f"   {n}: {k} of {len(P)} answers equal (text, reasoning, eval_count, done_reason)")
print("== quality gate 2: distribution of the first 5 tokens' text, two-sample chi-square at 1e-3, 300 against 300")
def cells(n):
    c = {}
    for x in A[n]:
        if x["what"] == "distribution":
            t = x["thinking"] + "\x00" + x["content"]
            c[t] = c.get(t, 0) + 1
    return c
dist_ok = {}
for n in ("head", "dflash2"):
    a, b = cells("plain"), cells(n)
    na, nb = sum(a.values()), sum(b.values())
    keys = set(a) | set(b)
    big = [k for k in keys if a.get(k, 0) + b.get(k, 0) >= 10]
    rows = [(a.get(k, 0), b.get(k, 0)) for k in big]
    rest = (na - sum(r[0] for r in rows), nb - sum(r[1] for r in rows))
    if rest[0] + rest[1] > 0:
        rows.append(rest)
    if len(rows) < 2 or na == 0 or nb == 0:
        print(f"   {n}: {len(rows)} cell(s), {na} and {nb} answers: no test")
        dist_ok[n] = False
        continue
    x2 = 0.0
    for ca, cb in rows:
        tot = ca + cb
        for c, nn in ((ca, na), (cb, nb)):
            e = tot * nn / (na + nb)
            x2 += (c - e) ** 2 / e
    df = len(rows) - 1
    k = crit(df, Z_1E3)
    dist_ok[n] = x2 < k
    print(f"   {n}: chi2 {x2:.1f} on {df} df against {k:.1f} ({len(big)} texts of 10 or more, {len(keys)} distinct): {'PASSES' if x2 < k else 'FAILS'}")
gate = gate and all(dist_ok.get(n, False) for n in ("head", "dflash2"))
print("== quality gate 3: mean ln p of the timed sampled answers, speculative minus plain within 3 standard errors (Welch)")
def lps(n, temp):
    v = []
    for i, x in enumerate(A[n]):
        g = info.get((n, i))
        if x["what"] == "sampled" and x["temp"] == temp and g and int(g[-1]) > 0:
            v.append(float(g[-2]))
    return v
for n in ("head", "dflash2"):
    for temp in (1.0, 0.7):
        a, b = lps("plain", temp), lps(n, temp)
        if len(a) < 2 or len(b) < 2:
            print(f"   {n} T {temp}: too few answers ({len(a)}, {len(b)})")
            gate = False
            continue
        se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
        d = statistics.mean(b) - statistics.mean(a)
        ok = abs(d) <= 3 * se
        gate = gate and ok
        print(f"   {n} T {temp}: plain {statistics.mean(a):.4f}, {n} {statistics.mean(b):.4f}, difference {d:+.4f}, 3 SE {3 * se:.4f}: {'PASSES' if ok else 'FAILS'}")
print("== behaviour: the sampled stream and the second turn")
for n in NAMES:
    st = [x for x in A[n] if x["what"] == "sampled stream"]
    tw = [x for x in A[n] if x["what"] == "sampled second turn"]
    if st and tw:
        print(f"   {n}: stream {st[0]['eval_count']} tokens in {st[0]['chunks']} chunks, {st[0]['done_reason']}; second turn {tw[0]['eval_count']} tokens, {tw[0]['done_reason']}")
print(f"== quality gates: {'PASS' if gate else 'FAIL'}")
print("== headline, the servers (measured): tok/s = eval_count / eval_duration summed over a kind's prompts, a round")
def rate(n, temp, kind, r):
    xs = [x for x in A[n] if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind and x["round"] == r]
    s = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / s if s > 0 else 0.0
ratios = {}
kinds = sorted({x["kind"] for x in A["plain"]}) if A["plain"] else []
for temp in (1.0, 0.7):
    for kind in kinds:
        rp = [rate("plain", temp, kind, r) for r in (1, 2, 3)]
        line = f"   T {temp} {kind:9s} plain {med(rp):7.2f} [{min(rp):.2f}, {max(rp):.2f}]"
        for n in ("head", "dflash2"):
            rx = [rate(n, temp, kind, r) for r in (1, 2, 3)]
            q = [b / a if a > 0 else 0.0 for a, b in zip(rp, rx)]
            ratios[(n, temp, kind)] = med(q)
            line += f"  {n} {med(rx):7.2f} x{med(q):.3f} [{min(q):.3f}, {max(q):.3f}]"
        print(line)
print("== the sampler's cost on the card's CPU (measured): the plain server, greedy against sampled, the six held-out prompts")
def ms_tok(what, temp, r):
    xs = [x for x in A["plain"] if x["what"] == what and x["temp"] == temp and x["round"] == r and x["kind"] != "edit"]
    c = sum(x["eval_count"] or 0 for x in xs)
    return sum(x["eval_duration"] or 0 for x in xs) / 1e6 / c if c else float("nan")
if A["plain"]:
    g = [ms_tok("greedy", 0.0, r) for r in (1, 2, 3)]
    print(f"   greedy {med(g):.3f} ms a token [{min(g):.3f}, {max(g):.3f}]")
    for temp in (1.0, 0.7):
        sm = [ms_tok("sampled", temp, r) for r in (1, 2, 3)]
        dd = [b - a for a, b in zip(g, sm)]
        print(f"   T {temp}: sampled {med(sm):.3f} ms a token [{min(sm):.3f}, {max(sm):.3f}], sampled minus greedy {med(dd):+.3f} [{min(dd):+.3f}, {max(dd):+.3f}] round by round (the sampler's host work less the greedy pick's argmax)")
print("== tokens a pass and drafts accepted a pass, from the server's log (every pass counted)")
for n in ("head", "dflash2"):
    for temp in (1.0, 0.7):
        for kind in kinds:
            g = [info[(n, i)] for i, x in enumerate(A[n]) if x["what"] == "sampled" and x["temp"] == temp and x["kind"] == kind and (n, i) in info]
            tok = sum(int(x[1]) for x in g)
            passes = sum(int(x[2]) for x in g)
            acc = sum(int(x[4]) for x in g)
            drafted = sum(int(x[3]) for x in g)
            if passes:
                print(f"   {n} T {temp} {kind:9s} {(tok - len(g)) / passes:.3f} tokens a pass, {acc / passes:.3f} accepted a pass, {acc} of {drafted} drafts accepted, copies {sum(int(x[5]) for x in g)} of {sum(int(x[6]) for x in g)}")
peaks = {}
for n in NAMES:
    pth = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(pth) if l.strip().isdigit()] if os.path.exists(pth) else []
    peaks[n] = max(v) / 1024 if v else 0.0
    print(f"   memory used at the peak, server {n}: {peaks[n]:.2f} GiB (nvidia-smi, 250 ms)")
print("== diagnostics, inkrun in the server's form, greedy (measured)")
I = load("inkrun-held.json")
cross = 0
if I:
    print(f"   gate {'PASSES' if I['gate_identical'] else 'FAILS'} ({len(I['mismatches'])} mismatches), arms {I['arms']}")
    for kind, per in sorted((I.get("summary") or {}).items()):
        if not isinstance(per, dict):
            continue
        for arm, x in per.items():
            if not isinstance(x, dict) or "tok_per_s_median" not in x:
                continue
            print(f"   {kind:9s} {arm:24s} {x['tok_per_s_median']:7.2f} tok/s  {x.get('tokens_per_pass', 0):.2f} tokens a pass")
    flat = lambda t: "".join(t.split())
    srv = {x["id"]: x for x in A["plain"] if x["round"] == 0 and x["what"] == "greedy"}
    for x in I["runs"]:
        if x["round"] != 0 or x["arm"] != "plain" or x["id"] not in srv:
            continue
        s = srv[x["id"]]
        ok = x.get("text") is not None and len(x["token_ids"]) == s["eval_count"] and flat(x["text"]) == flat(s["thinking"] + s["content"])
        cross += ok
        print(f"   cross-check {x['id']}: inkrun plain {len(x['token_ids'])} tokens, server plain {s['eval_count']}: {'the same answer' if ok else 'DIFFERENT'}")
print(f"== cross-check: {cross} prompt(s) where inkrun's plain answer is the plain server's" + ("" if cross else ": NO inkrun figure of this job is read"))
need = {"reasoning": 1.10, "code": 1.10, "chat": 0.95, "edit": 0.95}
for n in ("head", "dflash2"):
    miss = [(t, k) for t in (1.0, 0.7) for k, th in need.items() if ratios.get((n, t, k), 0) < th]
    keep = gate and not miss and 0 < peaks.get(n, 0) < 14.9
    v = "KEEP (on by default for this drafter)" if keep else "OFF (--speculative-sampling off by default for this drafter)"
    if miss:
        v += f" (short: {miss})"
    if not gate:
        v += " (a quality gate failed, or a server or its log could not be read)"
    print(f"== rule, {n}: {v}")
PY
ls -la "$O"
exit $RC
JOB

if [ "$DRY" = 1 ]; then
  JOBSCRIPT="set -euo pipefail
$PRE
$BODY"
  if [ "${PRINT_JOB:-0}" = 1 ]; then printf '%s\n' "$JOBSCRIPT"; exit 0; fi
  printf '%s\n' "$JOBSCRIPT" | bash -n && echo "DRY_RUN: job script parses; nothing launched" >&2
  N=$(printf '%s\n' "$JOBSCRIPT" | wc -c | tr -d ' ')
  [ "$N" -le 120000 ] || { echo "DRY_RUN: the job script is $N bytes; one argument holds 128 KiB on Linux, refused over 120000" >&2; exit 1; }
  echo "DRY_RUN: job script $N bytes" >&2
  for P in "${PREREGS[@]}"; do test -f "$P" || { echo "DRY_RUN: $P missing" >&2; exit 1; }; done
  for b in inkrun llvq; do
    grep -q -- "--bin $b\b" ops/Dockerfile.cuda && grep -q "/src/target/release/$b\b" ops/Dockerfile.cuda \
      || { echo "DRY_RUN: $b is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  done
  python3 -I ops/check_image_lists.py
  exit 0
fi

# The servers are read against each other, on a pinned flavor; inkrun against its own arms, on a pinned flavor.
uv run ops/run.py bench \
  --image hf.co/spaces/$SPACE \
  --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  --bucket "$BUCKET" --out-mount /out \
  --name "inkling-sampling-$FLAVOR${RETRY:+-r$RETRY}" \
  "$PRE" "$BODY"
