#!/usr/bin/env bash
# Inkling 2 Mini on CUDA: where the night of 2026-12-13 arrived on the L4, against where it started (job
# 6b1f1d9483f78225c4a36194, ops/jobs/inkling-l4-base.sh), on one L4
# (proofs/preregistration-inkling-l4-arrival-2026-12-14.md). Built from ops/jobs/inkling-l4-base.sh. No keep rule:
# each lever has its own job; this one reads their sum.
#   Servers: `llvq serve --local` runs, one after the other, every option named:
#     plain  `--speculative off`, int8 attention (the base job's plain server);
#     a0     last night's served default, the base job's s arm, every option of the night named at its old value
#            (commit per ring, packs kept, 8 rows, chain glue, today's attention and experts kernels, the host's q
#            and p, the target's sampled cost table);
#     a1     a0 with every bit-identical lever on: `--fused-commit on`, `--attn-quad on`, `--experts-lead on` unless
#            EXPERTS_LEAD=off, `--rows-max 16` only with ROWS16=on (llvq refuses it beside the two kernel levers);
#     b2     a1 with `--sampled-head-q card`, sampled set only, unless B2=off.
#   plain, a0 and a1 answer the base job's sets: the six held-out prompts at temperature 0 (30 answers), the
#   TypeScript edit uncapped, then the seven prompts at T 1.0 (a seed a request). a0 and a1 are also the sampled arms
#   B0 and B1. Gates: a0 and a1 against plain, 30 of 30 each; a1 against a0, every greedy and edit answer; B1 against
#   B0, every sampled answer seed for seed (the levers are bit-identical); the load lines against the flags; the
#   bench-equals-server cross-check (`inkrun --spec`).
# FLAVOR=l4x1. Duration, estimated (prereg): inputs 4 min, oracle 0.5, plain 10.6, a0 7.3, a1 7, b2 3, spec 3.5,
# starts 2: about 38 minutes, 31 to 45; $0.51 at 0.80 $/h. Timeout 55 min (at most $0.73).
#
#   DRY_RUN=1 bash ops/jobs/inkling-l4-arrival.sh             every preflight that can run off the card, for real:
#       the prereg committed, the bucket's inputs and the output directory, every `inkrun` and `llvq serve` line of
#       the job through the binaries' own parsers (`--check-args`, debug builds of this tree), `ops/run.py bench
#       --check` on the submission's arguments, the job script parsed; launches nothing
#   IMAGE_SHA=<space sha> bash ops/jobs/inkling-l4-arrival.sh  launches
#   EXPERTS_LEAD=off   drops `--experts-lead on` from a1 and b2 (its own job did not pass its identity gates)
#   ROWS16=on          adds `--rows-max 16` to a1 (only once the fixed rows16 branch is merged; refused by llvq while
#                      `--attn-quad on` or `--experts-lead on` is in the arm)
#   B2=off             drops the b2 server
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
. ops/jobs/lib-card.sh

PREREGS=(proofs/preregistration-inkling-l4-arrival-2026-12-14.md)
FLAVOR=${FLAVOR:-l4x1}
EXPERTS_LEAD=${EXPERTS_LEAD:-on}
ROWS16=${ROWS16:-off}
B2=${B2:-on}
case $EXPERTS_LEAD in on | off) ;; *) echo "refused: EXPERTS_LEAD=$EXPERTS_LEAD, on or off" >&2; exit 1 ;; esac
case $ROWS16 in on | off) ;; *) echo "refused: ROWS16=$ROWS16, on or off" >&2; exit 1 ;; esac
case $B2 in on | off) ;; *) echo "refused: B2=$B2, on or off" >&2; exit 1 ;; esac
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
OUT_NAME=inkling-l4-arrival-$FLAVOR-2026-12-14
IMAGE_SHA=${IMAGE_SHA:-}
BUCKET=Pier-Jean/jobs-artifacts
SPACE=Pier-Jean/llvq-runner-cuda
IN=/out/inkling2-mini-inputs-2026-11-22
O=/out/$OUT_NAME${RETRY:+-r$RETRY}
DRY=${DRY_RUN:-0}
[ "$FLAVOR" = l4x1 ] || { echo "refused: FLAVOR=$FLAVOR; this job reads the L4's arrival" >&2; exit 1; }
TIMEOUT=${TIMEOUT:-55m}
CAP_PLAIN=16              # minutes of the plain server's client (greedy, edit, sampled)
CAP_SERVED=12             # minutes of a speculative server's client
CAP_B2=6                  # minutes of b2's client (sampled only)
CAP_SPEC=7                # minutes of inkrun --spec
TOKENS_SHA=0f09e3e902b72965d8b2e146cda116b901273861a56ea13e2aeb5f886c216cdf
W0_SHA=89ea14b9f41b5c2b4b9aa9bb88929b4a3c0dfde763fe4f30ece25f2d7e400dfb
LAYERS=24
TEXTONLY_SHA=aaa23ae8b86c57c9198e102729cac6efcdb8fda2e42d4d8dd06bee50ce5576e8
CONFIG_SHA=3d271ca52a039a63a68758520c0a8279f1f861016b32e0112221486239baf5ff
MANIFEST_SHA=2d8d702ff0885dde9a46f3422d167ed13f65b1ea50892a9af2df0a4380cf5eb1
TEXTONLY_BYTES=3218968280
# The forms, every option named. The plain server takes no option of the loop: llvq serve refuses them with
# --speculative off. Every lever of the night is named in a0 at last night's value, so a0 is the base job's s arm
# whatever the branch serves by default today.
PLAIN=(--speculative off --speculative-sampling off --attn-q8 on --attn-window full --p1 none --glue-sums chain
  --attn-quad off --experts-lead off)
NIGHT=(--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on
  --attn-window full --p1 none --glue-sums chain --sampled-phases off --sampled-row-p host --sampled-draw host
  --sampled-costs card)
A0=("${NIGHT[@]}" --fused-commit off --fold-packs off --rows-max 8 --attn-quad off --experts-lead off --sampled-head-q host)
A1=("${NIGHT[@]}" --fused-commit on --fold-packs off --rows-max "$([ "$ROWS16" = on ] && echo 16 || echo 8)"
  --attn-quad on --experts-lead "$EXPERTS_LEAD" --sampled-head-q host)
B2A=("${NIGHT[@]}" --fused-commit on --fold-packs off --rows-max "$([ "$ROWS16" = on ] && echo 16 || echo 8)"
  --attn-quad on --experts-lead "$EXPERTS_LEAD" --sampled-head-q card)
card_served_want none "${PLAIN[@]}" > /dev/null
for a in A0 A1 B2A; do eval "card_served_want head \"\${$a[@]}\"" > /dev/null; done
# What the server's options line (`options: ...`, llvq-llm/src/inkling/options.rs `Resolved::line`) must say for each
# arm, beyond what card_served_guard reads: one text a line, "!" for a text it must not hold.
QUAD_LINE='attention kernels four rows a warp'
for t in "$QUAD_LINE" '"per slot"' '"lead"' 'sampled head q {}' 'commit {}'; do
  grep -q -F -- "$t" llvq-llm/src/inkling/options.rs || { echo "refused: '$t' is not in options.rs" >&2; exit 1; }
done
want_lines() {
  case $1 in
    a0) printf '%s\n' 'commit per ring, packs kept, rows max 8' 'experts per slot' "!$QUAD_LINE" 'sampled head q host' ;;
    a1 | b2)
      printf '%s\n' "commit fused, packs kept, rows max $([ "$ROWS16" = on ] && echo 16 || echo 8)" "$QUAD_LINE"
      if [ "$EXPERTS_LEAD" = on ]; then echo 'experts lead'; else echo 'experts per slot'; fi
      if [ "$1" = b2 ]; then echo 'sampled head q card'; else echo 'sampled head q host'; fi ;;
  esac
}
WANT_A0=$(want_lines a0)
WANT_A1=$(want_lines a1)
WANT_B2=$(want_lines b2)
# inkrun in the served form, int8 attention, for the cross-check only. @L@ is the card's local input directory.
INK=(--device cuda --require-layers 24 --moe four --glue fused --attn fused+scores --attn-q8 on --head int4
  --embed-tables @L@/tables --moe-rows batch --attn-bias device --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128)
IFS= read -r -d '' INKFN <<'FN' || true
# ink_argv L O NAME: ARGV, the whole inkrun line of run NAME, its inputs under L, its report under O.
ink_argv() {
  local l=$1 o=$2 n=$3 x
  case $n in
    spec) x=(--tokens @L@/tokens.json --mtp @L@/mtp.safetensors --mtp-config @L@/mtp-config.json
      --spec-tokenizer @L@/tokenizer.json --spec-prompts @L@/spec-prompts.json --spec 1 --spec-k auto --spec-moe wide
      --spec-draft copy-gate+head --draft-path fused --device-pick on --spec-per-kind 1 --spec-max-new 200) ;;
    *) echo "ink_argv: no run $n" >&2; return 1 ;;
  esac
  ARGV=(--config @L@/config.json --checkpoint @L@/model.safetensors --layers @L@/layers
    --head-table @L@/tables/unembed.q4g64.llvqraw "${INK[@]}" "${x[@]}" --out "$o/inkrun-$n.json")
  ARGV=("${ARGV[@]//@L@/$l}")
}
INK_RUNS=(spec)
FN
eval "$INKFN"
for r in "${INK_RUNS[@]}"; do
  ink_argv /scratch/inkling "$O" "$r"
  card_inkrun_served "${ARGV[@]}"
done
# Where the night started: the base job's medians (tok/s, measured, docs/mesures/inkling-l4-base-2026-12-13.txt).
REFS='{"base_plain": {"reasoning": 41.59, "code": 41.83, "chat": 41.88, "edit": 37.35}, "base_s": {"reasoning": 62.23, "code": 57.13, "chat": 46.54, "edit": 79.04}, "base_s_t1": {"reasoning": 55.85, "code": 48.72, "chat": 43.60, "edit": 59.54}}'
ARMS="plain a0 a1$([ "$B2" = on ] && echo ' b2')"
LEVERS="experts_lead=$EXPERTS_LEAD rows16=$ROWS16 b2=$B2"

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
echo "bucket inputs present, $NT layer archives; ${O#/out/}/ is new; arms $ARMS ($LEVERS)" >&2

if [ "$DRY" = 1 ]; then
  # Every command line of the job through the binaries' own parsers, built from this tree. The target directory may
  # be shared with other worktrees: the binaries are copied out the moment the build ends, and llvq's commit is checked.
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
  chk() {
    local name=$1 want=$2 line w
    shift 2
    line=$("$BIN/llvq" serve --check-args cuda --local /scratch/inkling/inkling.json "$@")
    echo "DRY_RUN server $name: $line" >&2
    while IFS= read -r w; do
      [ -n "$w" ] || continue
      case $w in
        '!'*) case $line in *"${w#!}"*) echo "DRY_RUN: server $name's line holds '${w#!}'" >&2; exit 1 ;; esac ;;
        *) case $line in *"$w"*) ;; *) echo "DRY_RUN: server $name's line lacks '$w'" >&2; exit 1 ;; esac ;;
      esac
    done <<< "$want"
  }
  chk plain '' "${PLAIN[@]}"
  chk a0 "$WANT_A0" "${A0[@]}"
  chk a1 "$WANT_A1" "${A1[@]}"
  [ "$B2" = off ] || chk b2 "$WANT_B2" "${B2A[@]}"
fi

PRE=$(printf 'SPEC_PROMPTS_GZ=%q\nSPEC_PROMPTS_SHA=%q\nCAP_PLAIN=%q\nCAP_SERVED=%q\nCAP_B2=%q\nCAP_SPEC=%q\nTOKENS_SHA=%q\nW0_SHA=%q\nINK=(%s)\nSERVE_PROMPTS_GZ=%q\nSERVE_PROMPTS_SHA=%q\nMTP_CONFIG_GZ=%q\nMTP_CONFIG_SHA=%q\nSPEC_ROUNDS=%q\nMTP_SHA=%q\nMTP_BYTES=%q\nUNEMBED_TABLE_SHA=%q\nEMBED_TABLE_SHA=%q\nTOKENIZER_SHA=%q\nO=%q\nIN=%q\nLAYERS=%q\nTEXTONLY_SHA=%q\nCONFIG_SHA=%q\nMANIFEST_SHA=%q\nTEXTONLY_BYTES=%q\nREFS=%q\nARMS=%q\nLEVERS=%q\nWANT_A0=%q\nWANT_A1=%q\nWANT_B2=%q\nPLAIN=(%s)\nA0=(%s)\nA1=(%s)\nB2A=(%s)\nexport HF_HOME=/tmp/hf' \
  "$SPEC_PROMPTS_GZ" "$SPEC_PROMPTS_SHA" "$CAP_PLAIN" "$CAP_SERVED" "$CAP_B2" "$CAP_SPEC" "$TOKENS_SHA" "$W0_SHA" "$(printf '%q ' "${INK[@]}")" "$SERVE_PROMPTS_GZ" "$SERVE_PROMPTS_SHA" "$MTP_CONFIG_GZ" "$MTP_CONFIG_SHA" "$SPEC_ROUNDS" "$MTP_SHA" "$MTP_BYTES" "$UNEMBED_TABLE_SHA" "$EMBED_TABLE_SHA" "$TOKENIZER_SHA" "$O" "$IN" "$LAYERS" "$TEXTONLY_SHA" "$CONFIG_SHA" "$MANIFEST_SHA" "$TEXTONLY_BYTES" "$REFS" "$ARMS" "$LEVERS" "$WANT_A0" "$WANT_A1" "$WANT_B2" "$(printf '%q ' "${PLAIN[@]}")" "$(printf '%q ' "${A0[@]}")" "$(printf '%q ' "${A1[@]}")" "$(printf '%q ' "${B2A[@]}")")
PRE="$PRE
$INKFN"

IFS= read -r -d '' BODY <<'JOB' || true
mkdir -p "$O"
if env | grep -q '^LLVQ_'; then echo 'refused: LLVQ_* set in the job env' >&2; exit 1; fi
for b in llvq inkrun oracle curl; do command -v "$b" > /dev/null || { echo "STOP: no $b in the image" >&2; exit 1; }; done
L=${SCRATCH:-/scratch}/inkling
echo "arms $ARMS ($LEVERS)" | tee "$O/arms.txt"
# Every command line through the binaries' own parsers before anything is paid for: a wrong line stops here.
for r in "${INK_RUNS[@]}"; do
  ink_argv "$L" "$O" "$r"
  inkrun --check-args on "${ARGV[@]}" | tee -a "$O/check-args.txt"
done
llvq serve --check-args cuda --local "$L/inkling.json" "${PLAIN[@]}" | tee -a "$O/check-args.txt"
llvq serve --check-args cuda --local "$L/inkling.json" "${A0[@]}" | tee -a "$O/check-args.txt"
llvq serve --check-args cuda --local "$L/inkling.json" "${A1[@]}" | tee -a "$O/check-args.txt"
case " $ARMS " in *" b2 "*) llvq serve --check-args cuda --local "$L/inkling.json" "${B2A[@]}" | tee -a "$O/check-args.txt" ;; esac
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
date -u | tee -a "$O/clock.txt"
RC=0
note() { echo "$*" | tee -a "$O/summary.txt"; }
cat > "$O/client.py" <<'PY'
"""client.py HOST MODEL PROMPTS ROUNDS OUT SETS: the sets named in SETS (comma-separated) on /api/chat, in this order.
greedy: the six held-out prompts at temperature 0, round 0 then ROUNDS rounds, a second turn after each round 0
answer (30 answers); edit: the edit prompt at temperature 0, its 2,400 tokens, round 0 then ROUNDS rounds; sampled:
the seven prompts at T 1.0 top_p 1.0, the edit capped at 600, a seed a request, round 0 then ROUNDS rounds.
The base job's client, unchanged."""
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
# same_answers A B WHAT N: every answer of A whose "what" is one of WHAT (comma-separated) equals B's with the same
# round, prompt and what, field for field (content, thinking, eval_count, done_reason), N on each side.
same_answers() {
  python3 - "$1" "$2" "$3" "$4" << 'PY'
import json, sys
a, b, whats, n = json.load(open(sys.argv[1]))["answers"], json.load(open(sys.argv[2]))["answers"], sys.argv[3].split(","), int(sys.argv[4])
key = lambda x: (x["round"], x["id"], x["what"], x.get("seed"))
P = {key(x): x for x in a if x["what"] in whats}
X = {key(x): x for x in b if x["what"] in whats}
diff = [k for k in P if k not in X or any(P[k][f] != X[k][f] for f in ("content", "thinking", "eval_count", "done_reason"))]
print(f"same answers ({','.join(whats)}): {len(P) - len(diff)} of {len(P)} equal ({len(X)} on the other side, {n} required)")
for k in diff[:10]:
    print(f"   differs: round {k[0]} {k[1]} {k[2]} seed {k[3]}")
sys.exit(0 if not diff and len(P) == len(X) == n else 1)
PY
}
# line_guard LOG WANT: the server's options line holds every text of WANT and none of its "!" texts.
line_guard() {
  local line w miss=
  line=$(grep -m1 -F 'options: attention window' "$1" || true)
  [ -n "$line" ] || { echo "options-line guard FAILS for $1: no options line"; return 1; }
  while IFS= read -r w; do
    [ -n "$w" ] || continue
    case $w in
      '!'*) case $line in *"${w#!}"*) miss="$miss; holds '${w#!}'" ;; esac ;;
      *) case $line in *"$w"*) ;; *) miss="$miss; lacks '$w'" ;; esac ;;
    esac
  done <<< "$2"
  if [ -n "$miss" ]; then echo "options-line guard FAILS for $1$miss"; return 1; fi
  echo "options-line guard passes for $1"
}
# serve NAME DRAFTER CAP SETS WANT FLAG...: one server, its memory polled, its client run on SETS, its load line and
# options line guarded, then stopped.
serve() {
  local name=$1 drafter=$2 cap=$3 sets=$4 want=$5
  shift 5
  card_mem_poll "$O/smi-$name.txt"
  card_server_start "$O/server-$name.log" "$L/inkling.json" "$L/home-$name" "$@"
  if card_server_wait 120; then
    set +e
    timeout "${cap}m" python3 "$O/client.py" http://127.0.0.1:11435 inkling2-mini:job "$L/serve-prompts.json" \
      "$SPEC_ROUNDS" "$O/serve-$name.json" "$sets" > "$O/client-$name.txt" 2>&1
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
  if [ -n "$want" ]; then line_guard "$O/server-$name.log" "$want" >> "$O/guard-$name.txt" 2>&1 || RC=1; fi
  note "$(cat "$O/guard-$name.txt")"
  note "server $name: peak $(card_mem_peak "$O/smi-$name.txt") GiB (nvidia-smi, 250 ms)"
}
serve plain none "$CAP_PLAIN" greedy,edit,sampled '' "${PLAIN[@]}"
serve a0 head "$CAP_SERVED" greedy,edit,sampled "$WANT_A0" "${A0[@]}"
serve a1 head "$CAP_SERVED" greedy,edit,sampled "$WANT_A1" "${A1[@]}"
case " $ARMS " in *" b2 "*) serve b2 head "$CAP_B2" sampled "$WANT_B2" "${B2A[@]}" ;; esac
# The gates: a0 and a1 give plain's greedy answers; a1 gives a0's answers, greedy and edit; B1 gives B0's sampled
# answers seed for seed (every lever of a1 is bit-identical).
card_identity_gate "$O/serve-plain.json" "$O/serve-a0.json" 30 > "$O/identity-a0.txt" 2>&1 || RC=1
note "a0 against plain: $(head -1 "$O/identity-a0.txt")"
card_identity_gate "$O/serve-plain.json" "$O/serve-a1.json" 30 > "$O/identity-a1.txt" 2>&1 || RC=1
note "a1 against plain: $(head -1 "$O/identity-a1.txt")"
same_answers "$O/serve-a0.json" "$O/serve-a1.json" "greedy,greedy second turn,timed edit" 34 > "$O/identity-a1-a0.txt" 2>&1 || RC=1
note "a1 against a0: $(cat "$O/identity-a1-a0.txt")"
same_answers "$O/serve-a0.json" "$O/serve-a1.json" sampled 28 > "$O/seed-b1-b0.txt" 2>&1 || RC=1
note "B1 against B0, seed for seed: $(cat "$O/seed-b1-b0.txt")"
date -u | tee -a "$O/clock.txt"
for r in "${INK_RUNS[@]}"; do
  ink_argv "$L" "$O" "$r"
  set +e
  timeout "${CAP_SPEC}m" inkrun "${ARGV[@]}" > "$O/inkrun-$r.txt" 2>&1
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
python3 - "$O" <<'PY' > "$O/readings.txt" 2>&1 || true
import json, os, statistics, sys
o = sys.argv[1]
med = statistics.median
def load(n):
    p = os.path.join(o, n)
    return json.load(open(p)) if os.path.exists(p) else None
names = [n for n in ("plain", "a0", "a1", "b2") if load(f"serve-{n}.json")]
S = {n: load(f"serve-{n}.json")["answers"] for n in names}
ref = json.load(open(os.path.join(o, "references.json")))
kinds = ("reasoning", "code", "chat", "edit")
def rate(n, kind, r, temp):
    what = ("timed edit" if kind == "edit" else "greedy") if temp == 0 else "sampled"
    xs = [x for x in S[n] if x["what"] == what and x["kind"] == kind and x["round"] == r]
    t = sum(x["eval_duration"] or 0 for x in xs) / 1e9
    return sum(x["eval_count"] or 0 for x in xs) / t if t > 0 else 0.0
fmt = lambda v: f"{med(v):7.2f} [{min(v):.2f}, {max(v):.2f}]"
ratio = lambda a, b: [x / y for x, y in zip(a, b)] if all(b) and all(a) else [0.0]
rfmt = lambda q: f"x{med(q):.3f} [{min(q):.3f}, {max(q):.3f}]"
def peak(n):
    p = os.path.join(o, f"smi-{n}.txt")
    v = [int(l) for l in open(p) if l.strip().isdigit()] if os.path.exists(p) else []
    return max(v) / 1024 if v else 0.0
print(f"== arms: {open(os.path.join(o, 'arms.txt')).read().strip()}")
for temp, title in ((0, "temperature 0"), (1, "T 1.0 top_p 1.0")):
    print(f"== servers, {title} (measured): eval_count / eval_duration summed over a kind's prompts, a round; median of rounds 1 to 3 [range]")
    for k in kinds:
        R = {n: [rate(n, k, r, temp) for r in (1, 2, 3)] for n in names if temp == 1 or n != "b2"}
        print(f"   {k:9s} " + "  ".join(f"{n} {fmt(v)}" for n, v in R.items()))
    print("   ratios formed round by round, median [range]:")
    for k in kinds:
        R = {n: [rate(n, k, r, temp) for r in (1, 2, 3)] for n in names if temp == 1 or n != "b2"}
        parts = [f"a0/plain {rfmt(ratio(R['a0'], R['plain']))}", f"a1/plain {rfmt(ratio(R['a1'], R['plain']))}",
                 f"a1/a0 {rfmt(ratio(R['a1'], R['a0']))}"]
        if "b2" in R:
            parts.append(f"b2/a1 {rfmt(ratio(R['b2'], R['a1']))}")
        print(f"   {k:9s} " + ", ".join(parts))
    base = ref["base_s"] if temp == 0 else ref["base_s_t1"]
    print("   against the base job (6b1f1d94, cross-job, read beside the 1.5 % two servers of one form differ across jobs):")
    for k in kinds:
        a0 = med([rate("a0", k, r, temp) for r in (1, 2, 3)])
        a1 = med([rate("a1", k, r, temp) for r in (1, 2, 3)])
        pl = med([rate("plain", k, r, temp) for r in (1, 2, 3)])
        extra = f", plain {pl:.2f} against {ref['base_plain'][k]:.2f}" if temp == 0 else ""
        print(f"   {k:9s} base s {base[k]:.2f}: a0 {a0:.2f} (x{a0 / base[k]:.3f}), a1 {a1:.2f} (x{a1 / base[k]:.3f}){extra}")
for n in names:
    print(f"   memory used at the peak, server {n}: {peak(n):.2f} GiB (nvidia-smi, 250 ms)")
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
BENCH=(--image hf.co/spaces/$SPACE --flavor "$FLAVOR" --any-flavor --timeout "$TIMEOUT" --bucket "$BUCKET"
  --out-mount /out --name "inkling-l4-arrival-$FLAVOR${RETRY:+-r$RETRY}")
if [ "$DRY" = 1 ]; then
  if [ "${PRINT_JOB:-0}" = 1 ]; then printf '%s\n' "$JOBSCRIPT"; exit 0; fi
  printf '%s' "$REFS" | python3 -I -c 'import json, sys; json.load(sys.stdin)' || { echo "DRY_RUN: REFS is not JSON" >&2; exit 1; }
  for b in llvq inkrun; do
    grep -q -- "--bin $b\b" ops/Dockerfile.cuda && grep -q "/src/target/release/$b\b" ops/Dockerfile.cuda \
      || { echo "DRY_RUN: $b is not in both lists of ops/Dockerfile.cuda" >&2; exit 1; }
  done
  python3 -I ops/check_image_lists.py
  card_bench "${BENCH[@]}" "$PRE" "$(card_job_lib)" "$BODY"
  echo "DRY_RUN: every preflight passed; nothing launched" >&2
  exit 0
fi
IMAGE_SHA=${IMAGE_SHA:?IMAGE_SHA=<the Space sha of the rebuild at the commit of this branch>}
card_image_is "$SPACE" "$IMAGE_SHA"
echo "image $IMAGE_SHA" >&2
card_bench "${BENCH[@]}" "$PRE" "$(card_job_lib)" "$BODY"
