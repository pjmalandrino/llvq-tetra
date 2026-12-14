#!/usr/bin/env bash
# The speed of `llvq serve` on this Mac (Metal), per kind, the way the card jobs read it: the prompts of
# ops/inkling/serve-prompts-perf-2026-12-13.json posted to /api/chat (one user message, think on, not streamed), the
# edit prompt capped at 600 tokens, round 0 then ROUNDS timed rounds, tok/s from the server's own eval_count and
# eval_duration. Greedy at temperature 0, then sampled at T 1.0 (seed = round) unless SAMPLED=0. Peak footprint from
# /usr/bin/time -l on the server. Run it under ~/.llvq-guard/heavy.sh: it loads the model and uses the GPU.
#
#   bash ops/inkling/serve-perf-mac.sh <llvq binary> <inkling.json> <output directory> [server flags...]
set -euo pipefail
LLVQ=${1:?llvq binary}; MODEL_FILE=${2:?inkling.json}; O=${3:?output directory}; shift 3
ROUNDS=${ROUNDS:-3}; SAMPLED=${SAMPLED:-1}; PORT=${PORT:-11437}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$O"
[ -z "$(ls -A "$O")" ] || { echo "refused: $O is not empty" >&2; exit 1; }
# TURNS=1 first runs the two-turn identity client (serve_turns_client.py); EDIT_MAX and ONLY reach the perf client.
if env | grep '^LLVQ_' | grep -qv '^LLVQ_THREADS='; then echo 'refused: LLVQ_* set in the environment' >&2; exit 1; fi
{ date '+%F %T'; uptime; memory_pressure | grep -i 'free percentage'; } > "$O/machine.txt"
shasum -a 256 "$LLVQ" > "$O/llvq.sha256"
cp "$REPO/ops/inkling/serve-prompts-perf-2026-12-13.json" "$O/prompts.json"
MODEL=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["name"])' "$MODEL_FILE")
H=http://127.0.0.1:$PORT
env LLVQ_HOME="$O/home" LLVQ_HOST=127.0.0.1:$PORT LLVQ_KEEP_ALIVE=-1 \
  /usr/bin/time -l "$LLVQ" serve --local "$MODEL_FILE" "$@" > "$O/server.log" 2> "$O/server.err" &
SRV=$!
trap 'kill "$SRV" 2>/dev/null || true; pkill -P "$SRV" 2>/dev/null || true' EXIT
UP=0
for _ in $(seq 1 90); do
  if curl -sS --max-time 2 "$H/api/version" > "$O/version.json" 2>/dev/null; then UP=1; break; fi
  kill -0 "$SRV" 2>/dev/null || break
  sleep 1
done
[ "$UP" = 1 ] || { echo 'STOP: no /api/version within 90 s' >&2; tail -20 "$O/server.err" >&2; exit 1; }
if [ "${TURNS:-0}" = 1 ]; then
  python3 -I "$REPO/ops/inkling/serve_turns_client.py" "$H" "$MODEL" "$O/prompts.json" "$O/turns.json" \
    > "$O/turns.txt" 2>&1 || { echo "turns client failed" >&2; tail -5 "$O/turns.txt" >&2; }
fi
python3 -I "$REPO/ops/inkling/serve_perf_client.py" "$H" "$MODEL" "$O/prompts.json" "$ROUNDS" "$SAMPLED" "$O/answers.json" \
  > "$O/client.txt" 2>&1 || { echo "client failed" >&2; tail -5 "$O/client.txt" >&2; }
SPID=$(pgrep -P "$SRV" -x llvq || true)
[ -n "$SPID" ] && footprint -p "$SPID" > "$O/footprint-end.txt" 2>&1 || true
kill -INT "$SRV" 2>/dev/null || true
pkill -INT -P "$SRV" 2>/dev/null || true
wait "$SRV" 2>/dev/null || true
trap - EXIT
grep -E 'peak memory footprint|maximum resident' "$O/server.err" | tee "$O/peak.txt" || true
python3 -I "$REPO/ops/inkling/serve_perf_client.py" summary "$O/answers.json" | tee "$O/summary.txt"
