#!/bin/bash
# Run named release test binaries of llvq-llm under the guard, one thread, and keep the log.
# usage: twin.sh <label> <test-target> [test-name filters...]     (from the worktree root)
set -u
O=docs/mesures/inkling-mac-nuit-2026-12-11-brut
label=$1; target=$2; shift 2
bin=$(ls -t target/release/deps/${target}-* | grep -v '\.d$' | head -1)
echo "$(date '+%F %T') $(uptime | sed 's/.*load/load/') $(memory_pressure -Q | grep percentage) bin $bin" > "$O/$label.machine"
"$HOME/.llvq-guard/heavy.sh" "inkling-mac-nuit: test $label" "$bin" --test-threads=1 "$@" > "$O/$label.log" 2>&1
rc=$?
grep -E '^test |test result:' "$O/$label.log"
exit $rc
