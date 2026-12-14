#!/bin/bash
# buildcopy.sh <dest dir> <cargo build args...>: build, then copy each executable cargo reports, at once.
set -euo pipefail
D=$1; shift
mkdir -p "$D"
cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-1213
export CARGO_TARGET_DIR=/private/tmp/claude-501/s/606012945781/scratchpad/target-mac
RAYON_NUM_THREADS=4 nice -n 15 cargo build -j 4 --release "$@" 2>&1 | grep -E "^(error|warning)|Finished" || true
nice -n 15 cargo build -j 4 --release "$@" --message-format=json 2>/dev/null | python3 -c "
import sys,json,shutil,os
for l in sys.stdin:
    try: m=json.loads(l)
    except Exception: continue
    if m.get('reason')=='compiler-artifact' and m.get('executable'):
        shutil.copy2(m['executable'], os.path.join(sys.argv[1], os.path.basename(m['executable']))); print('copied', m['executable'])
" "$D"
shasum -a 256 "$D"/* | cut -c1-16,65-
