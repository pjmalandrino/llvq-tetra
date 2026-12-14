#!/bin/bash
# Mutant of step 1 of proofs/preregistration-inkling-verif-lignes-2026-12-11.md: each BF16 weight the in-place
# loader widens is scaled by 1 + 2^-7. Both load sites are mutated and counted; the kernel test and `ident` must
# both fail; the file is restored from git (it is committed) and the binaries rebuilt.
# Run from the worktree root, through ~/.llvq-guard/heavy.sh (it runs the GPU).
set -u
F=llvq-llm/src/inkling/attn_wgemm.rs
OUT=docs/mesures/inkling-verif-lignes-mac-2026-12-11-brut
M=$HOME/.llvq/models/sha256-1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3/inkling.json
CTX=docs/mesures/inkling-mac-prefix-2026-11-26-brut/long.json
git diff --quiet -- "$F" || { echo "mutant: $F has local changes, refused"; exit 2; }
n=$(grep -c 'static_cast<T>(src\[' "$F"); [ "$n" = 2 ] || { echo "mutant: $n load sites, want 2"; exit 2; }
perl -pi -e 's/static_cast<T>\(src\[(.*?)\]\);/static_cast<T>(src[$1]) * T(1.0078125f);/' "$F"
m=$(grep -c 'T(1.0078125f)' "$F"); echo "mutant sites applied: $m (want 2)"; [ "$m" = 2 ] || { git checkout -- "$F"; exit 2; }
cargo test -j 2 --release -p llvq-llm --features metal --test inkling_attn_wgemm > "$OUT/mutant-test.log" 2>&1
echo "kernel test under the mutant: rc=$? (want non-zero)"; grep -c "test result:" "$OUT/mutant-test.log"
cargo build -j 2 --release -p llvq-runtime --features metal --bin inkverify > /dev/null 2>&1
./target/release/inkverify ident --model "$M" --context "$CTX" --out "$OUT/mutant-ident.json" --ctxs 0:500 --rows 2,4 2> "$OUT/mutant-ident.log"
echo "ident under the mutant: rc=$? (want non-zero)"
git checkout -- "$F"
grep -c 'T(1.0078125f)' "$F"   # 0 after the restore
cargo build -j 2 --release -p llvq-runtime --features metal --bin inkverify > /dev/null 2>&1
echo "restored and rebuilt"
