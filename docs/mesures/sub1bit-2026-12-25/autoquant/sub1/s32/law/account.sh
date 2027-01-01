#!/bin/bash
# the builder's own account on the tables of this folder; no lock, no GPU, no weights
. ../../build/lock.sh; trap - EXIT
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
for t in table_*.json; do echo "== $t $(shasum -a 256 $t | cut -c1-16)"; nice $PY $B/recipe_alloc.py --account-only --alloc $PWD/$t "${OPTS[@]}" 2>&1 | tail -2; done
