# Prereg: copied drafts on a whole file rewrite, Mac (2026-12-12)

Status: written after `preregistration-inkling-recopie-mac-2026-12-12.md` was measured, stamped before this run.
Cost: 0 $ (local M3 Max, under `~/.llvq-guard/heavy.sh`). Measured code: commit `274d6dd5`, binary `inkspec`
sha256 `c07a1be0a6c8395c`. A timestamped prereg is no longer edited; deviations go in `<name>-ECARTS.md`.

## Question

On the `edit` usage run to the end of the file, is a copy drafter faster than the fast plain path, and does keeping
a copy under way on its source (`copy-follow`) help? The first prereg capped `edit` at 512 tokens, inside the
model's preamble and the file's head; there copy read x1.022 [0.994, 1.108] (measured, deviation 2 beside it).

## Setup

```
run-recopie.sh <out> bench-edit <inkspec> bench --prompts ops/data/spec-prompts-recopie-v1.jsonl \
  --kinds edit --per-kind 2 --skip 0 --max-new 2400 --rounds 5 \
  --k auto --spec-draft copy,copy-follow,copy-follow+head --kmax 7 --copy-n 2..4
# fixed by the script: --level 2 --verify exact --rows-kernels on --wide-rows on --moe-r2 on --dtype f16 --tau 0.3
```

Same prompt file (sha256 `d79b8ae77ecb1409`), the two `edit` prompts. Arms: `k0` fast plain path, `k1001` copy (the
first prereg's matcher), `k1003` copy-follow, `k1004` copy-follow+head. The block drafter alone (`k1000`) is left
out: it read x0.954 on `edit` and below 1 on every usage of the first prereg. One warm-up round dropped, 5 timed.

## Controls

1. Every generation equals the same round's plain generation, token for token. One mismatch rejects the arm.
2. `uptime` and the load every minute beside the log; a load seen there is reported beside the numbers.

## What gets published

Per arm: decode tok/s median, ratio to `k0` median [min, max] over the 5 rounds, identity n/n, tokens per pass,
share of passes with a copied draft. Peak memory is taken from the first prereg's three memory runs.

## Decision rule (per arm, ratio to k0)

| result | reading |
|---|---|
| identity fails | rejected, no speed figure |
| median > 1.00 and min > 1.00 | faster than the fast plain path on whole file rewrites |
| median > 1.00 and min <= 1.00 | faster in the median, not on every round |
| 0.98 <= median <= 1.00 | no gain |
| median < 0.98 | slower |

Serving: the first prereg found no copy arm faster on `code`, `math` or `chat` (no gain at best). So a copy arm
faster here (row 2) is proposed as a flag for editing workloads, off by default, and the operator decides. Otherwise
it stays off.

## Signed prediction (estimated)

copy 1.10 to 1.40; copy-follow 1.30 to 1.70; copy-follow+head 1.25 to 1.70. Rationale: about 85 % of the output is
the file, and an aligned copy keeps 7 drafts a pass at near full acceptance, x1.84 at best on the copied part
(computed from 8 rows = 4.35 steps). Known flaw: the reasoning part runs at plain speed or below, and the model may
stop or change the file before its end.
