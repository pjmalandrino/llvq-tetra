# Prereg: drafts copied from the context against the fast plain path on the Mac (2026-12-12)

Status: written and stamped before the first timed run. Cost: 0 $ (local M3 Max, under `~/.llvq-guard/heavy.sh`).
Measured code: commit `57a8c87c`, branch debit/inkling-recopie-2026-12-12, binary `inkspec` built from it
(`cargo build --release -p llvq-runtime --features metal`), sha256 `b6f54650f86b9c08`.
A timestamped prereg is no longer edited. A deviation is written in `<name>-ECARTS.md` beside it.

## Question

Does a draft source that costs nothing, the tokens copied from the prompt and the text emitted so far, make lossless
speculative decoding faster than the fast plain path on the Mac for code editing? The block drafter alone was about
break-even against that path (computed, `inkling-spec-integ-mac-2026-12-12.txt`), so speculative stays off today.

## Setup

```
run-recopie.sh <out> bench <inkspec> bench --prompts ops/data/spec-prompts-recopie-v1.jsonl \
  --kinds edit,code,math,chat --per-kind 2 --skip 0 --max-new 512 --rounds 5 \
  --k auto --spec-draft head,copy,copy+head --kmax 7 --copy-n 2..4
# fixed by the script: --level 2 --verify exact --rows-kernels on --wide-rows on --moe-r2 on --dtype f16 --tau 0.3
```

Prompt file sha256 `d79b8ae77ecb1409`, written for this prereg; none of its prompts was used to tune `--spec-auto`.
Usages: (a) `edit`, a source file of this repository (142 and 153 lines) to rewrite whole with one rename; (b) `code`
from scratch; (c) `math`, two word problems; (d) `chat`, one English and one French question.
Arms, in one process, order rotated each round and prompt (`inkspec bench`): `k0` the fast plain path (one-row
step, the night's levers at their branch defaults); `k1000` head (`--k auto`, block drafter); `k1001` copy;
`k1002` copy+head. One warm-up round dropped, 5 timed rounds.
Memory: three more processes, `inkspec ident --kinds edit --per-kind 1 --max-new 512`, with `--k none`, with
`--k auto --spec-draft copy` and with `--k auto --spec-draft head`; peak memory footprint from `/usr/bin/time -l`.

## Controls

1. Every generation of every arm and round equals the same round's plain generation, token for token (`same true`,
   `mismatches` empty). One mismatch: the arm is rejected and no speed figure of it is published.
2. The merged branch's gates before this prereg (xident, four twin suites, inkrun logits acc472f2): green
   (`inkling-recopie-mac-2026-12-12-brut/gates/`).
3. `uptime` and memory before each run; no other heavy job under the guard during it. A load seen in the
   `.machine` files is reported beside the numbers.

## What gets published

Per usage and arm: decode tok/s median over rounds, the ratio to `k0` of the same round (median [min, max] over the 5
rounds), identity n/n, emitted tokens per pass, the share of passes whose drafts were copied, and the three peak
footprints. Decode speed only: the prompt read is the same code in every arm and is not compared.

## Decision rule (per arm and usage, on the ratio to k0)

| result | reading |
|---|---|
| identity fails | rejected, bug reported, no speed figure |
| median > 1.00 and min of the range > 1.00 | faster than the fast plain path on that usage |
| median > 1.00 and min <= 1.00 | faster in the median, not on every round |
| 0.98 <= median <= 1.00 | no gain |
| median < 0.98 | slower |

Serving: copy (or copy+head) is proposed as the Mac default only if it is faster on `edit` (row 2) and shows no
gain or better on the three other usages. If it is faster on `edit` and slower on another usage, it stays behind
`--spec-draft`, off by default, as a flag for editing workloads, and the operator decides. Otherwise it stays off.

## Signed prediction (estimated)

| usage | head | copy | copy+head |
|---|---|---|---|
| edit | 1.00 to 1.25 | 1.30 to 1.80 | 1.30 to 1.80 |
| code | 0.92 to 1.00 | 0.97 to 1.10 | 0.92 to 1.05 |
| math | 0.98 to 1.08 | 1.00 to 1.10 | 1.00 to 1.10 |
| chat | 0.88 to 1.00 | 0.97 to 1.03 | 0.88 to 1.02 |

Rationale: a 4-row verify pass costs 2.26 one-row steps and an 8-row one about 4.35 (measured before the merge), so a
copy accepted in full on 7 drafts gives at most 8 / 4.35 = x1.84 (computed); an edit copies most of its output. With
nothing to copy the copy arm takes plain steps, so its loss is bounded by the few passes whose copies fail.
Known flaw: the 512 tokens may hold a preamble before the file, and the cost of the wide pass was measured before
the merge, not on this binary. Added peak: copy under 0.05 GB, head about 0.90 GB.
