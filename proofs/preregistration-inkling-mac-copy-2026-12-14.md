# Prereg: the copy-only speculative loop served on the Mac (2026-12-14)

Status: written and stamped before the copy-only loop is built or timed. Cost: 0 $ (local M3 Max, 64 GB, every load
under `~/.llvq-guard/heavy.sh`, no timed run above a one-minute load of 8). Branch `debit/inkling-mac-2026-12-13`,
after b62eba6e. A timestamped prereg is no longer edited; a deviation goes in
`preregistration-inkling-mac-copy-2026-12-14-ECARTS.md` beside it.

## Why this lead

D5 of `docs/CERVEAU.md` covers the loop the head drafts: a 4-row pass costs 2.36 one-row steps on this Mac against the
2.1 it needs (`docs/mesures/inkling-mac-serve-2026-12-13.txt`). Copies from the context cost no drafting and are
accepted almost whole on an edit: on CUDA, 873 of 886 copied drafts were kept. The copy gate opens after 64 matched
tokens and closes after 3 empty copies (`llvq-llm/src/decode/copy.rs`, `CopyGate::DEFAULT`), so a prompt that does
not repeat its context should run plain steps.

## Step 1, read before this prereg: the 6 and 8-row passes, and the arithmetic

*Measured*, 02:40, load 4.06 at the start: `inkverify steady --ctx 500 --rows 2,4,6,8 --calls 24 --rounds 5 --level 2
--rows-kernels on --wide-rows on --moe-r2 on --phases on`, binary bin-k2 (the code of b62eba6e), raw file
`docs/mesures/inkling-mac-serve-2026-12-13-brut/steady/k2-rows8.log`. One-row step 29.23 ms. In one-row steps, median
[min, max] of 5 rounds: 2 rows 1.580 [1.562, 1.585], 4 rows 2.358 [2.298, 2.395], 6 rows 3.147 [3.068, 3.282],
8 rows 3.945 [3.870, 4.172].

Copied stretches of the TypeScript edit (`edit-ts-lru`), read from the CUDA trace of
`docs/mesures/inkling-refactor-gate-2026-12-13-brut/inkrun-edit-base.json.gz`, arm `auto-copy-gate+head`: the first
copied pass at token 323; in the first 600 tokens, 36 copied passes emit 281 tokens; in 2,400 tokens, 236 copied
passes emit 1,876, and 231 of those 236 emit 8 tokens. The Mac's greedy answer at 600 tokens (serve-base) also ends
copying the file, in its reasoning block.

Arithmetic (*computed*), every token outside a copied pass a plain step, a copied pass 8 rows. The 8-row cost was
read at a context of 500; the edit runs at 1,743 to 4,100 tokens of context, where the rows' attention costs more, so
the bracket is 3.95 to 4.6 steps (the upper bound *estimated*).
- capped at 600: 319 + 36 x [3.95, 4.6] = 461 to 485 steps for 600 tokens, x1.24 to x1.30;
- 2,400 tokens: 524 + 236 x [3.95, 4.6] = 1,456 to 1,610 steps, x1.49 to x1.65.
Both pass the coordinator's floor of x1.10, so the loop is built.

## The object

The generic engine on Metal, copy source only: `decode_stream` with `MetalTarget` (`Verify::Exact`, the stacked rows
kernels with `--wide-rows` and `--moe-r2` on), policy auto with the CUDA rule's knobs and the source `copy-gate` (no
head drafter loaded, no taps computed). Behind `llvq serve --speculative on --spec-draft copy-gate`, accepted on Metal
under the fused stack only, off by default; `--speculative on` alone stays refused on Metal by name (the head), and
`--spec-draft` is refused on every other load. Greedy answers only: a sampled answer decodes one token a step.

## Gates, before any timing

1. Token identity: on the held-out prompts (`ops/inkling/spec-prompts-heldout-2026-12-12.json`) and the edit, the
   copy-only server's greedy answers equal the plain server's, over two turns of one conversation.
2. With the option off, the Mac identity checks of the night unchanged: `inkverify xident`, the twin tests, the
   `inkrun` digest acc472f20aea922d, `inkspec ident`.
3. Host tests on the mock target for the option's resolution and refusals, each refusal killed by a one-site mutant.

## Measurement

`ops/inkling/serve-perf-mac.sh` on the same binary, plain (no option) against `--speculative on --spec-draft
copy-gate`, one server process each, round 0 then 3 timed rounds, per kind, greedy only, the edit capped at 600; the
edit uncapped (2,400) once if time allows. Ratio per kind = copy-only over plain of the same round, median [min, max]
of the 3 rounds. Peak footprint of each server. The load beside every timing.

## Keep rule

Kept as an option (never a default; serving is the operator's decision) when all hold: the edit at x1.15 or more;
reasoning, code and chat each not under x0.98; every greedy answer equal to the plain server's.

## Predictions (signed)

- edit capped at 600: x1.15 to x1.32 (*estimated* from the arithmetic, less the gate's empty passes and the Mac's
  answer differing from the CUDA trace);
- edit at 2,400: x1.35 to x1.70;
- reasoning, code, chat: x0.98 to x1.01 each, the gate never opening on them;
- peak footprint: plain + 0.0 to 0.3 GB;
- identity: every answer equal.

Signed before the build: Claude Opus 5.5, night agent of branch `debit/inkling-mac-2026-12-13`, 2026-12-14 02:46 CET.
