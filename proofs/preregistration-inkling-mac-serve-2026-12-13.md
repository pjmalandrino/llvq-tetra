# Prereg: Inkling 2 Mini served on the Mac tonight, and the cost of a rows pass (2026-12-13)

Status: written and stamped before the first timed run. Cost: 0 $ (local M3 Max, 64 GB, every load under
`~/.llvq-guard/heavy.sh`). Measured code: branch `debit/inkling-mac-2026-12-13`, cut from 56452a7a; binaries `llvq`,
`inkverify` (`cargo build --release -p llvq-runtime --features metal`) and `inkrun`
(`cargo build --release -p llvq-llm --features metal --bin inkrun`), copied out of the shared target directory before
each guarded run, their sha256 in the journal. Model: the served LLVQ_S file
`~/.llvq/models/sha256-1e9314db.../inkling.json`. A timestamped prereg is no longer edited; a deviation goes in
`preregistration-inkling-mac-serve-2026-12-13-ECARTS.md` beside it.

## Questions

1. What does `llvq serve` decode on this Mac tonight, per kind, greedy and sampled, and at what peak footprint?
2. What does a rows pass of 2 and 4 rows cost on Metal against the one-row step, back to back, and where does it
   spend its time?

## Part 1: the server

Levers read from the code before this prereg. The seven class A one-row levers of 2026-12-11 (`gu_dev`, `gu_r2`,
`down_r2`, `attn_r2`, `top8_par`, `glue_unroll`, `scores_unroll`) are defaults of `layers::phases::LEVERS`: the server
runs them, and no server option reaches them. The eighth, `attn_q8` (class B), is built only under the measurement
variable `LLVQ_NIGHT_ATTN_Q8` and read only when `inkrun --alternate` flips it; `llvq serve --attn-q8 on` is refused
on Metal. So the server is measured as it is, with no option, which is the class A set on.

Setup. `llvq serve --local <inkling.json>`, `LLVQ_HOME` a fresh directory, no other `LLVQ_*` but `LLVQ_THREADS`,
under `/usr/bin/time -l`. A client posts each prompt of `ops/inkling/serve-prompts-perf-2026-12-13.json` to `/api/chat`
as the card jobs do (one user message, `think: true`, not streamed), `num_predict` its `max_new` (200), the edit
prompt capped at 600. Greedy: temperature 0, round 0 then 3 timed rounds of the 7 prompts. Sampled: temperature 1.0,
top_p 1.0, seed = round, round 0 then 3 timed rounds. tok/s of a request = `eval_count / eval_duration`; per kind,
the median over rounds of the round's mean over the kind's prompts, with the range of the rounds. Peak footprint:
`/usr/bin/time -l` "peak memory footprint" of the server process. Greedy identity: every timed round's text equals
round 0's per prompt.

Cross-check. `inkrun` in the served form (the served file's tables, its default levers) on the token ids of at least
one held-out prompt (`ops/inkling/spec-prompts-heldout-2026-12-12.json`), greedy, 200 tokens: its tokens equal the
server's greedy answer on that prompt, re-encoded by the served tokenizer.

Predictions (*estimated* from `inkling-mac-nuit-2026-12-11.txt`, final32b and final2048, 36.0 and 32.1 tok/s through
`inkrun`, and the server's 26.9 to 27.1 of 2026-11-26 before the levers):
- greedy reasoning, code, chat: 30 to 37 tok/s each;
- greedy edit (about 1,300 prompt tokens, 600 new): 27 to 34 tok/s;
- sampled at T 1.0: each kind at 0.93 to 1.00 of its greedy figure;
- peak footprint: 13.5 to 16.5 GB;
- identity: every greedy timed round equal to round 0; inkrun equal to the server on the prompt compared.

## Part 2: the rows pass

Setup. `inkverify steady --ctx 500 --rows 2,4 --calls 24 --rounds 5 --level 2 --rows-kernels on --wide-rows on
--moe-r2 on` on the first 500 ids of `docs/mesures/inkling-mac-prefix-2026-11-26-brut/long.json`: one-row steps
(`s1`, the served step) against rows passes of 2 and 4 rows back to back, arms rotated, one warm-up round dropped;
ratio = arm over `s1` in the same round, median [min, max]. Then a phase split of the same arms under the drained
phase clock (`layers::phases`), one pass of `--calls` calls an arm, which inflates every phase: it attributes, it does
not time. Each change to the rows path is read again by the same command, and by nothing else, before it is kept.

Gate of every change (class A, each bit kept): `inkverify xident` at 0:500 and 0:8190, rows 2, 4 and 8, every pair
equal; the twin tests of the Mac kernels it touches; `inkrun` 257 steps with the levers alternated against all off,
logits sha256 acc472f20aea922d; `inkspec ident` on the held-out prompts, every list equal to plain greedy.

Predictions (*estimated*: 2.26 at 4 rows on 2026-12-12 against a one-row step that has since got x1.14 to x1.19
faster, 2.26 x 1.14 to 2.26 x 1.19):
- 4 rows: 2.4 to 2.9 one-row steps before any change tonight;
- 2 rows: 1.5 to 1.9;
- the largest phase over the one-row step at 4 rows: the MoE.

D5's overturn condition (`docs/CERVEAU.md`): a 4-row step under 2.1 one-row steps. The probability that tonight's
changes reach it: 0.35.

## What is not done here

No speculative figure: if the condition is met, a separate prereg is stamped before the speculative server is timed.
