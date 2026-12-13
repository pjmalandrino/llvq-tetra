# Deviations from preregistration-inkling-dflash2-card-2026-12-13.md (written 2026-12-13, before any card job)

The prereg was timestamped with `inkrun` arms as its headline. Two operator rules arrived after the stamp, before any
job: "integrating means putting it in the runtime engine", and every `inkrun` arm runs in the server's form. The job
`ops/jobs/inkling-dflash2.sh` is written to this file. Where the two disagree, this file holds.

## D1. The headline arms are servers

Six `llvq serve --local` runs, one after the other, on one L40S: plain, the head, DFlash2, in BF16 attention
(`--attn-q8 off`) then in int8 g64 attention (`--attn-q8 on`). The head and DFlash2 run `--speculative on`; the drafter
is the one the local file names (`drafter` absent: the head; `"drafter": "dflash2"` with `dflash2` and
`dflash2_config`). Each server is asked the six held-out prompts (200 new tokens) and the TypeScript edit prompt
`edit-ts-lru` (2,400) on `/api/chat` at temperature 0 with the template's effort, round 0 then 3 timed rounds, then a
second turn and a streamed answer: 30 answers a server (`ops/inkling/serve-prompts-perf-2026-12-13.json`, the client of
`ops/jobs/inkling-perf.sh`). tok/s = eval_count over eval_duration summed over a kind's prompts, a round.

The comparison is head against DFlash2 on the served embedding: the servers read the sealed int4 g64 embedding table.

## D2. The identity gate is the server's

Each speculative server's 30 answers equal the plain server's of the same attention form: text, reasoning,
eval_count and done_reason, 30 of 30. A miss on DFlash2 is a bug of the port; no speed figure of it is read.

## D3. `inkrun` is a diagnostic

One `inkrun` process in the server's form (`--embed-tables`, `--moe-rows batch`, `--attn-bias device`,
`--attn-q8 on`), both drafters, arms `plain`, `s7`, `auto`, `auto-copy-gate+head` and their DFlash2 twins, the six
held-out prompts. It gives the tokens a pass and the drafter's milliseconds a chain; its tok/s ratios are not the
decision. The edit prompt is not run in `inkrun`.

## D4. A cross-check gate

`inkrun --spec-tokenizer` writes the text of each plain answer of round 0. On at least one held-out prompt it must be
the plain int8 server's answer: the same token count as the server's eval_count, and the same text (reasoning then
answer, whitespace ignored). If no prompt passes, no figure of the job is published.

## D5. The rule

KEEP DFlash2 as a drafter to serve if, in both attention forms, the server ratio DFlash2 over the head (median of the
3 timed rounds, round by round) is at least x1.10 on reasoning and on code, at least x0.97 on chat and on the edit
prompt; the identity gate is 30 of 30 on all four speculative servers; the cross-check passes; and each DFlash2
server's memory peak is under 14.9 GiB (`nvidia-smi`, 250 ms). DROP otherwise. A KEEP does not change the served
default; the operator decides it.

## D6. Prompts: two per kind

The held-out file has two prompts per kind. `ops/inkling/spec-prompts-2026-12-11.json` holds 6 chat, 5 code and 7
reasoning prompts with pinned ids, but the auto rule TUNED was fitted on its twelve other prompts and the replay of
2026-12-13 read DFlash2 on all eighteen; only the six held-out ones are free of both, and the server needs their texts,
which `serve-prompts-perf-2026-12-13.json` pins. Six prompts a kind would also take the six servers past 40 minutes
(about 12 more). The job keeps two a kind.

## D7. Cost

About 34 minutes, 26 to 40 (*estimated*: inputs 3, oracle 0.5, plain servers 2 x 4.5 and head servers 2 x 2.7 as the
perf job of 2026-12-13 timed them, DFlash2 servers 2 x 3.5, inkrun 9); $1.02 at 1.80 $/h; timeout 50 minutes (at most
$1.50).

## D8. Predictions, the servers

The prereg's predictions of `df-auto-copy-gate+head` over `auto-copy-gate+head` move to the servers unchanged:
reasoning x1.25, code x1.28, chat x1.25 on the held-out prompts, the edit prompt x1.05; the int8 form within 0.03 of
the BF16 form (the attention form changes the target's pass, not the drafter's). The server adds a fixed cost a pass
the same for both drafters (N10 of 2026-12-13), which pulls both ratios toward 1 by a few points. Identity 30 of 30
on all four. DFlash2 server peak: the head server's plus 0.40 GB. Probability of KEEP: 0.50.

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
