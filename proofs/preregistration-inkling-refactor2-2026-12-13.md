# Prereg: does refactor 2 keep the served loop of Inkling 2 Mini on an L40S, its answers and its speed? (2026-12-13)

Status: timestamped on 2026-12-13 before any card run of the refactored code (OpenTimestamps, `.ots` beside this
file). Written on the branch `debit/inkling-consolidation-2026-12-13`; not launched.
Cost: one L40S job, about 18 minutes, 15 to 25 (*estimated*), $0.54 at 1.80 $/h; at most 30 minutes ($0.90) by its
caps, timeout 35 minutes (at most $1.05). Job: `ops/jobs/inkling-refactor2-gate.sh`.
Measured code: `llvq-llm/src/decode/engine.rs` (the one decode loop, audit C1), `llvq-llm/src/inkling/options.rs`
(the options as one value, audit C2 and B13), at the commit the job's image is built from. No kernel text changed.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-refactor2-2026-12-13-ECARTS.md`.

## Why

Refactor 2 rewrote the host code of every decode loop (greedy and sampled, plain, fixed and auto) into one skeleton,
and the server's options into one value read by every door. On the Mac the greedy tokens are bit for bit, the seeded
sampled outputs are pinned by tests and equal, and the CUDA half is type-checked only
(`docs/mesures/inkling-refactor2-2026-12-13.txt`). The CUDA target's rows pass, its device pick and its sampled
branch through the new skeleton have run on no card.

## What is compared

Three `llvq serve --local` runs on one L40S, one after the other, each naming every form option:

- `plain`: `--speculative off --speculative-sampling off --attn-q8 on --attn-window full`.
- `served-greedy` and `served-sampled`: `--speculative on --speculative-sampling on --spec-rows wide --device-pick on
  --spec-rule tuned --attn-q8 on --attn-window full`, the head drafter, the served form.

The sets, on `/api/chat` with `think: true`, the prompts of `ops/inkling/serve-prompts-perf-2026-12-13.json`:

1. Greedy identity set (T = 0), on `plain` and `served-greedy`: the six held-out prompts, 200 new tokens, round 0
   then 3 rounds, and a second turn after each round 0 answer: 30 answers.
2. Edit (T = 0), on `served-greedy`: the edit prompt, 2,400 new tokens, round 0 then 3 rounds.
3. Sampled set (T = 1.0, top_p 1.0), on `plain` and `served-sampled`: the seven prompts, the edit capped at 600 new
   tokens, round 0 then 3 rounds, seed 100 r + prompt index.
4. Distribution set, on `plain` and `served-sampled`: `mtbench-084`, 5 new tokens, T = 1.0, seeds 0 to 299.

## Gates (the job passes only if all hold)

- Identity: the 30 greedy answers of `served-greedy` equal `plain`'s, text, reasoning, `eval_count` and
  `done_reason` (`card_identity_gate`).
- Served form: each server's log holds the load lines its flags state, and none of the lines they exclude
  (`card_served_guard`).
- Distribution 1: the 5-token texts of the distribution set, `served-sampled` against `plain`, two-sample chi-square
  at 1e-3 over the texts seen 10 times or more, the rest pooled (the rule of `inkling-sampling.sh`).
- Distribution 2: the mean ln p of the timed sampled answers (rounds 0 to 3, from the server's log line of each),
  `served-sampled` minus `plain`, within 3 standard errors (Welch).

## Speed (a reading against the published figures)

Each kind's tok/s, `eval_count` over `eval_duration` summed over the kind's prompts a round, median of rounds 1 to 3,
beside the published figure; "within" when inside 2 % on either side:

| set | reasoning | code | chat | edit | source |
|---|---|---|---|---|---|
| T = 0, `served-greedy` | 144.20 | 102.61 | 95.42 | 193.93 | arm s2, `docs/mesures/inkling-rows-2026-12-13.txt` |
| T = 1.0, `served-sampled` | 107.79 | 84.93 | 81.46 | 134.07 | head, `docs/mesures/inkling-sampling-2026-12-13.txt` |

A kind outside 2 % is reported with its rounds and does not fail the job; a kind outside 2 % on both sets is a
finding to explain before the branch merges.

## What would change the plan

A failed identity or distribution gate stops the branch from merging until explained. A failed served-form guard
means the image or the flags are not the served form: the job is read as not run.
