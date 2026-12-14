# Prereg: the drafter's record on 18 prompts, to tune `--spec-k auto` off the card (2026-12-12)

Status: timestamped on 2026-12-12 before the card job (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-spec-trace.sh`, 10 to 14 minutes on `l4x1`, $0.13 to $0.19 (*estimated*); hard cap
its 22-minute timeout, $0.30.
Measured code: the commit that adds this file, on `debit/inkling-nuit-integ-2026-12-12`.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-spec-trace-2026-12-12-ECARTS.md`.

## Why

Job 6b1c92f5cc12545d656396e3 measured `--spec-k auto` at x1.482 on reasoning against x1.555 for w5, and x1.059 on code
against x1.150 for w3, on one prompt a usage. Its pass choices show why on code: 64 of 120 passes were plain steps,
most of them forced by the back-off of 8 plain steps after two missed passes. Tuning the rule by card runs costs a job a
try and fits three texts. This job records what any rule needs, once, so rules are compared off the card.

## Setup

- `inkrun --spec 0 --spec-per-kind 7 --spec-trace 7 --spec-k 3,5 --spec-moe wide`: all 18 prompts of
  `ops/inkling/spec-prompts-2026-12-11.json` (7 reasoning, 5 code, 6 chat), 200 new tokens, base stack.
  - `trace`: plain decoding (`plain_tapped`) that drafts a chain of 7 from every position's token with the drafter's
    probability of each draft, and the seconds of the chain and of the step.
  - `plain`, `w3`, `w5`: as in the previous job, every pass logged (rows, kept, seconds, drafting seconds).
  - Every arm gated against plain token for token.
- `--rows-ab 1 --rows-kinds w --rows 1..8` at 500 tokens of w0, base then `--attn-q8 on --p1 five`.

## Use, fixed now

1. A replay (`ops/inkling/spec_sim.py`) prices a rule on the record: a pass from position t with i drafts keeps the
   drafts that equal plain tokens t+1.., costs the recorded drafting of i drafts plus the median logged pass of i+1
   rows (interpolated from rows-ab where w3 and w5 did not run). It must reproduce w3 and w5 of this job within 4 %
   of their measured tokens a second, prompt by prompt median, or it is not used.
2. Rules are fitted on 9 prompts (reasoning 0-3, code 121-122, chat 081-083) and read on the other 9; the held-out
   ratio over plain is what is reported, and the headline job measures the chosen rule on the card.

## Signed predictions

- Gate passes on 18 prompts, 4 arms (probability 0.9).
- Mean accepted length of a chain of 7 (drafts equal to plain before the first miss): reasoning 2.2 to 3.4, code 1.4
  to 2.4, chat 1.2 to 2.2.
- Drafting a chain of 7: 12 to 25 ms on the L4; a plain step 27 to 31 ms.
- The replay reproduces w3 and w5 within 4 % (probability 0.7).
- Rows pass over the served step at 500 tokens, base: w1 1.1 to 1.25, w8 2.6 to 3.1, roughly linear between.
