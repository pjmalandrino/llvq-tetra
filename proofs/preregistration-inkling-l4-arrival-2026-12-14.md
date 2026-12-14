# Prereg: where the night of 2026-12-13 arrived on the L4 (2026-12-14)

Status: timestamped on 2026-12-14 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one L4 job (`l4x1`, 24 GB, 0.80 $/h), about 38 minutes, 31 to 45 (*estimated*, below), $0.51; timeout 55
minutes (at most $0.73). Job: `ops/jobs/inkling-l4-arrival.sh`. Not launched by the session that wrote it: the
operator publishes the image and launches.
Measured code: branch `debit/inkling-consolidation-2026-12-13`, at the commit the job's image is built from. That
branch holds every lever of the night, each off by default except the fused commit (served since 68cc140c).

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-l4-arrival-2026-12-14-ECARTS.md`.

## Why

The night of 2026-12-13 started from one L4 job (6b1f1d9483f78225c4a36194, `inkling-l4-base`, code 6ce925f3): the
served server decoded at temperature 0 reasoning / code / chat / edit at 62.23 / 57.13 / 46.54 / 79.04 tok/s, at
T 1.0 at 55.85 / 48.72 / 43.60 / 59.54, and the plain server at about 41.6. Each lever of the night was then read by
its own job, one arm over the one before. This job reads their sum on the same card, prompts and rounds: last night's
served form, and that form with every bit-identical lever on.

**This is the night's arrival reading. There is no keep rule.** Each lever was kept or dropped by its own job; this
job serves nothing and drops nothing.

## What runs

Inputs at their pins (the base job's), the oracle on the card first.

`llvq serve --local` servers, one after the other, every option named on the command line:

| server | options |
|---|---|
| plain | `--speculative off --speculative-sampling off --attn-q8 on --attn-window full --p1 none --glue-sums chain --attn-quad off --experts-lead off` |
| a0 | last night's served default, the base job's s arm: `--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full --p1 none --glue-sums chain --sampled-phases off --sampled-row-p host --sampled-draw host --sampled-costs card --fused-commit off --fold-packs off --rows-max 8 --attn-quad off --experts-lead off --sampled-head-q host` |
| a1 | a0 with every bit-identical lever on: `--fused-commit on` (KEEP on the L40S, D19), `--attn-quad on` (bit-identical, x1.022 on the L4's plain step, D27), `--experts-lead on` (see below), and `--rows-max 16` only as below |
| b2 | a1 with `--sampled-head-q card`, the sampled set only |

Two levers depend on the state of the branch at launch, each by one variable of the script, written by the job into
`arms.txt`:

- `--experts-lead on` is in a1 and b2 unless `EXPERTS_LEAD=off`. The operator sets it off if the lever's own L4 job
  (`ops/jobs/inkling-experts.sh`), launched before this one, does not pass its identity gates.
- `--rows-max 16` is in a1 and b2 only with `ROWS16=on`, once the fixed rows16 branch is merged and green. `llvq
  serve` refuses it beside `--attn-quad on` and beside `--experts-lead on`, whose rows kernels hold 8 rows: with
  either lever in the arm, `ROWS16=on` is refused by the dry run before anything is paid.
- `B2=off` drops the b2 server if the time is short.

Left out of a1 on purpose: `--fold-packs on` (dropped, D20), `--glue-sums tree` (class B, dropped, D26),
`--sampled-head-q card`, `--sampled-row-p card` and `--sampled-draw card`, which change the tokens a seed gives.

a0 and a1 serve both answer kinds: their greedy answers are arms A0 and A1, their sampled answers arms B0 and B1.
b2 is arm B2. Each load line is checked against its flags (`card_served_guard`), and each speculative server's
options line against the levers it names (the commit and rows bound, the quad label, the experts label, the head's q).

Each of plain, a0 and a1 answers, on `/api/chat`, thinking on, the base job's sets with the base job's client:

- at temperature 0: the six held-out prompts of `ops/inkling/serve-prompts-perf-2026-12-13.json`, round 0 then three
  timed rounds, a second turn after each round 0 answer (30 answers); the TypeScript edit `edit-ts-lru` uncapped
  (2,400 new tokens), round 0 then three timed rounds;
- at T 1.0, top_p 1.0: the seven prompts (the edit capped at 600), round 0 then three timed rounds, seed `100 r + i`.

b2 answers the T 1.0 set only. The card's memory is polled by `nvidia-smi` every 250 ms over each server.

`inkrun --spec` in the served form (as the base job's `spec` run), for the bench-equals-server cross-check only.

Every command line goes through the binaries' own parsers before the card is paid: on the Mac by the script's
`DRY_RUN=1` (`inkrun --check-args on`, `llvq serve --check-args cuda` with each options line checked, `ops/run.py
bench --check` on the submission), and again on the card before the inputs are copied.

## Gates

- A0 and A1 each give plain's 30 greedy answers, field for field (`card_identity_gate`).
- A1 gives A0's answers, greedy, second turns and the edit's four, 34 of 34: every lever of a1 is bit-identical.
- The seed gate: B1 gives B0's 28 sampled answers seed for seed, field for field. Under the fixed sampled cost table
  a seed gives one answer (D22), and the levers of a1 do not change a value, so the two servers must draw the same
  tokens. b2 has no seed gate: the card's `q` gives another draft for a seed (D23).
- Every load line and options line passes its guard.
- The cross-check: `inkrun --spec`'s plain answers of round 0 equal plain's (`card_cross_check`).

A failed gate is reported, and the speed figures of the arms it names are not read.

## Quantities

- Servers: tok/s per kind (reasoning, code, chat, edit) and server, `eval_count` over `eval_duration` summed over a
  kind's prompts in a round, median of the three timed rounds and their range (*measured*); a0 and a1 over plain,
  a1 over a0 and b2 over a1, formed round by round, median and range. The same at T 1.0.
- Against the base job: a0's and a1's medians over the base job's (*computed*, cross-job: read beside the 1.5 % two
  servers of one form differ across jobs). At T 1.0 the base job priced its drafts from the clock, and the same seeds
  decode other texts under the fixed table (D22): those two ratios are reported, not read.
- Peaks: the largest memory used of each server (GiB).

## Predictions (signed before the job)

House record: kernel predictions on this path ran 1 to 2 points too high, the levers of the night read under their
predictions on every L4 job, and two servers of one form differ by up to 1.5 % across jobs.

- Identity: A0 and A1 30 of 30 against plain, A1 34 of 34 against A0, B1 28 of 28 against B0. P = 0.95 that all hold.
- a0 against the base job's s: within 1.5 % on every kind at temperature 0 (the same form on a later code).
- A1 over A0, by the product of the measured effects discounted by half (the fused commit's L40S ratios D19, x1.043 /
  x1.031 / x1.042 / x1.027, times the quad lever's L4 speculative ratios D27, x1.029 / x1.018 / x1.000 / x1.029; the
  experts lever enters at x1.000, never timed): reasoning x1.037, code x1.025, chat x1.021, edit x1.028, each in
  x1.00 to x1.06. As tok/s against the base job: reasoning 64.5, code 58.6, chat 47.5, edit 81.3.
- B1 over B0: x1.01 to x1.04 on every kind, the same levers on the same passes, fewer of them under sampling.
- B2 over B1: x1.03 to x1.08 on every kind (D23 read x1.067 to x1.107 on the L40S, whose step is shorter).
- Plain: within 1.5 % of the base job's 41.59 / 41.83 / 41.88 / 37.35.
- Peaks: every speculative server within 0.15 GiB of the base job's 9.71 GiB.
- Cost: inputs 4 min, oracle 0.5, plain 10.6, a0 7.3, a1 7, b2 3, spec 3.5, starts 2: about 38 minutes, 31 to 45.

Signed: Claude Opus 5.5, for the operator, 2026-12-14.
