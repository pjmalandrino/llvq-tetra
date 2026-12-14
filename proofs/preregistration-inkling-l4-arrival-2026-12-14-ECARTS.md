# Deviations from the prereg of the night's arrival on the L4 (2026-12-14)

The prereg [`preregistration-inkling-l4-arrival-2026-12-14.md`](preregistration-inkling-l4-arrival-2026-12-14.md) is
timestamped. It is not edited. This file states what the job does differently, written on 2026-12-14 before any
launch, at the coordinator's request: L4 capacity is slow tonight, so the experts lever's own job
(`ops/jobs/inkling-experts.sh`) will not run, and this job carries its test.

## E1. The arms

At temperature 0, every option named on the command line:

| server | options |
|---|---|
| plain | as in the prereg |
| a0 | last night's served default, as in the prereg |
| a1 | a0 + `--fused-commit on` + `--attn-quad on`, `--experts-lead off` |
| a2 | a1 + `--experts-lead on` |
| a3 | a2 + `--rows-max 16`, only with `ROWS16=on` |

`ROWS16=on` is meant for the case where the fixed rows16 branch is merged and green at launch. Today `llvq serve`
refuses `--rows-max 16` beside `--attn-quad on` or `--experts-lead on`, so the dry run refuses `ROWS16=on` before
anything is paid. The prereg's b2 arm (`--sampled-head-q card`) and the variables `EXPERTS_LEAD` and `B2` are gone. The
script refuses them by name.

## E2. Rounds, sets and sampled arms

- Round 0, then 2 timed rounds, not 3. Two rounds give a range, not a median: each figure is the midpoint of its two
  rounds, with their range. Each ratio is formed round by round.
- Prompts: the base job's six held-out prompts and the TypeScript edit, uncapped (2,400 new tokens) as in the base
  job.
- A server answers 24 greedy answers: (1 + 2) x 6, and the 6 second turns.
- At T 1.0, only plain and a2 answer the seven prompts, as a reading. There are no B0, B1 or B2 arms and no seed gate.

## E3. Gates

- Every speculative server gives plain's 24 greedy answers.
- a1, a2 and a3 each give a0's answers exactly: the 24 greedy answers and the edit's 3, 27 of 27. Each is reported
  for its arm.
- The load and options lines are checked against the flags, and the inkrun `--spec` cross-check runs as in the
  prereg.
- For a2, also the experts prereg's digest gate: `inkrun` in the served form, 64 logits steps on the pinned tokens,
  with `--experts-lead off` and `on`. Their sha256 must be equal. inkrun's options line must name the experts form
  of each run.

## E4. The experts lever's keep rule, evaluated here

The rule is that of [`preregistration-inkling-experts-2026-12-14.md`](preregistration-inkling-experts-2026-12-14.md),
read on a2 over a1:

- **KEEP** if the plain step reads x1.03 or more in every round, OR the 4-row pass (w4, off over on) reads x1.08 or
  more in every round; AND no kind of a2 over a1 is under x0.99 at its midpoint; AND a1 and a2 pass every identity
  gate and guard of E3, and the logits digests are equal.
- **DROP** otherwise. A DROP leaves `--experts-lead` off by default.

Two parts change, because this job runs no plain server with the lever on:

- The plain step is `inkrun --rows-ab`'s one-row step `dseq`, off over on, read in each of its 3 rounds. The experts
  prereg predicted that ratio at x1.04, x1.01 to x1.05.
- The kinds are read on the speculative servers a2 over a1, not on p1 over p0 and s1 over s0.

`inkrun --rows-ab` runs wide at 1, 2, 4 and 8 rows, context 500, `--kernel-times on`, once with the lever off and once
on. The experts prereg's predictions stand: w4 x1.06, w8 x1.09, plain step x1.03 (x1.04 for `dseq`). The arrival
prereg's predictions for A1 over A0 now read for a1 over a0 without the experts lever: reasoning x1.037, code x1.025,
chat x1.021, edit x1.028, each from x1.00 to x1.06. The experts prereg's speculative predictions read for a2 over a1:
x1.04 / x1.04 / x1.03 / x1.04, each from x1.00 to x1.08.

## E5. Duration and cost

*Estimated*:

| step | minutes |
|---|---|
| inputs | 4 |
| oracle | 0.5 |
| plain (greedy, edit, sampled) | 8 |
| a0, a1, a2 | 4 each |
| a2's sampled set | 2 |
| logits | 2 x 1.5 |
| rows-ab | 2 x 4 |
| spec | 3.5 |
| starts | 2.5 |

That is about 43 minutes, 36 to 55, and 47 with a3: $0.57 at 0.80 $/h. Timeout 65 minutes, at most $0.87.

Signed: Claude Opus 5.5, for the operator, 2026-12-14.
