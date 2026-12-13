# Prereg: the speculative server, the head's ledger and the device pick, Inkling 2 Mini on CUDA (2026-12-13)

Status: timestamped on 2026-12-13 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-perf.sh`, on `l40sx1`: about 21 minutes, 18 to 30, $0.63 at 1.80 $/h (*estimated*,
the job's header). Hard cap: the 50-minute timeout, $1.50. It needs a new image, published at the commit that adds the
job script.
Measured code: commit `e0afda87` on `debit/inkling-perf-2026-12-13` (leads 3, 6 and 4), and the job script's commit
after it, which changes no Rust.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-perf-2026-12-13-ECARTS.md`.

## Question

Three leads of `docs/archive/runtime-optimisation-2026-12-12.md`, each off by default, each against its own off arm
in this job:

1. Lead 3. Does `llvq serve --speculative on` give a user of the server the tok/s that `inkrun` measured for the
   speculative loop, with the same answers? The server has only ever decoded one token a step on CUDA.
2. Lead 6. Does the head's ledger (`--spec-auto 5,0.8,0,0,8,0,4`) take back the loss of the auto rule on a long
   weak-draft prompt (x0.921 under q8+five, x0.986 under base, on w0 at 2,000 positions), without losing on the
   held-out prompts?
3. Lead 4. Does picking the greedy token on the card (`--device-pick on`) make the plain step and the auto loop faster?

## Setup

Card: one L40S (`l40sx1`). Model: the 24-layer file set of `inkrun`'s headline jobs, the int4 head, the fused stack,
`--kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128` (the server sets the same three itself). Drafter:
`mtp.safetensors` sha256 `7c3b6513`, `--draft-path fused`, rows kernels shared (`--spec-moe shared`).

Prompts:

- the six held-out prompts of `ops/inkling/spec-prompts-heldout-2026-12-12.json` (two reasoning, two code, two chat),
  200 new tokens;
- the TypeScript edit prompt `edit-ts-lru` of `ops/inkling/spec-prompts-copy-edit-2026-12-12.json` (1,743 ids), 2,400
  new tokens, the server only;
- the long weak-draft case of section 1 of the study: the first 2,000 ids of `w0` (sha256 `89ea14b9`), 200 new tokens,
  `inkrun` only.

The server sends text. `ops/inkling/serve-prompts-perf-2026-12-13.json` holds the user text of each prompt, decoded from
`ids[14:-1]` by the served tokenizer; the server renders it with the template's effort (`think: true`, effort 0.9, the
effort of the ids). Whether the server's ids equal `inkrun`'s was not checked; the server's two arms read the same ids.

Arms, every one with round 0 then 3 timed rounds (`SPEC_ROUNDS=3`):

| lead | run | arms | the one variable |
|---|---|---|---|
| 3 | `serve plain`, `serve spec` | `llvq serve --local inkling.json` against the same with `--speculative on` | `--speculative` |
| 6 | `held-tuned`, `held-ledger` | `inkrun --spec 3`, plain and auto | `--spec-auto 5,0.8,0,0,8,0` against `5,0.8,0,0,8,0,4` |
| 6 | `w0-tuned`, `w0-ledger` | the same, on w0 at 2,000 | the same |
| 4 | `held-tuned`, `held-pick` | `inkrun --spec 3`, plain and auto | `--device-pick on` |

Metric: tok/s, the median of the 3 timed rounds, with the range of the rounds. For the server, a kind's tok/s in a round
is its prompts' `eval_count` over their `eval_duration`, summed; the ratio speculative over plain is formed round by
round, then its median and range are taken. For `inkrun`, each run's own `ratio_median` and `ratio_range` (auto over
plain, round by round). Memory: the card's `memory.used` polled every 250 ms over each server's life, its maximum.

## Controls

1. `oracle Qwen/Qwen3-0.6B 64 cuda` prints MATCH.
2. Every input at its pin (the job checks each sha256).
3. Identity, the server: every answer of the speculative server equals the plain server's, round by round (content,
   reasoning, `eval_count`, `done_reason`), the second turn and the streamed answer included.
4. Identity, `inkrun`: every run's gate passes (every drafted generation equals that run's plain one), and the plain
   tokens of `held-pick` equal those of `held-tuned`.
5. The speculative server's log names the speculative path; the plain server's does not.

If control 3 or 4 fails, no tok/s of that lead is published.

## What gets published, and what does not get compared

Published: the server's tok/s per kind for both arms and their ratio, the peaks, the identity counts, the chunk count of
the streamed answers; `inkrun`'s plain and auto tok/s and ratios for the five runs.

Not compared: the server's tok/s with any earlier `inkrun` figure as a gain (a reading only, the stacks differ: HTTP,
parser, a cache that keeps the prompt between rounds); any figure across cards; the w0 figures with section 14's (other
round count, other new tokens).

## Decision rule

| lead | keep when | otherwise |
|---|---|---|
| 3 | control 3 holds, and edit x1.5 or more, reasoning x1.3 or more, no kind under x0.97, and the speculative peak at most the plain peak plus 1.0 GiB and under 14.9 GiB | not kept as written; operator decision |
| 6 | controls 4 hold, and w0 auto over plain moves +0.03 or more with the ledger, and no held-out kind moves under -0.02 | drop: TUNED stays the only rule |
| 4 | control 4 holds, and one of the six (kind, arm) cells is x1.010 or more on over off, none under x0.995 | drop, or not settled: operator decision |

A kept lead stays off by default. Turning it on by default is a separate operator decision.

Partition checks. Lead 3: edit x2.3, reasoning x1.7, chat x1.05 keeps; chat x0.95 does not; any identity failure does
not. Lead 6: w0 +0.05 and held-out -0.01 keeps; w0 +0.05 and held-out -0.04 drops; w0 +0.01 drops. Lead 4: x1.02 with
none under x0.995 keeps; x1.005 everywhere drops; x1.02 with one cell at x0.99 drops.

## Signed prediction

Lead 3 (*estimated*): edit x2.4 [2.0, 2.6], reasoning x1.8 [1.5, 1.9], code x1.4 [1.2, 1.5], chat x1.08 [1.0, 1.12].
Rationale: the copy-gate job's `auto-copy-gate+head` over plain on the same card, base, round ranges in tok/s (edit
[169.26, 170.86] over [66.71, 66.98], reasoning [133.43, 134.62] over [71.52, 72.18], code [102.42, 103.02] over
[71.76, 72.41], chat [79.88, 80.12] over [71.80, 72.12], *measured*, `docs/mesures/inkling-copy-gate-2026-12-12.txt`),
less a few per cent of server work per pass. Flaw: the server reads the prompt as text with its own template, so its ids and
answers may differ from `inkrun`'s, and the auto rule then sees another text. Peak: plain about 11 GiB, speculative
about 0.7 GiB more (the drafter's 0.636 GB and the rows pass's buffers).

Lead 6 (*estimated*): drop. The replay of the L4 trace of 2026-12-12 with `ops/inkling/spec_sim.py ledger` (*computed*,
18 prompts of 200 tokens) gives TUNED reasoning x1.604, code x1.347, chat x1.233 against x1.569, x1.346, x1.223 with a
ledger of 4: about -0.035 on reasoning, past the -0.02 bar. The w0 gain cannot be replayed (no trace of w0); about +0.02
to +0.05 from section 1's arithmetic (the drafting is 89 ms of a 0.93 s loss on 64 tokens). Flaw: the replay is an L4
at 200 tokens with a cost model, not this card.

Lead 4 (*estimated*): plain x1.015 to x1.025, auto x1.03 to x1.05 (the study's lead 4: 0.2 to 0.3 ms of a 12 to 14 ms
step, 1.0 to 1.5 ms of a 28 ms six-row pass). Flaw: those milliseconds are the study's estimate of a 0.8 MB copy and a
host scan, never timed apart; the copy may overlap other work.
