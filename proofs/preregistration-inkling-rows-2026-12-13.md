# Prereg: three levers of the speculative server's verify pass, served, on an L40S (2026-12-13)

Status: timestamped on 2026-12-13 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one L40S job, about 29 minutes, 24 to 40 (*estimated* from the clock of the DFlash2 job of the same day), $0.87
at 1.80 $/h; timeout 50 minutes (at most $1.50). Job: `ops/jobs/inkling-rows.sh`.
Measured code: branch `debit/inkling-rows-2026-12-13`, at the commit the job's image is built from. The three
options of `llvq serve` it reads: `--spec-rows wide|shared` (1657ec38), `--device-pick on|off` (32520bd9),
`--spec-rule tuned|steady` (905f27b3); `inkrun --rows-ab` drained after each rollback (94bf8181).

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-rows-2026-12-13-ECARTS.md`.

## Why

A read-only analysis of 2026-12-13 found that every verify pass of the speculative server carries 3.1 to 3.9 ms
more than its rows explain, and split it into causes. Three are levers that keep every token:

- **Rows form (A).** The server verifies on the shared kernels (`moe_shared_wide`). Every `--rows-ab` on disk reads
  them slower than the plain wide kernels: +1.4 to +1.65 ms at one row, +2.2 to +2.8 ms at 4 to 8 rows on the L40S
  (*measured*). They were never compared inside the speculative loop.
- **Device pick (B).** The greedy pick on the card (`kernels/ink_pick.cu`) read x1.012 plain and x1.018 to x1.029
  auto in `inkrun` (*measured*, `docs/mesures/inkling-perf-2026-12-13.txt`). The server does not run it.
- **Pricing (P).** The auto rule prices a plain step from the plain steps it took, and under TUNED the only one is the
  first step after the prompt: 18 to 19 ms against about 12.8 steady (*measured*). Replay of the trace job reads
  x1.011 / x1.021 / x1.029 on reasoning / code / chat for a correct price (*computed*). The fix (`AutoK::STEADY`) takes
  that first step unpriced and prices plain from the second step on.

The fourth cause, 192 small launches a pass for the commit (about 0.6 ms, *estimated*), is not built: no fused
commit in this job.

## Arms

Five `llvq serve --local` servers, one after the other, each in the served form: int8 attention (the CUDA default),
the head drafter (the local file names `mtp` and no `drafter` field), sources `copy-gate+head`. Every speculative
server is given all three options, so no arm depends on the image's defaults.

| arm | options | lever read against the arm before |
|---|---|---|
| plain | `--speculative off` | the identity reference |
| s0 | `--spec-rows shared --device-pick off --spec-rule tuned` | the server as published today |
| s1 | `--spec-rows wide --device-pick off --spec-rule tuned` | A, over s0 |
| s2 | `--spec-rows wide --device-pick on --spec-rule tuned` | B, over s1 |
| s3 | `--spec-rows wide --device-pick on --spec-rule steady` | P, over s2 |

Prompts: `ops/inkling/serve-prompts-perf-2026-12-13.json`, two prompts a kind (reasoning, code, chat, 200 new tokens)
and the TypeScript edit `edit-ts-lru` (2,400), on `/api/chat` at temperature 0 with thinking on. Round 0, then three
timed rounds, then a second turn and a streamed answer: 30 answers a server. The client is the DFlash2 job's.

Served-form guard: each server's log must name its form in the load's line (`auto rule TUNED (5,0.8,0,0,8,0,0,0)` or
`STEADY (5,0.8,0,0,8,0,0,1)`, `sources copy-gate+head`, `rows kernels shared|wide`, `greedy picks on the host|card`),
the int8 attention, and the head drafter. A server whose line is not its arm's is no arm: its figures are not read.

## Quantities (servers, the headline)

- tok/s per kind and arm: `eval_count` over `eval_duration` summed over a kind's prompts in a round, median of the
  three timed rounds, with the round range (*measured*).
- Each arm's ratio over s0, and each lever's ratio over the arm before it, formed round by round: median and range.
- Memory: the card's memory used, polled by `nvidia-smi` every 250 ms over each server; the peak per server.

## Diagnostics (`inkrun` in the served form, not the headline)

One process, int8 attention, served embedding, `--moe-rows batch --attn-bias device --draft-path fused
--device-pick on`, the six held-out prompts of `ops/inkling/spec-prompts-heldout-2026-12-12.json` at 200 tokens, one
timed round after round 0: `--spec-moe wide,shared --spec-k 1,3,5,7,auto --spec-auto 5,0.8,0,0,8,0,0,1 --spec-trace 7
--spec-draft copy-gate+head`. Read: V(rows), the median verify seconds of a pass by row count, for the wide and the
shared fixed-k arms inside the loop; the trace with the drafter's probabilities, kept for a later rule fit.

One `inkrun --rows-ab 3 --rows-kinds w,s --rows 1,2,4,8 --contexts 500,2000 --reps 3 --kernel-times on` on w0, the
same served flags: w over s at each row count, formed round by round, now drained after each rollback; the commit
check; the kernel census of rows 1, 2, 4, 8 and of the one-row step.

Bench-equals-server cross-check: on each held-out prompt, `inkrun`'s plain answer must be the plain server's (token
count and text). With no prompt passing, no `inkrun` figure of this job is published.

## Identity gate

Every answer of every speculative server equals the plain server's: text, reasoning, `eval_count`, `done_reason`, 30
of 30 a server. `inkrun`'s gate: no mismatch on any arm. `--rows-ab`'s commit check: every row bit identical.

## Keep rule, per lever (written before the job)

Each lever is judged on its own step, the arm over the arm before it (s1/s0, s2/s1, s3/s2), servers only:

- **KEEP** if no kind is under x0.99, at least two kinds read x1.01 or more, both servers pass the identity gate 30 of
  30 and the served-form guard, and the later server's peak is under 14.9 GiB.
- **DROP** otherwise. A DROP reverts that lever's default switch commit alone: A `0d0220d0`, B `220b4851`, P
  `48b24a85` (each checked to revert alone at the job's commit). The option stays; only its default moves back.
- The cross-check must pass for any `inkrun` figure to be quoted; it does not decide a lever.

## Predictions (signed before the job)

Lever A, s1 over s0 (*computed* by the analysis: the `--rows-ab` gap at each row count, weighted by the passes of
each row count in the DFlash2 job's `pass_log`): reasoning x1.093 (x1.083 to x1.103), code x1.100 (x1.091 to
x1.109), chat x1.101 (x1.092 to x1.110), edit x1.080 (x1.073 to x1.088). P(KEEP) = 0.75. What would make it fail: the
gap was read on the model's own continuation tokens, which every row keeps, and never inside the loop. Drafts that
the target refuses route to other experts than a continuation does; if the rows of a real pass share fewer experts,
shared loses its read-once advantage and the gap grows (wide gains more), and if they share more, the gap shrinks.
A drafter or a commit that overlaps the rows' work differently on the two forms moves it too.

Lever B, s2 over s1: reasoning x1.025, code x1.020, chat x1.018 (each x1.005 to x1.035, from the `inkrun` auto
reading); edit x1.03 (x1.01 to x1.05), where a pass holds more rows and the pick saves a read of each. P(KEEP) = 0.70.
What would make it fail: in `inkrun` the auto arm ran on the shared kernels; on the wide ones a pass is shorter, so
the same saving weighs more, unless the server's loop already overlaps the read with other host work.

Lever P, s3 over s2: reasoning x1.010 (x1.000 to x1.020), code x1.020 (x1.000 to x1.030), chat x1.025 (x1.000 to
x1.040), edit x1.000 (x0.990 to x1.010). P(KEEP) = 0.45. What would make it fail: the replay priced plain at the
steady 12.8 ms; STEADY prices it from the second step after the prompt, which nobody has timed alone. If that step is
slow too, the price stays high and the gain shrinks; the extra plain step itself costs about one pass an answer.

s0 reads within 1 % of the int8 head server of the DFlash2 job: 129.13 / 92.17 / 86.01 / 170.87 tok/s on reasoning /
code / chat / edit (*measured* there).
All levers, s3 over s0: reasoning x1.13, code x1.14, chat x1.15, edit x1.11.
Identity 30 of 30 on every speculative server. Peaks within 0.1 GiB of s0's (10.0 GiB in the DFlash2 job's int8 head
server), all under 14.9 GiB.
`--rows-ab`: w over s below x0.95 at 4 and 8 rows and below x0.90 at 1 row; every fT arm 2 to 4 ms below the same arm
of the earlier jobs, now that no arm carries the previous call's rollback.

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
