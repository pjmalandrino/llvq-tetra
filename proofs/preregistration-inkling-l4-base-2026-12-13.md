# Prereg: the L4's starting point, today's served Inkling 2 Mini and its kernel census (2026-12-13)

Status: timestamped on 2026-12-13 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one L4 job (`l4x1`, 24 GB, 0.80 $/h), about 37 minutes, 30 to 45 (*estimated*, below), $0.50; timeout 55
minutes (at most $0.73). Job: `ops/jobs/inkling-l4-base.sh`. Not launched by the session that wrote it: the operator
publishes the image and launches.
Measured code: branch `debit/inkling-consolidation-2026-12-13`, at the commit the job's image is built from. That
commit serves what pull request 67 serves; neither `--fused-commit` nor `--fold-packs` exists in it.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-l4-base-2026-12-13-ECARTS.md`.

## Why

The operator moved the CUDA measurements of the throughput work to the L4 on 2026-12-13: cheaper (0.80 against
1.80 $/h) and quicker to get. No L4 figure of today's server exists. The last L4 figures (2026-12-11 and 12) ran older
code: shared rows kernels, host picks, the phase 1 levers. This job fixes the L4's starting point before the night's
work moves it, and gives the budget table of the plain step and of a rows pass, kernel family by kernel family, that
stage 0 of the kernel plan asks for.

**There is no keep rule.** Nothing is kept or dropped by this job. Its figures are the reference every later L4 job of
the throughput work is read against, and its census is the budget the kernel work is planned from.

## What runs

Inputs at their pins (the inputs of `inkling-pass-2026-12-13`), the oracle on the card first.

Two `llvq serve --local` servers, one after the other, every option named on the command line:

| server | options |
|---|---|
| plain | `--speculative off --speculative-sampling off --attn-q8 on --attn-window full` |
| s | `--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full` |

s is today's served default: int8 attention, the speculative loop with the head drafter, the TUNED rule, sources
`copy-gate+head`, the wide rows kernels, greedy picks on the card. Its load line is checked against these flags
(`card_served_guard`).

Each server answers, on `/api/chat`, thinking on:

- at temperature 0: the six held-out prompts of `ops/inkling/serve-prompts-perf-2026-12-13.json` (two a kind,
  reasoning, code, chat, 200 new tokens), round 0 then three timed rounds, a second turn after each round 0 answer
  (30 answers); the TypeScript edit `edit-ts-lru` uncapped (2,400 new tokens), round 0 then three timed rounds;
- at T 1.0, top_p 1.0: the seven prompts (the edit capped at 600), round 0 then three timed rounds, seed `100 r + i`.
  A seed gives the same text on the same code; across jobs on this code the texts of a seed differ, so these figures
  are reported and compared with nothing outside this job.

The card's memory is polled by `nvidia-smi` every 250 ms over each server.

Stage 0, `inkrun` in the served form (`--embed-tables <dir> --moe-rows batch --attn-bias device`, int8 attention, int4
head, fused glue and attention, `--kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128`), on the WikiText-2
window `w0`:

- `step-500`, `step-2000`: the plain step, 64 steps after a context of 500 and of 2,000 tokens, timed (wall time and
  host issue time a step);
- `census-500`, `census-2000`: the same 64 steps under the drained kernel census (`--kernel-times on`);
- `rows`: `--rows-ab 3 --rows-kinds w --rows 1,2,4,8 --contexts 500,2000 --reps 3 --kernel-times on`, the wide rows
  pass at 1, 2, 4 and 8 rows, with its census and the census of 8 one-row steps (`dseq`);
- `spec`: `--spec 1 --spec-k auto --spec-moe wide --spec-draft copy-gate+head --draft-path fused --device-pick on
  --spec-per-kind 1 --spec-max-new 200`, for the bench-equals-server cross-check only.

Every one of these command lines goes through the binaries' own parsers before the card is paid: on the Mac by the
script's `DRY_RUN=1` (`inkrun --check-args on`, `llvq serve --check-args cuda`), and again on the card before the
inputs are copied.

## Quantities

- Servers: tok/s per kind (reasoning, code, chat, edit) and server, `eval_count` over `eval_duration` summed over a
  kind's prompts in a round, median of the three timed rounds and the range of the rounds (*measured*); s over plain
  formed round by round, median and range. The same at T 1.0.
- Identity: s's 30 greedy answers equal plain's, field for field (`card_identity_gate`).
- Peaks: the largest memory used of each server (GiB).
- The plain step: the median wall time a step over the 63 steps after the first, its range, the median host issue
  time, the kernel launches counted a step, at both contexts.
- The census, per step (plain) and per call (rows), by kernel family: launches, ms. Glue and router are split into
  their own kernels (`glue-router`, `glue-gate-down`, `glue-post-attn`, `glue-pre`, every other `glue-*`); the
  attention into products, scores, out, finish; the experts into gate/up, down, rotations, act, and the rest; the
  head; packs; commits. The census drains the stream around each kernel: its sum is not a step's time.
- Bytes read and the bandwidth floor (bytes over 300 GB/s, the L4 datasheet's figure, an assumption): the int8
  attention's bytes from the report (`attention_q8_bytes_per_token`); the routed experts' *estimated* as the mean
  matrix bytes of an expert times top-k (8) times the visits a step (the census's `moe_tetra_gu` launches), gate/up
  two thirds and down one third; the head as the int4 table's file size. No expert floor for a pass of several rows
  (the union of their experts is not counted). No floor for a family whose bytes the report does not give.
- Cross-check: `inkrun`'s plain answers of round 0 against the plain server's, whitespace aside (`card_cross_check`).
  If it fails, no `inkrun` figure of this job is quoted.

## Duration (*estimated*)

From the clock of `inkling-rows-2026-12-13` (L40S) and an L4 step about twice the L40S's: inputs 4 min (8 vCPU),
oracle 0.5, plain server 10.6 (load 1.5; 6,000 greedy, 8,928 edit and 7,200 sampled tokens at about 40 tok/s), s
server 7.3, four plain `inkrun` runs 7 (each about 1.6 min of load: 57 s on the L40S), rows 4.5, spec 3.5. About 37
minutes, 30 to 45: $0.50 at 0.80 $/h. Timeout 55 minutes.

## Predictions (signed before the job)

The served ratios on the L40S today (`docs/mesures/inkling-rows-2026-12-13.txt`, arm s2 over plain): x1.84 reasoning,
x1.30 code, x1.21 chat, x2.64 edit. The L4 plain step was measured at 23.58 ms on 2026-12-12 under int8 attention and
the five phase 1 levers (`docs/mesures/inkling-nuit-cuda-2026-12-12.txt` §8).

- Plain step at 500: 24.5 ms (22.5 to 26.5). Why: 23.58 ms with the five levers, which were worth about x1.04 on the
  L4 and are off in the served form; nothing since has changed the one-row step's kernels.
- Plain step at 2,000: 1.0 ms above the step at 500 (0.3 to 2.0). The L40S adds 0.5 ms from 500 to 2,000 (`dseq`
  12.86 to 13.34 ms), and the scores read the cache at a third of the bandwidth.
- Host issue time a step: 6 ms (4 to 9), a quarter of the wall. The L4 is bound by the card, not by the host.
- Plain server: 40 tok/s on reasoning, code and chat (37 to 43), 37 on the edit (34 to 41).
- s over plain at temperature 0, centred on the L40S's: reasoning x1.84 (1.55 to 2.15), code x1.30 (1.12 to 1.50),
  chat x1.21 (1.03 to 1.40), edit x2.64 (2.15 to 3.10). Why centred there: two effects pull in opposite directions.
  A pass of several rows reads the attention and the head once for all its rows, and on a card bound by bytes that
  makes a pass cheaper in steps than on the L40S (a 4-row pass read 1.83 to 1.87 steps on the L4 on 2026-12-12,
  against 2.1 drained on the L40S today). The drafter's head costs 1.13 ms on the L4 against 0.41 on the L40S
  (`docs/mesures/inkling-draft-head-2026-12-12.txt`), a larger share of a pass. I do not know which wins.
- s over plain at T 1.0: reasoning x1.45 (1.20 to 1.70), code x1.12 (0.98 to 1.30), chat x1.06 (0.92 to 1.20), edit
  x1.90 (1.50 to 2.30), the L40S's head figures of `inkling-sampling-2026-12-13` with the wide rows' few percent.
- Identity 30 of 30 (P = 0.95). Cross-check: the same answer on every prompt compared (P = 0.9).
- Peaks: plain 9.0 to 9.6 GiB, s 9.6 to 10.2 GiB (the L40S's 9.25 and 9.86, same model, same buffers).
- Census of the plain step at 500 (per step, drained): attention products and out together 5.5 ms (floor 4.6 ms,
  *computed* from about 1.37 GB a token); routed experts gate/up and down together 5.5 ms (floor 2.7 ms, *estimated*);
  the head 1.1 ms (floor 0.87 ms); the glue kernels together 9 ms, bound by launches, not bytes. The drained sum is
  above the wall time a step (about 30 ms against 24.5). The families whose floor is known sum to about 8 ms of floor
  in a 24.5 ms step: the L4 plain step runs at about a third of its bandwidth floor.
- Rows pass at 500, drained, in one-row steps: w1 1.4, w2 1.6, w4 1.85, w8 2.6 (each 0.2 either way).

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
