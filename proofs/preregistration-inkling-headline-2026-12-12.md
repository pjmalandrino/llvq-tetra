# Prereg: the headline of Inkling's lossless speculative route on CUDA (2026-12-12)

Status: timestamped on 2026-12-12 before the card job (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-headline.sh`, L40S first then L4 on failure: 13 to 16 minutes on `l40sx1`, $0.39
to $0.48; 15 to 18 minutes on `l4x1`, $0.20 to $0.24 (*estimated*). Hard cap: the 28-minute timeout, $0.84 / $0.37.
Measured code: the image built at bd4f2eb1 (`debit/inkling-nuit-integ-2026-12-12`); the job script, the prompt file
and the rule's numbers at the commit that adds this file. No new image.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-headline-2026-12-12-ECARTS.md`.

## The rule of `--spec-k auto`, fixed off the card

Record: job 6b1c9f7c83f78225c49f6818 (`inkling-spec-trace`, L4, bd4f2eb1), 18 prompts, 3,250 positions, gate passed.
The replay (`ops/inkling/spec_sim.py check`) reproduces the measured w3 and w5 of that job at a median error of 1.2 %
(36 generations); one outlier, gsm8k 0000 under w3 at -45.8 %, is the first rows generation of the process (kernel
compilation in its round-0 time). The prereg's 4 % bar is met.

Grid on the 9 fit prompts (kmax 4-7, stop_p 0-0.95, plain_run 0/2/4/8, kmin 0-2, prior 2/8, drafting priced or not).
Every rule near the top has no plain-step back-off (`plain_run` 0); stop_p has a plateau from 0.75 to 0.85 and a
cliff at 0.9. Chosen, at the middle of the plateau: `--spec-auto 5,0.8,0,0,8,0`
(kmax 5, stop at a calibrated probability under 0.8, never a forced plain run, no minimum, prior 8/8, drafting not
priced). Replay, ratio over plain, median of the prompts of a usage:

| prompts | usage | auto | best fixed K | K = 3 | the rule of job 6b1c92f5 |
|---|---|---|---|---|---|
| held-out 9 | reasoning | 1.673 | 1.527 | 1.527 | 1.498 |
| held-out 9 | code | 1.347 | 1.317 | 1.221 | 1.125 |
| held-out 9 | chat | 1.200 | 1.142 | 1.011 | 1.041 |

With the q8+five costs (rows-ab of the same job), held-out: auto 1.474 / 1.234 / 1.103 against best fixed 1.324 /
1.173 / 1.068. Replays are *computed* on the wide kernels; the headline runs the shared ones (cheaper rows), and the
rule prices passes online.

## Setup

Six held-out prompts, `ops/inkling/spec-prompts-heldout-2026-12-12.json` (gsm8k 4, 5; MT-Bench 123, 125, 084, 085).

1. Preflight under q8+five, 16 tokens, s3 and auto; the job stops on a failure.
2. `spec-base`, `spec-q8five` (`--attn-q8 on --p1 five`): plain, s2, s3, s5, auto (`--spec-moe shared`), 200 new
   tokens, round 0 the token gate against plain with the same switches, round 1 timed, arm order rotated a prompt.
3. Memory: 2,000 ids of w0 as the prompt, then plain and auto generations of 64 tokens, drafter loaded,
   `--peak-probe on` (driver used after every layer visit, every rows pass, every generation, before and after a
   drain), q8+five then base.
4. `--rows-ab 2 --rows-kinds w,s --rows 1,4,8` at 500 tokens, base then q8+five: wide against shared, bit for bit
   against the one-row step, commit check, census.

## Decision rule

| result | reading |
|---|---|
| any gate, row or commit check not bit-identical | that path is not served; nothing of it is read |
| auto at least best fixed K - 0.03 and at least x1.0 on the 6 cells (3 usages x 2 configurations) | `--spec-k auto` passes and becomes the served draft rule |
| otherwise | auto fails; the journal names the cell and its pass choices |
| s4 under 1.6 decode steps (base, 500 tokens) | the experts target is met |
| peak at 2,000 tokens with the drafter and a drafted generation under 16 GB | the speculative route fits the card budget |

## Signed predictions (this agent; L4 numbers, L40S ratios within 0.1)

- All gates bit-identical (probability 0.85).
- Rows, decode steps, base: w4 1.75 to 1.90 (1.825 in the trace job), s4 1.45 to 1.70, s8 2.1 to 2.6. q8+five:
  s4 1.75 to 2.0.
- Plain: base 34 to 37 tok/s, q8+five 40 to 45 tok/s on the L4.
- Auto over plain, base: reasoning 1.45 to 1.80, code 1.25 to 1.50, chat 1.10 to 1.35; q8+five: 1.30 to 1.65,
  1.15 to 1.40, 1.02 to 1.25.
- Auto at least best fixed K - 0.03 on all 6 cells (probability 0.75); strictly above best fixed on at least 4.
- Peak at 2,000 tokens, drafter loaded: base 11.8 to 12.9 GB, q8+five 11.2 to 12.4 GB, both under 16 GB.
