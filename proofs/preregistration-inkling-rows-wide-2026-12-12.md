# Prereg: the wide rows kernels of the verification pass, and `--spec-k auto`, on CUDA (2026-12-12)

Status: timestamped on 2026-12-12 before the card job of this stage (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-rows-wide.sh`, 11 to 16 minutes on `l4x1`, $0.15 to $0.21 (*estimated*). Hard cap:
the job's 25-minute timeout, $0.34.
Measured code: commit 4c0f531b on `debit/inkling-nuit-integ-2026-12-12` and the commit that adds this file.

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-inkling-rows-wide-2026-12-12-ECARTS.md`.

## Question

1. Do the wide rows kernels (`fused_cuda::set_rows_wide`: `moe_slots_wide` for gate-up and down, packed 16-byte
   attention rows, the int4 head read once for up to 8 rows) bring a pass of 4 rows under 1.9 decode steps on the L4,
   with every row's logits bit-identical to the one-row step? The L4 reading of job 6b1c83a5cc12545d65635ba8 put the
   old kernels at f4 2.399 and f8 4.272 steps at a 500-token context.
2. Does `--spec-k auto` stay lossless, never fall under x0.98 of plain on chat and code, and keep at least the
   fixed-K gain on reasoning?

## Setup

`inkrun` under the served stack of the S1 job (`--moe four --glue fused --attn fused+scores --head int4`, bounded
cache of 1,024, prefill in pieces of 512). Inputs at the pins of `inkling-nuit-final.sh`.

- `rows-base`: `--rows-ab 3 --contexts 500 --rows 1,2,4,8 --reps 3 --rows-kinds f,w` on w0. Arms dseq, d1, f1..f8
  (old kernels) and w1..w8 (wide), order rotated a round. Each row against the one-row reference bit for bit, the
  commit check (keep 0, T/2, T rows, then one one-row step) under both kernel sets, census of d1, f4, w4, f8, w8.
- `spec-pre`: `--spec 0 --spec-max-new 16 --spec-k 3,auto --spec-moe wide`; the job stops on its failure.
- `spec-base`, `spec-q8best`: plain, w3, w5 and auto (`AutoK` 6, 0.25, 8), on wide kernels, 200 new tokens, on the
  reasoning, code and chat prompts of `ops/inkling/spec-prompts-2026-12-11.json`; round 0 is the gate, one timed
  round (`SPEC_ROUNDS=1`); in base, then under `--attn-q8 on --p1 best`.
- `rows-q8best`: rows 4 and 8 under `--attn-q8 on --p1 best`, same protocol.

Auto, per pass: the first step is plain (to price a pass); drafts are drawn one at a time and stop at the first one
whose calibrated probability falls under 0.25, or at 6; the kept count is the one with the most expected tokens a
second at the running cost of each rows pass, or a plain step when none beats 1 / plain; two passes in a row that
kept nothing switch to 8 plain steps.

## Controls

1. Oracle on this backend, inputs at their pins, the int8 digest of the Mac reading.
2. Gate: every drafted generation (w3, w5, auto) equals plain token for token, every round, both configurations.
3. Every w row bit-identical to the one-row reference; every commit check bit-identical.

## Decision rule

| result | reading |
|---|---|
| a w row or a commit check not bit-identical | the wide kernels are not served; the journal names the arm and the row |
| bit-identical, w4 < 1.9 steps (median, 500 tokens, base) | target met: the wide kernels become the rows path of `--spec` |
| bit-identical, w4 in [1.9, 2.2] | kept as the rows path (cheaper than f), target missed; the census names the next kernel |
| w4 > 2.2 | no gain worth a path; dropped |
| the spec gate fails | auto and w are not lossless; no speed read |
| gate passes, auto at least x0.98 of plain on chat and code and at least max(w3, w5) - 0.03 on reasoning, both configurations | `--spec-k auto` passes its gate |
| otherwise | auto fails its gate; the journal names the kind and the pass choices |

The union path (u<T>) is not measured: its loss was its activation loads, now the same 16-byte loads as the wide
kernels, and it is dropped from serving.

## Signed predictions (this agent, L4, base unless said)

- Identity: all w rows and commit checks bit-identical (probability 0.85; the host replays cover each kernel, not
  the whole model on the card).
- Rows, decode steps at 500 tokens: f4 2.3 to 2.5 and f8 4.1 to 4.4 (the old reading); w1 1.10 to 1.25, w2 1.25 to
  1.50, w4 1.6 to 1.9, w8 2.3 to 3.2. Under q8+best, w4 within 0.15 of base.
- Census: w4's MoE gate-up and down together under 9 ms a pass (f4: 23.0), the head under 2 ms (f4: 4.55).
- Spec, ratio over plain: reasoning w3 1.30 to 1.60, w5 1.25 to 1.60; code w3 1.00 to 1.25; chat w3 0.95 to 1.15.
- Auto: reasoning 1.30 to 1.65, at least w3 - 0.03; code 1.00 to 1.25; chat 0.98 to 1.15. Most passes on chat
  choose 1 to 3 drafts.
- Memory: the largest used after a generation under 10 GB.
