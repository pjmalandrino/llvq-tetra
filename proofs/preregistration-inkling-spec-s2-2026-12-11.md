# Prereg: lossless greedy decoding of Inkling 2 Mini on CUDA with its block drafter, verified by the rows step (stage S2, 2026-12-11)

Status: timestamped on 2026-12-11 before any card job of this stage (OpenTimestamps, `.ots` beside this file).
Cost: carried by the S1 job, which runs this stage after the rows arms (`ops/jobs/inkling-spec-s1.sh`): the job as a
whole 16 to 25 minutes on `l4x1`, $0.21 to $0.33; 13 to 20 minutes on `l40sx1`, $0.39 to $0.60 (*estimated*).
Hard cap: the job's 40-minute timeout. Night budget: $5, shared.
Measured code: the commit that adds this file (branch `debit/inkling-spec-cuda-2026-12-11`); the rows step is the
one of `preregistration-inkling-spec-ft-2026-12-11.md`.

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-inkling-spec-s2-2026-12-11-ECARTS.md`.

## Question

With the checkpoint's own block drafter (`mtp.safetensors`, 318 M BF16 parameters, sha256 7c3b6513...a1d2) proposing
K tokens and the rows step of stage fT verifying `[anchor, d1..dK]` in one pass, does greedy decoding on CUDA emit
exactly the tokens of plain greedy decoding, and how many tokens a second does it gain over it?

## Setup

`inkrun --spec R` under the served stack of the S1 job (same flags), the drafter in BF16 (`inkling::draft`, the
Mac branch's `draft.rs` as committed at `21be8321`, unchanged). Prompts: the first one of each kind of
`ops/inkling/spec-prompts-2026-12-11.json` (the Mac study's rendered prompts): reasoning GSM8K test 0, code MT-Bench
121, chat MT-Bench 081. At most 200 new tokens, stop on token 200010. Both loops read the prompt in pieces of 512
with the visits recorded (the drafter's taps: outputs of visits 4, 22, 40 and the final normed state), then pick the
first maximum of the logits read to the host. Plain: one served one-row step a token. Drafted, K in {3, 5, 7}: one
draft, one rows step of K + 1 rows, the drafts the target agrees with kept, `commit_rows(a + 1)`.

Round 0 runs every arm on every prompt and is the gate; rounds 1 to 3 are timed, the arm order rotated by one a round
and a prompt, each generation on a fresh cache. Every round is gated too. Tokens a second = tokens emitted over the
seconds from the first token to the last; the ratio is over the plain arm of the same round and prompt. Memory: the
driver's used bytes after the resident load, after the drafter's load, and the largest after any generation.
Preflight: `--spec 0 --spec-max-new 16 --spec-k 3` on the same prompts; the job stops on its failure.

## Controls

1. The S1 job's controls (oracle, inputs at their pins), and the drafter file at its sha256 before the run.
2. Gate: every drafted generation's tokens equal the plain generation's on the same prompt, every round, every K.

## Decision rule

| result | reading |
|---|---|
| the gate fails anywhere | the draft route is not lossless on CUDA; no speed is read; the journal names the first differing token, and the fT bits of the same job say where to look |
| the gate passes, ratio at the best K on reasoning above 1.10 on the L40S | `--spec K` is worth serving behind a switch (off by default); the operator decides |
| the gate passes, ratio at most 1.10 | the route waits for the next lever (each expert of the union read once) |

## Signed predictions (this agent, L40S unless said)

- Gate: passes on all 3 prompts, every K, every round (probability 0.8; the flaw named in the fT prereg applies).
- Tokens a pass on reasoning: 2.4 to 3.2 at K = 3, 2.8 to 3.9 at K = 7 (Mac: 2.81 and 3.62); chat 0.5 to 1.0 lower.
- Ratio over plain, reasoning: 1.0 to 1.5 at K = 3, 0.8 to 1.4 at K = 7; code within 0.2 of reasoning; chat 0.7 to
  1.2. The drafter costs 0.2 to 0.5 of a decode step a pass (block, K head calls over the whole int4 table).
- Memory: the drafter adds 0.6 to 0.9 GB; the largest used after a generation stays under 10 GB (16 GB is the limit).
