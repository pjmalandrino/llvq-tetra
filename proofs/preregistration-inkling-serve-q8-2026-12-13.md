# Prereg: the int8 attention and the speculative loop as the served defaults of Inkling 2 Mini on CUDA (2026-12-13)

Status: timestamped on 2026-12-13 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-serve-q8.sh`, on `l40sx1`: about 25 minutes, 20 to 35, $0.75 at 1.80 $/h
(*estimated*, the job's header). Hard cap: the 50-minute timeout, $1.50. It needs a new image, published at the commit
that adds the job script.
Measured code: on `debit/inkling-perf-2026-12-13`, commit `9d94402d` (the server options `--attn-q8` and `--p1`, and
`--speculative` resolved by load), `4f09464d` (the int8 attention served by default on CUDA) and `291582b5` (the
speculative loop served by default on CUDA when the local file names the drafter), and the job script's commit after
them, which changes no Rust.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-serve-q8-2026-12-13-ECARTS.md`.

## Question

The operator decided on 2026-12-13 to serve two forms by default on CUDA: the int8 g64 attention ("Go int8") and the
speculative loop ("Spec défaut oui"). Both defaults are committed, each in a commit of its own that reverts alone. This
job does not decide them. It checks what a user of `llvq serve` gets from them on one L40S:

1. Does the int8 attention make the server faster, in both loops, for less memory?
2. Does the speculative loop keep its answers identical to the plain loop's under the int8 attention, as it does under
   BF16?
3. Does a server started with no form flag take the int8 attention and the speculative loop?
4. Does the int8 attention's quality on this card read as it did on the L4 (KL of int8 from BF16)?
5. A reading: what `--p1 five` adds on top of the speculative int8 server. It stays off by default.

## Setup

Card: one L40S (`l40sx1`). Model: the 24-layer file set of `inkling-perf-2026-12-13`, the int4 tables, the fused
stack, the drafter `mtp.safetensors` (sha256 `7c3b6513`) named in the local file of every server. Inputs at the pins of
`ops/jobs/inkling-perf.sh`.

Prompts: the six held-out prompts and the TypeScript edit prompt of `ops/inkling/serve-prompts-perf-2026-12-13.json`,
on `/api/chat`, temperature 0, `think: true`, 200 new tokens (2,400 for the edit). Each server: round 0 then 3 timed
rounds, then a second turn and a streamed answer: 30 answers.

Servers, each form named on the command line, never left to the new defaults:

| server | flags |
|---|---|
| `plain-bf16` | `--attn-q8 off --speculative off --p1 none` |
| `plain-int8` | `--attn-q8 on --speculative off --p1 none` |
| `spec-bf16` | `--attn-q8 off --speculative on --p1 none` |
| `spec-int8` | `--attn-q8 on --speculative on --p1 none` |
| `spec-int8-five` | `--attn-q8 on --speculative on --p1 five` |
| `default` | none; round 0 then 1 timed round: 16 answers |

Quality: `inkrun --q8-ab 3 --q8-kl w0.json --q8-kl-from 32 --q8-kl-n 300` at the 32-token prompt of `tokens.json`,
full cache, both forms held in one process, the fused stack and `--events off`.

Metric: tok/s, a kind's `eval_count` over its `eval_duration`, summed over its prompts, a round; the median of the 3
timed rounds with their range; ratios formed round by round, then their median and range. Memory: `memory.used` of
`nvidia-smi` every 250 ms over each server's life, its maximum.

## Controls

1. `oracle Qwen/Qwen3-0.6B 64 cuda` prints MATCH.
2. Every input at its pin (the job checks each sha256).
3. Identity within each attention form: `spec-bf16` gives the answers of `plain-bf16` (content, reasoning,
   `eval_count`, `done_reason`), 30 of 30; `spec-int8` those of `plain-int8`, 30 of 30.
4. `spec-int8-five` gives the answers of `plain-int8`, 30 of 30 (the five levers are meant to keep every bit).
5. The `default` server's log names `attention: int8 g64` and `speculative: on` and no phase 1 line, and its 16 answers
   equal `spec-int8`'s of the same round and prompt.
6. The KL of int8 from BF16 has a mean of 0.005 or less and a top-1 agreement of 290 of 300 or more, and the int8
   values decode to the Mac reading's sha256 `d4cb2bf2`.
7. Each server's log names the form its flags asked for, and only that one.

If control 3 fails for a form, no tok/s of the speculative arm of that form is published. Between the forms, the
answers are expected to differ (class B): the job reports how many differ and the first differing character of the
reasoning then the text, as a reading, not a gate.

## What gets published, and what does not get compared

Published: every server's tok/s per kind, the five ratios (`plain-int8` over `plain-bf16`, `spec-bf16` over
`plain-bf16`, `spec-int8` over `spec-bf16`, `spec-int8` over `plain-bf16`, `spec-int8-five` over `spec-int8`), the
peaks, the identity counts, the between-forms reading, the KL.

Not compared: ratios across forms as an identity (the texts differ, so the token counts and the drafts' acceptance
differ too: a ratio across forms mixes the kernel's speed with another text); any figure with `inkrun`'s as a gain;
any figure across cards.

## Decision rule

| what | holds when | otherwise |
|---|---|---|
| the int8 default | controls 3, 5 and 6 hold, `plain-int8` over `plain-bf16` is x1.05 or more on reasoning, code and chat, `spec-int8` over `spec-bf16` x1.00 or more on every kind, and each int8 peak is at least 0.4 GiB under its BF16 peak | not confirmed as written: the operator decides whether to revert `4f09464d` |
| the speculative default | control 3 holds for int8 and control 5 holds | not confirmed: the operator decides whether to revert `291582b5` |
| `--p1 five` | a reading only; it stays off by default whatever it reads | |

Partition checks. int8: x1.12 plain, x1.04 speculative, -0.56 GiB, identity 30/30, KL 0.0009 holds; x1.12 plain and
x0.98 on chat under the speculative loop does not; any identity failure does not. Speculative: 30/30 and 16/16 holds;
29/30 does not.

## Signed prediction

All *estimated*.

- `plain-int8` over `plain-bf16`: reasoning, code, chat x1.13 [1.08, 1.18]; edit x1.10 [1.05, 1.15]. Rationale: the
  L4 step gained x1.154 (`inkling-attn-q8-cuda-2026-12-11.txt`); the L40S bench read plain 84.7 under int8 + five
  against 72.4 base, x1.17 with five's few per cent inside.
- `spec-bf16` over `plain-bf16`: as `inkling-perf-2026-12-13`: edit x2.64, reasoning x1.74, code x1.20, chat x1.10,
  each within 0.05.
- `spec-int8` over `spec-bf16`: reasoning x1.05 [1.02, 1.09], code x1.05 [1.02, 1.09], chat x1.08 [1.04, 1.12], edit
  x1.04 [1.00, 1.08]. Rationale: the bench's auto arms read reasoning 142.6 against 134.3, code 109.8 against 102.9,
  chat 89.1 against 80.1 under int8 + five; five's part removed. Flaw: other texts, other acceptance.
- `spec-int8` over `plain-bf16`, what the default gives a user against the published plain server: edit x2.75
  [2.4, 3.0], reasoning x1.83 [1.6, 2.0], code x1.26 [1.1, 1.4], chat x1.19 [1.1, 1.25].
- `spec-int8-five` over `spec-int8`: x1.02 [1.00, 1.04] on each kind.
- Peaks: `plain-bf16` 9.85 GiB, `plain-int8` 9.3 [9.1, 9.5], `spec-bf16` 10.51, `spec-int8` 9.95 [9.7, 10.1]. The int8
  form saves 0.604 GB of BF16 rows (*measured* on the L4); the conversion at load is layer by layer.
- Identity: 30 of 30 in each form, 30 of 30 for five, 16 of 16 for the default.
- Between the forms: 5 to 7 of the 7 round-0 first answers differ; the first difference within the first few hundred
  characters of the reasoning.
- KL mean 0.0009 [0.0006, 0.0015], top-1 295 to 299 of 300; one-row step of int8 over BF16 x1.13 [1.08, 1.18].
- Duration 25 minutes [20, 35].
