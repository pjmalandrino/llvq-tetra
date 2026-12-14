# Prereg: what a pass of T rows costs Inkling 2 Mini on CUDA after a held context, through the served prompt path (2026-12-11)

Status: timestamped on 2026-12-11 before any card job of this stage (OpenTimestamps, `.ots` beside this file).
Cost: 10 to 16 minutes on `l4x1`, $0.13 to $0.21; 8 to 13 minutes on `l40sx1`, $0.24 to $0.39 (*estimated*).
Hard cap: 30-minute timeout, so at most $0.40 on the L4 and $0.90 on the L40S. Night budget: $5, shared.
Measured code: commit `47cd8dad` (branch `debit/inkling-spec-cuda-2026-12-11`). Job: `ops/jobs/inkling-spec-s1.sh`.

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-inkling-spec-s1-2026-12-11-ECARTS.md`.

## Question

How many served decode steps does one pass that reads T rows after a held context cost on CUDA, for T in 1, 2, 3, 4
and 8, after 500 and 4,000 tokens, through the prompt path the runtime serves today? Lossless speculative decoding
with the checkpoint's own block drafter pays only if a pass of K + 1 rows costs close to one decode step: on the Mac
it gets 2.81 tokens a pass at K = 3 and 3.62 at K = 7 on reasoning (*measured*,
`docs/mesures/inkling-brouillon-mac-2026-12-11.txt` on branch `recherche/inkling-brouillon-2026-12-11`), and a
3-row pass cost 5.01 decode steps there. On CUDA the cost has never been measured.

## Setup

`inkrun --rows-ab 5 --contexts 500,4000 --rows 1,2,3,4,8 --reps 3` under the served stack (`--moe four --glue fused
--attn fused+scores --head int4 --kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128`), one process a card.
Each several-row arm runs the runtime's own prompt settings on CUDA: experts of all rows in one launch a step, score
bias built on the device. For each context: the WikiText-2 ids (windows w0 then w1) read in pieces of 512, the
model's next 9 greedy tokens g0..g8 decoded by one-row steps (their logits are the reference rows), a rollback. Arms,
each one call on the held context ended by the logits read to the host, then a rollback:

- `dseq`: 8 one-row steps in a row fed g0..g7, the served step; its median is the unit of every ratio.
- `d1`: one one-row step fed g0 right after a rollback (the rings are rebuilt in that call).
- `pT`: the prompt path fed g0..g(T-1), the logits of every row.
- `lT`: `pT` with each layer's seven attention matrices widened to f32 once and kept
  (`attn_dense::set_keep_widened`), instead of widened at every visit. Meant to keep every bit of `pT`.

One warm-up round dropped, then 5 rounds, the arm order rotated by one a round, each arm called 3 times a round and
its median kept. c(arm) = the arm's median over the `dseq` median of the same round; the journal gives the median of
the 5 and their range. After the rounds, per context, one drained pass of `d1`, `p4`, `l4`, `p8`, `l8` under the
phase clock (`inkling::layers::phases`), and one under the kernel census (`--kernel-times` machinery). Preflight:
`--rows-ab 1 --contexts 16 --rows 1,4 --reps 1` on the 32-token prompt; the job stops on its failure.

## Controls

1. `oracle` first on the card, MATCH.
2. Inputs at their pins (the sha256 lines of the job), the 24 layers' codes checked.
3. Every arm writes the same logits at every call (`logits_same_every_call`); otherwise no number of that arm is
   read.
4. `lT` against `pT`: the first call's rows byte-identical, at every T and both contexts.

## What gets published, and what does not get compared

Published: c(T) of `pT` and `lT` with ranges at both contexts, `d1`, the phase split and the census, and per row the
argmax agreement and the largest absolute logit difference against the one-row reference. Not compared: ratios
across cards, absolute times with the Mac lot.

## Decision rule

Read on each card on its own; the L40S row decides the draft route, the L4 row is reported.

| result | reading |
|---|---|
| a control fails | no c(T) is reported for the arms concerned; the journal names the first differing pair |
| `lT` not byte-identical to `pT` | the kept copy is a fault; `lT` is not a speed result |
| min(c(p4), c(l4)) at most 1.6 at both contexts | the prompt path is cheap enough to verify; it still differs from the one-row step in its low bits, so S2's token gate decides whether it serves |
| above 1.6 at one context or both | the prompt path is not the verifier; S2 verifies through a several-row form of the fused one-row step, bit for bit by construction, and this job is its baseline |
| otherwise | not settled, operator decision |

## Signed predictions

Coordinator (2026-12-11, copied as given): "I predict a clean 4-row pass at 1.25 to 1.6 decode steps on L40S (the
union of experts over 3 positions is about 16 instead of 8, so expert bytes double; attention weights are read
once)." A clean pass is not this prompt path: it is the several-row fused step the decision rule names.

This agent, for the arms of this job, L40S: c(p4) 3 to 6 at 500 tokens and 0.5 to 3 more at 4,000, because every
visit widens 53.75 MB of BF16 attention matrices to f32 and copies the held keys and values for the head repeat;
c(l4) 0.5 to 1.5 below c(p4); `lT` byte-identical to `pT`; every row of every arm with the reference's argmax, no
row bit-identical to it. Flaw: the host reads the routing of every visit, 48 waits a pass, which may cost more than
the bytes on a fast card.
