# Prereg: what a T-row pass built on the fused one-row kernels costs Inkling 2 Mini on CUDA, and whether it keeps every bit (arm fT, 2026-12-11)

Status: timestamped on 2026-12-11 before any card job that runs arm fT (OpenTimestamps, `.ots` beside this file).
Cost: carried by the S1 job, which now runs this arm too (`ops/jobs/inkling-spec-s1.sh`): 12 to 19 minutes on
`l4x1`, $0.16 to $0.25; 10 to 16 minutes on `l40sx1`, $0.30 to $0.48 (*estimated*). Hard cap: the job's 30-minute
timeout. Night budget: $5, shared.
Measured code: commit `d61cdd83` (branch `debit/inkling-spec-cuda-2026-12-11`), kernels of `656eca9b`.
Deviation of the S1 prereg that this arm causes: `preregistration-inkling-spec-s1-2026-12-11-ECARTS.md`.

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-inkling-spec-ft-2026-12-11-ECARTS.md`.

## Question

Can the verifier of a lossless draft route on CUDA be a T-row pass that keeps the one-row step's bits, and what does
it cost in served decode steps? The prompt path (arms pT, lT of S1) differs from the one-row step in its low bits.
Arm fT is built from the served one-row kernels themselves: each kernel's text is reused as a device function per
row (`llvq_cuda::bodies`), and the kernels that read weights hold T sums per weight row, each in the served order.

## What fT does, per visit

- `pre`, the gates and their norms, the post-attention glue, the router, the top eight and the routing: one launch
  each for the T rows (grid times T), the router's weight rows read once.
- Attention: products and output projection read each BF16 weight row once for the T rows; the finish launch, the
  scores (row t sees the positions the one-row step at `pos0 + t` sees) and the cache append for the T rows.
- Routed experts: the served gate/up, activation and down rotation on the T x 8 slots of a flat routing, the input
  rotation and down reading each slot's row. **Each slot reads its expert's weights: a duplicate expert across rows
  is read again** (from L2 when it is still there); the union is not formed. This is short of the coordinator's
  design, which reads each expert of the union once.
- Embedding, final input, norm and head: row by row, the one-row step's calls.
- No convolution ring moves during the pass. `commit_rows(n)` then writes each ring as n one-row steps leave it
  (one launch a ring) and cuts the cache back to n positions. A rejected draft needs no rollback.

## Setup

The S1 job as preregistered, with the arms fT added for every T of `--rows` (1, 2, 3, 4, 8) in the same rotation,
three calls a round, the median kept. An fT call is timed from the call to its logits on the host and the commit of
its T rows. The census and the phase clock also take f4 and f8. After the rounds, per context, the commit check: for
each T and each kept count m in {0, T/2, T} below 8, `forward_rows(g0..g(T-1))`, `commit_rows(m)`, then one one-row
step fed g(m), its logits against the reference row m.

## Controls

1. The S1 controls 1 to 3 hold for fT.
2. The host replay of every rows kernel family against T one-row launches is byte for byte, 13 mutants killed
   (`llvq-cuda/tests/ink_rows_matches_served.rs`, *measured* on the Mac CPU). On the card, NVRTC compiles the same
   bodies in another unit; that it emits the same arithmetic is what this job tests.

## Decision rule

Read on the L40S; the L4 row is reported.

| result | reading |
|---|---|
| every fT row bit-identical to the one-row reference, and every commit check bit-identical, at both contexts | fT is the lossless verifier of S2 |
| an fT row differs in its bits but every argmax and every commit check's next token agree | fT is the verifier of S2 under the token gate (3 prompts x 200 tokens identical to plain decode); the journal names the first differing kernel by bisection on the next job |
| an argmax differs or a commit check gives another token | fT is not served; S2 waits for the fault |
| c(f4) at most 1.6 at both contexts | S2 measured at K = 3 first |
| c(f4) above 1.6 | S2 still measured (the gain is 2.81 tokens over c(f4) at the Mac acceptance), and the union of experts is the next lever |

## Signed predictions (this agent, L40S unless said)

- Bits: every fT row bit-identical to the one-row reference at both contexts and every T; every commit check
  bit-identical. Flaw: NVRTC may contract a multiply-add differently in the new unit.
- c(f1) 1.00 to 1.15 (the same launches, one more commit launch a ring and two launches a visit for the split router).
- c(f4) 1.5 to 2.4 at 500 tokens, 0.0 to 0.3 more at 4,000; c(f8) 2.3 to 4.0. The attention weight rows (3.84 ms
  of 13.8 a step, coordinator) are read once; the expert bytes grow with the T x 8 slots, softened by L2 hits on
  duplicate experts; the head (one launch a row over the whole table) and the embedding are paid T times.
- c(f4) below c(l4) by at least 1.0 decode step at both contexts.
- Added memory at the end of the run under 0.1 GB against S1 alone: four small units and T-row scratch.
