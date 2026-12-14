# Prereg: a several-row step of Inkling 2 Mini on the Mac that keeps every bit and costs close to one decode step (2026-12-11)

Status: timestamped on 2026-12-11 before any measurement of this lot (OpenTimestamps, `.ots` beside this file).
Cost: 0 $, local Mac only, no HF job. Hard cap: about 4 hours of Mac GPU time over the whole lot.
Measured code: commit `2020f6c` (branch recherche/inkling-brouillon-2026-12-11).

A timestamped prereg is no longer edited. A deviation is written in
`preregistration-inkling-verif-lignes-2026-12-11-ECARTS.md`.

## Question

Can the step that reads several rows after a cached context (a draft verify pass, and every prompt piece) cost close
to one decode step plus a small cost a row, with logits byte-identical to what that step produces today? The
previous lot (`docs/mesures/inkling-brouillon-mac-2026-12-11.txt`, commit 618efe50) read 4.81, 5.01 and 6.05 decode
steps for 2, 3 and 8 rows after 500 tokens, and closed the draft route on that step alone.

## Setup

Object: the served LLVQ_S file, `~/.llvq/models/sha256-1e9314db.../inkling.json`, loaded by
`llvq_runtime::inkling::load_for_measurement`, as in the previous lot. Binary `inkverify` (crate `llvq-runtime`,
measurement only), `cargo build --release -p llvq-runtime --features metal --bin inkverify`.

Two paths for a several-row call, chosen per call in one process (`set_path` in `inkverify.rs`):
- reference: what the engine runs today (the seven BF16 attention matrices widened to new f32 tensors at every
  visit, the experts one at a time, the score bias built on the host).
- lean: three switches, each meant to keep every bit (class A): the attention products read the BF16 matrices in
  place through candle's own GEMM source with the right-hand loader reading BF16 (`attn_wgemm`,
  `layers::set_bf16_products`); the experts of all rows in one launch a step (`set_moe_batch_rows`, gated class A
  on Metal on 2026-11-26); the score bias on the device (`attn_bias::set_on_device`, gated class A on 2026-11-26).
  The served loader is not changed.

Steps, in this order, each through `~/.llvq-guard/heavy.sh` after `uptime` and `memory_pressure -Q`:
1. Kernel gates: `cargo test --release -p llvq-llm --features metal --test inkling_attn_wgemm --test
   inkling_moe_rows --test inkling_attn_bias`. Then one mutant of the in-place loader (each widened weight scaled by
   1 + 2^-7 in the derived MSL), site counted, must turn `inkling_attn_wgemm` red.
2. G1, `inkverify ident --ctxs 0:500,2000:2500,0:4000 --rows 2,3,4,8`: for each window of
   `docs/mesures/inkling-mac-prefix-2026-11-26-brut/long.json`, the window read by both paths, then 2, 3, 4 and 8
   rows on the held context by both paths, every logit compared as f32 bits. The same mutant must make it fail.
3. Attribution, no gate: `inkverify diag --ctx 500 --rows 2,4,8 --rounds 3 --cfgs base,rows,bias,inplace,lean`.
4. G2, `inkverify verify --ctx 500,4000 --kmax 8 --rounds 7 --reps 3 --lean on`: the previous lot's protocol (one
   warm-up round dropped, arms rotated a round, three calls an arm a round, median), with arms `l2`..`l8` beside
   `d1`, `c1`, `v2`..`v8`. c(K) = arm median over the `d1` median of the same round; median of 7, range of the 7.
   Then the drained phase split of `d1`, `c1`, `v3`, `v4`, `v8`, `l3`, `l4`, `l8`.
5. Prompt read: `inkverify ttft --n 2000 --rounds 7`: a 2,000-id prompt read through the served prompt path
   (pieces of 512) to its first token on the host, reference against lean, alternated, one warm-up round dropped.

Before this prereg, one `inkverify diag` process (an earlier form of step 3) was started at 21:34 and killed during
its model load, on the operator's order to free the GPU. It printed no timing and its log is empty; nothing from it
is used.

## Controls

1. G1 holds before any time is reported as a gain of the lean path.
2. The lean arms read their products in place (`bf16_product_calls` above zero in the reports).
3. The mutant of step 1 is seen red in both the kernel test and `ident`.
4. A round with load above 6 at its start is reported, and the lot pauses if the operator's applications hold the GPU.

## What gets published, and what does not get compared

Published: c(K) of both paths at N = 500 and 4,000 with their ranges, the phase split, the identity result, the
prompt-read ratio. Not compared: absolute milliseconds across runs or with the previous lot (the machine is shared);
no ratio across processes.

## Decision rule

G1: every compared pair equal, on 3 windows and T in {2, 3, 4, 8}, and the prompt reads equal.
G2: median c_lean(4) at N = 500 at most 2.0, over 7 alternated rounds.
G3 (*computed*): speedup(K) = tokens a pass / (c_lean(K + 1) + drafter(K)), with the measured reasoning acceptance
and drafter cost of the previous lot: K = 3, 2.81 / (c_lean(4) + 0.20); K = 7, 3.62 / (c_lean(8) + 0.34). G3 holds if
one K reaches x1.30.

| G1 | G2 | G3 | reading |
|---|---|---|---|
| fails | any | any | no gain is reported; the journal names the first differing pair; the lean path is not adoptable |
| holds | holds | holds | the verify step no longer closes the draft route on this Mac; serving the lean path is the operator's decision |
| holds | holds | fails | the step is cheap enough by G2 but the route still does not pay at the measured acceptance |
| holds | fails | any | the journal gives the phase table of `l4` and names what would remove the remaining time |
| otherwise | | | not settled, operator decision |

## Signed prediction (coordinator, 2026-12-11; copied as given)

- A 4-row verify step after a 500-token context costs 1.4 to 2.2 decode steps (point 1.7).
- 2 rows: 1.2 to 1.8 decode steps.
- 8 rows: 1.8 to 3.0 decode steps.

Rationale: the previous lot's phase split put most of the jump in the widened attention matrices, the per-expert MoE
and the cache copies, and the extra rows were nearly free (v8 / v2 = 1.26). Known flaw: that split was taken with the
device drained at every phase boundary, which inflates each phase; the 48 host reads of the routing a call stay in
the lean path, and their cost was never isolated.
