# Prereg: Inkling 2 Mini on CUDA, phase 2, the expert matrices with memory in flight (2026-12-11)

Written before the run. Not edited after its timestamp; deviations go in `-ECARTS.md` beside it.

## Question

On the L4 the routed experts' gate-up and down kernels read at 59 % and 39 % of the card's usable bandwidth, against
96 % for the attention products (*computed* from the census of job `6b1c6bc4cc12545d6562f71f`,
`docs/mesures/inkling-phase1-l4-2026-12-11.txt`): they are bound by latency, not by bytes. Two new kernels keep the
served sums and put more memory in flight. Do they keep every logit bit, and what do they give, alone and with the
five small levers of phase 1?

## Object and method

Two new switches of `inkrun --p1` (`llvq_llm::inkling::p1`), off by default, in `kernels/moe_tetra_p1.cu`:

- `down2`: `moe_tetra_down2`, one warp an output row as served, one accumulator per routed expert (8 at most; above
  that the served kernel runs), the eight experts' word loads issued before their products, the activations read
  from memory instead of staged behind `__syncthreads`, no shared memory.
- `gu2`: `moe_tetra_gu2`, two consecutive output rows a warp (same matrix, same expert), both rows' loads issued
  before their products, no staging, no shared memory.

Each lane sums its blocks lane, lane + 32, ... in ascending order, as the served kernels do for every tile that is
a multiple of 32 blocks, then the same warp tree and the same epilogue; for down the experts are added in ascending
order from +0 as served. The Mac gate holds: the host replay of both kernels against the served ones, byte for byte,
at the model's shapes, with tails, with 1, 3, 5 and 8 experts, and 7 mutants killed, each site counted
(`llvq-cuda/tests/ink_visit_matches_served.rs`, `p2_*`).

The named sets: `five` = gate1 + msghoist + top8 + bf16w + rotreg; `best` = five + down2 + gu2.

Job `ops/jobs/inkling-phase1.sh` with `ARMS=five,down2,gu2,best`, one `l4x1` and one `l40sx1`, the stack of phase 1
(`--moe four --glue fused --attn fused+scores --head int4 --events off`), the image at the commit of this prereg:

- oracle first;
- preflight: none then best at a 4-token prompt and 3 steps, logits compared; the job stops at the first failure;
- `--p1-ab 7 --p1-arms five,down2,gu2,best` at 32 tokens, full cache: seven rounds, each a new cache, the prefill and
  31 steps of base and of each arm, the order rotated by one arm a round; per arm the median of each round, the
  round range, and whether every round wrote the logits of round 0 of base, byte for byte;
- best with `--kernel-times on`: the census.

## Decision rule

The ratio is base's median step over the arm's, round by round; its median and range are over the seven rounds.

- An arm (down2, gu2, best) is KEPT on a card if every logits file it wrote is byte-identical to base AND its median
  ratio is at least 1.02 AND its lowest round is above 1.00.
- five is judged by its own prereg (`proofs/preregistration-inkling-phase1-five-2026-12-11.md`, 1.03), see its
  `-ECARTS.md` for the change of job.
- Each card decides for itself. A ratio is never carried across cards.
- A logits file that differs is a fault to find, not a speed result.

## Signed prediction (this session, before the run)

Saved a step in ms, *estimated*; the drained census times move a little more than the plain step.

| arm | L4 ms | L4 ratio | L4 kept | L40S ms | L40S ratio | L40S kept |
|---|---|---|---|---|---|---|
| five | 1.1 | 1.040 | yes (1.03) | 0.8 | 1.06 | yes (1.03) |
| down2 | 0.8 | 1.030 | yes | 0.5 | 1.037 | yes |
| gu2 | 0.45 | 1.016 | no | 0.2 | 1.015 | no |
| best | 2.0 (sum 2.35, shaded) | 1.08 | yes | 1.3 (sum 1.5, shaded) | 1.10 | yes |

- Logits: byte-identical for every arm.
- Census of best on the L4: `moe_tetra_down2` 28 to 36 us a launch against 53.5 served; `moe_tetra_gu2` 58 to 66 us
  against 73.8 served (`inkling-cuda-kernels-2026-11-24.txt`).
- Counted launches a step: 867 for five and best (msghoist), 889 for down2 and gu2.

Basis: down moves 5.4 MB a visit, a byte floor of 21 us on the L4 (261 GB/s usable) and 7 us on the L40S (751),
plus about 7 us of launch; gate-up moves 10.8 MB, floors of 41 and 14 us. The served down kernel runs 8 experts in
series behind 16 barriers; down2 has none and 8 loads in flight a lane. gu2 only doubles the loads in flight and
drops the staging, hence the smaller gain.

Signed: this session, 2026-12-11.

## Cost (*estimated*)

8 to 11 minutes a card, of which about 2.5 to stage the inputs: $0.11 to $0.15 on an `l4x1` at 0.80 $/h, $0.24 to
$0.33 on an `l40sx1` at 1.80 $/h. 15-minute timeout each, so at most $0.20 and $0.45.
