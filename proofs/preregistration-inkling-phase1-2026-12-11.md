# Prereg: Inkling 2 Mini on CUDA, phase 1 of the decode step, eight bit-identical levers (2026-12-11)

Written before the run. Not edited after its timestamp; deviations go in `-ECARTS.md` beside it.

## Question

A decode step of the fused stack takes 13.8 ms on an L40S (72.5 tok/s) and 28.15 ms on an L4 (35.5 tok/s) after a
32-token prompt (*measured*, stage A, `docs/mesures/inkling-visite-a-2026-12-11.txt`). Stage A showed that fewer
launches do not pay: the step is bound by the device, not by the host. Phase 1 changes what the device does inside
the launches, with the same operations in the same order. Does each lever keep every logit bit, and what does each
give in tok/s, alone and together?

## Object and method

`inkrun --p1 LIST` against `inkrun --p1 none` (the served path, the default), at the commit of this prereg. Eight
levers, each behind its own switch (`llvq_llm::inkling::p1`), in units of their own (`kernels/ink_p1.cu`,
`kernels/moe_tetra_p1.cu`); the served units do not change:

- `gate1`: `glue_gate_apply` at one channel a warp instead of 16 in series.
- `msghoist`: the twelve `glue_msg` launches of a loop pass in one launch at the pass's start.
- `top8`: the selection of `glue_top8` listed by a warp ballot, then the eight weights summed in order by one thread.
- `bf16w`: the router and message-gate weights read as the BF16 words the file stores, widened in the kernel.
- `bar`: the block residual attention of `glue_pre`, `glue_post_attn` and `glue_msg` with its trees batched.
- `prefetch`: extra blocks of `glue_pre` (16 MiB of the attention product rows), `glue_post_attn` (router and MLP
  gate) and the two expert rotations (the routed experts' gate and up, then down) issue `prefetch.global.L2`.
- `rotreg`: the Walsh-Hadamard stages of the expert rotations in registers and shuffles.
- `downslot`: the down projection of the routed experts, one warp a routed expert, summed in ascending order.

The Mac gate holds: the host replay of every lever against the launches it replaces, byte for byte, and 21 mutants
killed, each lever at least one, each mutant's site counted (`llvq-cuda/tests/ink_visit_matches_served.rs`). It does
not see NVRTC's contractions, the memory ordering between SMs, nor any time; this run does.

Job `ops/jobs/inkling-phase1.sh`, one `l4x1` (the default) and, on the operator's word, one `l40sx1`; the whole stack
(`--moe four --glue fused --attn fused+scores --head int4 --events off`), the image at the commit of this prereg:

- oracle first;
- preflight: `none` then `all` at a 4-token prompt and 3 steps, logits compared; the job stops at the first failure;
- `--p1-ab 5` at 32 tokens, full cache: five rounds, each a new cache, the prefill and 31 steps of base, of each lever
  alone and of all, the order rotated by one arm a round; per arm the median of each round, the round range, the
  host issue time, and whether every round wrote the logits of round 0 of base, byte for byte;
- `none` and `all`, each writing its logits, at 32 tokens and at 2,000 tokens of WikiText-2 window 0, bounded cache;
- `all` with `--kernel-times on`: the census.

## Decision rule

The ratio of an arm is base's median step over the arm's, round by round; its median and range are over the rounds.

- An arm is KEPT if every logits file it wrote is byte-identical to base AND its median ratio is at least 1.02 AND
  its round range does not cross 1 (lowest round above 1.00).
- `all` is SERVED if it is byte-identical everywhere (the ab rounds, 32 and 2,000 tokens) AND its median ratio is at
  least 1.05 with the round range above 1.00.
- A logits file that differs is not a speed result: the lever is a fault to find, and it is not kept.
- Each card decides for itself; the rule is applied to the L4 first. A ratio is never carried across cards.

## Signed prediction (this session, before the run)

Saved a step, ms, *estimated* from the audit of 2026-12-11 and stage A's census; the ratio is the arm's tok/s over
base's.

| lever | L40S ms | L40S ratio | L4 ms | L4 ratio | kept (predicted) |
|---|---|---|---|---|---|
| gate1 | 0.10 | 1.007 | 0.12 | 1.004 | no |
| msghoist | 0.12 | 1.009 | 0.12 | 1.004 | no |
| top8 | 0.05 | 1.004 | 0.06 | 1.002 | no |
| bf16w | 0.05 | 1.004 | 0.15 | 1.005 | no |
| bar | 0.30 | 1.022 | 0.35 | 1.013 | L40S borderline, L4 no |
| prefetch | 1.00 | 1.078 | 1.00 | 1.037 | yes |
| rotreg | 0.30 | 1.022 | 0.35 | 1.013 | L40S borderline, L4 no |
| downslot | 0.25 | 1.018 | 0.30 | 1.011 | no |
| all | 1.8 (sum 2.17, shaded) | 1.15 | 2.2 (sum 2.45, shaded) | 1.085 | served on both |

- Logits: byte-identical for every arm and file.
- All together: 13.8 to about 12.0 ms on the L40S, about 83 tok/s; 28.15 to about 25.9 ms on the L4, about 38.5 tok/s.
- Counted launches a step: `msghoist` removes 22 (24 `glue_msg` become 2); the other levers change none.
- Host issue time below the step for every arm, on both cards.

Signed: this session, 2026-12-11.

## Cost (*estimated*)

10 to 15 minutes on an `l4x1`, $0.13 to $0.20 at 0.80 $/h; 8 to 12 minutes on an `l40sx1`, $0.24 to $0.36 at 1.80
$/h. Stage A ran eleven loads in 705 s on the L4 for $0.16; this job runs eight loads, one of them ten arms of five
rounds. 35-minute timeout each, so at most $0.47 on the L4 and $1.05 on the L40S.
