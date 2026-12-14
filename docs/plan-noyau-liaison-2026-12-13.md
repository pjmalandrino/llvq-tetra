# Inkling 2 Mini on CUDA, stage 1 of the plain step: the glue's sums as fixed trees (2026-12-13)

Status: built and proved on the host, not timed on a card. The lever is `--glue-sums tree` (`llvq serve`, `inkrun`),
`Levers::glue_tree`, off by default. The card job is `ops/jobs/inkling-liaison.sh`, prepared and not launched, under
`proofs/preregistration-inkling-liaison-2026-12-13.md`.

## What this stage changes, and what it does not

The 456 glue launches of a plain step stay 456. K11 closed the folding of launches at x0.93 of the plain step
(`docs/ETAT.md` §6, `docs/mesures/inkling-visite-a-2026-12-11.txt`). This stage shortens what each launch does: the
serial chains of dependent adds inside seven glue kernels.

The rewrite is class B. A float sum in another order gives other bits, so the tree glue's logits differ from the
chain glue's. Three guarantees replace bit identity with the served kernels:

1. Each tree kernel equals its CPU twin bit for bit (`llvq-cuda/tests/twin_glue_tree.h`).
2. A rows pass under the tree order equals the plain step under the tree order, bit for bit: the plain and rows
   kernels of a family share one body, and the speculative loop keeps the tokens of its plain loop.
3. The difference to the chain order is bounded on realistic activations, and the router's top-8 flips are counted.

## The contract of the tree order

`kernels/ink_glue_tree.cu`, every kernel on blocks of `LT` = 256 threads, every add, product and fma written as an
explicit `__fadd_rn`, `__fmul_rn`, `__fmaf_rn`, so NVRTC cannot contract or reorder one.

- Thread partial: thread `p` accumulates the terms `c = p + 256 i`, `i` ascending, by `__fmaf_rn`.
- Warp sum: the xor butterfly at offsets 16, 8, 4, 2, 1.
- Block sum: the eight warp sums in a shared slot each, 24 zero slots after them, the same butterfly over 32 lanes.
- Gate apply: eight sub-lanes a channel; sub-lane `s` of quad `q` takes the ranks `r = 32 i + 4 s + q`, then the
  butterfly at offsets 4, 2, 1.
- Block residual attention (`gt_bar`): the squares of every source, the query dot of every source and the message's
  squares in one batched block reduction of up to 17 sums, then the weighted sum `X` and one block sum of `X²`.

The served kernels use 1,024 threads a block for the block reductions, one warp an output for the router and
gate-down, and one warp for 16 channels for gate-apply. The p1 `bar` lever kept 1,024 threads and lost 0.17 ms on the
L4, by register spills at the 64-register cap and arrays indexed at run time
(`docs/mesures/inkling-phase1-l4-2026-12-11.txt`). The tree kernels use 256 threads and arrays whose every index is
known at compile time.

## The kernels, one by one, on the L4

Baseline: the L4 census of 2026-12-13, today's served form with int8 attention (job 6b1f1d94, `--kernel-times on`,
64 drained steps at context 500, *measured*). The plain step reads 24.64 ms of wall time [23.90, 25.17], the host
issues it in 8.53 ms, so the card holds it. The 889 drained kernels sum to 26.32 ms. The glue's eleven kernels sum to
7.45 ms of that, 28 %: the glue is not half of the step. Attention products (4.87 ms), the experts (8.59 ms with
rotations and activation) and the rest of the attention (4.27 ms) are the other 72 %.

A drained time carries one round trip a launch. On the L4 the drained sum exceeds the wall step by 1.68 ms over 889
launches, so a launch's cost inside the stream is about its drained time minus 1.9 us (*computed*). `glue-sel`, which
does almost nothing, reads 7.08 us drained, so about 5 us is the cost of any kernel in this stream: a launch-latency
floor. No rewrite takes a kernel under about 7 us drained.

| kernel | launches a step | ms a step | us a launch | computes | geometry today | what holds it | tree form | predicted us a launch | ms saved a step |
|---|---|---|---|---|---|---|---|---|---|
| post-attn | 48 | 1.213 | 25.3 | the block residual of the attention output, its norms, the convolution ring, the MLP query | 1 block of 1,024 | a dependent chain: about 14 block sums of 1,024 threads in series | `gt_post_attn`: one batched reduction, then one sum of X², 256 threads | 11 to 14 | 0.54 to 0.68 |
| gate-down | 48 | 1.131 | 23.6 | a message gate's down projection, rank 64, inputs 4,608, 1.8 MB of weights a visit | 1 warp an output, 64 or 192 warps | a dependent chain (144 FMAs a lane) and occupancy (one warp a weight row, too few warps to pull 1.8 MB at the card's rate: about 6 us at 300 GB/s) | `gt_gate_down`: 18 terms a thread, block tree | 11 to 14 | 0.46 to 0.60 |
| gate-apply | 48 | 1.004 | 20.9 | the gate's up projection and the gated update, 2,304 channels, 1.8 MB a visit | 1 warp for 16 channels | a dependent chain (16 channels x 64 ranks a warp) and occupancy | `gt_gate_apply`: 8 sub-lanes a channel, 32 channels a block | 11 to 13 | 0.38 to 0.48 |
| router | 48 | 0.734 | 15.3 | 128 expert scores over 2,304, 1.2 MB of weights | 1 warp an expert | a dependent chain (72 FMAs a lane); the weights alone take about 4 us at 300 GB/s | `gt_router`: 9 terms a thread, block tree | 9 to 11 | 0.21 to 0.30 |
| pre | 24 | 0.510 | 21.3 | the block residual into the attention input | 1 block of 1,024 an output | a dependent chain of block sums | `gt_pre` | 11 to 14 | 0.18 to 0.25 |
| pre-a | 24 | 0.483 | 20.1 | the same, with the two factors a gate starts with | as pre | as pre | `gt_pre`, split gates | 11 to 14 | 0.15 to 0.22 |
| msg | 24 | 0.397 | 16.5 | the messages of a loop layer, four queries | 1 block of 1,024 a query | a dependent chain of block sums | `gt_msg` | 9 to 11 | 0.13 to 0.18 |
| top8 | 48 | 0.749 | 15.6 | the top 8 of 128 scores | 1 block | ranks by comparison: no float chain to reorder | kept (the p1 `top8` lever exists) | - | - |
| post-mlp | 48 | 0.468 | 9.8 | the MLP output into the ring | elementwise | the launch floor | kept | - | - |
| gate-norm | 48 | 0.430 | 9.0 | the RMS norm after a gate | 1 block, one block sum | near the launch floor | kept | - | - |
| sel | 48 | 0.340 | 7.1 | ids and weights for the experts | 8 threads | the launch floor | kept | - | - |

Sum of the saving (*estimated*, drained us a launch saved times launches; the inside-the-stream saving is the same,
the 1.9 us round trip being on both sides): 2.05 to 2.71 ms of a 24.64 ms step, x1.09 to x1.12 if all of it lands.
The house record discounts this: the speed predictions on this path ran 1 to 2 points high, and the nearest relative,
the p1 `bar` lever, lost 0.17 ms on this card. The prereg carries x1.04 to x1.10, x1.07 central: at most about 2 ms
of 24.6, and the x1.10 keep rule is more likely to fail than to pass.

## Is a class B change worth it here

Only for the seven chain kernels, and only because no bit-identical form can shorten a chain: a chain of dependent
adds is the order, and a shorter chain is another order. The bit-identical forms on the table are folds of whole
kernels with the order kept, and K11 measured them on this stack (`docs/mesures/inkling-visite-a-2026-12-11.txt`):
nine folds took 889 launches to 529 and the step lost x0.93 on the L40S and x0.95 on the L4. The loss had one main
cause, A7: the three gate kernels folded behind a ticket recomputed gate-down's warps in every block of 1,024 threads,
so a chain that ran once ran in every block (+28 us a visit on the L4, +1.34 ms a step drained). A9 grew `ad_out` to
1,024-thread blocks and lost 10 us a visit on the L4. Three folds gained and keep every bit: A4 (post-mlp as the
epilogue of the down kernel), A5 (the activation as the epilogue of gate/up) and A6 (msg and pre-a in one launch by
block roles), together about 0.54 ms a step on the L40S and 0.4 to 1.0 ms drained on the L4 (*computed* from that
journal). They sit on branch `debit/inkling-visite-2026-12-11` behind `inkrun --visit fold`.

So the order of work this note recommends: if the card job DROPs the tree order, the next stage is the three gaining
folds alone, bit-identical, reopened under K11's written condition (at least 0.66 ms a step of device time saved on
the L40S, each fold timed). If the job KEEPs it, the folds still apply on top, since A4 and A5 touch no tree kernel.
Fusing the eleven glue kernels into three or four with the order kept was considered and set aside: every fusion
across a chain kernel needs either a grid-wide dependency (a ticket, which K11 showed serializes) or the chain run in
every block (A7's loss).

## What the L4 census must give

The job's `--kernel-times on` runs give, for the plain step under each order, per kernel name:

- `glue-post-attn` and `glue-post-attn-tree`: drained us a launch, launches a step.
- `glue-gate-down` and `glue-gate-down-tree`.
- `glue-gate-apply` and `glue-gate-apply-tree`.
- `glue-router` and `glue-router-tree`.
- `glue-pre` and `glue-pre-tree`; `glue-pre-a` and `glue-pre-a-tree`.
- `glue-msg` and `glue-msg-tree`.
- The kept kernels under both orders, as a control that they did not move: `glue-top8`, `glue-sel`,
  `glue-post-mlp`, `glue-gate-norm`.
- The counted launches a step under each order, which must be equal (456 glue launches).
- The drained step total under each order.

These numbers decide whether a kernel's tree form is kept: a tree kernel slower than its chain kernel on the L4 is a
reason to keep that family on the chain order even if the step gains.

## Quality: why there is no Mac gate

Metal's glue reduces with `simd_sum`, whose order is neither the CUDA chain order nor the tree order. Running the tree
order on the Mac would need a Metal port of `ink_glue_tree.cu` with the same butterflies over 256 threads, which is a
second implementation, not an emulation. A Mac perplexity of such a port would measure the port. So the quality gate is
in the card job: `inkrun --glue-ab 3 --glue-kl w0.json`, teacher-forced on 300 positions of WikiText window w0, the KL
of the tree order from the chain order, the top-1 agreement, and the routings whose set of experts differs.

Estimated flips (*estimated*): the recorded margins of 28,800 visits on the Mac (`lot3-e/runs/routing_600_c256.json`)
put 3 visits under a margin of 1e-6, 8 under 3e-6 and 29 under 1e-5. Two summation orders on the Mac flipped 1 visit
in 28,800, at a margin of 2.04e-5. The host bound on the router's own difference is about 2e-7. Over the 14,400 visits
of 300 positions, 0 to 15 flips, most likely 1 to 5.

## The host proofs

`llvq-cuda/tests/ink_liaison_matches_twin.rs` runs the kernel source on the CPU (`host_grid.h`) through the driver
`host_ink_liaison.cpp`:

- `every_tree_kernel_equals_its_twin`: guarantee 1, 19 cases over the seven families.
- `every_rows_form_equals_the_plain_launches`: guarantee 2, rows against one-row launches row by row, up to 8 rows.
- `the_tree_order_stays_within_a_few_ulps_of_the_chain_order`: guarantee 3, the served kernel against the tree
  kernel on the same inputs, max |diff| under 5e-6 of the RMS of the output.
- `router_top8_flips_are_counted` (release): 512 rows of realistic scores through the served top-8, chain scores
  against tree scores.
- `every_liaison_guarantee_has_a_killed_mutant` (release): each mutant applied once, red, then restored.

## The kernels that stay on the chain order

`top8`, `gate-norm`, `post-mlp`, `sel` and the ring state: none has a chain long enough to shorten. Under the tree
order the gates fall back to the chain kernels when the rank is not a multiple of 32 (the model's is 64). The tree
order is refused beside the phase 1 levers `gate1` and `bf16w`, whose kernels it replaces.
