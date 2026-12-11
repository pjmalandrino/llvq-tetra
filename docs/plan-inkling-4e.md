# Plan: fewer launches per Inkling 2 Mini decode token on CUDA, toward a 4E-style persistent step

Goal approved by the operator on 2026-12-11. One Inkling 2 Mini decode token on CUDA costs 889 counted launches and
about 13.9 ms on an L40S (72.2 tok/s, *measured*, `docs/mesures/inkling-cuda-kernels-2026-11-24.txt`); the 4E route of
the dense Qwen3 files serves a token in one launch. This plan goes there in four stages, each with its launch count
after, its gate and its risk. Every stage keeps tokens and logits bit for bit against the path it replaces (class A);
a stage that cannot is stopped and reported, it does not slide into the ±0.12 % band of class B. Stage 1 is
implemented, NOT SERVED, and unmeasured on a card.

## 1. Where the 889 launches go

The count is the one `crate::inkling::count_launch()` makes, at its sites in `glue.rs` (`Launch`), `attn_dense.rs`,
`attn_scores.rs`, `attn_bias.rs`, `fused_cuda/moe.rs` and `fused_cuda/head.rs`. It is *computed* from the code for
LLVQ_S (dense BF16 attention, experts resident in Tetra codes, fused glue, routing on the card) and matches the
kernel table of the journal launch for launch.

A token makes 48 layer visits: layers 0 to 5 and 18 to 23 once, the loop layers 6 to 17 three times. Eight visits
are full attention, 40 sliding: layers 5 and 23 once, layers 11 and 17 on each of their three passes, 2 + 6 = 8. The 24 visits of passes 2 and 3 carry messages; the other 24 do not.

| part | launches a visit | visits | a step |
|---|---|---|---|
| attention: products, finish, `attn_row`, out | 4 | 48 | 192 |
| experts: `moe_rot` ×2, `moe_tetra_gu`, `moe_act`, `moe_tetra_down` | 5 | 48 | 240 |
| glue, visit without messages: pre, post-attn, router, top8, sel, post-mlp | 6 | 24 | 144 |
| glue, visit with messages: msg, pre-a, gate down, apply, norm (pre gates), post-attn, gate down, apply, norm (MLP gate), router, top8, sel, post-mlp | 13 | 24 | 312 |
| head: `tv_emb_q4_xf` | 1 | 1 | 1 |
| total | | | 889 |

The journal's per-kernel line agrees: apply, down, norm, post-attn, post-mlp, router, sel and top8 at 48 a step,
msg, pre and pre-a at 24. Glue is 456 of the 889 and 36 % of the drained kernel time on the L40S (*measured*).

The counter does not see every launch. Candle ops outside the counted sites add about 175 a step (*estimated* from
the code): the f16 cast of the hidden row before each MoE call (48), the two `slice_set` copies of `append_kv` a
visit (96), and about 30 for the embedding norm, the last block residual, the final norm and the softcap. The
journal's 889 is the counted figure; stage measurements report the counted figure and say that it is one.

Coded attention (LLVQ_XS, LLVQ_XXS) changes the attention row and is another agent's work; this map is LLVQ_S's.

## 2. What 4E gives and what Inkling needs beyond it

4E (`llvq-cuda/kernels/llvq_pers.cuh`, `llvq-cuda/src/pers/`, `llvq-llm/src/persist4e_cuda/`) is one cooperative
launch a token, one CTA per SM, 512 threads, grid barriers between phases (218 a token on the 4B), rows claimed from
a global counter, bit for bit with the multi-launch path because every reduction is written out with its order.
Reusable as it stands: the grid barrier and its reset, the row-claim loop, the Tetra row decode, the split-KV
attention for full layers, the module cache and the launch plumbing.

Inkling needs what 4E never had:

- the router and its top 8: expert ids known only after a barrier, read from global memory by every CTA;
- the expert gather: the MoE pointer table indexed by those ids, 8 experts a token among 128;
- sliding windows of 512 on ring caches, and full slots beside them, in the same step;
- the attention sink and the attention gate;
- the low-rank gates (rank 64), the block residual attention and the messages between passes;
- 48 visits a token instead of 36 layers, the loop layers revisiting their weights.

## 3. Stages

| stage | what | counted launches a step after | gate | risk |
|---|---|---|---|---|
| 1 | chained glue: three ticket-tail kernels replace eight glue kernels a message visit and three a plain visit | 721 (−168, *computed*) | host probe word for word against the served glue, both contraction modes, CTA orders permuted, mutants; on a card, tokens and logits bytes against `--glue fused` | low: same expressions; the fence and ticket are unproven until a card runs them |
| 2 | experts: `rot_in` into the gate/up prologue, act and `rot_down` into the down prologue, post-mlp into the down epilogue, the f16 cast folded | about 529 (−192, *computed*) | probe and card bytes against stage 1 | medium: the epilogue changes who writes `y`; the rotation must keep its summation order |
| 3 | attention side: finish and `attn_row` merged, out and post-attn chained, the two `append_kv` copies into the products kernel | about 300 to 380 (*estimated*) | card bytes; coordinated with the coded-attention work, which owns `ink_attn.cu` and `attn_dense.rs` | medium: shared files, two kinds of slot |
| 4 | one persistent cooperative launch a token, 4E's skeleton with the needs of §2 | 1 to a few (*estimated*) | tokens and logits bytes against stage 3 on both cards | high: data-dependent expert ids behind a barrier, 48 visits of barriers, register pressure |

Stage 1 is first because it is the cheapest proof that a ticket tail (a grid's last block to finish runs the serial
part, `__threadfence` then an atomic count) is exact here, with no cooperative launch and no grid barrier. Stages 2
and 3 can go in either order; stage 4 waits for both, and for a measurement that says the launches, not the
bandwidth, are what is left.

Four speed predictions on this path in a row were too high (journal of 2026-11-24). The prediction for each stage is
written low: stage 1, 0 to 5 % a step on the L40S (*estimated*: 168 launches at 1 to 4 µs is 0.17 to 0.67 ms of
13.9 ms).

## 4. Stage 1 as implemented

`llvq-llm/kernels/ink_glue_chain.cu` holds three kernels, compiled with the served text in one NVRTC unit only by
`Glue::new_chained`; the served unit `ink_glue.cu` keeps its bytes.

- `glue_pre_msg` = `glue_msg` + stage A of `glue_pre`: four blocks, block 3 the message, blocks 0 to 2 the factors.
- `glue_gate_tail` = gate apply + gate norm: the warps of the apply, NSG to a block, then the last block norms each
  row it reads back with `__ldcg`.
- `glue_route` = router + top8 + sel: one warp a block for the scores, the last block ranks, sums and writes the
  routing words.

A message visit goes from 13 glue launches to 8, a plain visit from 6 to 4: 456 to 288 glue launches, 889 to 721 a
step (*computed*). The expressions, their lanes and their order are the served ones; no result depends on the
block count or the order blocks finish in, which the probe checks by permuting it.

It runs behind `--glue chain` in `inkrun` only. `GlueKind::Chain::check_served` refuses it at every served door
(`llvq`'s model stacks and `inkchat`) with "NOT SERVED"; off CUDA it is refused. It takes the single-token decode
step; a prompt and a recorded step take the fused path.

Gates: `llvq-llm/tests/inkling_glue_chain.rs` compiles `llvq-llm/tests/host_ink_glue_chain.cpp`, the served and
chained texts run as host C++ through `llvq-cuda/tests/host_grid.h`, and compares them word for word on eight
visits (toy and real sizes, both layer kinds, 0 to 4 block states, 0 to 2 previous passes, a router tie, permuted
CTA orders), with and without contraction; nine mutants of the chained text must each turn it red. Not covered
without a card: NVRTC's own contraction of the two texts, the fence and ticket with blocks truly concurrent, the
speed. The draft prereg `proofs/preregistration-inkling-glue-chain-2026-12-11-BROUILLON.md` asks for those.
