# Prereg: Inkling 2 Mini on CUDA, stage A of the visit study, one decode visit in fewer kernels (2026-12-11)

Written before the run. Not edited after its timestamp; deviations go in `-ECARTS.md` beside it.

## Question

A decode step of the fused stack issues 889 counted launches, plus 175 to 235 candle launches the counter does not
see (*computed*, `docs/mesures/inkling-visite-etude-2026-12-11.txt` section 1). It runs at 72.2 tok/s on an L40S
after a 32-token prompt (*measured*, job `6b04d2fdc97b8ed4fcd6c0a0`, 2026-11-24) and 36.2 to 36.8 on an L4. Stage A
folds the glue kernels into their neighbours, with the same operations in the same order. Does it keep every logit
bit, and what does it give in tok/s?

## Object and method

`inkrun --visit fold` against `inkrun --visit base` (the served path, the default), at the commit of this prereg.
The nine folds of the study's section 3, all built, none dropped:

- A1 and A8: `glue_router`, `glue_top8`, `glue_sel` in one launch (`iv_router_top8`, a ticket).
- A2: the f16 cast before the input rotation, folded into it (`moe_rot_in_f32`).
- A3: the two `slice_set` copies of the key and the value, stored by `ad_finish_kv`.
- A4: `glue_post_mlp` in the down launch (`moe_tetra_down_post`).
- A5: `moe_act` in the gate and up launch (`moe_tetra_gu_act`).
- A6: `glue_msg` and stage A of `glue_pre` in one launch (`iv_msg_pre_a`).
- A7: `glue_gate_down`, `glue_gate_apply`, `glue_gate_norm` in one launch (`iv_gates`, a ticket a gate).
- A9: `ad_out` and stage A of `glue_post_attn` in one launch (`iv_out_post_attn`, a ticket).

Counted launches a step after A: 24 visits of 10 and 24 of 12, plus the head, 529 (*computed* from the code). The
folds live in units of their own; the served units do not change. The Mac gate holds: the host replay of every fold
against the launches it replaces, byte for byte at the model's shapes with the CTA order permuted, and 17 mutants
killed (`llvq-cuda/tests/ink_visit_matches_served.rs`). It does not see NVRTC's contractions nor the memory ordering
between SMs; this run does.

Job `ops/jobs/inkling-visite-a.sh`, one `l40sx1` and one `l4x1`, the whole stack (`--moe four --glue fused --attn
fused+scores --head int4 --events off`), the image at the commit of this prereg:

- oracle first;
- base and fold, each writing its logits (the prompt's last position and 31 steps), at the 32-token prompt and at
  2,000 tokens of WikiText-2 window 0, with `--kv-window full` and `--kv-window bounded`; fold with the rollback gate
  on the bounded cache at 32 tokens;
- `--visit-ab 5` at 32 tokens, full cache: five rounds, each a new cache, the prefill and 31 steps of base and of
  fold, the first arm alternating; per arm the median of each round, the round range, and the host issue time
  (from the step's start until `CausalLm::step` returns, before the read back, no drain);
- fold with `--kernel-times on`: the census.

## Decision rule

ADOPT if every logits file compared is identical, byte for byte, AND on the L40S the ratio of the fold's tok/s to
the base's (median of the five round medians) is at least 1.05 with the round ranges disjoint. Otherwise CLOSE stage
A. The L4 is reported and does not decide.

A logits file that differs is not a speed result: it is a fault to find, reported as such, and stage A closes on it.

## Signed prediction (the main session, before the run)

| quantity | predicted |
|---|---|
| logits, every compared file | byte-identical |
| counted launches a step, fold | 529 (+-10) |
| L40S, fold, tok/s at 32 tokens | 75 to 84 (base 72.2, *measured* 2026-11-24) |
| L4, fold, tok/s at 32 tokens | 38.0 to 40.3 |
| host issue time, both arms | below the step, on both cards |

Signed: the main session, 2026-12-11.

## Cost (*estimated*)

12 to 16 minutes on an `l40sx1`, $0.36 to $0.48; 15 to 20 minutes on an `l4x1`, $0.20 to $0.27. At most $0.75 for
both, from the 2026-11-24 jobs ($0.10 an L40S and $0.05 an L4 for two inkrun arms) at 1.80 and 0.80 $/h. 35-minute
timeout each.
