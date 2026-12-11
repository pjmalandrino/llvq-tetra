# Prereg: Inkling 2 Mini on CUDA, phase 1, the five small levers as one arm (2026-12-11)

Written before the run. Not edited after its timestamp; deviations go in `-ECARTS.md` beside it.

## Question

On the L4, five levers of phase 1 each gained alone, every round above 1.00, each under the 1.02 the per-arm rule
asked (*measured*, job `6b1c6bc4cc12545d6562f71f`, `docs/mesures/inkling-phase1-l4-2026-12-11.txt`): gate1 1.0081,
msghoist 1.0090, top8 1.0114, bf16w 1.0108, rotreg 1.0096. Their gains sum to 1.21 ms of a 27.60 ms step, and the
eight levers of that run added up within about 0.15 ms. Do the five together keep every logit bit and pass 1.03, on
the L4 and on the L40S?

This arm was chosen after seeing the L4 data. The L4 run below is a new run with new rounds, not a reuse of that
data; the L40S has never run any phase 1 arm.

## Object and method

`inkrun --p1 five` (`llvq_llm::inkling::p1::FIVE` = gate1 + msghoist + top8 + bf16w + rotreg) against `--p1 none`
(the served path), at the commit of this prereg. The kernels are those of phase 1, unchanged.

Job `ops/jobs/inkling-phase1.sh` with `ARMS=five`, one `l4x1` and one `l40sx1`, the stack of phase 1 (`--moe four
--glue fused --attn fused+scores --head int4 --events off`), the image at the commit of this prereg:

- oracle first;
- preflight: none then five at a 4-token prompt and 3 steps, logits compared; the job stops at the first failure;
- `--p1-ab 7 --p1-arms five` at 32 tokens, full cache: seven rounds, each a new cache, the prefill and 31 steps of
  base and of five, the first arm alternating; per arm the median of each round and the round range; whether every
  round of five wrote the logits of round 0 of base, byte for byte.

## Decision rule

The ratio is base's median step over five's, round by round; its median and range are over the seven rounds.

- five is SERVED on a card if every logits file it wrote is byte-identical to base AND its median ratio is at least
  1.03 AND its lowest round is above 1.00.
- Each card decides for itself. A ratio is never carried across cards.
- A logits file that differs is a fault to find, not a speed result.

## Signed prediction (this session, before the run)

| quantity | L4 | L40S |
|---|---|---|
| logits | byte-identical | byte-identical |
| five, ms saved a step | 1.1 (sum of singles 1.21, shaded) | 0.8 |
| five over base, median ratio | 1.040 | 1.06 |
| served by the rule | yes | yes |
| counted launches a step | 867 against 889 | 867 against 889 |

The L40S figure is *estimated*: the five levers shorten latency-bound glue and rotation kernels, which take about
the same absolute time on both cards (`inkling-cuda-kernels-2026-11-24.txt`: the eleven glue kernels 7.47 ms on the
L4 and 6.36 on the L40S), against a step of 13.8 ms.

Signed: this session, 2026-12-11.

## Cost (*estimated*)

6 to 8 minutes a card, of which about 2.5 to stage the inputs: $0.08 to $0.11 on an `l4x1` at 0.80 $/h, $0.18 to
$0.24 on an `l40sx1` at 1.80 $/h. 15-minute timeout each, so at most $0.20 and $0.45.
