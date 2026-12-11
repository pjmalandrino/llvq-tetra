# Prereg: Inkling 2 Mini on CUDA, the night's composition of phase 1-2, int8 attention and speculative decoding (2026-12-12)

Written before the run. Not edited after its timestamp; deviations go in `-ECARTS.md` beside it.

## Question

Three levers were built apart on 2026-12-11: the bit-identical decode switches `--p1` (set `best`), the int8 g64
attention rows `--attn-q8 on` (class B), and lossless speculative decoding `--spec K` verified by the rows step. Do
they compose in one `inkrun` with each claim intact, and what does the composition give on one L40S?

This prereg covers what is new: `q8+best`, the three `--spec` configurations and the memory of each. The arms of
part (i) (base, five, down2, gu2, best) are covered by `preregistration-inkling-phase2-experts-2026-12-11.md`, whose
rule and predictions apply unchanged.

## Object and method

Branch `debit/inkling-nuit-integ-2026-12-12`, the image at the commit of this prereg. What makes the composition:

- The rows step reads the int8 attention through `kernels/ink_attn_rows_q8.cu`. Each row writes the bytes of the
  one-row `ad_products_q8` and `ad_out_q8` on its own input (host replay `llvq-cuda/tests/ink_rows_q8_matches_q8.rs`,
  T = 1 to 8, model widths, 10 mutants killed). So the verification rows read the values plain q8 decode reads.
- The rows step accepts a phase 1 mask. The levers switch one-row launches only; the rows kernels read none of them
  and keep the served expert kernels (no rows form of down2 or gu2). A spec run under `best` is gated against plain
  decode under `best`.
- `--q8-ab R --q8-p1 best`: base, q8 and q8+best in one process, rotated by one a round.

Job `ops/jobs/inkling-nuit-final.sh`, one `l40sx1`, stack `--moe four --glue fused --attn fused+scores --head int4
--events off`, each `inkrun` under its own `timeout`, stop at the first failure:

1. oracle; inputs at their pins; drafter at sha256 `7c3b6513...a1d2`.
2. Preflight at 4 tokens: best writes base's logits byte for byte; q8 prints the Mac digest `d4cb2bf2...`; q8+best
   writes q8's logits byte for byte.
3. (i) `--p1-ab 7 --p1-arms five,down2,gu2,best` at 32 tokens, full cache (phase 2 prereg).
4. (ii) `--q8-ab 5 --q8-p1 best` at 32 tokens, full cache; KL of q8 from base, teacher-forced, 300 positions of w0.
5. (iii) Spec preflight under q8+best (`--spec 0 --spec-max-new 16 --spec-k 3`); then for base, best and q8+best:
   `--spec 2 --spec-k 3,5,7 --spec-max-new 200 --spec-moe union`, one reasoning, one code, one chat prompt, plain
   against each K, token gate every round, ratio over plain of the same round. Spec flags as the S1 job
   (`--kv-window bounded=1024 --prefill-chunk 512 --attn-chunk 128`).
6. (iv) base, best, q8+best at a 2,000-token prompt of w0, bounded cache, `--peak-probe on`: memory at the end and
   peak. Then the kernel census of the fastest configuration of (i) and (ii).

## Decision rule

Ratios are base's median step over the arm's, round by round, in one process; median and range over the rounds.

- Composition (a) holds if both identity checks of q8+best against q8 pass (preflight file, round 0 of (ii)).
  Otherwise the fault is looked for; no speed of q8+best is read.
- q8+best is a SERVED CANDIDATE if (a) holds, its median ratio over base is at least 1.15, its lowest round is above
  1.00, the KL mean of q8 is at most 0.005, and its peak at 2,000 tokens is under 16 GB.
- A spec configuration is lossless on CUDA if its gate passes on every prompt, K and round. It is worth serving
  behind a switch if, in addition, its ratio at the best K on reasoning is above 1.10 (rule of the S2 prereg).
- A gate that fails under best or q8+best while it passes under base points at the one-row levers' card bits, not at
  the rows step; the journal names the first differing token.
- Memory: a spec configuration fits the target card if its peak at 2,000 tokens plus the drafter's weights and cache
  (*computed*) stays under 16 GB.

## Signed predictions

Coordinator, L40S, signed 2026-12-11:

| quantity | prediction |
|---|---|
| best over base | x1.06 to x1.10 |
| q8 over base | x1.08 to x1.15 |
| q8+best over base | x1.15 to x1.25 (about 83 to 90 tok/s from 72.5) |
| spec on reasoning at the best K, over plain with the same switches | x1.2 to x1.7 |

This agent, L40S, signed 2026-12-12:

- Identities: every preflight check passes; q8+best writes q8's logits byte for byte in (ii) (probability 0.9).
- Spec gate passes in all three configurations, every K and round (probability 0.75).
- Spec ratio at the best K on reasoning under best is 0.03 to 0.10 below the one under base: plain gets the levers,
  the rows step does not. Under q8+best it sits within 0.08 of the one under base.
- Best K on reasoning: 3 or 5. Chat gains least, 0.9 to 1.2.
- Memory at 2,000 tokens: q8+best 0.55 to 0.66 GB below base at the end and at the peak; every peak under 16 GB;
  the drafter adds 0.6 to 0.9 GB.

## Cost (*estimated*)

20 to 25 minutes on an `l40sx1`, $0.60 to $0.75 at 1.80 $/h: 14 loads, of which three spec runs of about 3 minutes.
40-minute timeout, so at most $1.20.
