# Prereg: speculative decoding against the fast plain path on the Mac (2026-12-12)

Written and stamped before the first measurement. Branch debit/inkling-mac-integ-2026-12-12, merge commit 178dc893:
the speculative branch (recherche/inkling-brouillon-2026-12-11, 23b919dd) with debit/inkling-mac-nuit-2026-12-11
(6d327b3b) merged in. The plain arm now runs the night's one-row levers at their branch defaults (gu_dev, gu_r2,
down_r2, attn_r2, top8_par, glue_unroll, scores_unroll); the several-row verify pass keeps its own kernels.

## Question

Does lossless speculative decoding still pay on the Mac once the one-row step is the fast one?

## Gates, before any speed figure

1. `inkverify xident` on the merged binary, 0:500 and 0:8190, 2, 4 and 8 rows, rows kernels, wide rows, moe r2:
   every pair equal.
2. The night branch's twin tests (inkling_attn_dense, inkling_attn_scores, inkling_glue, inkling_decode_kernels):
   all pass.
3. `inkrun`, 257 steps, the default levers alternated with every lever flipped off: logits sha256 equal to the
   night branch's all-off run of the same length (acc472f2...).
4. Every bench run: the token lists of every arm equal to plain greedy ("same true").

If a gate is red at 06:15, the merge is dropped and no figure of this prereg is measured.

## Measurement

`inkspec bench`, the S2e settings: --level 2 --verify exact --rows-kernels on --wide-rows on --moe-r2 on
--dtype f16 --tau 0.3, kinds math, code and chat (one run a kind), --per-kind 2 --skip 3 --max-new 200,
arms plain, k3 and auto, 5 alternated rounds. Ratio = median over rounds of plain time / arm time, with the range
over rounds. Peak memory from /usr/bin/time -l, against a plain-only run of the same binary.

## Predictions (*computed* from S2e, x1.14 on the one-row step, the verify pass unchanged)

| kind | k3 | auto |
|---|---|---|
| math | 1.02 to 1.07 | 1.00 to 1.05 |
| code | 0.90 to 0.95 | 0.92 to 0.97 |
| chat | 0.55 to 0.70 | 0.90 to 1.00 |

Auto's idle steps are plain one-row steps and gain the levers too, so auto chat should stay near 1.
Added peak memory: under 1.0 GB, as S1e (+0.90).

## Reading

Speculative is worth serving on the Mac today only if auto is at least x1.0 on all three kinds and above x1.0 on
math. Otherwise it stays behind its flag, off by default.
