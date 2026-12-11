# Deviations from prereg inkling-attn-int8-mac-2026-12-11

1. The teacher logits of part a were not on the Mac. The curve lot of 2026-12-05 deleted them after its run
   (`inkling-curve-2026-12-05.txt`, "Not kept"). The first launch of the two arms (14:32) stopped at the first window
   on the missing `D/eval/teacher/w0.f32`, before any score was computed; the second arm of that launch was stopped
   by hand at 14:42 for the same reason. `curve.py teacher` wrote them again (14:42 to 14:47) and its control passed:
   the 8 teacher NLLs recorded on 2026-11-21 are reproduced exactly. The arms then ran as written. No figure comes
   from the first launch. `curve.py teacher` overwrote `D/curve/teacher_check.json`; the copy of 2026-12-05 was put
   back, and this run's copy is in the raw files (`a/teacher_check.json`).
2. A control not in the prereg, read after the runs: the `served` arm of part b (`--attn candle`) gives the same
   NLL bits, position for position, as the `full` arm of 2026-11-27 (`--attn fused+scores`) on the four texts
   compared (w0, w5, jw012, jw345). The scoring mode reads every text in pieces of several rows, which widen the
   matrices for candle's matmul under both attention kinds.
