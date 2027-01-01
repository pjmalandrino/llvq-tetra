# The S1 arm: lines sealed before the build (main session, 2027-01-01)

Why: two agents (`s32/law/`, `s32/theory/`), independently, find that the isolated price S1 tracks the six built arms best
(one scale .532 leaves .0091 nat rms on F; recounted by me), and the arm that maximises S1 was never built. Table:
`prices/alloc_S1.json` (copied here as S1.json), 427,131,008 bits, the present menu. Seed 0, no training, builder unchanged.
Read on V20, F, C4, ARC by `build/run_arm.sh`; reader `read_arm.py S1`. One seed, no replication (operator: research phase).

## Lines
- A (S1 alone is enough). Paired on F, KL(S1) minus KL(S3ROB): upper bound of the 95 % interval under zero.
- B (the hedge carries information). Same difference: lower bound above zero.
- Neither: not separated; then the point value and C4 decide which rule prices the wide menu.
- C (the law's level). S1 read through the scale fitted on six arms gives .834. Within .010 of it: the scale holds on its own
  optimum. Above .844: the winner's curse is at least .010 nat.

## My forecasts
F KL .846, 80 % range [.832, .862]. A holds 15 %. B holds 20 %. Below .847 in point value 50 %. C within .010: 35 %.
C4 KL 1.545, range [1.50, 1.59] (S1 puts few bits on value channels, where C4 seemed to gain). F top-1 58.3 %, range [57.7, 58.9].
