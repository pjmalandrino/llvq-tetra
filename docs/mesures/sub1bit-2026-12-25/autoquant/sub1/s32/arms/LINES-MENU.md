# The wide-menu arm S3MENU: lines sealed before the build (main session, 2027-01-01)

Table `s32/menu/table/S3MENU.json` (sha256 60e2841b...), made by the sealed solver of the menu agent from 68 cells all MEASURED
on the 16 train price windows (price pass 02:25:19 to 02:54:30, 1,751 s of GPU, every gate at ratio 1.00000 with the same
codes). S3ROB's rule (max-min of the normalised gains under S1, S3, REP) on the menu extended with q+k 192/144 and 144/96
(blocks 1 to 27) and 576/408 (block 0), v+o 840/960/1,020 (block 0) and 840 (blocks 4, 25), MLP 2,664 (blocks 0, 2, 3, 4, 26,
27) and 3,048 (26, 27). 427,128,320 bits, 69,888 unused, builder's account gate passed. Against S3ROB: 43 groups change;
-18.0 Mbit on q+k (19 groups at 144/96, 5 at 192/144), +16.1 on MLP, +1.9 on v+o. Summed gain over HAND against S3ROB's:
S1 +25.0 %, S3 +25.2 %, REP +31.8 % (the agent's kill line was +10 %; its estimate before pricing +12.1 %).
Builder unchanged, seed 0, no training. Exploration: the sealed menu of PREREG-SUB1 stays the reference.

## Lines
- M1. Paired on F, KL(S3MENU) minus KL(S3ROB): upper bound of the 95 % interval under zero.
- M2. Mean F KL under .80.
- M3. Paired C4 KL against S3ROB: upper bound under zero.
- M4 (the risk). If the F difference has its LOWER bound above zero: 24 low-rank q+k blocks together cost more than their
  isolated prices said; then the ceilings-only table is the fallback and the q+k floor was protecting us.

## My forecasts
S1 read through the scale of point 428 gives .813; S3ROB read .839 that way and measured .847. F KL .822, 80 % range
[.800, .850]. M1 holds 70 %. M2 holds 12 %. M3 holds 65 %; C4 KL 1.50, range [1.44, 1.57]. M4 (worse, separated) 8 %.
F top-1 58.9 %, range [58.2, 59.6].
