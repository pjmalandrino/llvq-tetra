# Look-ahead readjustment of the wide-menu arm (S3MENU_LA_s0): lines sealed before S3MENU itself is read (main session, 2027-01-01)

Same pass as S3ROB_LA_s0 (`s32/seq/readjust.py`, unchanged, default budget, blocks 2 to 27), applied to `build/arms/S3MENU_s0` as soon as
that arm is built and read. Chained by `chain_LA_menu.sh`, which waits on the PID of the S3MENU launcher and starts the pass only if
`build/eval/S3MENU_s0.json` exists. Written while S3MENU is building: its reading is not known.

## Known (*measured*, point 437 to come): S3ROB_LA reads F KL .75458 (S3ROB .84721, -.0926, 44 windows of 44), F top-1 60.05 %,
C4 KL 1.38447 (S3ROB 1.53583). The pass took 4,031 s for 26 blocks, 3 kept as built (7, 8, 9).

## Lines
- LM1. Paired on F, KL(S3MENU_LA) minus KL(S3ROB_LA): upper bound of the 95 % interval under zero (the wide menu still helps after the pass).
- LM2. Paired on F, KL(S3MENU_LA) minus KL(S3MENU): upper bound under zero, and the gain at least .06 nat (the pass helps the wide arm too).
- LM3. Paired C4 KL against S3ROB_LA: upper bound under zero.
- LM4. Mean F KL under .75 and F top-1 above 60 %.
Reading: if LM1 fails while S3MENU beats S3ROB before the pass, the pass and the allocation repair the same thing, and the gain of a
better table shrinks once the scales are readjusted (as it shrank under training: S3ROB kept 36 % of its gain, point 432).

## My forecasts
The pass multiplies S3ROB's F KL by .891. On S3MENU I expect a factor .90, range [.87, .94], so F KL = .90 x KL(S3MENU).
With my S3MENU forecast of .822: F KL .740, 80 % range [.705, .780]. LM1 holds 45 %. LM2 holds 85 %. LM3 holds 45 %. LM4 holds 50 %.
The share of S3MENU's gain over S3ROB kept after the pass: 50 %, range [10 %, 90 %].
