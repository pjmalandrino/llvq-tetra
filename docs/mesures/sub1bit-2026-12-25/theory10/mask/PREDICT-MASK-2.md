# PREDICT-MASK-2: V1 and C1. Frozen before V1 is run on any arm of this list
Written Mon Dec 28 19:29:21 CET 2026. Lines M6 to M8: LINES-MASK-ADDENDUM-1.md, hash checked, not edited. PREDICT-MASK.md is unchanged.
## What is known at this time
- Of mask/: the code check only (F and v4 on s n0.6, values already in ladder/). No MA, MB, MR, NS or V1 number.
- V1 on the two .5 b/w arms: -2.0 and +4.1 % (duel). On .6, .75, .9 and 1.0 b/w: never run.
- **C1 is almost all arithmetic on known numbers.** From ladder/table.csv it reads, on q .6, q .9, s .6, s .9, q .75, s .75: -4.2, +2.5, -.4, -12.3, -4.3, -4.7 % (computed). Only the two 1.0 b/w arms need their singles, which I run on the 32 windows; from 8-window values it would be near 0 there. So M8 is no test of mine: 6 of its 8 arms are inside already, and 6 is the line.
## Choices
- V1: laws.step, law "v1", untouched: d' = d + G + E - Q G + rho eps + fresh, Q the CLEAN ridge map of the coded error on the clean response, the fresh term on the scale of G. No coded group on a displaced stream. The branch of laws.step asks for a fitted Q' only to know whether the group receives a displacement; v1 does not read it, and I pass a flag. Check: on the two .5 b/w arms V1 must equal the duel's file window by window (gap under .001 relative).
- C1: 1.135 x the sum of the single groups' KLs, constant as written in the addendum. In sample on q .5 and s .5, so M8 and every comparison with C1 use the eight other arms.
- "Container arms" = the ten of PREDICT-MASK.md. Three quarters: 8 of 10 for M6, 6 of 8 for M8. M7 on the ten arms.
- Top-1 and cross-entropy are read for V1; C1 has none (a scalar).
- Separation, pinned: difference of mean absolute errors between two predictors; (a) 10,000 bootstrap draws over the 32 windows, paired, arms fixed; (b) 10,000 draws over arms, windows fixed. "Separated" = both 95 % intervals leave 0. Pairs: F and v4 against C1 and V1, C1 on eight arms, V1 on ten. With eight to ten arms of two models built alike, (b) is optimistic.
- "Cheapest within 15 %" = within 15 % on every arm it is scored on; the counts are given.
- The referee's third point will be answered in RESULTS.md, and ACCOUNTING.md corrected there.
## My odds
M6 .80, M7 .65, M8 .97. V1's lost response is the clean one; under 1 bit the response is mostly what the removed neurons carried, which a clean map sees well. I expect V1 near 5 %, and F not separated from it.
