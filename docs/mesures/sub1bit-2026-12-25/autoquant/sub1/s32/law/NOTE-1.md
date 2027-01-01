# NOTE 1: which price tracks the built arms (2027-01-01 01:00:53)

Six arms besides HAND (S2, S3, S3ROB, X, S2vo, PAIRvo), one seed, rebuild noise unknown. S1 was never built; C4 has four arms.
Realised figures *measured*, prices and ratios *computed* (q1.txt, q2.txt, q3b.txt, q5.txt, q5b.txt).

**1. The isolated price S1 tracks the arms best. The in-place slope adds nothing visible at arm level.**

| gain against HAND | S1 | R (S2's) | L (S3's) | REP | F KL | C4 KL | V20 KL | F top-1 |
|---|---|---|---|---|---|---|---|---|
| S2 | .162 | .274 | .305 | .300 | .0901 | .2209 | .0881 | +1.88 |
| S3 | .133 | .139 | .406 | .304 | .0664 | .2247 | .0531 | +1.11 |
| S3ROB | .197 | .219 | .386 | .396 | .0967 | .2458 | .0782 | +1.59 |
| X | -.126 | -.080 | -.261 | -.134 | -.0847 | -.1016 | -.0796 | -1.01 |
| S2vo | .061 | .084 | .193 | .090 | .0259 | | .0270 | +.77 |
| PAIRvo | .051 | .060 | .191 | .057 | .0213 | | .0211 | +.14 |
| realised/predicted on F, improving arms | .42 to .56 | .31 to .48 | .11 to .30 | .22 to .37 | | | | |
| error left after one scale, F (nat) | **.009** | .024 | .021 | .022 | | | | |
| pairs of arms in the right order, F | 15/15 | 14/15 | 13/15 | 14/15 | | | | |

X's loss is realised at .67 by S1, 1.05 by R. The order alone does not separate S1 from R: R's only fault on F is
S2/S3ROB, not separated. On V20 R has 15/15 and S1 14/15; on C4 R puts S2 above S3ROB, which is wrong and separated.

**2. Same sign of error everywhere?** L is wrong on S3ROB against S3 and on S3 against S2. Every slope overprices blocks 0 to 3
against the measured value in place (R 7 times on 0 v+o, about 20 times on MLP 0 to 3).

**3. For the choice of the next arms.**
- On the present menu no price, even with its scale fitted on F, promises less than .826 on F; S1 promises .834 for its
  own best table, and S3ROB already holds 95 % of that gain. **KL under .80 is not reachable by moving levels of this menu.**
- The menu binds at three places (S1, e-3 nat a Mbit; the market price is 2.6): value channels of block 0 at 720 (28.0), MLP 27 at
  2,280 (10.4), MLP 26 (5.1); and q+k sits at its lowest level in 26 blocks of 28 where the last step is worth 1.0 to 1.7
  in most. Widening there: 0 v+o at 960, MLP 26 and 27 up to 3,048, q+k at 192/144 and 144/96. By extrapolated curves (*estimated*, and S1's
  scale fitted on F) F KL about .80 to .82. This is the lead I would buy first.
- If one arm is built on the present menu: `table_S1R.json` (best worst share of S1 and R, .94 each; needs the
  assembled model) for quality; `table_S1.json` (equal to alloc_S1.json) to test the law, because S1 and the in-place price
  disagree on it (.834 against .861 to .877).
