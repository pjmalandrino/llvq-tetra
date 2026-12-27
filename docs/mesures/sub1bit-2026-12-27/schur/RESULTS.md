# RESULTS: stage 1 of wgptq/LINES-SCHUR.md and its addendum 1, 2026-12-27

**S2 fails by two orders of magnitude: choosing the codes by what the refit of down can recover lowers the held-out block loss by 0.03 %, against
the 5 % of the line. Stage 2 is not worth running.** The criterion does what the algebra says; there is almost nothing for it to win here.

## Verdicts
| line | asked | measured | verdict |
|---|---|---|---|
| S1 | S differs from A on at least 10 % of the kept neurons, median over blocks | 43.7 % (31.7 to 55.5) | HOLDS |
| S2 | held-out loss after refit lower by at least 5 %, median over 28 blocks | 0.026 % lower (best block 0.48 %, worst 0.05 % higher; lower in 25 of 28) | **FAILS** |
| S3 | one switch from A to S lowers the held-out loss in at least 60 % of the cases | 56.6 % (10,226 of 18,052; Wilson 95 %: 55.9 to 57.4) | **FAILS** |
| DEAD | S3 under 50 % AND no mean gain in S2 | S3 is over 50 %, mean gain 0.08 % | not met |
| S4 | S beats P by at least 2 %, median | 0.03 % (lower in 24 of 28) | **FAILS** |
| S5 | S and P both beat R | S by 0.19 %, P by 0.14 %, each in 28 of 28 blocks | HOLDS |
The letter of DEAD is not met. In practice the gain is about 200 times under the line that opens stage 2.
All figures in this file are measured unless marked otherwise. Had any S number been seen before the S4 and S5 predictions were hashed? No. They are in the
same PREDICT-S.md, hashed at 16:06:54; the run started after it.

## Gate and checks
- Held-out KL of the reloaded state: 1.25812 on the CPU, 1.25807 in the recipe's log. PASS.
- My streams, target and ridge solve give the recipe's own logged solve of down at blocks 0, 1 and 3 to five decimals (.57768 -> .34394, .34869 -> .24178,
  .20154 -> .16551).
- My coder call at damping .01 returns the state's own rows (at least 99.93 % of them in every block).
- algebra.py on a random case: G equals the drop of J* to 1e-12, M leaves the neuron out, the fast sweep equals the brute-force sweep.
- In the run: Gram loss against direct residuals under 1e-3 for every arm, three switches a block against a full refit; drift of the inverse under 1e-9.

## Tokens against neurons
Every fit: 122,820 tokens (60 windows) for 1,482 neurons, 83 a neuron. Judged on 32,752 tokens (16 windows) that no step of the recipe read. Blocks 0 and 1 add
1,844 one-token sequences to the fit (1.2 a neuron) and 204 to the reading, as the recipe does.

## All selections against A (relative change of the block loss, median over 28 blocks)
| selection | fit windows | held out | held out, recipe's own ridge refit | held out, before refit (A's down) |
|---|---|---|---|---|
| S | -0.12 % | **-0.03 %** | -0.04 % | +0.51 % |
| P, cosine after the activation, no M | 0.00 % | 0.00 % | 0.00 % | +0.03 % |
| D1, damping 1 everywhere | +0.16 % | +0.11 % | +0.12 % | +1.29 % |
| D10, damping 10 everywhere | +0.42 % | +0.31 % | +0.31 % | +2.17 % |
| R, random | +0.20 % | +0.14 % | +0.14 % | +1.19 % |
| Sr, S with a ridge in the criterion (extra) | -0.10 % | -0.02 % | -0.02 % | +0.53 % |
"Before refit" favours A by construction, since that down was fitted on A.

## Reading
1. **Control D: the gain is not the damping's.** D1 is worse than A in all 28 blocks, D10 too. S beats the better of the two in all 28 (0.17 % median). The
   gain, such as it is, belongs to the criterion.
2. **The refit makes the block loss almost blind to the codes of gate and up.** Damping 10 doubles the coding distortion (2.07 times, median) and costs 0.31 %.
   A random pick costs 0.14 %. So the three candidates of a neuron are nearly interchangeable once down is refitted, and no way of choosing among them can reach 5 %.
   *Computed*, after the fact: the straight line through A, D1 and D10 read at zero distortion gives about 0.3 % (0.06 to 1.05 % by block). It is an extrapolation,
   not a floor I measured.
3. **Part of S's choice is noise.** Of the 0.12 % won on the fitting windows, about a third shows on new ones. The refit itself overfits: held-out over fit
   loss is 1.28 (median), the same for every selection. Single switches improve the held-out loss in 65 % of the cases for the quarter with the largest
   fit gain in each block and in 50 % for the quarter with the smallest (after the fact).
4. **The gain is real, and tiny.** Paired over the 16 windows, S is under A by more than 2 standard errors in 20 blocks and never over. Its largest values are at
   blocks 2 to 7 (0.14 to 0.48 %).
5. **S against P.** P picks the coder's own code for 96.5 % of the neurons: judged after the activation, damping .01 already is the best code. So P equals A, and all of
   S's small gain comes from the Schur term M and the target Y. S4 as frozen fails because that gain is 0.03 %, not because P matches it.
6. **Does the advantage of S over P grow with the block's damage? Not shown.** Spearman +.23 (p .23) against the pinned measure (held-out loss of A
   with the original down). Against the stream's drift it is -.79: the advantage is in the early blocks. Drift grows with depth, so that is no separate evidence.
S picks damping .01 / 1 / 10 for 23,444 / 11,919 / 6,133 neurons (56 / 29 / 15 %). P: 40,054 / 1,398 / 44.

## By block (loss after the plain refit, held out, unless said)
| block | differ | S picks .01 / 1 / 10 | A | S | D1 | D10 | P | R | S vs A | S vs P | S3 rate (n) | before: A, S | fit loss: A, S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.54 | 689 / 430 / 363 | 0.3499 | 0.3499 | 0.3517 | 0.3546 | 0.3499 | 0.3517 | -0.03 % | -0.02 % | 0.51 (793) | 0.3499, 0.3638 | 0.2032, 0.2010 |
| 1 | 0.49 | 761 / 380 / 341 | 0.2329 | 0.2329 | 0.2346 | 0.2364 | 0.2324 | 0.2342 | -0.01 % | +0.23 % | 0.49 (721) | 0.3798, 0.3826 | 0.1582, 0.1566 |
| 2 | 0.54 | 679 / 455 / 348 | 0.1438 | 0.1433 | 0.1441 | 0.1445 | 0.1437 | 0.1441 | -0.34 % | -0.32 % | 0.66 (803) | 0.1490, 0.1531 | 0.1327, 0.1321 |
| 3 | 0.49 | 762 / 445 / 275 | 0.1523 | 0.1515 | 0.1524 | 0.1531 | 0.1522 | 0.1527 | -0.48 % | -0.41 % | 0.66 (720) | 0.1564, 0.1593 | 0.1356, 0.1346 |
| 4 | 0.52 | 717 / 465 / 300 | 0.1458 | 0.1454 | 0.1461 | 0.1466 | 0.1457 | 0.1462 | -0.30 % | -0.24 % | 0.65 (765) | 0.1504, 0.1527 | 0.1254, 0.1249 |
| 5 | 0.47 | 788 / 445 / 249 | 0.1552 | 0.1550 | 0.1554 | 0.1558 | 0.1552 | 0.1555 | -0.14 % | -0.15 % | 0.62 (694) | 0.1859, 0.1862 | 0.1316, 0.1313 |
| 6 | 0.52 | 710 / 466 / 306 | 0.1755 | 0.1751 | 0.1757 | 0.1761 | 0.1755 | 0.1757 | -0.22 % | -0.22 % | 0.66 (772) | 0.1796, 0.1819 | 0.1493, 0.1488 |
| 7 | 0.49 | 757 / 472 / 253 | 0.1872 | 0.1869 | 0.1874 | 0.1878 | 0.1872 | 0.1875 | -0.15 % | -0.15 % | 0.67 (725) | 0.1907, 0.1924 | 0.1571, 0.1568 |
| 8 | 0.50 | 734 / 489 / 259 | 0.1894 | 0.1892 | 0.1896 | 0.1899 | 0.1894 | 0.1896 | -0.12 % | -0.12 % | 0.61 (748) | 0.1922, 0.1938 | 0.1557, 0.1554 |
| 9 | 0.45 | 818 / 425 / 239 | 0.1786 | 0.1784 | 0.1787 | 0.1791 | 0.1786 | 0.1788 | -0.10 % | -0.10 % | 0.63 (664) | 0.1813, 0.1826 | 0.1432, 0.1430 |
| 10 | 0.40 | 892 / 415 / 175 | 0.1656 | 0.1655 | 0.1658 | 0.1661 | 0.1656 | 0.1659 | -0.05 % | -0.05 % | 0.58 (590) | 0.1677, 0.1688 | 0.1307, 0.1306 |
| 11 | 0.44 | 834 / 425 / 223 | 0.1573 | 0.1572 | 0.1574 | 0.1576 | 0.1573 | 0.1574 | -0.05 % | -0.04 % | 0.56 (648) | 0.1590, 0.1603 | 0.1245, 0.1243 |
| 12 | 0.43 | 840 / 467 / 175 | 0.1605 | 0.1604 | 0.1605 | 0.1607 | 0.1605 | 0.1606 | -0.03 % | -0.03 % | 0.54 (642) | 0.1619, 0.1630 | 0.1258, 0.1257 |
| 13 | 0.42 | 865 / 430 / 187 | 0.1634 | 0.1634 | 0.1635 | 0.1637 | 0.1634 | 0.1635 | -0.02 % | -0.02 % | 0.53 (617) | 0.1646, 0.1654 | 0.1280, 0.1279 |
| 14 | 0.44 | 828 / 473 / 181 | 0.1618 | 0.1618 | 0.1619 | 0.1620 | 0.1618 | 0.1619 | -0.02 % | -0.02 % | 0.56 (654) | 0.1629, 0.1638 | 0.1256, 0.1255 |
| 15 | 0.36 | 953 / 385 / 144 | 0.1742 | 0.1742 | 0.1744 | 0.1746 | 0.1742 | 0.1744 | -0.01 % | -0.01 % | 0.54 (529) | 0.1785, 0.1790 | 0.1342, 0.1341 |
| 16 | 0.37 | 940 / 413 / 129 | 0.1703 | 0.1703 | 0.1705 | 0.1708 | 0.1703 | 0.1705 | -0.03 % | -0.03 % | 0.54 (542) | 0.1766, 0.1777 | 0.1316, 0.1314 |
| 17 | 0.32 | 1012 / 355 / 115 | 0.1717 | 0.1716 | 0.1719 | 0.1722 | 0.1717 | 0.1719 | -0.04 % | -0.04 % | 0.56 (470) | 0.1775, 0.1779 | 0.1314, 0.1313 |
| 18 | 0.32 | 1012 / 352 / 118 | 0.1670 | 0.1669 | 0.1673 | 0.1677 | 0.1670 | 0.1673 | -0.02 % | -0.02 % | 0.56 (470) | 0.1729, 0.1735 | 0.1263, 0.1262 |
| 19 | 0.34 | 973 / 401 / 108 | 0.1743 | 0.1743 | 0.1746 | 0.1751 | 0.1743 | 0.1747 | -0.01 % | -0.01 % | 0.52 (509) | 0.1814, 0.1822 | 0.1315, 0.1313 |
| 20 | 0.32 | 1001 / 373 / 108 | 0.1729 | 0.1728 | 0.1733 | 0.1736 | 0.1729 | 0.1733 | -0.02 % | -0.01 % | 0.54 (481) | 0.1789, 0.1794 | 0.1273, 0.1272 |
| 21 | 0.37 | 931 / 409 / 142 | 0.1726 | 0.1725 | 0.1730 | 0.1733 | 0.1726 | 0.1731 | -0.03 % | -0.02 % | 0.52 (551) | 0.1776, 0.1781 | 0.1230, 0.1229 |
| 22 | 0.37 | 929 / 403 / 150 | 0.1609 | 0.1609 | 0.1612 | 0.1614 | 0.1609 | 0.1611 | -0.02 % | -0.01 % | 0.52 (553) | 0.1644, 0.1646 | 0.1132, 0.1131 |
| 23 | 0.40 | 895 / 432 / 155 | 0.1626 | 0.1626 | 0.1628 | 0.1632 | 0.1626 | 0.1629 | -0.04 % | -0.03 % | 0.50 (587) | 0.1650, 0.1652 | 0.1140, 0.1138 |
| 24 | 0.42 | 854 / 408 / 220 | 0.1475 | 0.1476 | 0.1478 | 0.1480 | 0.1475 | 0.1477 | +0.04 % | +0.04 % | 0.50 (628) | 0.1498, 0.1499 | 0.1026, 0.1024 |
| 25 | 0.44 | 834 / 418 / 230 | 0.1380 | 0.1379 | 0.1380 | 0.1381 | 0.1380 | 0.1381 | -0.06 % | -0.07 % | 0.52 (648) | 0.1425, 0.1425 | 0.0970, 0.0969 |
| 26 | 0.48 | 776 / 434 / 272 | 0.1277 | 0.1277 | 0.1278 | 0.1279 | 0.1277 | 0.1279 | +0.00 % | +0.01 % | 0.49 (706) | 0.1299, 0.1303 | 0.0900, 0.0899 |
| 27 | 0.55 | 660 / 454 / 368 | 0.1681 | 0.1682 | 0.1683 | 0.1683 | 0.1681 | 0.1683 | +0.05 % | +0.04 % | 0.51 (822) | 0.1755, 0.1755 | 0.1135, 0.1132 |
Blocks 0 and 1 include the recipe's one-token term, whose held-out part rests on 204 sequences. Without it S is at -0.25 % and -0.04 % there, D1 at +0.60 % and +0.63 %.
per_block.csv has every column, including the recipe's refit, P's picks and the distortions.

## What this says and does not say
- It says: with these three candidates, on this state, the choice of codes for gate and up hardly matters to a block whose down is then refitted freely.
- It does not say the coding of gate and up is harmless to the MODEL. The loss here is one block's, with inherited error in it; the final KL is not read.
- It does not say the criterion is useless with other candidates. These three come from one coder; candidates that differ more, or many more of them, were not tried.
- It does not cover down's storage: down is refitted in floating point and never coded. That version is outside stage 1, as frozen.
- It fits point 190, where changed codes under an old down cost a lot: here a random pick costs 1.19 % before down is refitted and 0.14 % after.

## Stage 2
Not worth running: S2, its condition, fails. If someone wants it anyway, *estimated* about 1 hour of Mac GPU for one arm: 39 min measured for the
same recipe (GEO2ID, block stage 35 min and 512 steps 4 min), plus about 10 min of extra coder calls and 10 min of sweeps.

## Forecast against result
S1 .45 forecast, .437 measured. S2 -2.0 % (band -4.5 to 0), measured -0.03 %, inside the band but at its edge: I expected 75 times more. S3 .80 (band .62 to .92), measured
.566, outside; I gave S3 .92 and it fails. D1 +1 %, measured +0.11 %. D10 +5 %, measured +0.31 %. S against P -1.0 %, measured -0.03 %. Spearman +.2, measured +.23.
Odds given: S1 .97, S2 .09, S3 .92, S4 .15, S5 .90.

## Deviations
- None from the lines or from PREDICT-S.md. schur.py and algebra.py are the hashed versions.
- extra.py (quarters of S3, the straight line, the token term alone at blocks 0 and 1) was written after the results were seen. No verdict rests on it.
- PREDICT-S.md pins the S3 verdict on the pooled rate. By block: median .54, .49 to .67; 8 of 28 blocks (2 to 9) reach .60.

## Not done
Stage 2; the dose; coding down; a float gate and up arm (the true ceiling of any selector, about 30 min of CPU); a second sweep or another sweep order; other
seeds. Validation and test splits not read. 0 dollar, no GPU.
