# Odds for the interaction test, written with LINES.md before reading any noise, map or prediction output

What I know: the code check (log/check-A.log, check-B.log) on 2 DRY train windows, maps fitted on those same 2 windows:
two allocations at the container measured 2.21 and 1.80; K0 propagated 6.54 and 5.13, SC 3.26 and 2.88, CM 2.12 and
1.76. At GPTQ: measured .682 and .613; K0 .459 and .432, SC .582 and .541, CM .586 and .527. Gram cross terms at the
original on three groups are 3 to 30 times smaller than the diagonal. Journal 317, 319, 320: the clean map ranks single
moves well (.72 to .83) and chooses sets well at half the menu; the second reader's synthetic CM contrast score .87 to .88
against .74 to .82 for the rivals, on small nets where interactions reverse 5.6 to 8.4 % of comparisons.

| line | my odds that it HOLDS | reason |
|---|---|---|
| (a) P3 highest R1 on both anchors | .20 | on A the level of K0 is off by a factor 3, so P1's contrast should be badly scaled and P3 should lead; on B the regime is near-additive, contrasts are small against the window noise, and the Gram or the pairs can tie or lead |
| (a) KILL: P3's R1 below 0 on an anchor | .45 | a second difference of four KLs predicted on another lot: the lot noise alone can push any R1 under 0 on B |
| (b) P3 beats P5 and P4 beyond the interval on one anchor | .40 | A is the candidate: pairs and Gram are read at the original, far from a container where 26 to 52 groups stay coded |
| (c) C changes with context beyond noise on 11 of 32 or more | .65 | at A, 3 against 27 restored groups is a very different state; at B the change should mostly sit inside the noise |
| (d) P3's sign of dC above 60 % beyond noise | .55 | |
| (e) P3's own regret not above P4's | .75 | the interval rule is lenient; on A the Gram's own level u'Ju is far from the real one |

Beside, no line: R1 at A, P3 about .3, P2 about .1, P1 below 0, P4 and P5 about 0; at B every R1 between -.3 and .4.
Share of panels with |C| inside 2 SE: about a third at A, two thirds at B. Real inversions: under 15 % of panels.
