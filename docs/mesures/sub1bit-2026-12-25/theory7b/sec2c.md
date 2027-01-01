
### 2c. Natural errors at one map (w2.py, w2.log, w5.log; measured, same sets; attention identical in all arms, MLP error of another kind scaled group by group)
| MLP error | singles on A | S_A, S_B | joint A, B | over ref A, B |
|---|---|---|---|---|
| neurons, coded (ref) | | 1.4263, 1.4159 | 1.772, 1.792 | 1 |
| neurons, coded, another calibration draw | 0.998 to 1.001 | 1.4262, 1.3996 | 1.782, 1.780 | 1.006, 0.993 |
| products, coded | 0.993 to 1.000 | 1.4257, 1.4719 | 2.040, 1.910 | 1.151, 1.066 |
| random half of the neurons deleted | @@RD@@ |
| Gaussian weight noise | 0.999 to 1.000 | 1.4263, 1.3830 | 2.686, 2.610 | 1.516, 1.456 |
| line | asked | measured | |
|---|---|---|---|
| M2 | 2 % a group | held for neu2, prod, gaus; rdel had one group at 1.34, re-matched in w5.py | HELD after repair |
| W5 | prod over ref 0.75 to 0.95 | 1.15, 1.07 | REFUTED, and the other way |
| W6 | neu2 over ref 0.93 to 1.07 | 1.006, 0.993 | HELD |
| W7 | max/min on B at least 1.10 | 1.46 | HELD |
| W8 | noise costs less than ref | 1.52, 1.46 | REFUTED, the other way |
So: another draw of the SAME container, 0.7 %; the other container, 7 to 15 %; other kinds of error, up to 50 % (floor of T5 for a rule that must serve them all: 19 to 21 %; for the two containers: 3 to 7 %).
This is why a fitted constant per container works and cannot be carried over: the map does not say which kind of error it was made of. On raw splices the products are MORE super-additive than the neurons, the reverse of the recipe's 0.80 against 0.94:
the smaller constant of the products is therefore made by the closed-form repair, not by the assembly (inference from W5 and FINDINGS 137, not measured on one bench).
