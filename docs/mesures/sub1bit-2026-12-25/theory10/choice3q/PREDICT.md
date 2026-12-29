# Forecasts, written with LINES.md before any candidate is read

Known to me: journal 317 (.5 b/w: CM as good as G or better, Spearman .80 and .94, PS .19), journal 307 (3 bits, 21
classes: the gradient chooses best for 1 and 3 classes, singles from 6 on), journal 304 (the plain sum orders coder
classes at product damage), journal 318 (a fifth of the error energy of rounding is a constant offset, .3 % for the
containers), and that K0-type laws are 35 % low on A's joint and 11 % high on B's.

| line | A, GPTQ | B, rounding |
|---|---|---|
| (a) CM not worse than G at 4 sizes of 5 or more | .72 (killed .10) | .70 (killed .12) |
| (b) the exact pattern of PS matching CM (A: 12 and 27; B: 27) | .30 | .35 |
| (c) no harmful CM set | .93 | .95 |
| (d) Spearman of CM at least .7 | .72 | .75 |

Per size, odds that PS matches CM: A .15, .20, .40, .65, .85; B .10, .15, .30, .45, .75 (sizes 1, 3, 6, 12, 27).
Others: G's Spearman at least .8, .75 both; CM better than G (interval excluding 0) at one size or more, .55 both; O2 at
or below PS's level of choice (mean KL not lower) at 3 sizes or more, .70; G's sets overlap more than CM's at 27, .60.
Reason for (a): at 3 bits a coded group's response is near the original's, so the map has less to correct and CM should be
nearer G than at .5 b/w; the risk is A, whose joint exceeds what clean errors carried by the original network explain.
