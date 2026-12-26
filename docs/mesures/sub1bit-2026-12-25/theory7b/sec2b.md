
### 2b. Same signs, no response (w4.py, w4.log, an4.py; measured, same sets)
Each group adds its error as it was on the ORIGINAL stream, whatever stream it receives. Every single-group model is then identical to w1's, output for output on every context, not only in KL: this is T6 on a real model.
| | joint A, B with response (w1) | joint A, B without (w4) |
|---|---|---|
| all + | 1.772, 1.792 | 4.658, 4.628 |
| all - | 6.705, 6.283 | 0.876, 0.906 |
| 12 random: mean, sd/mean on A | 3.517, 0.314 | 2.094, 0.116 |
F1 (ratio at least 1.5): 2.63 on A, 2.58 on B, HELD. F2 (scatter at most half): 0.37 on A HELD; 0.52 on B, a hair over. F3 (Spearman with order 2 rises): -0.10 to 0.27, HELD, weak.
So even a map that stored the whole output law of every single-group model could not give the joint better than 45 % (T5 with r = 2.63).
What it says of the level: the errors compression makes, if the network did nothing but carry them, would cost 3.3 S; the compressed groups answer inherited error less than the original ones do, and this brings it to 1.24 S. Two factors, about 3.3 and 0.38, cancel to a number near 1, on this model.
The single-group map sees neither. (theory4a found the same two numbers, 5.46 and 2.05 nat, on other windows.) A reversed group answers inherited error MORE than the original: that is why every random draw costs more than the true assembly.
