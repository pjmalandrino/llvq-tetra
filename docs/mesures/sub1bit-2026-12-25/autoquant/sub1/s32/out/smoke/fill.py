import pathlib,sys
p=pathlib.Path('REPORT.md');s=p.read_text()
g=pathlib.Path('smoke/gate_read.txt').read_text().split('RESTORE')[0].rstrip(); r=pathlib.Path('smoke/restore_read.txt').read_text(); r=r[r.index('RESTORE'):].rstrip()
s=s.replace('@@CHECKS@@','''1. Mechanics: `price` on blocks 26-27 and on block 0 with `--follow 1` (3 + 1 calibration windows, 1 price window) runs to the end. Those numbers are void: 6,144 fit positions for a writer of 1,464 to 2,280 inputs. CPU clock, 2 threads, load 7 to 10: 234 s and 175 s in all.
2. Gate G: 16 + 2 calibration windows, 4 price windows, dose 1 below block 24 and read on the tail from there; 354 to 425 s a table.
```
'''+g+'''
```
   G1 HOLDS (Spearman .93 over 7 tables, .75 wanted). G2 HOLDS (S2 is .005 above S3, inside the .01 allowed). G3 HOLDS (1.285 for HAND, real 1.124 on the same 4 windows; Lost Response gives 1.454 on HAND's codes).
   What it does not see: S3 and S2 are inverted (-.005 rehearsed, +.024 on F). So two tables closer than about .03 rehearsed are not told apart. Top-1 is not ranked at all (.36): the rehearsal gives no right to a top-1 forecast. No number was fitted on F, but seven tables are few.
3. Check R, each group restored alone in the rehearsed HAND-level network (12 + 2 calibration windows, 3 price windows), against TRUE of HAND's real codes:
```
'''+r+'''
```
   R1 .709: NOT HELD (.75) and NOT REFUTED (.65). R2 HOLDS (.858). R3 HOLDS (MLP .51, S1 .03). Above S1 and S3's L on the whole and far above both on MLP and v+o; under HAND's own gradient, which needs the assembled model.
'''+pathlib.Path('smoke/r2.txt').read_text()+'''5. Solver: gives back the stored S1, S3 and S3ROB tables exactly (0 group of difference). On a SYNTHETIC price (S1 with random factors) both tables pass the builder's account. Uncovered groups are filled with the scaled S3 price and said so.''')
s=s.replace('@@GPU@@','''## GPU time (*estimated*, never run on MPS; +-40 %)
From the stored clocks (.5 to .6 s for a full pass of one 2,048 window in `prices/`): preparation 1 min, price P1 about 20 min, three rehearsals about 10 min: 31 min. P1 is saved before the rehearsals. OUT2 (26 min more) starts only if the clock is under 1,500 s by then, so it is probably skipped.
If time is short, `--follow 0` in the launcher saves about 7 min and loses the answer of the next writer.
Not covered by the time limit: blocks 0 to 2, 33 options of 308, by decision (HYPOTHESES-3.md). The other 275 are read.''')
p.write_text(s)
