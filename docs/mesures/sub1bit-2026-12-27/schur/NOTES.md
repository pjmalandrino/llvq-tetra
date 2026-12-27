# NOTES: running log of the Schur diagnostic (stage 1). The verdict is in RESULTS.md: S2, S3 and S4 fail, no stage 2.
- 15:56 lines, ktests and the recipe read. LINES.sha256 checks. Copied into schur/: recipe_geom.py, recipe_damp.py, g4.py, the pinned matquant of GEO2ID (same sha256).
- 15:59 gate PASS, 1.25812. algebra.py PASS.
- 16:01 first check of the pipeline on selection A: the loss before the solve matched the recipe's log, the loss after it did not (.33967 for .34394). Cause, mine: the
  recipe's ridge unit is the mean over 3,072 neurons, deleted ones included; I took the mean over the 1,482 kept. Fixed; blocks 0, 1, 3 then match to five decimals.
- 16:05 addendum 1 read (S4, S5, selections P and R). No comparison number existed yet, PREDICT-S.md not yet hashed: both lines went into it.
- 16:06:54 PREDICT-S.md hashed with schur.py and algebra.py (clock.txt, PREDICT.sha256). Run launched, PID in run.pid.
- 16:06 to 16:57:49 run.out, 28 blocks, 6 threads, nice 10, CPU only, resident memory 12.6 GB when read at block 0.
- 16:58 report.py (tables, per_block.csv), then extra.py, written after seeing the results.
- schur_check_version.py is the script as it stood for the check, before P and R were added.
