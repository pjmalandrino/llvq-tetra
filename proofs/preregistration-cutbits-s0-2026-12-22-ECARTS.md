# Deviations from preregistration-cutbits-s0-2026-12-22.md

The prereg is not edited. Each deviation is dated and written here.

## E1, 2026-12-22, before the measurement on real blocks: control 1 misspecified, failed by its letter

Control 1 asked Tetra's MSE to read 0.0850 within 0.0005 on seeds 11 and 12. It reads 0.08445 and 0.08446
(`docs/mesures/cutbits-s0-2026-12-22-brut/gauss-11.txt`, `gauss-12.txt`), 0.00055 under the band. By the letter
the control fails and nothing is read.

The reference was wrong, not the code. The exploratory session printed `tetra MSE 0.08445` for these same two
seeds through the same protocol; 0.08501 is the reading of another block set (its `ref.py`), and 0.0850 was copied
from it into the prereg. The two other parts of the control, which carry its purpose (the moved code is the
code that produced the figures), pass exactly: S2c10 reads -0.175 and -0.195 (mean -0.185, the band's centre) and
S4c14 -0.296 and -0.310 (mean -0.303, the band's centre), the figures of the exploratory session to the third
decimal.

The real-block run had not started when this was written; its dump had been recorded but not encoded. The
measurement goes ahead and its reading is reported conditional on this deviation: a reader who only trusts the
announced criterion should treat stage 0 as unread. The operator decides whether it is accepted.

The other prereg item touched before measuring: none.
