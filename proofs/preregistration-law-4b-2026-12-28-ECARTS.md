# Deviations from preregistration-law-4b-2026-12-28.md (sha256 de107cb8fe72ffc88245f8e98ad05b4cf2ed22e8e52f6d41ee1e67282c151f61)

Written 2026-12-28 12:13 CET, after the full job (6b3237e616600d2fc6ecb498) and before the MMLU census of T7.

1. The search ran 1,190 s where the prereg says 900 (*measured*). The code reads the limit between rounds only, and the third round started at 801 s. The time
   being spent, none of the 40 planned exchanges was tried. The law's pick is the best set of three rounds (233 evaluations), chosen on train windows and
   frozen before any joint. Found on reading the log after the job; the code was not changed.
2. The clock guard projected 33.6 min in all; the run took 48.9 min (*measured*). The projection counted too little for the search and for the other walks. The
   62 min limit was not reached, so the guard's decision does not change.
3. T7's read-back uses checkfile.py, written after the prereg to meet condition 2 of addendum 1. mkfile.py is the one the prereg pins.
