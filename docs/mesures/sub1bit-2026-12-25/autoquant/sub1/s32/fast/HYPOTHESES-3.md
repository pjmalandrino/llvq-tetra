# Third set, before any reading of a KL by position

H7 (ratio estimator) is refuted by `ratio_study.txt`. estimate.py says tail and KL reading hold most of the GPU work, and a reading is
almost only the product by the 151,936-word head. Reading one position in s costs 1/s of it, the tail being paid anyway.
- H9. A position's KL has a spread of about 3 times its mean and neighbours are weakly tied. Reading one position in 4 then moves the mean of
  16 windows by 3 % (one sigma), against about 9 % for redrawing the windows. In the tables: one position in 4 changes 4 groups (S1) and 5
  (S3ROB) in the median, fewer than dropping to 12 windows (5 and 6.5). Refuted if it changes as many as 8 windows (8 and 8).
- H10. The new reading (kl_fast) equals the old one within 1e-3 relative on each cell, and is less than 1.3 times faster, because of the product.
Fri Jan  1 01:25:41 CET 2027
