# Second set, written after the log split and the first allocation study, before the computation it is about

Fact that suggests it: the tail and the KL reading are about 60 % of the GPU work (estimate.py), and window means of the levels of one group
should move together (a hard window is hard for all four levels). So the hand level is read on 16 windows, the other levels on m windows
only, and their price is mean_m(level) / mean_m(hand) x mean_16(hand): a ratio estimator.
- H7. m = 4: S1 median 3 groups change (0 to 8), S3ROB 4; m = 8: 2 and 3. Loss under .1 % and under .5 point. Against 8 plain windows
  (8 and 8 groups, .16 %, .89 point, measured in alloc_study.txt), for fewer window-cells. Refuted if m = 4 changes as many groups as 8 plain windows.
- H8. Window-cells at m = 4 with q+k top on demand: 47 % of 4,928 to 43 %.
Fri Jan  1 01:12:46 CET 2027
