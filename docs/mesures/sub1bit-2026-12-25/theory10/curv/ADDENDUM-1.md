# Addendum 1: a budget cut, written before any sealed output was read
At 08:19 the interior nodes run at 250 s for 12 panels and 4 windows, 16 % above the estimate. The sealed order would leave no lock for R-D.
Cut, first item of the brief's list (fewer interior windows, not under 8): the 20 panels inside noise (ra20-A) and the weight path
(rw-A) go from 16 windows to 8. Order of the last stages: re-A, rw-A, rd-A, ra20-A becomes rw-A, rd-A, ra20-A after re-A.
Guards: rd-A starts under 9,500 s of lock, the others under 9,900 s, so that the total stays under 10,800 s. Code: main_b.py and
analyze_b.py, copies with these numbers changed. Nothing else changes: panels, contexts, numerics, lines, odds.
No .npz of a sealed stage has been opened; only stage names and seconds were read.
