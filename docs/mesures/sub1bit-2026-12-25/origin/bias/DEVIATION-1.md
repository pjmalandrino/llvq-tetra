# Deviation 1 (Tue Dec 29 09:46:18 CET 2026)
The first corrected stage (post_q_n0.5) ran every variant and control, printed them (log/post_q_n0.5.fail1.log) and died at the last line on a naming clash in np.savez (the offsets array and the result both called c2): nothing was saved.
bias2.py = bias.py with the two saved offset arrays renamed off_c2 and off_c4 and the seal check reading every sealed file but bias.py itself (which stays as sealed, unedited). No number, window or variant changes. The stage is rerun whole; its printed numbers are compared with the failed run's log.
I had read that failed log before rerunning: variant (i) RAISES the KL of q_n0.5 (2.381 to 2.477) and the flip lowers it (2.339). Nothing in the lines or predictions was changed after that reading.
