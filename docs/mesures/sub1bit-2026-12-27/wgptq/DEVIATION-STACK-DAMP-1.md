# Deviation 1 from LINES-STACK-DAMP.md part B, written Sun Dec 27 14:55:58 CET 2026, BEFORE any damping arm is run. Frozen file not edited.
Why: after part B was frozen (14:15), the K agent measured on the real coder (ktests/RESULTS-GEOM.md, damping table,
gate, blocks 3, 14, 20, 26) what each damping does to the error. Added damping .1 moves the shape very little: squared
norm of the error .80 to .83 of the undamped one, distortion 1.03 to 1.06. The reshaped arm ROT, whose gain is what
the damping is meant to reach, sits at .09 to .16. Levels .1 and .3 would therefore give an effect expected under
the seed gap with one seed: a run that cannot conclude. The table reads, for damping 1: squared norm .68 to .72,
distortion 1.28 to 1.46; for damping 10: .65 to .70 and 1.7 to 2.2.
Change: the two arms are run at damping 1 and 10 (of the mean diagonal), in place of .1 and .3.
Lines, restated for the new levels (odds are the main session's, written now):
 B2' held-out KL before the global stage is lower at damping 1 than at .01. Odds: .50.
 B3' the best of {.01, 1, 10} before the global stage is 1 or 10. Odds: .55.
 B4  unchanged: the best level's gain over .01 is at most half of ROT's (.089 before, .076 after). Odds: .65.
 B6  new: at damping 10 the loss is WORSE than at .01 (the distortion paid outweighs the shape). Odds: .50.
B1 and B5 unchanged (B5 is done: journal point 189).
