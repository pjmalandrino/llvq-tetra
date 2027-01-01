# D-choice: addendum 2 (a line that needs a run; written AFTER the 4B check of the noise law, said so)

Seen before this line: everything in PREDICTIONS.md and addendum 1 with their results, and `checks/b4pos.out`: on the
21 pairs of the 4B's seven sets the per-position sd of a paired KL difference is .51 to .88 (median .71) times
2 sqrt(L_A C), with C taken from the singles, and the design effect of a window is .54 to 1.19. The line below is
therefore shaped by one object; it is blind only for an object on which no paired difference has been read.

## F0 (the noise law on another object; NEEDS: an assembled anchor and candidates, the 0.6B of the protocol)
For every bundle of swaps scored in the protocol of NOTE.md section 8, with L_A the anchor's KL on the lot and
C the bundle's cost read from the sampled Fisher Gram of step 0 (before the bundle is assembled):
(per-position sd of the paired KL difference, bundle against anchor) / (2 sqrt(L_A C)) lies in [.35, 1.2] for at
least 80 % of the bundles, and the design effect of a window of 512 lies in [.4, 2]. Odds .55.
Kill: a median ratio outside [.35, 1.2], or a median design effect above 3 (then positions cannot be counted as
units and every sample size of the note is too small by that factor).
Why it may fail: at an anchor of 1 nat or more chi2(p||q) is far above 2 KL (ratio 14 at 1.5 nat in a random
softmax toy), which pushes the true sd above the scale; heavy positions (a copy of position 0) carry a large
share of both factors.
