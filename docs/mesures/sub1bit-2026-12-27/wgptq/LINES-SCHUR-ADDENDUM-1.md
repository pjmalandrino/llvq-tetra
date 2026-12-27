# Addendum 1 to LINES-SCHUR.md, written Sun Dec 27 16:03:45 CET 2026. The frozen file is not edited. The main session has read no number of
# the diagnostic (schur/ holds code, an algebra check and a gate so far); the agent may be further.
From the literature note lit-schur/NOTE.md (verdict: published in a close form; nearest SchurQuant, arXiv 2608.15567;
the formula is orthogonal least squares, textbook). The note's reader says, by algebra and not by measurement: while
the other neurons are still original the outgoing weights drop out and G reduces to a cosine between the candidate's
activation z and the original activation z0 with the other neurons projected out. Hence the control that decides
whether the Schur term itself does anything:
 Selection P = per neuron, the candidate with the largest cos^2(z, z0) on the calibration tokens, post-activation,
    WITHOUT the projector M (no knowledge of the other neurons, no knowledge of Y beyond z0).
 Selection R = a random candidate per neuron (fixed seed).
 S4 selection S (with M) beats selection P on the held-out block loss after refit, by at least 2 % relative in median
    over blocks. My odds: .35. If it does not, whatever gain there is comes from judging after the activation, not
    from anticipating the refit, and the idea reduces to a known heuristic.
 S5 selections S and P both beat R. My odds: .85 (a sanity line).
Reported, as the note asks: J* on tokens NOT used for the refit only; the number of tokens against the number of
neurons; and whether the advantage of S over P grows with the block's damage (rank correlation over blocks).
