# PREDICT-FA: is the new energy of the attention's residual made by the attention pattern moving? Frozen before fa.py has ever run
Reading: coded attention groups alone, 32 train windows, at the stream v3 predicts for the arm (own displacement x1), T gptqh8 (3-bit rounding on attention) and T neurons (1-bit products on attention). eps' after removing Q g - b|h| and a refitted Q'G, same instrument.
(a) as now. (b) softmax weights of the original and of the coded group both held at their CLEAN-stream values; only the value path sees the displacement. (c) the reverse: value path on the clean stream, pattern moves (added by me, for closure).
Known: r = |eps'|/|eps| in (a) has median 1.15 on gptqh8 and .95 on neurons.
 FA1 on gptqh8 median r under (b) between .85 and 1.05, that is lower than (a) by at least .10: the extra energy comes from the pattern. .65.
 FA2 the drop is largest in the last third of the blocks: .4.
 FA3 rho is higher under (b) than under (a) by at least .15 on both arms (a frozen pattern forgets less): .7.
 FA4 on neurons r under (b) is within .10 of (a): .5.
Refuted if on gptqh8 r under (b) is within .05 of (a) or above: then the value path makes the energy.
