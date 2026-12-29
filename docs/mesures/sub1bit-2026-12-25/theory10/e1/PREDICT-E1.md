# PREDICT-E1: choices and odds, frozen before any number of the table
Written Mon Dec 28 19:38:44 CET 2026. Lines: LINES-E1.md (d3a229a0...), not edited. Design: the referee's note, attack 5, E1. Not blind: the ten joints, F and v4 on eight arms, and v1 on the two .5 b/w arms are known. mask/ is running; its first arm (SmolLM2 .6 b/w) is finished on disk and **I have not opened its V1, MA or MB numbers.**

## The columns
- **F**: law F of the duel, unchanged. Q' is the ridge map of the interaction on the original's response G, at the displacement of v3's train stream. It must equal mask/'s F window by window (gap under 1e-4).
- **V1**: mask/v1's runs, reused.
- **Truncations of the fitted Q'**, no new pass of the coded group. They are taken in the metric of the response the map was fitted on: C = sum of G G' over the train tokens (G over |h|, position 0 out), which needs the ORIGINAL model only. Scalar: tr(Q' C)/tr(C) times the identity. Diagonal: (Q' C)_ii / C_ii. Rank r (8, 64): U U' Q', U the r leading eigenvectors of Q' C Q''. Each is the least-squares cut of Q' G. A cut in plain Frobenius norm would weigh directions G never takes. Everything else of F, and its train stream, is kept; each cut runs its own validation stream. The energy of Q' G each cut leaves is reported.
- **iso**: Q' fitted again, same ridge, at h + d_iso: token by token, |d_iso| = |d| of the law's train stream at that group, direction uniform on the sphere (Gaussian, seed 51000 + group), position 0 zero. One new pass of the coded group a group.
- **Another arm**, .5 and .9 b/w of the same model, both ways. The line can be read in two ways; both are run. **disp**: this arm's coded group, its Q' fitted at the OTHER arm's v3 displacement, unscaled. **swap**: the other arm's own Q' put in this arm's law. swap also changes the coder (a .5 map loses more response than a .9 one), so it should fail for a reason that has nothing to do with the trajectory; I expect that.
- **Constant**: c x plain sum, c fitted on the five arms of the OTHER model by least squares on the relative error, c = sum(S/J) / sum((S/J)^2). It needs five assembled models. KL only.
- **Train assembly**: the coded model on the 32 train windows, read three ways on ITS windows (top-1 against the original there, cross-entropy on the true next tokens there), against the validation joint. Its KL per arm is given.
- Rest: 32 validation windows, positions 1::4, 2 draws, seeds of the duel. KL, top-1, cross-entropy.
## Kill lines, as I will score them
- (a) FIRES if iso is over 15 % in absolute error on at least 5 of the 10 arms. disp and swap exist on 4 arms and are shown beside, not scored.
- (b) FIRES if |error of V1 - error of F| (signed errors, points) is at most 5 on at least 8 of 10.
- (c) FIRES if the mean absolute error of the constant is at most F's + 2 points on the ten arms.
- (d) FIRES if the mean absolute error of rank 8 is at most F's + 2 points on the ten arms.
Each: verdict by the point; share of 10,000 paired bootstrap draws over windows in which it fires, "not decided" between .1 and .9; and the same share over arms. For (c) the constant is refitted in each window draw.
## Time and order
About 50 min of GPU: 5 min an arm on the 0.6B, 3.5 on SmolLM2, 2.5 more on the .5 and .9 ones. The containers mask/ builds are kept compressed (keep.sh, CPU), so nothing is built again unless a copy was missed. Start after mask/ ends, near 22:30; end near 23:45. If it looks like passing 01:00, columns are cut in the coordinator's order.
## My odds that each fires
(a) .35, (b) .70, (c) .55, (d) .15.
Why. (a) For a deleted neuron the lost part is the same operator whatever the displacement, but the gate is non-linear and attention's pattern moves differently under noise than under a real error; the derivative route drifted. (c) From known tables the constant would be near 1.15 to 1.17 and off by 4 to 5 % in mean, for F's 3. (d) Half the neurons go and they answer in many directions: eight are few for 960 to 1,024. I give rank 64 .40 on the same bar, the diagonal .25, the scalar .15.
