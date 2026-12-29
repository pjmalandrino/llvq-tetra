# PREDICT-MASK: the exact form, the choices and my odds. Frozen before any number of this run
Written Mon Dec 28 17:53:19 CET 2026. Lines: LINES-MASK.md, hash checked, not edited. **Not blind:** the joints of .5, .6, .75, .9 b/w and F and v4 on them were read; the 1.0 b/w ones too (0.6B: 1.2434 on these 32 windows; SmolLM2: 1.936 on the first 8 only). Llama and Pleias are not opened.

## The form (MA)
F, unchanged, is d' = d + G + E - L + rho eps + sqrt(|G|^2/|g|^2 - rho^2) |eps| z, with G the original group's own answer to d, E the clean error of the coded group, eps its residual after the clean maps Q and b, rho = <g, G>/|g|^2 token by token, and L = Q'G the lost response, Q' read by one probe pass.
**In MA, for every MLP, L is what the removed neurons answered in the original model:**
    L = D_rem [ a(norm(h + d)) - a(norm(h)) ]_rem,      a(x) = act(gate x) * (up x),
original gate, up and down; "rem" = the hidden neurons the container removed (zero column of its down, zero row of its gate or up); the REAL displacement of the law's own stream, no expansion, no map, no constant. Attention keeps F's response, Q' from one probe at the law's own train displacement.
- Coded MLPs are run on the clean stream only (E, Q, b, the covariance shape), on train and on validation. The law's train stream is MA's own, not v3's.
- Everything else is F's. eps stays the residual of F's clean maps, not redefined as E + (removed neurons' clean output): so response and residual come from two sources, which point 220 found harmful with maps. I keep the literal form of the lines and say it here.
## Variants, named in advance
- MAd: the kept neurons of the original through the CODED down matrix: L = G - Dq_kept [change of a]_kept. It puts in the refit of down, a clean weight.
- MA1: MA at first order (the derivative of a along norm(h + d) - norm(h)).
**MA is the form the lines are scored on. If MAd or MA1 fits better, it is reported as a choice made after seeing, and counted so.**
- MB: MA for MLPs, attention's response zero. No displaced pass of any coded group, no train displacement.
- MR: MA with a random mask of the same count, block by block, seed 0 (scored); seed 1 beside (MR1). Only L uses the random mask; E, eps and the maps are the true container's.
- NS, the naive share: L = (removed / all) G for MLPs.
In all of them attention is read by its probe, except MB. Block 0's MLP receives no displacement and has no L.
## Arms
.5, .6, .75, .9 and 1.0 b/w on both models: ten arms. 1.0 b/w are the weights on disk (theory7a/w/Q06, theory7b/resp/smlinks), another run of the same builder, other calibration count not checked. "Three quarters" = 8 of 10; "all but one" = 9 of 10; "half" = 5 of 10. F is run again everywhere (top-1); v4 on .5 and 1.0 only, its other values come from ladder/table.csv.
## Readings
KL, top-1 agreement, cross-entropy on the true next token, positions 1::4, 32 validation windows, 2 draws, as ladder/. Lines on the KL, M5 on top-1 (absolute gap, points). Beside, per group on validation: the lost share <L, G>/|G|^2 and |L|/|G| of every law, all over |h|, and F's own.
"Not decided": 10 to 90 % of 10,000 paired bootstrap draws over windows.
Code check: F and v4 on s n0.6 against ladder/table.csv, under .005 point.
## The rule for the last sentence
MA is proposed for freezing if M1 and M2 both hold. If only a variant would pass both, it is proposed WITH the mention that it was picked among three after seeing. If none passes: "the lost response still needs its probe under 1 bit".
## My odds
M1 .45, M2 .35, M3 .75, M4 .10, M5 .45.
Why: at .5 b/w the removed neurons' share equals the measured one (.502 for .500), at 1.0 it falls short (.266 for .321): MA should lose too little there and read too high, by how much depends on the damage. K0, which loses nothing, is 2.8 to 3 times too high, so 15 % of the lost share left out may cost over 15 % of KL. MB leaves attention's loss out entirely: I expect it far too high. A random mask loses about the share of neurons (.5 to .8) instead of .3 to .5: too much loss, a prediction too low.
Expected mean absolute error: MA 14 %, F 3 to 5.
