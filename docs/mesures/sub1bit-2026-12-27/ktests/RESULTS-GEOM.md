# RESULTS-GEOM: shape of the coding error at matched distortion (LINES-GEOMETRY + DEVIATION-GEOMETRY-1), 2026-12-27

## Verdicts, judged under wgptq/DEVIATION-GEOMETRY-1.md
- G1 order SIGc < ROT < U of held-out KL before the global stage: **FAILS**. Order found: ROT 1.169 < SIGc 1.191 < U 1.258.
- G2 SIGc under U by at least .03 before the global stage: **HOLDS** (-.067).
- G3 SIGc under U by at least .015 in E after it: **HOLDS** (-.078; 3 to 5 seed gaps, one seed).
- G4 median R ordered SIGc < ROT < U, ROT in [.8, 1.25]: **HOLDS** (.58 < 1.18 < 4.15). Nearly built in, see PREDICT-GEOM-2.
- NULL (all within .02): **does not occur** (spread .089).
Reading: at equal distortion on the coder's H, reshaping the gate, up, down error lowers the loss. The predicted ranking
of the two shapes is wrong before the global stage; after it, they are .009 nat apart, under one seed gap.

## Arms (*measured*; E and differences *computed*). Qwen3-0.6B-Base, seed 0, 20 validation windows, 0 block steps, 512 global
| arm | ppl before | ppl after | E before | E after | dE after | KL before | KL after | dKL before | dKL after | b/w |
|---|---|---|---|---|---|---|---|---|---|---|
| ID (= U) | 35.667167 | 27.717936 | 1.1046 | .8525 | | 1.25807 | .98858 | | | .9999 |
| ROT | 32.911696 | 25.879664 | 1.0242 | .7839 | -.0686 | 1.16901 | .91268 | -.0891 | -.0759 | .9999 (*) |
| SIGc | 32.910432 | 25.647799 | 1.0242 | .7749 | -.0776 | 1.19084 | .90879 | -.0672 | -.0798 | .9999 (*) |
(*) Rate of the code whose error was reshaped. ROT and SIGc are oracles: no file at 1.0 b/w holds them.
Gate PASSED: ID gives 35.667167 then 27.717936, and its block log equals K0's U but for timings and the option's lines.

## Control readings (gate, up: 28 blocks, 4 validation windows, position 0 out; medians)
1. Norm of e' over that of e (Frobenius, not squared). It is NOT equal: the match is on the coder's H.
   ROT gate .350, up .343, down .476. SIGc gate .128, up .127, down .181.
2. Distortion. On the coder's own H, matched to 4e-16 at every chosen call.
   On the CLEAN teacher stream, over ID's: ROT gate .577, up .585; SIGc gate .534, up .533. NOT equal: U's error is
   nearly twice as large there, because its coder fits the student's damaged stream.
3. Distortion on the stream each student really sees, over ID's: ROT gate .992, up .989; SIGc .992, .989. These are windows
   the coder never saw, so the match holds out of sample, on gate and up.
   r2 = E|e'(h + d)|^2 / E|e' h|^2: ID .558 and .562; ROT .987 and .984; SIGc 1.048 and 1.052.
   So U has R = 4.15 (d read alone) but r2 under 1: the cross term between h and d outweighs the energy on d.
   R alone does not give the sign of the change here.
4. Single KL, coding error of gate and up only (kept rows coded, all other weights original; clean stream, 1,023 positions
   of each window, one in four):
   | arm | sum of 28 singles | all 28 together | joint / sum |
   |---|---|---|---|
   | ID | .1288 | .1401 | 1.087 |
   | ROT | .0648 | .0665 | 1.026 |
   | SIGc | .0550 | .0547 | .995 |
   Most of the gap is already in the singles, as reading 2 suggests; the assembly factor moves by 6 to 8 %. Singles with
   down, or on the real container, are not done: each arm's down is refitted to its own damaged stream.
5. Choices each arm recomputes:
   | arm | doses 0 / .5 / 1 | blocks with another dose than ID | neurons shared with ID, of 1,482 (median, min) |
   |---|---|---|---|
   | ID | 4 / 11 / 13 | 0 | 1,482, 1,482 |
   | ROT | 3 / 8 / 17 | 5 | 1,440, 1,369 |
   | SIGc | 3 / 9 / 16 | 4 | 1,444, 1,373 |
   Median |d|^2 / |h|^2 at the MLP input: ID .142, ROT .136, SIGc .134.
Not available for down: readings 2 (clean) and 3. Its target after refit and dose is not saved.

## The refit of down for SIGc
Median share of the held-out block loss the solve removes: ID .086, ROT .083, SIGc .093. Gain of the chosen dose over no
refit, summed over blocks (held-out KL through the original tail): ID .940, ROT 1.014, SIGc .949. Block loss BEFORE the
solve is already lower: ID .186, ROT .179, SIGc .179. So the refit does not serve SIGc clearly better than U, and it
does not look like the main source of the gain. This is not a clean separation: no arm was run with the refit off.

## Damping: can ROT be read as a much more damped metric at the lightly damped distortion?
The coder's damping is .01 of the mean diagonal, fixed in the Rust binary; factor_duel.DAMP = .01 is a separate constant used
in two solves. Real coder on gate, blocks 3, 14, 20, 26, original model (damp.out), damping added to H:
| added | norm^2 of e, over none | distortion on H, over none | norm^2 once scaled to equal distortion |
|---|---|---|---|
| .1 | .80 to .83 | 1.03 to 1.06 | .76 to .80 |
| 1 | .68 to .72 | 1.28 to 1.46 | .48 to .56 |
| 10 | .65 to .70 | 1.7 to 2.2 | .30 to .41 |
| 1000 | .65 to .69 | 3.7 to 6.4 | .10 to .18 |
| ROT | .09 to .16 | 1 | .09 to .16 |
Yes for the shape: ROT is close to the error of an extremely damped coder, by this one number. No for the amplitude: the
real coder pays 3.7 to 6.4 times the distortion for that shape. Damping .1 goes only a small part of the way.

## What this does not show
- "Same error, better shape" is true on the damaged stream only. The norm and the clean-stream distortion both fall.
- No codable gain is shown. Comparing ROT with K0's arm S (-.075) says nothing on what a code can reach: both are oracles.
- Cause not isolated. Readings 2 and 4 leave open that the gain comes from less error on the clean part of the stream.

## Forecast against result
| | forecast (80 %) | measured |
|---|---|---|
| ROT - U, KL before | -.03 (-.10 to +.04) | -.089, inside |
| SIGc - U, KL before | -.08 (-.25 to +.10) | -.067, inside |
| ROT - U, final E | -.015 (-.06 to +.03) | -.069, outside |
| SIGc - U, final E | -.04 (-.15 to +.07) | -.078, inside |
Odds given: G1 .40, G2 .55, G3 .45, G4 .80, NULL .20.

## Deviations and not done
- DEVIATION-GEOMETRY-1 applied: MLP only, SIGc for SIG, OFF not run. The first launch died at once (launcher not executable).
- Not done: second seed, other model or rate, refit off, single KL on the full container, down on readings 2 and 3.
- Files: readings.py/.out/.json, g4.json, damp.out, geo_gate.txt, NOTES.md. Test split not read, 0 $.
