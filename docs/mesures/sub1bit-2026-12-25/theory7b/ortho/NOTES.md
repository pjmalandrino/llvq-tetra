# ortho: is an error orthogonal to the group's output (c1 = 0) what makes it compose well? (theory7b, third task, 2026-12-26)
Bench of resp/blib.py (8 validation windows of 1,024, positions 1::4, block 0's attention original, attention products in all arms). MLP errors matched group by group on the single KL (1 %) by an output amplitude. c1 and e2 = |e|^2/|f|^2 weighted by single KL, after the match. Hashes: PREDICT.sha256.

## 0. Verdict
Orthogonality (c1 = 0) is a CORRELATE, not a cause. A least-squares refit makes c1 small AND lowers the joint; setting c1 to 0 without the refit does not give the gain, and moving c1 far from 0 does not cost it.
1. Same c1, other joints: neurons grown by 1.2 have c1 = +.47 and cost 1.09 S', raw noise has c1 = +.43 and costs 1.79.
2. c1 = 0 imposed by one scale a group, single KL matched: deletion 1.446 (refit 1.356), noise 1.857 (raw 1.787, refit 1.217).
3. On two blind models an overdose past c1 = 0 on deletion does not raise the joint.
What survives, three models, both kinds: the refit itself, at equal single damage. A refit imposes far more than c1 = 0: it makes the error orthogonal to every kept activation, for every output row (normal equations), of which c1 = 0 is one scalar consequence (exact algebra, up to the ridge).
   That this full condition is the cause is a hypothesis; it was not isolated here.
Practical: no free gain from an orthogonalising scale on our containers, it HURTS after the closed form (+1 to +9 % of excess). Growing the MLP outputs by 5 to 10 % helps a little (-1 to -3 %).


## 1. Dose, Qwen3-0.6B (o1_q.log, an.log; measured)
| `down` = (1-d) raw + d refit | 0 | .25 | .5 | .75 | 1 | 1.5 |
|---|---|---|---|---|---|---|
| random deletion: joint/S' | 1.491 | 1.382 | 1.337 | 1.332 | 1.356 | 1.488 |
| c1 | -.37 | -.37 | -.32 | -.21 | -.03 | +.30 |
| noise 0.5: joint/S' | 1.787 | 1.706 | 1.576 | 1.356 | 1.217 | 1.416 |
| c1 | +.43 | +.39 | +.33 | +.21 | +.08 | +.17 |
D1 REFUTED: deletion has its minimum near d = .6, at c1 about -.25, not at 0; Spearman(|c1|, joint/S') .83 over the ten points (asked .9). A quarter dose already takes 80 % of the refit's gain on deletion while c1 has not moved (-.371 to -.366).
D2 HELD: overdose raises the joint (+10 %, +16 %). But that is what any overshoot of a least-squares fit does.
A caution on the earlier tasks: raw deletion at full size has c1 = -.09; its -.37 is made by the matching amplitude (0.65).

## 2. Scale only (o1_q.log)
| | raw | scale a group | scale a row | refit |
|---|---|---|---|---|
| deletion joint/S' | 1.491 | 1.466 | 1.435 | 1.356 |
| share of the refit's gain | | 19 % | 41 % | |
| noise joint/S' | 1.787 | 1.695 | 1.654 | 1.217 |
| share | | 16 % | 23 % | |
S1: deletion inside its band (10 to 70), noise REFUTED (25 to 75 asked). S2: deletion inside (20 to 80), noise REFUTED (30 to 80 asked).
### The intervention on c1 alone: coded neurons, output times a factor, re-matched
| factor | 0.8 | 0.9 | 1 | 1.1 | 1.2 |
|---|---|---|---|---|---|
| c1 | -.42 | -.20 | +.07 | +.31 | +.47 |
| joint/S' | 1.173 | 1.128 | 1.097 | 1.088 | 1.090 |
N1 REFUTED. Expanding neurons, with c1 = +.47, the value of raw noise or more, cost 1.09, against 1.73 to 1.79 for noise. Same c1, 60 % apart. Shrinking costs a little (+7 % at 0.8), growing costs nothing.

## 3. Our containers (o1_q.log)
As shipped c1 = +.07 (neurons) and +.03 (products): already nearly orthogonal. Raw joint: neurons 1.169 -> 1.168 (group) -> 1.170 (row); products 1.930 -> 1.928 -> 1.942. C1 HELD: nothing to take.

## 4. Lead 1, containers before and after a refit (item5.log, from theory7a's per-block singles; computed)
Neurons beat products on 28 MLP of 28 on raw splices (ratio 1.20 to 2.59), after a refit on the original stream (1.17 to 2.49) and after the refit on the compressed stream (1.22 to 2.29). Winner changes: 0. O5 HELD. The map picks the right one of these two; no gain there.
Limit: two containers only, singles read on the intact model.

## 5. c1 set to 0 exactly, nothing else changed (o3_q.log, o2_q.log; measured, 0.6B)
| | c1 as is: joint/S' (c1) | c1 = 0 by one scale a group, single KL matched | refit |
|---|---|---|---|
| deletion | 1.491 (-.37) | 1.446 | 1.356 |
| noise 0.5 | 1.787 (+.43) | 1.857 | 1.217 |
| neurons | 1.097 (+.07) | 1.098 | |
Z1 HELD: share of the refit's gain 34 % on deletion, -12 % on noise. Z2 HELD.
Natural knobs, amplitude 1 (share deleted, median 0.20; noise level, median 0.23): deletion 1.439 at c1 -.07 (one group off by 59 %, S' 1 % low), 1.423 at c1 .01, 1.408 with a scale a row; noise 1.720 at c1 +.43, 1.779 at c1 +.03 with a group scale, 1.668 with a row scale.
M1 MISSED, not refuted (1.439; asked under 1.42, refuted over 1.47). M2 HELD. So at c1 = 0 deletion still costs 1.41 to 1.45 and noise 1.67 to 1.86 where neurons cost 1.10: c1 does not carry the difference between kinds.

## 6. After the closed form (c2_q.log; excess loss on 20 validation windows of 2,048; theory7a's refitted splices; scale fitted after the coder on the compressed stream)
| 0.6B | as is | least-squares scale a group | a row |
|---|---|---|---|
| neurons | 1.1555 | 1.2032 (+4.1 %) | 1.2635 (+9.3 %) |
| products | 1.6480 | 1.7023 (+3.3 %) | 1.7829 (+8.2 %) |
C2 held to the letter (no fall over 3 %) and worse than I expected: it RISES. The least-squares scales are under 1 (0.87 to 1.0) and shrinking hurts. The one-line fix is harmful.

## 7. Blind replication (o4_p.log, o4_s.log, score4.py; joint/S', c1 in brackets)
| arm | Pleias | SmolLM2 |
|---|---|---|
| deletion d 0, .5, 1, 1.5 | 2.035 (-.41), 1.792 (-.34), 1.626 (.00), 1.570 (+.34) | 2.040 (-.31), 1.515 (-.26), 1.409 (+.05), 1.406 (+.39) |
| noise 0.5 d 0, .5, 1, 1.5 | 1.902 (+.45), 1.643 (+.35), 1.454 (+.14), 1.596 (+.14) | 2.492 (+.48), 2.181 (+.39), 1.349 (+.20), 1.593 (+.25) |
| deletion, scale a group, a row | 1.853, 2.222 | 1.969, 1.932 |
| noise, scale a group, a row | 1.894, 2.292 | 2.471, 2.266 |
| share of the refit's gain, group: deletion, noise | 45, 2 % | 11, 2 % |
| the same, row | -46, -87 % | 17, 20 % |
| neurons x 0.8, 1, 1.2 | 1.572 (-.39), 1.398, 1.270 (+.44) | 1.166 (-.33), 1.097, 1.101 (+.45) |
B1: 13 of 20 lines in band (asked 16, refuted under 13): MISSED, not refuted, at the edge. In band 5 of 10 on Pleias, 8 of 10 on SmolLM2.
B2: c1 of the grown neurons is +.44 and +.45; joint -9 % on Pleias (outside the 5 % band, on the good side), +0.3 % on SmolLM2. The claim does not come back.
The overdose on deletion does NOT raise the joint: -3.5 % and -0.2 %, while c1 goes from 0 to +.34 and +.39. By the coordinator's own signature ("a joint that keeps falling past c1 = 0 kills the claim") the claim is dead on Pleias.
E1 (e2 orders the arms): .42 on Pleias, .93 on SmolLM2: REFUTED. |c1|: .00 and -.12.

## 8. The other way: growing the output after the closed form (c2_p, c3_*, c4_* logs; excess loss, 20 validation windows of 2,048; one seed; validation used to read, no fit)
| | as is | least-squares scale: group, row | x 1.05 | x 1.10 | x 1.20 |
|---|---|---|---|---|---|
| 0.6B neurons | 1.1555 | +4.1, +9.3 % | -1.1 % | -1.1 % | +1.7 % |
| 0.6B products | 1.6480 | +3.3, +8.2 % | -1.7 % | -2.3 % | -1.3 % |
| Pleias neurons | 1.3145 | +1.0, +3.1 % | -2.3 % | -3.2 % | -1.2 % |
| Pleias products | 1.6957 | +1.4, +1.8 % | -2.0 % | -2.8 % | -1.6 % |
E2 REFUTED: the energy-matched scale destroys the model (excess 14 to 22 nat). My definition was wrong: the target contains the correction of the inherited error, whose energy the scale then chases up to 30 times. E4 has no meaning after that (the sign is the same, for the wrong reason).
E3 (0.6B, -3 to +1 %) HELD. G1 (1.5 to 5 % on all four) MISSED: three of four. G2 HELD, four of four.
One constant, 1.05 to 1.10 on every MLP output, takes back 1 to 3 % of the excess (perplexity -1.3 to -4.7 %) at zero bits. The factor 1.10 was read on the windows it is quoted on. These are my bench's refitted splices, BEFORE the global stage, which trains the scales itself: whether anything is left after it was not measured, and I expect little.

## 9. Limits
One seed a kind, 1.0 b/w, attention untouched, 8 windows for the joints. After a match by amplitude the refitted arms are no longer exact projections. The d = 0 and d = 1 ends on Pleias and SmolLM2 were known from resp/. Item 5 compares two containers only.
