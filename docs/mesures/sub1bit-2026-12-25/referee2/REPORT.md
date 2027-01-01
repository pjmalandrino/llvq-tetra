# Second referee: audit of the night of 2026-12-25/26 (FINDINGS 125 to 135)
Read-only. No model run. Scripts and outputs: `audit.py`, `audit.log`, `audit2.py`, `audit2.log`, `numbers-recomputed.md`.
"measured" = read in a raw log. "computed" = my arithmetic on logs and maps on disk.

## Verdict
Still a modest empirical paper, a better one than yesterday. The level rule is a useful one-container fit, not a law: the fourth-family test
could not tell it from "same loss as the average of the earlier models", and it misses the second container by 13.5 % on data already on disk.

## 1. Scoring audit
### Recomputed and correct
| point | quantity | value (computed from the named logs) |
|---|---|---|
| 131 | Z0P_Q06_b1.0 | 54.1365, 1.5219 nat; SK_s0, SK_s1 finals 1.0844, 1.0580, mean 1.0712; ratio 0.704 |
| 132 | E of REF, MID, S2, S3, ALL1 | 0.8064, 0.8075, 0.8583, 0.9457, 0.9672 |
| 132 | the three differences | +0.161, +0.087 and +0.001, +0.052; budgets 0.9961 to 1.0000 b/w |
| 134 | Pleias | Z0 1.1494, final 0.8365, ratio 0.7277; errors +6.9 %, +8.1 %, formula N -3.4 % |
| 135 | split | 1.026 -> 0.783; fall 0.242 = L 0.024 + N 0.218; rerun identical, 18.545376 |
| 128 | 1.7B | Z0 0.9764 (+1.3 %), ratio 0.748 |
`predict4.py` rerun on the maps gives a file identical to the frozen numbers file. All quoted hashes match the files.

### Order of events: good
| prediction | file date | run start (lanes.log) |
|---|---|---|
| z0-products | 23:43:54 | 01:19:12 |
| floor LINES.md | 12-25 14:22:25 | 01:40:38 |
| fourth-family rule, deviation | 01:21:56, 01:25:54 | map 01:26:26, run 04:09:35 |
| fourth-family numbers | 04:09:35 | 04:09:35 (the script writes and hashes, then launches) |
| theory6 line N | 01:45:34 | 04:09:35 |
| global split | 01:33:34 | 04:38:58 |
| fourth-family budgets | 04:06:16 | maps 04:09:47 |
Reserve: these are local file dates. Only q06, the numbers and the budgets have a hash file in `crible/`; the other hashes live in the journal, which is
editable, or in a launcher. The project anchors its preregistrations with OpenTimestamps elsewhere; here it did not. An outsider cannot check the order.
I cannot check statements of the kind "this log was not opened".

### Errors, overstatements, ambiguities
1. **134, the test has no power against a trivial rival (the main point).** The mean of the four earlier models at 1.0 b/w (0.6B, 1.7B, SmolLM2, Llama)
   predicts Pleias at Z0 1.226 (miss -6.3 %) and final 0.909 (miss -8.0 %). The rule misses by +6.9 % and +8.1 %. Both pass the bands. The model happened to
   be average. Elsewhere the rule does beat that rival: leaving one model out, errors are -3.1, +0.5, -1.0, -3.4, +7.5 % for c (S - A0) against
   -9.7, -22.6, +25.0, +20.5, -5.1 % for the mean of the others. (computed; geometric means here, arithmetic for the first two figures)
2. **134, "the eight earlier points were within 4 %".** Not exact: the 0.6B at 0.75 b/w is +4.1 % and SmolLM2 at 1.5 b/w is +4.4 %.
3. **134, the domain clause contradicts the record.** It says the rule was read on maps where no group exceeds 0.4 nat. The 0.6B maps at 0.5 and 0.75 b/w have a
   group at 1.008 and 0.545 (block 0's attention). Those two points are out of the stated domain. The clause must say "outside block 0's attention".
4. **134, the A0 term was not tested.** A0 is 0.0004 on Pleias. The rule was tested as 0.94 S. A0 matters on the two Qwen only.
5. **134, "fourth family" means another lab and corpus, not another architecture.** The tool reads the model as `llama`, like SmolLM2 and Llama-3.2.
6. **0.72 is biased for the route it is now used on.** By the zero-step route the ratios are 0.772, 0.748, 0.762, 0.728, mean 0.752. The map-only final
   (0.72 x 0.94) is too low on all four: +5.4, +5.3, +3.9, +8.1 %. The 0.6B's 0.772 is outside the band 0.68 to 0.77 used in line 2; point 125
   gives 0.771 and does not say so.
7. **134, formula N is shown without its rival.** Given Z0, 0.72 Z0 misses Pleias by +1.1 %, formula N by -3.4 %. The simple form was closer.
8. **131, a weak test, and the strong one was not reported.** The same container after 56 steps read 1.542 and 1.487 nat, known and written in the frozen file.
   Z0 is usually within 5 % of that, so 1.391 to 1.599 was nearly certain. The finals used had the 56 steps, as the point says. "Second container" holds for
   final / Z0 only. The LEVEL rule on this container gives 0.94 (2.195 - 0.322) = 1.760 for 1.522 measured: **-13.5 %, outside the 9 % band**, largest
   group 0.322, so inside the domain. Same 44-bit word and same rate in map and run. Computed after the fact; no frozen line existed.
9. **135, the line could not refute the claim.** Before the stage N is already 83 % of the KL. A stage that shrinks L and N in the same proportion would give
   83 %, above the 75 % asked. What was measured: L falls by 14 % (0.024, se 0.005), N by 26 %. On the 0.6B, 16 % and 33 %, against 86 % for the proportional
   rival. The stage favours N by about two to one. "Not the forgetting" is too strong: on the 1.7B L falls by nearly five standard errors.
10. **135, the first model is not the same experiment.** CN_s0 is an older recipe, with a trained block stage and 2,048 global steps, not 512. Point 135
   omits it.
11. **132, one seed, and the seed gap is understated.** The point takes 0.016. The journal's point 103 says it may be 0.026, and SK_s0 against SK_s1 gives 0.026
   (computed). The lattice gain, 0.052, is then two seed gaps. The +0.161 is safe. "Plateau from 1.5 to 2 bits" rests on two points and two codebooks.
12. **133, "thirteen missed, eight held".** From the notes' table I count 8 rows held in full, 11 not, 1 open; 13 must count parts of rows.
13. Clock times written inside several prediction files are 10 to 15 minutes ahead of the file dates. Disclosed in point 129 for two of them.

### Was the band too wide, and did the replacement weaken the test?
The band is honest (same as for the 1.7B) and too wide to be decisive: it admits the trivial rival, and it is nearly twice the 5 % bar.
The replacement is acceptable: the first model was refused before any splice, the second was chosen on its config, the lines did not move.
The weakness is that nothing required the new model to be far from the average.

## 2. Count (my split; a row counts as held only if every part holds)
| source | held | failed or missed |
|---|---|---|
| operator: law v4 (3 lines), products, fourth family (4), global split (2), floor (3) | 11 | 2 (56 steps do not matter; SmolLM2 at 0.75) |
| theory4a, 1.7B | 1 | 0 |
| theory4b, 1.7B table and Z0 | 7 | 3 |
| theory5 | 10 | 6 (its 1.7B level, "temperature takes 80 %", N unchanged by repair, noise compounds less, ratio near 1 on SmolLM2, G small) |
| theory6, with line N | 9 | 11 |
| total | 38 | 22 |
Not run: law v4's SmolLM2 half of line 2, theory5's D3.
What holds: container choices, orderings, signs, and level lines with bands of 9 to 20 % carried by a fitted constant.
What fails: statements that a mechanism produces a number (forgetting route, readable share, tied and free error, shrinkage, projection).
The operator's 11 of 13 is flattered by lines a trivial rival also passes (items 1, 8, 9).

## 3. The theory this morning
1. Theorem: KL splits exactly into L (move towards the unigram) and N; a refit removes exactly the linear projection of the error on what is kept; the first
   block's attention error follows from token counts. All elementary.
2. Derived at second order, then measured on three models, one coder seed: a group's price is 1 + own-token term + coherence term, about 0.4 and 0.3 to 0.4.
3. Measured on four families (five models): at 1.0 b/w whole neurons beat products in the MLP and products beat heads in attention. The firmest result.
4. Measured on one model, one seed: deleting neurons beats keeping all at 1 bit after training, by 0.161 nat; 1.46 and 2 bits are level.
5. Measured on three models: k E s ranks the groups inside a model (Spearman 0.93 to 0.95, first referee's figures).
6. Fit: Z0 = 0.94 (S - A0) for the neuron container, five models at 1.0 b/w, spread 3.4 %; blind on two of them (+1.3 %, +6.9 %).
7. That fit fails on products everywhere (-13.5 %, one model) and at 0.5 b/w on SmolLM2 (-14.5 %).
8. Fit: 512 global steps leave about 0.75 of Z0 at 1.0 b/w (0.728 to 0.772, four models), more when the damage is smaller (0.68 to 0.87, one model).
9. Measured on two models each: closed-form repair lowers L, not N (0.6B, SmolLM2); the global stage lowers N about twice as much as L, in proportion (0.6B, 1.7B).
10. No mechanism gives 0.94, 0.75, or the assembly factor; three attempts to unify have failed.

Withdraw or reword: "the global stage takes back the rest, not the forgetting" (say "mostly the rest"); "law 6 on a second container" (say final / Z0 only);
"0.72" for the zero-step route (0.75); "assembly is 1.3 S" (1.25 to 1.50); "optimum at 2 bits" (level from 1.46 to 2);
"six laws"; "a level law fitted on other families predicts an unseen one" (true in the letter, but so does their average).

## 4. Against the first referee's bars
| bar | state |
|---|---|
| blind level within 5 %, three unseen models, two containers, two budgets, real saving | one of three (1.7B, a sibling of a fitted model); second container fails; no second budget yet; no saving |
| demonstrated mechanism | no; the unification was refuted, honestly |
| headline result | nothing new tonight |
On saving: the Pleias map took 2 h 43 on a busy CPU; the zero-step run it predicts took 26 min on the GPU and the global stage 3 min (measured, lanes.log; different
hardware). The map is worth its price for choosing containers, not for forecasting the level.
Movement: two of the five experiments the first referee asked for are done and passed as written. The floor test makes one claim solid enough for a paper.
"Law": no. "Empirical rule for one container near 1 bit per weight": yes.
Strongest sentence: "Below one bit per weight, on five small models from four families, deleting whole MLP neurons and storing the rest at about 2 bits costs less than
low-rank products, and on the one model where we trained both it also beats keeping every neuron at 1 bit."
Strongest title: "Delete, then quantize: choosing what to store below one bit per weight from a one-group-at-a-time map".

## 5. Next three experiments
1. **The level rule on a second container, blind.** Pleias with products everywhere, zero steps then global. Its map already holds the numbers: S 1.960, A0 0.0004,
   largest group 0.298. The rule gives 1.842. A constant specific to the container (0.813, read on the 0.6B) gives 1.594. About 30 min GPU by the neuron run.
   Refuted as one rule for both containers if Z0 is outside 5 % of 1.842. If within 5 % of 1.594, the constant belongs to the container.
2. **A family chosen to be hard.** Map two or three unseen models; keep, by a rule frozen beforehand, the one whose 0.94 (S - A0) is farthest from 1.21 nat, the mean
   of the five, and at least 25 % away. Prefer a non-Llama architecture if the tool can read one. Final = 0.75 Z0.
   Refuted if Z0 is outside 5 %, or if the mean of the earlier models is closer. One map took 2 h 43, the runs about 30 min for a 350M model.
3. **Does the global stage spare the forgetting?** The 0.6B at 0.5 b/w, zero steps, then global with both models saved, where L is large (0.520 after the stage in the trained
   run). Read the relative falls of L and N. Refuted if L falls by more than half as much, relatively, as N. About 40 min plus the CPU reading.
Cheap housekeeping: seed 1 of REF, MID and S2 (about 35 min each) before writing "plateau" or "the lattice pays".

### The two queued runs (Pleias at 0.75 and 1.5 b/w)
Well frozen: numbers are written by script before each run and the rival is named. Worth finishing. Limits:
- same model, so they add budgets, not a family; the offset of +6.9 % will probably carry over, and a 9 % band would then pass it. Report the 5 % verdict beside it.
- line 2 separates its rivals at 1.5 b/w (ratio near 0.81 against 0.72) and does not at 0.75 (both near 0.72).
- line 1 needs a named rival: Pleias's own 1.0 b/w point scaled by the 0.6B's rate function (S - A0 times 1.28 and 0.59, computed), 1.47 and 0.68 nat.
