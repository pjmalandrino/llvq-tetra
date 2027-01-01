# Synthesis 2: the state of the law on the morning of 2026-12-29 (unify3, editor)

The compass, kept in front: `f(targets, existing model, KL, top-1) = optimum`. Given an original model, an existing state,
a target text, a budget and a set of legal transformations, find the one that minimises the divergence to the original
under a floor on agreement of decisions. The propagation law is an input of f, the decision readout is how it is scored,
the optimisation is its use. The operator's order: "Demain je veux juste que la loi s'améliore avec notre objectif de base."

The criterion (unify3/COMMON.md): at a compute cost BELOW a direct measurement, does the choice made with the predictor
have a lower regret than simple rivals, on a model not used to build it?

**Verdict in four points.** (1) The law improved in COST and in REACH: under 1 bit it no longer needs a displaced probe,
and for any change of a writer matrix its whole clean-stream input is algebra on the weights; with that input, eleven
arms sealed before any coded pass came out within 0 to 8 %. (2) The law did NOT pass the criterion: every form that gives
a level costs at least one pass of the original network a candidate, which is what assembling the candidate costs, and
on the rate axis under 1 bit a free interpolation between neighbours is as near as any law. (3) What chooses depends on the size of
the move, and in neither case is it the law. For one-group moves at an existing compressed model it is the gradient at
that model, a published family: it won the night's sealed decision pilot, where a predictor of the law's family with no
assembled model got 80 % of the gain. For a budgeted choice of half a menu scored on a target task (the run that ended at
03:53, read by me from its raw tables, no agent report yet), prices taken at the ORIGINAL on running text chose as well
as a direct measurement on the task at a small fraction of its passes, and prices taken at the anchor chose at the level
of random draws. (4) One sealed result
does change the standing of the simple rival: at equal local damage, one constant times the plain sum fails across classes
of damage (one model, high damage levels).

## 0. What was read, what was run, how numbers are tagged

Read in full: `unify3/COMMON.md`; journal points 250 to 299 (the journal ends at 299 at 03:57); the first fifteen to
twenty lines of the eight notes and the sections named below; `unify2/SYNTHESIS.md` lines 1 to 150, its C1 to C6, parts F
and G; `theory10/class/RESULTS.md` (head, both kappa tables, "what does not hold"), `theory10/choice/RESULTS.md` (to its
deviations), `unify3/H-curve/mc/judge2.out`, `unify3/H-curve/blind/judge_blind.out`, `unify3/F-threebits/gpu/judge.out`
and `robust.out`, `LINES-F3-CONFIRM.md` (head), `priorart/A-propagation.md` (summary lines and the entry on 2611.12634).
NOT read in full: the bodies of the eight notes (about 4,300 lines), `theory10/mask/RESULTS.md` and `theory10/e1/RESULTS.md`
(their tables were recounted instead), priorart B to E (only by keyword).

Run by me (CPU, nice 10, seconds each, no model, no GPU; scripts and outputs in `unify3/SYNTH2/`):
- `recount.py`: recounts `theory10/mask/table.csv`, `theory10/e1/table.csv`, `theory10/class/table_e0.15.csv` and
  `table_level1.csv`. Every figure equals the journal's.
- `asym.out`: from `unify3/B-closure/cpu` and `cpu_s` arrays, the ranking by the gradient and the split by group type
  (settles part of tension E7).
- `ratios.py`: from the class tables, joint over plain sum and joint over K0 against the probed lost response (settles E10).
- `interp.py`: the free interpolation of the neighbours' joints on the six interior container arms (new, tension E9).
- `fourb.py`: recounts the 4B's seven allocations from `tetra4b/full/table.csv` (constants .623, .890, .873, 1.077; rms
  residuals .0050, .0042, .0030, .0047 nat): equal to journal 254.

Tags on numbers of parts A, B, C: **[R]** found by me in a raw table or in the experiment's own output file; **[J n]**
journal point n says "recounted"; **[A]** agent's word only. All numbers are *measured* by a run of the lab unless
marked *computed* (from arrays, by an agent or by me) or *estimated*.

State of the two late runs. `theory10/target/` ENDED at 03:53 (1,211 s of GPU lock): its script's five tables are in
`theory10/target/log/read.log` and are used below, tagged [R target]. There is no RESULTS.md from its agent yet. Journal point 299 (03:54) is the
main session's first reading of the same log, "numbers copied from the log, not recomputed"; it agrees with mine. The
verdicts of the sealed lines given here are MY reading of LINES-TARGET.md against the raw tables, and the arrays were
recounted by nobody. The pre-designated confirmation of v4b and K0s
(`unify3/F-threebits/gpu/confirm.sh`, lines sealed 03:38, journal 298) was waiting for the GPU lock; its state at
closing time is in the last section.

Notation: that of `unify2/SYNTHESIS.md` A.1 (h clean stream, d gap, F and Fhat a group and its coded version,
G = F(h + d) - F(h) the original's response, E = Fhat - F, e = E(h) the clean error, I = E(h + d) - E(h) the interaction,
kappa = -<I, G>/|G|^2 the lost response, D = |I|^2/|G|^2, Y = |Ghat|^2/|G|^2). Added: W a group's writer matrix, L its
change, a(x) the group's hidden activations, Da = a(h + d) - a(h), C the Gram of a(h) on clean text. joint = the
assembled model's KL to the original. PS = plain sum of the single-group KLs. K0 = every clean error carried by the
ORIGINAL network (the transport). Laws: V1 (the coded group's clean map Q, a regression of its clean error on the
original's clean answer; no displaced probe), F (V1 plus one displaced probe), v4 (five passes a group), LW (V1 with Q
and e computed from the weights and C), MC (the corrected mask law) and MCv (MC with no coded group on a displaced
stream), K0s and K0k (no probe), v4b and v4c (v4 with coefficients read on its own probes). Costs are in passes: for the
container laws, coded-group passes a group (assembling = 1); elsewhere, forward passes of the whole network a candidate.

## A. The law this morning (fifteen lines)

**1. IDENTITY. PUBLISHED** (arXiv 2607.14630 lemma 1; 2608.08188 eq. 11). `d+ = d + G + e + I`. Run exactly it is the
assembled forward pass. Unchanged since yesterday.

**2. IDENTITY. KNOWN UNDER ANOTHER NAME** (matrix Bussgang decomposition, polarisation); its use on the response to an
inherited gap is OURS. `I = -P G + n`, `kappa = (D + 1 - Y)/2`. New tonight, PROPOSITION T (A-weights; OURS; not
re-derived): `kappa = type x transfer ratio x clean error`, the transfer ratio being a ratio of two Grams of the
original, *computed* 1.0 for coders that ignore the activations and 1.8 to 2.4 for coders fitted on the clean Gram [A],
one model.

**3. THEOREM W** (A-weights section 1; exact; OURS as a statement; contains yesterday's deletion theorem; RE-DERIVED by
me, three lines). For any change of a writer, Fhat = (W + L) a(x) with the original's activations (neuron mask, entry
pruning, rank cut, additive code, a refit): `e = L a(h)`, `I = L Da`, `G = W Da` at every gap and size, and
`I = -Q G + (L + Q W) Da` with `Q = -L C W' (W C W')^-1`. So kappa, D, Y and V1's clean map are traces of (L, W, Grams
of the original): no coded group is run. Not exact when gate or up change, nor for a coded attention pattern.

**4. THEOREM G1** (G-general section 1; output side re-derived, the rest not). Where the change sits decides the object.
Output side (shrink, weight decay, layer drop, an SVD cut of a writer): I = -A G for every gap. Hidden side (deletion,
pruning, noise, a delta, a merge): I = Delta Da, the gap enters through one second moment of the original. Input side
(readers, norm gains): no map on G exists in general. For attention (E-attention; THEOREMS R, R', A-att; R re-derived,
the others not): a coded last matrix of rank r loses exactly the original response outside its range; the analogue of
theorem W holds for every coder that leaves q and k alone, and for no coder that codes them. OURS as statements.

**5. THEOREM, first order, and OBSERVATION.** (F-threebits F1, F2; yesterday's T3; not re-derived.) A zero-mean weight
error independent of the gap has no lost response in the mean at first order, for writers. What is left is second
order and sits in the readers. OBSERVATION, known arms, 2 models of 1 family: under rounding the ATTENTION loses
response (kappa median +.039, positive on 26 groups of 27, 0.6B at 3 bits; +.0076 on the 1.7B at 4 bits; MLPs +.007 and
+.0015); under independent GPTQ it GAINS (-.030 and -.017, negative on 22 of 27) [J 257]. Yesterday's "zero-mean shear"
was a reading of the MLPs alone.

**6. OBSERVATION, regime "under 1 bit, containers", known arms. OURS; NOT blind.** Ten arms (Qwen3-0.6B-Base and
SmolLM2-360M at .5 to 1.0 b/w, one builder), 32 validation windows, mean absolute KL error: V1 3.34 %, F 3.30 %, MC
3.09 %, MCv 4.22 %, v4 4.18 %, one constant read on the other model times PS 4.17 %, the assembled model read on 32
train windows .83 % [R]. Nothing is separated among V1, F, MC and the constant for the KL (MC against the constant: over
windows only, not over arms). Top-1 gap: MC .66 point, V1
.91, F .95, train assembly .89; a constant gives no top-1; the map cut to one scalar a group is at 6.98 % of KL and 6.2
points of top-1; cut to rank 64 it is at 154 % [R]. Cost in coded-group passes a group: V1 2 (clean only), MCv 2, MC
2.5, F 3, v4 5; assembling 1 [J 255, 294]. Current best form: V1 or MC, by equal accuracy at lower cost than F; V1 was
chosen after seeing the ten arms, and MC is a frozen law on known joints that contradicted its author's own sealed
expectation.

**7. OBSERVATION, same regime, ONE blind arm** (0.6B at .7 b/w, never assembled; predictions hashed before the joint
[J 296]; joint 1.7617 nat). MC -0.37 % (window median -0.72), V1 +1.58, MCv +2.13, F -5.55, 1.135 x PS -2.88; the free
log-linear interpolation of the two neighbouring rates' joints +1.89 [R]. MC is not separated from V1 nor from the
interpolation. One arm, one model, a rate between two known ones, the same builder.

**8. OBSERVATION, regime "a change of the writer, any class". OURS; arms sealed before any coded pass, model known.**
Qwen3-0.6B-Base, down_proj of the MLPs of blocks 1 to 26, 32 validation windows; five classes at clean error .15 a MLP
(noise, magnitude pruning, plain SVD cut, activation-aware rank cut, neuron deletion) and six at about .43 (the sign
code added). LW: mean absolute KL error 1.64 % and 1.73 %, worst +8.0 % (deletion); 2.73 % and 2.59 % without the two
rank cuts, for which the law is an identity; top-1 within 1.4 point and cross-entropy within .15 nat on every arm;
Spearman with the joint 1.00 and 1.00 [R]. Rivals: the best constant fitted on the same joints times PS 24.6 % and
30.8 % [A for the fit; my recount of PS and joints agrees], 1.135 x PS 25.4 % and 39.5 %, K0 right in rank (.90 and
1.00) and 7 to 304 % too high, PS rank .50 and .09 [J 293]. Cost: LW one pass of the ORIGINAL a candidate plus about 55 s
of algebra, zero coded pass; assembling one pass; PS 12.5 passes a candidate [class RESULTS]. One model, one corpus, MLP
writers only, damage of .39 to 6.0 nat: no arm at the damage of the lab's products.

**9. OBSERVATION. OURS. The lost response is read from the weights; the KL is not a function of it.** kappa from the
weights is within .03 of the probe on 11 arms of 11 (class test line L4) [R table of RESULTS.md]. Used in place of the
map, the three scalars (kappa, D, Y) read 28 to 125 % too high [A]; pruning and the SVD cut have the same clean error
(.149), the same kappa (.149) and joints of .66 and 1.89 nat [R]. IDENTITY (trivial): joint/PS = (K0/PS) x (joint/K0).
At equal clean error K0/PS runs from 1.2 (noise) to 16.7 (SVD cut) and joint/PS from 1.14 to 4.12 [R]: neither is a
class constant, and neither is "about 3". Every closure in a few numbers a group that was tried fails (B-closure: 24.0 %
against 12.8 %; 22.9 % against 1.85 %; 60 % against 15 %) [A; the 4B figures J 262].

**10. OBSERVATION, regime "2 to 4 bits, rounding and GPTQ". OURS; predictions hashed before each joint; the winning
variant and the statistic chosen AFTER.** Fourteen arms, three families (0.6B, SmolLM2, Llama-3.2-1B), six never
assembled before. Window-median error, mean absolute, on the five blind arms kept (SmolLM2's 4-bit rounding set aside
after the fact): K0 16.8 %, K0s 10.2, v4 6.4, v4c 5.6, v4b 2.4; on thirteen arms: K0 19.1, K0s 12.3, v4 8.1, v4b 3.5 [R
robust.out; J 290, 297]. In plain means over the fourteen: v4 12.3, v4b 10.1, K0s 11.9, K0 21.4: NOT separated [R
judge.out]. v4b costs v4's five passes a group and no more; K0s costs one pass of the original a candidate and the
stored weight error, no probe. The author's sealed candidate v4c is KILLED; v4b awaits its pre-designated rerun. Not
understood: no law holds on SmolLM2's rounding arms with massive positions. On the 4B (lattice code, seven
allocations), each predictor times its own fitted constant leaves an rms residual of .0050 nat for PS (1.7 % of the
mean KL), .0042 for v4, .0030 for F and .0047 for the train assembly: not separated from one another [R `fourb.out`,
J 254].

**11. THEOREM and OBSERVATION, the decision link** (C-decision T1, T2; first half PUBLISHED 2610.00694; closed forms OURS
as far as the audits go; not re-derived). On a four-way task the share of changed answers is the total variation of the
answer distribution: flips / TV in [.962, 1.103] on 14 census dumps of three model sizes [J 256], where
100 x flips / sqrt(KL) runs from 25.8 to 46.2. The ratio tends to a number of the original alone (*computed* 1.147,
1.085, 1.060 for 1.116, 1.080, 1.076 measured) [A]. The KL is not closed by pooled moments [A]. So the agreement floor
of the compass is a ceiling on the target's total variation, and it costs nothing beyond the candidate's own readout.
LIMIT found at 03:53: the ratio is not 1 in general. On ARC-Challenge with the 0.6B (59 coded models, flips 39 to 79 %)
flips / TV runs from 1.17 to 1.76, median 1.58 [R target]. The theorem says the ratio is a number of the original on
the target, not that it is 1 (1.475 *computed* for the 0.6B on running text [A]); nobody computed it for ARC, and those
gaps are not small. "Within 10 % of the total variation" is a fact of MMLU on three model sizes.

**12. IDENTITY and APPROXIMATION, the choice** (the second reader's split; KNOWN: three-point identity of a Bregman
divergence, Newton's step; RE-DERIVED by me). `KL(p||q') - KL(p||q) = (q - p)' dz + KL(q||q')`: a change gains iff its
slope at the existing model beats the cost of its step; at second order the step ratio t* = -slope / (2 cost) decides
(gain iff t* > 1/2) (D-choice; OURS as a reading). The propagation law is not an input of this local form; it is an
input of the dual problem (bytes at a target KL) and of choices between objects whose factors differ.

**13. OBSERVATION, choosing from an existing model. The method is PUBLISHED (end-loss gradients at the compressed
model); the measurement is OURS.** (a) Two models, the .5 b/w container in every group, 55 and 63 one-group
restorations, 8 windows: Spearman of the true benefit with the first-order gradient at that model .919 and .945, with
the group's single KL -.103 and +.021 [R, J 277, 288]; same windows for gradient and truth. (b) Sealed pilot, 0.6B,
anchor = the original with a container's MLP masks as pure deletions, six sites, four disjoint lots, 16
forward-equivalents a site: mean regret in thousandths of a nat a site: gradient at the anchor .56, rule R .75 (not
separated), twelve guided direct measures 5.05, clean map with no assembled anchor 12.24 (80 % of the gain, harmful at 0
site of 6), stream target 50.6, plain sum 58.3 (harmful at 3 of 6) [R, J 295]. One model, one anchor, a pure deletion,
one MLP at a time. (c) The target run [R target; raw tables, no report yet]: 0.6B, anchor = everything at 3 bits, menu
of 21 classes (7 types by 3 thirds of depth), choose the classes to leave original under half of the weights, scored on
594 held-out ARC questions by the four-letter KL (the anchor is at .779, eight random choices at .238 to .522, mean
.387). Choice by running-text SINGLES .207 (the best), by the task's own measured restorations at the anchor .214 (the
direct rival, 12,650 prompt passes; difference +.007, paired se .010), by the second-order price at the ORIGINAL on
running text .225 (56 window passes of the original, no coded model; regret +.017, se .006). Choices by prices taken AT
THE ANCHOR are at the random level: tangent on the task .365, tangent on running text .368, measured running-text
restorations .386. So at half a menu the order of the pilot is reversed: marginal values at the anchor do not add (the
21 restorations sum to 1.44 times the anchor's damage on running text).

**14. OBSERVATION, cost and criterion. OURS.** No form that gives a level is cheaper than assembling: V1 2 coded passes
a group, LW and K0s one pass of the original a candidate, the plain sum 12.5 passes a candidate. Every law that reads
the candidate's weights (LW, K0s) or its coded groups (V1, F, v4, MC) also pays the ENCODER, as a direct measurement
does; only forms read on the original alone with the class's numbers escape it, and those give the lost response, not
the KL (line 15). The criterion's answer this morning: NO for the level, in every regime; YES for the gradient at the
existing model on one-group moves (two known models, one sealed pilot on one of them), which is the rival named in the
criterion; and, on one menu of one model at 03:53, YES for a second-order price at the original on running text against
a direct measure on the task (56 window passes against 12,650 prompt passes, 90 % of the gap between random and best),
which is a PUBLISHED kind of price (Fisher metric; arXiv 2611.12634 for the level) and is beaten there by the simplest
rival, the running-text singles. In neither of the two is the winner the propagation law, and neither was run on a
model never opened, which the criterion asks for.

**15. CONJECTURES and what is read before anything is built.** Standing as OBSERVATION [A]: for a deletion, kappa is
the sum of the removed neurons' shares of the original response (IDENTITY, trivial, re-derived), read on the original
with the real mask to .014 and .015; a fine-tuning delta reads as a lost response (kappa +.052 an MLP, one pair of
checkpoints). NEGATIVE [A]: the model's KL from the original alone (level 9.2 % on the 0.6B, 35.3 % on SmolLM2, shapes
killed); the thinned network as a zeroth order (.19 and .18 of the joint). CONJECTURE, open: a formula for how clean
errors add across blocks when the original carries them together (the unexplained factor 16.7 of the SVD cut); what
decides when prices at the original choose and when prices at the anchor do (the size of the move is the candidate:
D-choice's step ratio; not tested as such).

## B. What improved since yesterday evening

| # | subject | before (unify2, 20:15) | after | evidence | status |
|---|---|---|---|---|---|
| 1 | under 1 bit, the form with no displaced probe (COST) | F, 3 coded passes a group, one on the displaced stream; "the lost response needs its probe" | V1, 2 clean passes, no displaced pass: 3.34 % for F's 3.30 % | ten arms [R]; one blind arm +1.58 for F's -5.55 [R] | ten arms post hoc (V1 picked after seeing them); one arm blind |
| 2 | under 1 bit, the mask route (ACCURACY against yesterday's mask law, not against F) | MA 26.75 % | MC 3.09 %, MCv 4.22 %; the removed part is read on the original with the mask | ten arms [R]; blind arm -0.37 % [R, J 296] | frozen law, known target; one arm blind |
| 3 | change of a writer, any class (REACH and COST) | an identity and conjecture C1 | theorem W; LW within 0 to 8 % on 11 arms, mean 1.64 and 1.73 %; zero coded pass | class test [R] | sealed before any coded pass; model known |
| 4 | the lost response from the weights (COST) | computed on disk after the fact | within .03 of the probe on 11 arms; six of six inside the weights mathematician's sealed intervals | class test [R table; A for the intervals] | sealed |
| 5 | the simple rival, one constant times the plain sum | "not yet separated from the law" | still not separated on containers (4.17 against 3.30 %; fires in .79 of the window draws) nor on the 4B; FAILS across classes at equal clean error (24.6 and 30.8 % at best) | E1 [R], class test [R], J 254 | E1 frozen law, known target; class sealed |
| 6 | 2 to 4 bits, the probe law (ACCURACY, no extra pass) | v4: 8.1 % on thirteen arms, 6.4 % on five blind arms | v4b: 3.5 % and 2.4 % | F-threebits table [R, J 297] | predictions hashed before each joint; variant, statistic and the arm set aside chosen post hoc; rerun pending |
| 7 | 2 to 4 bits, no probe (COST) | K0: 19.1 % (thirteen), 16.8 % (five blind) | K0s: 12.3 % and 10.2 %; worse than K0 on the 0.6B's sequential GPTQ, neutral on Llama | same [R] | same |
| 8 | roundings from the grid's step alone (COST) | none | K0k +0.3 % on the 0.6B's blind 3-bit arm for K0's +11.2; fails on SmolLM2 (-16.7 to -29.9) | same [R] | one arm blind; coefficients read on that model |
| 9 | choosing from an existing model | "no law changed a decision", three failed attempts | the gradient at the model ranks (.92, .95) and wins the pilot (regret .56 against 58.3 for the plain sum) | J 277, 288, 295; [R] | ranking: same windows, post hoc; pilot: sealed, four lots |
| 10 | choosing with no assembled model | nothing | the clean map: 80 % of the gain, 0 harmful of 6 | pilot [R] | sealed design; one model |
| 11 | decisions from the gap | flips against the square root of the KL (published), spread of a factor 2 | flips = total variation within about 10 % | 14 dumps [J 256]; 33 arms [A] | sealed line S2 holds; dumps of September |
| 12 | attention | "no theorem" | theorems R, R', A-att; a container attention's kappa .440 = .209 (range) + .138 (domain) + .099 | E-attention [A] | CPU, one container; no KL |
| 13 | why a map fitted off the trajectory fails | open (the referee's question) | a map fitted at an ISOTROPIC displacement is 29.0 % off (25 to 32 % low on 10 of 10); V1's clean map and a map from another arm's real displacement hold | E1 [R] | frozen law, known target |
| 14 | "a factor near 3" | a suspect constant | an identity with two factors; K0/PS from 1.2 to 16.7 at equal clean error; joint/K0 .25 to .94 | class test [R]; containers J 262 | sealed |
| 15 | the encoder's own input | not asked | GPTQ's error at an input is the innovation of that input under the calibration's regression (F3); weights-only fresh energy 1.24, 1.21, 1.18 for 1.20, 1.19, 1.21 by probe | F-threebits [J 297 for the three pairs] | post hoc |

| 16 | choosing on a target text | "calibrate on the target" (published); the 4B's r = -.80; the 0.6B's CPU test on 63 questions | the true correlation between the two texts' restoration gains is weak and positive (Pearson +.29, 95 % [+.17, +.39], 21 classes); running-text singles choose as well as the task's own measured gains (.207 against .214) at 352 window passes against 12,650 prompt passes | target run [R target] | choices hashed before the evaluation lot was read; one model, one task, one menu; no report, no recount yet |

Improved in COST only (rows 1, 3, 4, 7, 8): the accuracy is equal or the level is still paid at one pass a candidate.
Improved in ACCURACY (rows 2, 6): row 2 against the lab's own failed law, row 6 pending its rerun. Rows 9 and 16 are the ones
that move the criterion, and neither is the law's.

## C. The compass, case by case

| case | best measured tool | its number | its cost | whose method | what is still "no" |
|---|---|---|---|---|---|
| C1. Choosing from an existing compressed model | the first-order gradient of the KL at that model | Spearman .919 and .945 with the true benefit of one-group restorations (two models) [R]; pilot: regret .56 thousandth of a nat a site against 58.3 for the plain sum, 50.6 for the stream target [R] | 2 passes for all 55 moves against 27.5 for direct measures [J 277]; pilot: 8.2 forward passes for six sites and 3,072 swaps [pilot RESULTS] | PUBLISHED family | several groups at once (its level on whole subsets is 45 to 80 % high [A]; on the target run's half menu, prices at the anchor chose at the random level, tension E14); a coded anchor in the pilot; attention moves; a model never opened; new text for the ranking |
| C2. Choosing with no assembled model | the clean map (the second reader's; the law's family) | 80 % of the gradient's gain, harmful at 0 site of 6; loses 11.5 thousandths a site to the gradient (separated) [R] | 60 s against the gradient's 54 s [pilot RESULTS]: not cheaper | the map: OURS and the second reader's; its use in a choice: tonight | it does not beat the gradient it approximates; MLP deletions only; one model |
| C2b. Ordering candidates of different classes | LW | rank 1.00 with the joint at both levels; PS .50 and .09; K0 .90 and 1.00 [R] | one pass of the original a candidate = assembling; K0 the same price | OURS | no saving over measuring; no scalar from the weights orders the classes (rank between -.6 and +.6 [class RESULTS]) |
| C3. Predicting level, top-1 and cross-entropy of a built candidate | under 1 bit: V1 or MC; writer changes: LW; 2 to 4 bits: v4 (v4b unconfirmed); and beside them the direct rival, the assembled model on other windows | V1 3.34 % and top-1 .91 point (ten arms); LW 1.64 %, top-1 within 1.4 point, cross-entropy within .15 nat (eleven arms); v4 6.4 % (five blind arms); assembled model on train windows .83 % and .89 point [R] | 2 coded passes a group; 1 pass of the original; 5 passes a group; assembling 1 | OURS for the laws | every law is at least as dear as assembling and four times farther than the train assembly under 1 bit; a constant is not excluded for the KL alone under 1 bit; nothing holds on SmolLM2's rounding with massive positions |
| C4. Predicting before anything is built | the lost response by class from the weights; the lost share of a mask from the original; for a new RATE, the interpolation of two built neighbours | kappa within .03 (eleven arms) [R]; mask share to .014 and .015 [A]; interpolation +1.89 % on the blind arm and 1.94 % on six known interior arms against 2.84 to 2.97 % for V1, MC and F (*computed* by me, post hoc) [R] | zero pass; one sweep of the original; nothing | OURS; the interpolation is nobody's | the KL itself: 9.2 % then 35.3 % from the original alone [A]; kappa does not give the KL [R]; published at 4 to 8 bits for a level before the build: arXiv 2611.12634 (priorart A), not run here |
| C5. On a target text, a budgeted choice of half a menu | running-text SINGLES as prices; next, the second-order price at the original on running text; beside them the direct rival (the task's own measured restorations) | four-letter KL on 594 held-out ARC questions: .207, .225, and .214 for the direct rival; random choices .387 in mean; shares of the random-to-best gap 1.00, .90, .96 [R target]. The decision link on MMLU: flips / TV in [.962, 1.103] [J 256]; on ARC it is 1.17 to 1.76 [R target] | 352 window passes of 21 coded models; 56 window passes of the original and no coded model; 12,650 prompt passes of 22 coded models | singles: the plain rival; second-order price: KNOWN (Fisher metric), PUBLISHED for the level (2611.12634); calibrating on the target: PUBLISHED (2608.21019) | prices at the anchor (tangent on either text, measured running-text restorations) choose at the random level here (.365 to .386); the task's own second-order price at the original earns .08 of the gap; the 4B's r = -.80 [A] is not reproduced (+.29 here) and not explained; one model, one task, one menu, no recount |

On the main session's remark (the encoder is in the cost). It gives room to a predictor only if the predictor does
NOT read the encoded candidate. Tonight's level laws all read it: LW needs L, K0s the stored weight error, V1, F, v4
and MC the coded groups; MC on the blind arm needed the trained container. The forms that need no encoding are K0k and
S0 for roundings (where encoding is free anyway), the lost-share curve given a mask, and the class numbers of line A2:
they give a lost response or a rounding's level on one model, not a calibrated coder's KL. One candidate for a real
saving is named in part G, rank 3. For the CHOICE the remark cuts the other way: restoration moves and deletion swaps
need no encoder at all, which is part of why the gradient's cost is so low in C1.

## D. What fell tonight

Sealed lines killed or failed, by lead:
- The mask law MA (response from the removed neurons alone): 26.75 %, lines M1 to M5 fail; MB 128.9 % [J 255].
- The curve mathematician's sizing of MA's fault ("failed by the double count", then "the corrected laws stay near 19 to
  22 %"): retracted, then contradicted (MC 3.09 %) [J 268, 271, 274, 294]. His KL from the original alone: shape killed
  on two models, level 35.3 % on the second ("the 0.6B's 9.2 % was luck"); K2 killed; K4 fails on SmolLM2 [J 285, 294].
- The closure mathematician's closures, all of them: B1 fails; a block restoration predicted at 11 % of its single KL,
  measured 133 %; the two-moment closure 60 % against 15 %; his class numbers 2 to 5 times too low [J 262, 277, 288].
- The three-bits mathematician's sealed candidate v4c: farther than v4 on 4 blind arms of 6, G6 KILLED; K0k fails
  outside the 0.6B's 3-bit rounding; A1, A2, L7, W4, P2 fail [J 257, 289, 297].
- The decision mathematician's cheap target predictor (second-order price at the original): KILLED by his own S9; S1b,
  S6, S7 killed [J 279].
- The choice mathematician's rule at shrinkage 1/2 (safe and useless), P3b killed; his forecast that single swaps are
  not resolvable (odds .90) wrong by nearly two orders of magnitude; rule R not separated from the plain gradient
  [J 261, 295].
- The general-theorem mathematician's sizes: pruning ".93, sub-additive" (measured 1.66 and 2.34), the rank cut ".85"
  (4.12 and 4.05), the fine-tuning delta "above 2", the superposition of the singles as a reading of K0, equalising
  gains [J 276, 293].
- The attention mathematician's quantitative guesses on the pattern part: 16 clauses fail, 7 killed [J 283].
- The weights mathematician: plain SVD does not lose more than pruning (killed); the "2.4 to 3.3" of his checkpoint
  withdrawn [J 284].
- The target run, as I read its sealed lines against the raw tables (no report yet): L1 (the true correlation between
  the texts at least .60, dead under .30) is DEAD at +.286; L2 misses (the anchor-tangent price tracks the task's gains
  at Spearman .627 for a line of .70; the second-order price at the original .145); L3 FAILS on its second clause (the
  choice by the anchor-tangent price is .158 above the running-text singles' choice, se .014); L4 HOLDS (running-text
  singles within 10 % of the direct rival); the KILL LINE does not fire (+.482, 95 % [+.144, +.682]): the anchor-tangent
  price ranks one-class moves better, and still chooses no better (.365 against .373).
- "A choice made on a proxy keeps the share r of what the target's own values earn" (C-decision T4) as a tool on this
  menu: a price correlated at .35 with the task's measured gains earns the whole gap, and one correlated at .94 with the
  running text's own gains earns none. The theorem's premise (additive values) does not hold at half a menu.
- "Flips are the total variation within 10 %" as a general link: 1.17 to 1.76 on ARC with the 0.6B.

Lines of yesterday's synthesis that fall or change:
- C2 (the thinned network is the zeroth order under 1 bit): FAILS, .19 and .18 of the container's joint [J 288, A].
- C3 (a coherent share along the gap is the GPTQ leak): found, in ATTENTION, on the 0.6B only; not a fact of SmolLM2 or
  Llama [J 282, 289, 297].
- C1 (the class statement predicts from the weights): HALF. The lost response is predicted (.03); the KL is not a
  function of it.
- C4 (a second moment closes the readout): the KL is not closed by pooled moments [A, J 279].
- Line 3 (b), read as "an additive coder has no lost response": true for writers at first order; attention loses
  response under rounding [J 257].
- Line 4, "no form costs fewer passes than assembling": stands for a LEVEL; false for a CHOICE (the gradient).
- Line 10, "no law changed a decision": the clean map changed six of six in the pilot, and lost to the gradient.
- Its rank-2 experiment's premise, "kappa computed from the weights turns the identity into a prediction": it does, of
  kappa; "the class sets the regime" does not carry to the KL.
- Its part F entries "predicted before assembly" and "no coded group is run on a displaced stream" are no longer
  forbidden for LW, V1 and MCv (see part F below).

Sentences the main session told the operator and withdrew:
- 22:16, "aucun terme d'interaction n'est démontré là" (the 4B): corrected, a true spread of about .016 exists [J 261].
- 22:19, "the class of damage sets the factor and its sign": not established, false in general [J 260].
- 22:19, the 4B pick's null on MMLU "explained" by the opposite prices: stands on the 4B, loses its generality [J 279].
- 22:28, "l'échec du masque a peut-être une cause simple": withdrawn at 22:52, then the simple cause turned out to be
  the OTHER named fault, the missing kept coder [J 268, 274].
- 00:56, "une loi sans sonde est la meilleure du tableau": withdrawn, two means carried by one window each [J 290].
- Point 255, "the mask route fails": corrected to "the law MA failed" [J 274]. Point 277, "restoring a block raises the
  final angular gap on 27 of 27": wrong [J 277 correction]. Point 289, "K0s moves K0 toward zero on all four independent
  GPTQ arms of three families": false on Llama [J 290].

## E. Contradictions and tensions

Settled or narrowed by a check of mine (scripts in `unify3/SYNTH2/`):

**E7. The type asymmetry** (B-closure: in context an attention group weighs 3.07 and 1.58 times its single KL, an MLP
.53 and .29; E-attention: the range theorem predicts the opposite at the group's output, "made downstream or in the
denominator"). Check (`asym.out`, *computed*): it is in BOTH. 0.6B: an attention's single KL is .019 nat in median
against .044 for an MLP (alone, attention is 2.3 times cheaper) and its marginal in context .052 against .031 (in
context, 1.7 times dearer). SmolLM2: .018 against .046, and .031 against .014. What is still open is why the marginal
in context is larger for attention; the check: the same restorations at an anchor where only MLPs are coded and at one
where only attentions are (the attention-only and MLP-only containers the closure note already ran as allocations).

**E10. Is the factor ordered by the lost response?** (B-closure: on his CPU copy, joint/PS falls as kappa rises, rank
-1.0; class test: "the second factor is not ordered by the lost response".) Two different ratios. Check (`ratios.out`,
*computed*, probed kappa, lossy classes only): Spearman of kappa with joint/PS -.95 (level 2) and -.90 (level 1); with
joint/K0 -.11 and -.60. So B's reading replicates in rank on the sealed test, and kappa still does not determine the
factor: pruning and the SVD cut share kappa .149 with joint/PS 1.66 and 4.12.

**E9. A law against a free interpolation on the rate axis** (H-curve's blind arm: MC -0.37 %, interpolation +1.89 %,
not separated). Check (`interp.out`, *computed*, post hoc): on the six interior known arms the log-linear
interpolation of the two neighbours' joints is at 1.94 % of mean absolute error, V1 2.84, MC 2.88, F 2.97, MCv 3.75,
the train assembly .93. So along the rate, with one builder, no law is shown to beat a rival that costs nothing once
two neighbours are built. The check that would give the law a chance: an arm OUTSIDE the range (.4 b/w), where there
is nothing to interpolate, and the same on SmolLM2.

**G2's wording** (G-general line 2 says kappa is minus the derivative of the log of the response ENERGY; A-weights
line 3 says half the response energy). Read and re-derived: G's body defines Gamma = (1/2) ln |G|^2; the two agree; the
summary line lacks the one half.

NOT resolved, each with its one check:

**E1. Does the value of a move transfer between texts?** NARROWED at 03:53, not closed. On the 0.6B with ARC the true
correlation of the 21 classes' restoration gains per weight is +.29 (Pearson, 95 % [+.17, +.39]; Spearman +.23); the
4B's analogue (restorations on the task against singles on running text) reads +.34 [R target]. So neither the 4B's
-.80 [A] nor a strong agreement; and yet the running-text prices chose best on the task. The 4B's sign stays
unexplained (four classes, another model, another task, another coder). Check: the same reading on the 4B's September
dumps with restorations instead of singles, if the dumps hold them (arrays on disk; not looked at by me).

**E14. Prices at the anchor or prices at the original?** NEW, and the main tension of the morning. One-group moves:
the gradient at the anchor ranks at .92 and .95 and wins the pilot, the single KLs rank at chance (lines A13 a, b).
Half a menu: the singles and the second-order price at the original choose best, the tangent and even the MEASURED
restorations at the anchor choose at the random level (line A13 c). Three readings, none tested: (i) the size of the
move (D-choice: a tangent is good while the step ratio is above 1/2; B-closure: the gradient's level on whole subsets
is 45 to 80 % high); (ii) the menus differ (restorations to the original in a container, against 3-bit rounding with
two classes whose restoration HURTS the task, gate in the middle third -.116 and up in the first third -.157 nat);
(iii) one draw of one menu: the eight random choices alone span .238 to .522; (iv) the regime (the main session's
first reading, journal 299): at 3 bits the damages are nearly additive and the plain singles are a good price, under 1
bit they are not. One more fact that no reading explains yet (flagged in journal 299): on running text the anchor
tangent of this run ranks the MEASURED restorations at Spearman -.09 (Pearson -.45), where the gradient ranked at .92
and .95 at the sub-1-bit anchor; its price carries a second-order cost term read on 6 probes a window and is strongly
negative for the early thirds (-1.61 for v, -1.08 for down, per 100 M weights), so either the move (a third of the
depth of one type) is beyond the tangent's range or the cost term is misread: unknown. Check: on the target run's own menu, the
choice by each price at budgets of 1, 3, 6 and 11 classes, evaluated once (about 10 s a set; no new build): where the
two families cross decides (i) against (ii).

**E2. v4b against the sealed v4c.** The best probe law at 2 to 4 bits is the variant its author had written would fail;
the window median and the arm set aside were chosen after the fact. Check: the pre-designated rerun (four blind arms,
kill lines of the main session), armed.

**E3. Where the 3-bit leak lives.** F and E agree on the 0.6B (the law with attention's interaction exact reads +0.8 to
+2.5 %, with the MLPs' exact -9.9 to -13.8, window medians, three arms; mechanism: GPTQ miscodes the key of position 0).
On SmolLM2 and Llama the MLP-exact oracle is the nearer on 5 GPTQ arms of 6 and tied on one, by 2 to 5 points only
[R robust.out]: the oracles hardly discriminate there, so "the oracle points to the MLPs" is weak too. Check:
E-attention's second experiment (GPTQ of q and k with position 0 weighted as a whole window, 30 to 40 min): if the
0.6B's -11 % of v4 closes without v4c, the mechanism is the cause on that model.

**E4. What makes K0 so much larger than the plain sum.** A-weights: the COHERENCE of the clean errors across blocks
(with one random sign a MLP the transport falls to .35 to .76 nat for all classes). H-curve: not a first-order
coherence (1.0 to 1.3 at first order for 3.2 to 3.8 measured on containers) but the original's NONLINEAR answer to a
finite gap. B-closure: one mismatch made and undone (K0 with each clean error's scalar projection removed is 1.06 and
1.01 times the joint). G-general: the SIZE of the damage (the factor is within .91 to 1.14 under .3 nat in every class).
From the class table (*computed* by me): the superposition of the singles before the last norm over PS is 1.75 to 3.62
at level 2 and K0 over that superposition .70 to 4.60: both a coherence-like and a nonlinear-like spread exist and the
SVD cut is extreme in both, but the superposition is not a clean first-order object (it is ABOVE K0 on noise). Check:
K0 on the class test's stored clean errors scaled by .1 (one pass of the original a class, minutes): if K0/PS still
spans a factor 2 across classes, it is coherence and a class number; if it collapses toward 1, it is size.

**E5. Scalar or matrix.** For the containers' KL a scalar a group is nearly enough (E1: 6.98 % against 3.3 %; B's
scalar-projection form 1.06 and 1.01 on two arms [A]); for top-1 it is not (6.2 points); for writer classes it is not
(28 to 125 % too high); for a pure deletion the exact scalar share reads 26 to 29 % low [A]. And a low-rank cut of the
map is far worse than a scalar (154 % at rank 64). Check: B's form (one pass of the original, no map) on the ten
container arms and the eleven class arms, sealed.

**E6. Attention at the clean point.** E-attention: any predictor built at the clean point is outside its domain in
attention at these gaps (the gap's logit change is beyond the radius of convergence on 16 to 63 % of rows). Yet V1 and
MCv use a CLEAN map for attention and hold on ten containers. A reading that reconciles them [A, not tested]: in a
container 81 % of the attention's lost response is on the writer side, where the map is exact at any gap; under
rounding 86 % is in the pattern, where it is not. Check: V1 on an arm where only q and k are coded hard.

**E8. MC by model.** MC is the nearest of the three laws on the 0.6B (1.51 % against 5.90 and 3.33) and the farthest
on SmolLM2 (4.68 % against .69 and 3.34), high on all five arms there [R]; the blind arm is on the 0.6B. Check: a blind
SmolLM2 arm at .7 b/w.

**E11. Does the class matter at the damage of the products?** The class test's lowest arm is .39 nat; G-general reads
K0/PS within .91 to 1.14 under .3 nat in every class [A]. "A constant fails across classes" is shown at high damage
only. Check: the class test at a clean error of .02 to .05 a MLP, sealed (part G, rank 2).

**E12. The noise law of the choice.** D-choice's per-position noise formula overstates by a factor 2 on the 0.6B (.50)
and was calibrated at .71 on the 4B; his statements "eight windows pick the best of seven 95 times of 100" and "one
int4 switch needs about 300 windows" rest on it [A]. Check: a bootstrap on `tetra4b/full` windows (arrays on disk).

**E13. "Within a class nothing beats the plain sum times a constant"** (G-general, D-choice) against "the plain sum
ranks moves at chance" (B-closure, the pilot). Not a contradiction once the question is named: the first is about the
LEVEL across whole allocations whose sums are spread (containers, the 4B); the second about the marginal value of a
move at an existing model. Both must be written with their question. No check needed; a wording rule (part F).

Small numeric disagreements, no consequence: journal 294 gives MC 3.08, MCv 4.24, MC0 21.13 where `judge2.out` gives
3.09, 4.22, 21.14; the closure note gives the sum of benefits on SmolLM2 as .63 of the anchor's KL where my recount of
his arrays gives .67.

## F. Sentences

Must leave every document (yesterday's list stands; added this morning):
- "The class of damage sets the factor on the plain sum, and its sign." "Super-additive under 1 bit, sub-additive at 2
  to 4 bits" as a law. "A factor near 3" in any form.
- "The lost response predicts the damage." "kappa from the weights gives the KL." It gives kappa.
- "The law predicts from the weights at no cost." It costs one pass of the original a candidate.
- "The mask route fails", and "the mask law failed by construction".
- "A law with no probe is the best of the table." "K0s improves K0 on every independent GPTQ arm."
- "The 3-bit leak is the attention's" without "on the 0.6B".
- "v4b was the sealed candidate." "The law went from 8 % to 3.5 % blind": the variant and the statistic were chosen
  after the fact.
- "An additive coder has no lost response" without "writers, first order".
- "The thinned network is the zeroth order under 1 bit."
- "The curve of quality against size is read on the original": the lost share is, the model's damage is not.
- "The law beats a constant under 1 bit": not separated for the KL.
- "The law beats the interpolation" for MC on the blind arm.
- "The gradient at the existing model" presented as ours, or "rule R beats the gradient".
- "No interaction term exists on the 4B", and its opposite "the law beats the sum on the 4B".
- "The 4B pick failed on MMLU because the two texts price moves oppositely" as a general mechanism.
- "Blind" for the ten container arms, for the choice of V1, or for the ranking by the gradient; "an unseen model" for
  anything: no family never opened was run.
- "The gradient at the existing model chooses" without "for one-group moves": at half a menu it chose at the random
  level (one run). "Flips equal the total variation within 10 %" without "on MMLU, three model sizes". "A proxy text
  keeps the share r of the gain."
- Any mean over windows on an arm with one dominant window; any "within a class the plain sum suffices" without saying
  "for the level across allocations".

May now be written, each with its evidence:
- "At equal local damage, one constant times the plain sum of single-block damages does not give the joint across six
  classes of writer damage: the ratio runs from 1.14 to 4.12; a law fed from the weights and one clean statistic of the
  original gives it within 0 to 8 %." Class test, sealed, one model, damage of .39 nat and above.
- "For any change of a writer matrix, the clean-stream input of the law is closed-form in the weights and one Gram of
  the original." Theorem W, re-derived.
- "Under 1 bit, a law that runs no coded group on a displaced stream is within 3.3 % on ten known arms and 1.6 % on
  one blind arm." Mask run, E1, blind arm.
- "A corrected mask law is at 3.1 % on ten known arms and -0.4 % on one blind arm; it is not separated from V1 nor
  from the interpolation of the neighbouring rates." H-curve mc and blind.
- "The lost response of five classes of damage is read from the weights to .03 before any pass." Class test L4.
- "At an existing sub-1-bit model, the gradient at that model ranks one-group moves (two models) and wins a sealed
  decision pilot at equal passes; the plain sum and the stream target choose at chance. The method is published."
- "A predictor of the law's family that never assembles the model obtained 80 % of the gain in that pilot."
- "On a four-way task, the share of changed answers is the total variation of the answer distribution within about
  10 % (14 dumps)."
- "Under rounding the attention loses response and under independent GPTQ it gains (two models of one family)."
- "With predictions hashed before each joint, the five-pass law is at 6.4 % on five arms of three families at 3 to 4
  bits (window medians; one arm set aside after the fact)."
- "No form that predicts a level costs less than assembling the model." Every table of the night.
- "On one model and one task, a budgeted choice priced on running text (single-class damages, or a second-order price
  read on the original alone) did as well on the task as pricing by direct measurement on the task, at a small fraction
  of the passes." Target run, choices hashed before the evaluation lot; to be written only after its agent's report
  and a recount.

## G. The next experiments, ranked by what they decide for the compass

| rank | experiment | decides | kill line | cost on the Mac | download | blind |
|---|---|---|---|---|---|---|
| 1 | The decision pilot at a REAL coded anchor, WITH A SWEEP OF THE BUDGET: the 0.6B's .5 b/w container, about 110 moves (each group to the original or to GPTQ 3 bits), attention groups included, sets of 1, 3, 6, 12 and 27 groups, four disjoint lots; prices at the anchor against prices at the original (singles, second order); gradient at the anchor against the clean map (no anchor), the plain sum, the type-constant sum, the stream target, guided direct measures at equal passes; then SmolLM2 | C1 and C2 beyond the easy regime, and tension E14: whether the gradient still chooses with coded groups, attention moves and several groups at once, at which size of move the prices at the original take over, and whether the law's family keeps its 80 % or falls where E-attention says it must (attention) | Spearman of the gradient on the evaluation lot under .7, or its ten best under .8 of the benefit (B-closure's line); for the clean map: under half of the gradient's gain or harmful at 2 sites | about 20 min of CPU for the ranking (B's estimate), about 30 min of GPU for the pilot form; the GPTQ builds of single groups add minutes | no | lots sealed; model known |
| 2 | The class test at the products' damage and beyond the MLP writer: clean error .02 to .05 a MLP, the same six classes, then o_proj (theorem W holds there), then SmolLM2; phase 2 with equalised plain sums | whether "a constant fails across classes" holds where the products live (E11), and whether LW reaches attention writers and a second model | joint/PS spread across classes inside the window noise at low damage (then a constant suffices there and the law has nothing to win); LW mean absolute error above 10 % | about 30 min of GPU a level (measured tonight) | no | arms sealed before any coded pass; models known |
| 3 | A level BEFORE encoding for a dear encoder: K0s fed from the calibration Hessians alone (theorem F3: fresh energy and weight-space bias from the Hessian, no GPTQ run), scored on the fourteen known arms and the rerun's arms against K0s with the stored weights and against the direct measure with the encoder's time counted | the only cell where a level law can cost less than measuring (the main session's remark): does a form that never encodes order coder options (independent or sequential, 3 or 4 bits)? | farther than K0 on more than half of the arms, or an inverted pair that K0s with weights orders right | Hessians: one pass of the original a model; no build; under 30 min | no | known arms not blind; rerun arms blind if frozen before their joints are read |
| 4 | Blind rate arms where the free rival is weak: the 0.6B at .4 b/w (outside the range) and SmolLM2 at .7 b/w; MC, MCv, V1 against extrapolation and interpolation | whether any sub-1-bit law beats a rival that costs nothing (E8, E9) | MC and V1 not nearer than the free rival on both arms | about 20 min of GPU an arm (1,223 s measured) plus the build | no | yes for the arms; models known |
| 5 | The target run again, where it can fail: its agent's report and a recount first; then the same menu with the budget sweep of E14 (sets of 1, 3, 6, 11 classes), a second task from disk and SmolLM2, the prices frozen before | C5: whether "price on running text at the original" is a rule or one draw of one menu, and whether the 4B's opposite sign has a cause | the running-text singles' choice more than 10 % above the direct rival's on the second task or model; or the order of the price families not reproduced | about 20 min of GPU a (model, task) (1,211 s measured tonight) | no (tasks on disk only) | evaluation lot read once |
| 6 | A family never opened: the gradient ranking of rank 1 and the class test of rank 2 on a model never downloaded | the last clause of the criterion ("on a model not used to build it"), which nothing of tonight meets | as in ranks 1 and 2 | hours | **YES: not allowed without the operator** | yes |

Pending, not ranked because already armed: the rerun of v4b and K0s (regime 2's improvement stands or falls on it).
Proposed by the notes and left out of the six because they test a product gain, not the law: G-general's zero-byte
rescale of writers by their clean least-squares gain; E-attention's response-aware writer subspace.

## H. Version téléphone (pour l'opérateur)

1. Verdict : la loi s'est améliorée cette nuit sur son coût et sur son terrain, pas encore sur le critère.
2. Le critère, c'est choisir mieux que les rivaux simples pour moins cher qu'une mesure directe. Réponse ce matin : non pour la loi.
3. Pour un petit changement (un groupe à la fois) à partir d'un modèle déjà compressé, ce qui choisit bien est le gradient pris sur ce modèle. C'est une méthode publiée, pas la nôtre.
4. Essai de décision scellé, Qwen3 0.6B, six sites, lots de texte séparés : regret de 0,56 millième de nat avec le gradient, 58,3 avec la somme simple des dégâts (plan scellé, modèle connu, donc pas à l'aveugle sur le modèle).
5. Dans cet essai, la carte propre, qui est de la famille de notre loi et n'a pas besoin du modèle assemblé, obtient 80 % du gain du gradient, sans aucun choix nuisible sur 6 (pas à l'aveugle sur le modèle).
6. Sur deux modèles, le gradient classe 55 et 63 restaurations d'un groupe avec une corrélation de rang de 0,92 et 0,95. La somme simple fait moins 0,10 et plus 0,02, donc le hasard (mêmes fenêtres, pas à l'aveugle).
7. Terrain nouveau : six sortes de dégâts de même taille locale sur un modèle. La loi nourrie par les poids donne la perte finale à 1,6 % et 1,7 % en moyenne sur onze bras (à l'aveugle sur les bras : prédictions scellées avant tout passage du modèle abîmé ; pas à l'aveugle sur le modèle).
8. Sur ces mêmes bras, la somme simple fois une constante se trompe de 24,6 % et 30,8 % au mieux (mêmes bras scellés, pas à l'aveugle sur le modèle). C'est la première fois que ce rival simple échoue sous scellé.
9. Limite : ces dégâts sont gros (0,39 nat et plus, mesuré), sur un seul modèle. Aux dégâts de nos produits, ce n'est pas mesuré.
10. Limite de coût : cette loi demande un passage du modèle original par candidat, autant que mesurer directement.
11. Sous 1 bit, une forme sans sonde déplacée (sonde déplacée : faire tourner le groupe compressé sur le flux déjà abîmé) fait 3,34 % d'erreur sur dix bras connus (pas à l'aveugle) et plus 1,58 % sur un bras à l'aveugle.
12. La loi du masque corrigée passe de 26,75 % à 3,09 % sur dix bras connus (pas à l'aveugle), et fait moins 0,37 % sur un bras à l'aveugle.
13. Mais sur ce bras, une simple interpolation entre les deux débits voisins fait plus 1,89 % (à l'aveugle), sans être séparée de la loi.
14. Sur six bras connus, cette interpolation fait 1,94 % contre 2,84 à 2,97 % pour nos lois (calcul de l'éditeur, pas à l'aveugle).
15. À 2 à 4 bits, la loi à sondes passe de 6,4 % à 2,4 % sur cinq bras prédits à l'aveugle, et de 8,1 % à 3,5 % sur treize bras dont huit connus, donc pas tous à l'aveugle (médianes par fenêtre).
16. Réserve : la variante gagnante a été choisie après coup, celle qui était scellée a été tuée. Une confirmation désignée d'avance est armée.
17. Toujours à 2 à 4 bits, la forme sans sonde passe de 16,8 % à 10,2 % sur les cinq bras à l'aveugle. Elle est moins bonne sur un cas du 0.6B.
18. Décisions : sur MMLU, la part de réponses changées vaut la variation totale (l'écart moyen entre les deux distributions de réponses) à 10 % près, rapport entre 0,96 et 1,10 sur 14 relevés (pas à l'aveugle). Sur une autre tâche avec le 0.6B, le rapport va de 1,17 à 1,76 (mesuré cette nuit) : ce n'est pas une règle générale.
19. Avant de rien construire : on lit dans les poids la part de réponse perdue à 0,03 près (scellé). On ne lit pas la perte finale : 9,2 % d'erreur sur un modèle, 35,3 % sur l'autre (pas à l'aveugle).
20. La part de réponse perdue ne suffit pas : deux dégâts avec la même part (0,149) donnent 0,66 et 1,89 nat (mesuré, scellé).
21. Texte cible, essai fini à 03 h 53, lu par l'éditeur sur les tables brutes, sans rapport ni recomptage : choisir la moitié d'un menu de 21 classes pour une tâche. Les prix lus sur du texte courant donnent 0,207 nat de perte sur la tâche, la mesure directe sur la tâche 0,214, un tirage au hasard 0,387 en moyenne (choix scellés avant lecture du lot d'évaluation, pas à l'aveugle sur le modèle).
22. Dans cet essai, un prix lu sur le modèle original seul, sans rien compresser, obtient 90 % de l'écart entre le hasard et le meilleur choix, pour 56 passages contre 12 650 pour la mesure directe (méthode connue, pas la nôtre ; choix scellés, pas à l'aveugle sur le modèle).
23. Mais là, les prix pris sur le modèle déjà compressé choisissent comme le hasard (0,365 à 0,386 nat, choix scellés, pas à l'aveugle sur le modèle). C'est l'inverse de l'essai de la ligne 4 : la taille du changement semble décider, ce n'est pas testé.
24. Le signe opposé vu sur le 4B (corrélation de moins 0,80, pas à l'aveugle) n'est pas retrouvé ici (plus 0,29, mesuré) et reste sans explication.
25. Tombé cette nuit : la loi du masque d'hier, toutes les fermetures en quelques nombres par groupe, le réseau aminci comme ordre zéro, le prix du second ordre lu sur la tâche elle-même, « un facteur proche de 3 ».
26. Retiré : « une loi sans sonde est la meilleure du tableau » et « la classe de dégât fixe le facteur et son signe ».
27. Aucun résultat de la nuit n'est sur une famille de modèles jamais ouverte.
28. Suite, dans l'ordre : l'essai de décision sur un vrai modèle compressé en faisant varier le nombre de groupes changés, puis l'essai des classes aux dégâts de nos produits, puis une prédiction avant encodage pour les codeurs chers.
29. Un seul essai de la liste demande un téléchargement (une famille jamais ouverte) : il attend ton accord.

## What I could not check

- The bodies of the eight notes beyond their first lines and the sections cited: every [A] above is an agent's word.
  In particular: every number of E-attention, G-general and C-decision except the flips / total-variation band; the
  thinned network's .19 and .18; H-curve's original-only readings; B-closure's scalar-projection form (1.06, 1.01);
  D-choice's proposition L, its noise law and its sample sizes; A-weights' transfer ratios.
- No proof beyond the ones marked "re-derived" (theorem W and its splitting, the range theorem R, the output side of
  G1, the deletion identity for kappa, the slope and cost identity, G2's one half). T1 and T2 of the decision link,
  theorem E2, F1 to F3, R' and A-att, proposition L were NOT re-derived.
- The best-constant fits of the class test (24.6 and 30.8 %) are the agent's; I recounted the joints, LW, K0 and PS.
- The MMLU band (journal 256), the attention's kappa under rounding and GPTQ (journal 257) and the window noise on the
  4B (.0086) are the main session's recounts or the agent's word, not mine. The 4B's constants and residuals are mine.
- The per-window arrays of the 3-bit job: I used `robust.out` and `judge.out`, not the npz files.
- Whether the ten container arms and the blind arm share any calibration draw with the laws' fits.
- The target run: read from `theory10/target/log/read.log` only, at 03:54. No report of its agent, no recount of its
  arrays by anybody (journal 299 copies the same log); the verdicts of its lines are my reading; one evaluation of one
  menu; why its anchor tangent fails to rank on running text is not known.
- The confirmation of v4b and K0s: its first blind arm (SmolLM2, independent GPTQ, seed 6) was running at 03:57;
  nothing of it is in this document.
- Prior art: read from the audits' summaries only; "PUBLISHED" and "OURS" mean "per the five audit files".
