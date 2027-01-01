# REFEREE: attack on the three design passes (design2/R, 2026-12-26)

Read-only work. Sources: ../../FINDINGS.md (points cited [n]), ../COMMON.md, ../A, ../B, ../C, ../../deep/budget
(diag3.json, read3.py, chain.out, curves.txt), ../../target.py, run logs. One CPU script of mine on numbers only
(scratchpad stack_mc.py, Monte Carlo of STACK.md). Labels: *measured* (a file on disk), *computed* (arithmetic of
mine on those), *estimated* (judgement), *reported* (a paper, through design2/C, not checked by me).

## Verdict in ten lines
1. C1 holds in its narrow form: no single-group container a one-word decoder reads takes the 22 to 49 % of S' that
   under 20 needs at fixed training. That part rests on A's GAP measurements of today. The other half ("every new
   mechanism under 0.05 nat") is mostly the journal and COMMON restated; B measured two kills, not a class.
2. "Only a long stage reaches under 20" was not found three times. A and B read C before concluding (B/PRIOR.md
   line 3; A/METHOD.md section 4 quotes C/NOTES.md and C's cost). The 1e8 tokens and "one to two days" are C's alone.
3. The base of every "under 20" sum is optimistic and has no derivation on disk. [77] says 23.6 / 22.2 / 20.8; the
   22.8 (21.4-23.9) of COMMON appears nowhere before COMMON. My base: 23.4 to 23.7 central, 80 % 22.3 to 25.1.
4. C's import 1 (windows) double counts: the nine-times base already assumes at least 512 windows [64], and its
   only scaling measurement ran at 512 windows. At 128 windows nine times the steps is about 64 epochs a block.
5. The windows gap DOES survive the global stage on disk (diag3.json): 0.755 / 0.730 seen against 0.954 unseen after
   2,048 global steps, products container only. Nobody has measured it on the neuron container.
6. The tempered metric has negative evidence in the journal ([66] closed, A's P6 diagonal scaling 0 %, the derived
   metric's gain halving per fourfold budget [45]). I put it at 0 to -0.02.
7. Design A's odds are too high: [26] lattice moves duplicate a scale step, [31] codes freeze after 16 steps, [47]
   a whole float factor buys 0.09 nat, [58] a float gain of 9.4 % leaves 1 % after coding. My P(A0 beats G by > 0.03
   at 1e7 tokens) is 0.35, not 0.55.
8. The base is not today's recipe: CN_s0 has no stored first-token state and sits at 0.983 b/w; rcompile.sh (stacked,
   0.973 b/w, ShamAN-Q's exact rate) has never run [93]. That run is the cheapest real step and nobody proposed it.
9. My P(test under 20): 0.02 cheap additions only, 0.05 with 1e7 tokens, 0.15 with 1e8 (C: 0.2 and 0.5-0.6; B 0.30).
10. My P(under ShamAN-Q's 22.96 at its 0.973 b/w): 0.6, 0.7, 0.75. Beating ShamAN-Q is reachable; under 20 is not.

## C1. "No container or post-training mechanism reaches under 20 at equal training"

(a) Strongest objection. The conclusion is two claims glued. The container ceiling (about -10 % of S') is single-group,
untrained, one coder seed, three blocks per kind, with a float oracle that overfitted (A/NOTES.md, limits). The
"every mechanism under 0.05 nat" claim is B's TRIED.md ledger of earlier points, not new tests. And the conversion to
"under 20" runs through COMMON's base and laws (F4, F5, F14), which every agent received as given.

(b) For. Measured today: A/GAP.md, OBS subset -1.7 to -4.0 % of deletion E, float oracle then coded -7.3 to +1.7 %,
widths per matrix mean -4.4 % (five groups), a second word +12 to +21 % (worse), diagonal scaling 0 %; bounds.log,
coder 2.3 to 2.8 dB above iso water-filling of which 1.34 dB is the word's own gap. [156] (stack2, today): of four
levers only one passed at 0.5 b/w; at 1.0 b/w differences of 0.023 nat before the global stage shrink under 0.008
after it. B/calc: block skipping nets 0 to -0.03 (skipc.log), bigram-determined positions carry 1.3 % of the excess.
Against. Nothing measured today on the assembled model at the nine-times budget; A's floor "about -23 % with an ideal
coder" is computed with gate and up linearised and read 26 % low on block 26 (A/NOTES.md). The float-twin assembly
(every coded error set to zero, structure kept) has never been run [no point], so the true coding ceiling in place
is unknown; MLP errors combine at 0.76 to 0.84 and attention at 1.39 to 1.67 [150], so attention gains are worth more
in place than single-group arithmetic says (A notes this for value channels only).
(c) What survives. "No single-group container change reaches under 20 at fixed training": yes, and more firmly than
the agents say, because the base is worse (C5). "No post-training mechanism": survives as a judgement, not a result.
(d) My number. P(any plan without a stage that moves kept weights reaches test under 20) = 0.02 (agents 0.03).
Single cheapest test of A's ceiling: the float-twin assembly (KILLS.md, K0), about 45 min of Mac GPU.

## C2. "The only route is a long stage moving the kept weights, 1e8 tokens"; B's odds 0.55 / 0.07 / 0.30

(a) Strongest objection. The journal already measured the pieces of Design A at small scale, and they point down.
[26]: the smallest Tetra move is 1.81 times the word's coding error; 300 lattice moves on block 27 took held-out KL
0.271 to 0.199, one scales-only step reached 0.205, and the two did not add. [31]: under a pull, the nearest-code
target stops changing after about 16 steps. [38, 47]: one factor of every product left entirely in floats under the
global KL bought 0.096 nat held-out (1.386 to 1.290), 43.18 to 39.38 in ppl; that is the ceiling with NO projection.
[58]: 9.4 % less error in floats before coding became 1 % after it. Design A's forward pass uses the coded words, so
if few words flip, A0 equals G by construction; [31] says few will.
(b) For B. [58] also says the 0.096 is not tight (one factor, 256 steps, curve still falling); A's oracle-then-coded
kept 60 % of the float gain on block 20 (-12.1 % float, -7.3 % coded) while losing it on block 3 (-6.3 to +1.7 %).
PV-Tuning took 23 % of the excess on a 1.58-bit VQ on Llama-2-7B (B/PRIOR.md, reported). Against B. B's "recoding
once at the end took back most of a float gain [47, 48]" is not what [48] says (that chain was never run end to end).
B's float ceiling of 0.10 to 0.20 nat at 1e7 scales [38]'s absolute 0.096 from a model at 1.39 nat of KL; in relative
terms (7 %) on our 0.62 to 0.72 it is 0.04 to 0.05 at 256 steps (*computed*). B's retention of 40 to 70 % has on disk
a spread of -30 % to +130 % across three blocks (A/GAP.md) and 10 % in [58].
Transfer of published QAT (line 3). The two ratios under 1.58 are LittleBit on OPT-1.3B and a README reimplementation
on Qwen3-0.6B at 0.55 b/w with FP 20.95 (C/LADDER.md, reported, not checked). The second protocol is not ours: an FP
perplexity of 20.95 against 12.66 means a different context or split handling, and the excess in nats of a ratio is
not portable across contexts. Both start from binary factors far worse than our start, where QAT gains are largest;
from a start at ratio 1.8 the curve is unknown. Pessimistic reading: the README's own slope, 1.74 to 1.46 from 1e8 to
1e9 tokens, is 0.175 nat a decade at 0.55 b/w; from a start already near ShamAN-Q, a decade buys a fraction of that,
0.03 to 0.10 (*estimated*), and the scales-only control gains some of it too.
Correlation (line 1). C proposed the long stage from literature (C/NOTES.md verdict 6-7). B's blind file
(BLIND.md, 18:13) lists global re-encoding as one candidate of seven, not as the only route; B's DESIGN came after
reading C. A's METHOD section 4 cites C for both the ratios and the 1e8 cost. One source, three echoes.
(c) What survives. "A stage that moves weights is the only lever left with a ceiling above 0.1 nat" survives as a
literature fact. "It reaches under 20 from our container" is not supported by anything measured here.
(d) My numbers. P(A0 beats G by more than 0.03 nat at 1e7 tokens) = 0.35. P(under 20) with 1e7 = 0.05, with
1e8 = 0.15. P(fewer than 0.5 % of words flip per V step after the first 20 % of the stage) = 0.5.

## C3. "Leaving the Tetra word buys 0 to 0.02 nat and costs 0.02 to 0.05"

(a) Strongest objection. The cost side is measured only after SHORT training ([132]: S2 against REF +0.052, one seed,
seed gap 0.016). The buy side under a long stage is a guess, and it is exactly where the lattice is weakest: a Tetra
move is 1.81 times the word's error [26], a scalar move is one grid step of one coordinate. Every published sub-2-bit
QAT success in C/READ.md uses scalar, ternary or sign codes (reported).
(b) For. A/BOUNDS: the word's gap to Shannon is 1.34 dB, worth at most 0.05 nat at the end; scalar fixed rate is
1.40 dB worse; [132] after training. Against. No arm on disk trains a lattice word and a scalar word for more than a
short stage; [132] is one seed.
(c) Survives for the served recipe (short training): yes, measured. For a long stage: unknown.
(d) Mine: with a long stage, leaving Tetra is -0.05 to +0.05 nat (*estimated*), centred near 0. B's arm B in its
experiment is the right test; it must not be dropped to save cost.

## C4. The cheap additions and the stack of 19.6 to 21.6

(a) Strongest objection. Double counting and gains read at the wrong budget. (i) The base already contains the
windows: [64] states the nine-times estimate "at least 512 calibration windows", and the only nine-times measurement
([62], big_c512_s8200) used 512 windows. (ii) [45]: a brick's gain halves per fourfold budget (derived metric -20 %
at 56 steps, -8 % at 224), while a container change did not shrink ([68] -21.5 % small, [77] -23 % stacked). The
tempered metric and widths are coding-quality bricks; value channels and allocation are structural. (iii) Allocation
and widths both move rate between parts of a block; they overlap. (iv) No stacked arm has ever been run [156].
(b) Line by line (full table in STACK.md). Windows: diag3.json shows the overfit gap survives the global stage on
products (0.755 against 0.954; B16_g512m 1.009 against 1.189; MG4 with 64 windows 0.791 seen, 1.122 and 1.149
unseen); on the first two blocks 4 times the windows bought 0.006 nat ([62], chain.out: 0.2413 to 0.2356). Value
channels: -21 to -25 % untrained on attention, never trained [97]. Allocation: the one allocation arm run, B15, was
predicted -0.15 and measured +0.021 [153]; bits to attention worse, monotone [156]. Tempered metric: [66] closed,
A's P6 0 %, [71] -1.7 %. Widths: -4.4 % mean single, -1.7 % on the 0.6B, and it needs a second word width in the
kernel (A/METHOD.md table), so it is not "as is".
(c) Survives: value channels as the one addition with a measured single-group gain over 15 %; the windows as a
precondition of the base rather than an addition.
(d) My stack, cheap additions after absorption and overlap: -0.04 to -0.09 nat, central -0.06 (STACK.md), test
20.9 to 23.7, central 22.2 at the run's bits. C's 19.6 to 21.6 needs the 22.8 base, the windows twice and every
line at its top.

## C5. The base: "22.8 at nine times the steps"

(a) Strongest objection. It is not on disk. [77] gives 23.6 / 22.2 / 20.8 on test "from the budget scaling read on
the product container (two blocks)"; A/BUDGET.md cites [69, 77] for 0.588; C/LADDER.md cites COMMON. [69] gives
26 / 23.5 / 21 for an older pipeline. target.py, run 5, gave 25.4 / 23.2 / 21.4 on validation. No file computes 22.8.
(b) The measured scalings (*computed* from logs and [39, 45, 62, 68, 77]): products, plain pipeline, 0.849 then
0.829 of the final excess per fourfold of block steps (56 to 896); products, recipe, 0.954 from 56 to 224; recipe on
the first two blocks only, 0.73 for nine times (0.82 a fourfold), where the in-block held-out gain is six times larger
than in the last blocks [63]; neurons, 56 to 896 steps, before the global stage 0.79 for two fourfolds (40.08 to 31.01),
about 0.90 a fourfold on the final once the 4 times longer global stage is credited through the start-to-final law.
[116]: on the neuron recipe the 56 block steps bring only -4 %. The neuron container has its own, flatter curve.
(c) Survives: a nine-times run lands between 22 and 25 on test, near ShamAN-Q.
(d) Mine: 9x factor 0.85 to 0.97 a fourfold, 1.585 fourfolds: test excess 0.57 to 0.68, ppl 22.4 to 25.1, central
23.5 (*estimated*). Two things move it down and are not in it: the current recipe's stored first-token state and dose
rule ([70] -5 % ppl at small budget, never run stacked), and nothing moves the comparison to equal bits: at 0.973 b/w
the run loses about 0.01 to 0.03 nat (B/ARITH section 0, 1/28 of the budget is about 0.04 nat, *computed*).

## Attack 8 in one paragraph (detail in MISSED.md)
All three accepted the base, accepted that the target is about one ShamAN-Q-sized step below it, and proposed
experiments that start from an old pipeline. Not looked at: running the current recipe stacked at 0.973 b/w; the
gain-halving rule [45] as a filter on every import; selection of kept neurons by in-place KL attribution rather than
output energy, given that the excess sits on rare knowledge [57, 159] and energy selection favours frequently firing
neurons [68]; the float-twin assembly as the hard ceiling of all coding work.

## What I could not verify
- Where 22.8 (21.4-23.9) was computed. Not in FINDINGS, target.py, STACK.md, A, B or C before COMMON.
- Any published number (all through C/READ.md, reported, not checked), including the protocol behind FP 20.95.
- Whether the global stage's 2,048 windows of 512 tokens overlap the "new" windows of diag3 (both from the train
  split); if they do, the gap of 0.2 is a floor of the block-stage overfit, not an overestimate.
- The neuron container's seen/unseen gap: not on disk.
- B's 0.096 "plateau": [58] says it was still falling; I found no longer run.
