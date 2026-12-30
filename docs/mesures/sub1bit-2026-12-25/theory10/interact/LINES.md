# Interactions at equal served bytes: does the clean-map propagation predict them, and their change with context? Frozen before any panel allocation is measured

Main session's order of 2026-12-29 21:17 (journal 322; the second reader's report, pages 6, 7, 10, 11, 12, read as a
description of a method; none of his code run, his zip not opened). 0 dollar, Mac GPU (MPS) under
`encoder-law/GPU-BUSY`, released between stages. The WikiText-2 test split is never read.

SCHEDULE CHANGE ONLY: the brief's hard stop "19:30" was written by the main session from a wrong reading of the clock
(the agent started at 21:17); the main session replaced it at 21:20 by 01:00 on 2026-12-30. Nothing else changes.

## Question
At a fixed budget the KL after restoring a set S splits as D(S) = mu_k - sum b_i(k) + r_k(S); no individual price sees r.
Does the lab's clean-map propagation, run per combination, predict the INTERACTION part, and its dependence on the
context, better than five simple rivals?

## Object
- Qwen/Qwen3-0.6B-Base (revision da87bfb6), float32, MPS; bench convention of theory10/choice2: windows of 1,024,
  positions 1, 5, ... scored (256 a window), position 0 of the stream restored after every group; KL(original || model).
- 55 coded groups, numbered 1..55: k even = attention of block k/2 (blocks 1..27), k odd = MLP of block (k-1)/2 (blocks
  0..27). Block 0's attention is never coded. A MOVE restores a group to the original's weights.
- ANCHOR A: the .5 b/w container in every group (`theory10/e1/keep/q_n0.5.tar.gz`, untarred here, removed at the end).
  ANCHOR B: independent GPTQ at 3 bits (`shuffle/w/q_g3i0`, read in place). Code check passed before this file
  (log/check-A.log, log/check-B.log): joint KL on the bench's 32 validation windows 2.4024 against 2.4024 stored
  (largest window gap .00005) and .7500 against .7500 (.00002).

## Served bytes, verified (panels.json, `served_bytes()` of interact.py)
Original: bf16 (config `torch_dtype`), 2 bytes a weight. A: bits of each group read from the container's build log
(`theory10/mask/log/build_q_n0.5.log`): every MLP 4,345,600 bits, every attention 2,895,648 bits. B: 3-bit codes plus an
fp16 step and an fp16 zero point per row and 128 columns (conservative), after checking that every row-group of every
coded matrix holds at most 8 distinct values (max found: 8). Increment of served bytes on restoring a group:
A attention 12,220,956, MLP 18,331,168; B attention 10,027,008, MLP 15,040,512; two distinct values a anchor, one a
type. The four allocations of every panel were checked equal in total bytes on both anchors (assert in `design`).

## Panels (panels.json sha256 30ab421a..., seed 20261229, drawn before any score)
- Menu M1: a, b, c, d four distinct MLP groups. Menu M2: a, d two attention groups, b, c two MLP groups. 8 quadruplets
  a menu. The same 16 quadruplets and contexts serve both anchors.
- Contexts, drawn once a quadruplet, disjoint from it: SMALL = 3 groups (any type); HALF = the small context plus 24 more,
  27 groups (with the two restored of the panel, 29 of 55). Nested on purpose: the change is "24 more groups restored".
- A panel = a quadruplet in a context: allocations T+ab, T+ac, T+bd, T+cd (restored sets). 32 panels and 128
  allocations an anchor.
- Two more quadruplets (menu NOISE, one of each type mix) are NOT panels: they measure the resolution before the seal.

## The contrast
C = [D(T+ab) - D(T+ac)] - [D(T+bd) - D(T+cd)]. It is the interaction of a 2 x 2 table (row a or d, column b or c): level
and every individual price cancel. Brackets: b1 = D(ab) - D(ac), b2 = D(bd) - D(cd); a PREFERENCE INVERSION is
sign(b1) != sign(b2). dC = C(HALF) - C(SMALL) for a quadruplet.

## Lots (lots.json)
- FIT: 16 train chunks (free[34:50] of refpoint's free list: never the bench's, GPTQ's calibration, the containers'
  calibration, the pilots' 0-239, nor refpoint's): the clean maps, and the noise pilot.
- PRED: 16 train chunks (free[50:66]): every predictor (P1 to P5, the Gram included) is evaluated here.
- EVAL: validation chunks 64 to 95, read ONCE after the seal. Not used by choice2 (32-63) nor choice3q (96-127); they WERE
  read by theory10/refpoint on another anchor of the same model (the 1.0 b/w container). Every validation chunk 0-127 has
  been read by some pilot; these are the least used. Never the test split.

## Six predictors (same information about the coded groups: each coded group run on the ORIGINAL stream H; none uses a
measured assembled prefix; all on PRED)
- P0: C = 0.
- P1, K0, original transport: per allocation, a propagated model in which a restored group answers orig(h) and a coded
  group answers coded(H_k) + [orig(h) - orig(H_k)] (transport of the inherited error by the ORIGINAL group; mask/'s law K0
  step, laws.py). Its C is the contrast of its four propagated KLs (it is not zero: the original is nonlinear).
- P2, SC, the clean map cut to one scalar a group: the same with [orig(h) - orig(H_k)] (1 + s_k), s_k = tr(G'E) / tr(G'G)
  on FIT (G the original group's output, E the coded group's error, both on the original stream, tokens 1 on; least
  squares of E on G with one scalar, no penalty).
- P3, CM, full clean-map propagation per combination: the same with [orig(h) - orig(H_k)] (I + A_k), A_k = (G'G + .01
  tr(G'G)/1024 I)^-1 G'E on FIT (choice2's map, unchanged). Evaluated on each of the four allocations, not as a slope.
- P4, Gram at the intact model: J_ij = 1/2 mean over positions and windows of v_i' F v_j; v_i = d logits / d t_i at t = 0
  for a gate on group i of the ORIGINAL (output orig + t (coded - orig) at the original's stream), propagated by the
  original; F = diag(p) - p p' at the original's logits. v_i by a central difference of the final normed state at t =
  +-.05 (checked: equal to t = +-.02 within .3 %; (KL(+t) + KL(-t))/2 = t^2 J_ii within .13 % on two groups and two
  anchors), then through the unembedding (all 151,936 logits, all 256 positions). Cost a window: 55 x 2 partial passes
  of the original from group i to the end, plus 55 directions through the unembedding. D_Gram(S) = u'Ju with u_i = 1 for
  a group left coded; C_Gram = 2 (J_ab + J_cd - J_ac - J_bd), the same in every context by construction.
- P5, pairs predicted from the clean map: L(U) = the KL at the ORIGINAL with only the groups of U coded, each coded group
  answered as in P3. L2(U) = sum a_i + sum h_ij with a_i = L({i}), h_ij = L({i,j}) - a_i - a_j gives C_P5 = h_ab + h_cd
  - h_ac - h_bd = L({a,b}) + L({c,d}) - L({a,c}) - L({b,d}): 4 pair passes a quadruplet, the same in both contexts.

## Readings, each kept apart, by anchor and by menu
- R1, amplitude: 1 - sum (C_pred - C_real)^2 / sum C_real^2 over the panels (P0 scores 0 by construction).
- R2, sign: share of panels where sign(C_pred) = sign(C_real) (P0: none).
- R3, inversions: real ones, found, announced, announced and true. PRIMARY mode, all six predictors: the REAL main effects
  of the panel (measured on EVAL) with the PREDICTED C, i.e. predicted brackets (b1 + b2)/2 +- C_pred/2: this isolates
  the interaction. BESIDE, own mode for P1 to P4 (each with its own D of the four allocations).
- R4, regret of the choice among the four allocations of a panel (equal bytes): D_real(chosen) - min of the four, mean
  over panels, in mK. Same two modes: real main effects + predicted C (all six; P0 = main effects alone), and own D for
  P1 to P4. P5 has no own D of an allocation (it would need the pair table over the whole context); said.
- R5, context dependence: dC predicted against dC real, scored as R1 (P0, P4, P5 predict 0 and score 0); sign of dC for
  P1 to P3.

## Noise
EVAL window bootstrap (2,000 draws, the four allocations of a panel kept together): SE of C by panel, SE of dC by
quadruplet (eight allocations together); panels with |C| < 2 SE named; R1 ceiling = 1 - sum SE^2 / sum C^2. PRED window
bootstrap gives the prediction-lot noise of each predictor. Before the seal: the real C of the two NOISE quadruplets on
FIT (16 windows), bootstrap SE (reported at the seal; it changes no line).
For line (b): bootstrap of 2,000 draws over quadruplets (stratified by menu, both contexts together), EVAL windows and PRED
windows jointly; 95 % percentile intervals.

## Lines (odds in PREDICT.md)
- (a) P3 has the highest R1 of P0 to P5 on each anchor (all panels). KILL: P3's R1 below 0 (P0's) on an anchor.
- (b) On at least one anchor, the bootstrap intervals of R1(P3) - R1(P5) and of R1(P3) - R1(P4) both lie wholly above 0.
- (c) The real C changes with the context beyond noise (|dC| > 2 SE) on at least a third of the quadruplets: at least 11
  of the 32 quadruplet-anchor pairs, pooled. Per anchor beside (a third = 6 of 16).
- (d) P3 predicts the sign of dC above chance: more than 60 % on the quadruplets whose dC is beyond noise, pooled over
  the two anchors (beside: on all 32). Not judgeable if none is beyond noise.
- (e) P3's own-mode regret R4 is not larger than P4's: on each anchor, the bootstrap interval of mean R4(P3) - R4(P4)
  (own mode) is not wholly above 0.

## Order (each file hashed in clock.txt or SEAL.sha256)
1. design, check (done before this file); `PRESEAL-CODE.sha256` (interact.py, lots.json, panels.json, run.sh) at 21:30:30
   before any map, noise or prediction. 2. fit, noise, predict on both anchors (launched 21:30:30). 3. This file and
PREDICT.md written WITHOUT reading the noise or prediction logs, hashed in PRESEAL-LINES.sha256. 4. SEAL.sha256: LINES.md,
PREDICT.md, interact.py, lots.json, panels.json, PREDICTIONS-A.csv, PREDICTIONS-B.csv, report.py; checkpoint to main.
5. evaluate A, then B (asserts the seal). 6. report.py, then RESULTS.md.

## Known departures, written now
- P1 is read as mask/'s law K0 run per combination (the original's transport, T = I); its interaction is not zero.
- P2's scalar is the unpenalized least-squares scalar tr(G'E)/tr(G'G) (the second reader's), not e1's projection of the
  fitted map (they differ by the ridge only).
- The Gram is built by central differences, not forward-mode derivatives; its accuracy is checked above.
- R3 and R4 have two modes; the primary is the interaction-only mode, since P0 and P5 have no own allocation-level D.
- One draw of each lot, one model; the quadruplets are the same on both anchors.
- The bench's validation chunks are exhausted; EVAL was read by refpoint on another anchor.
