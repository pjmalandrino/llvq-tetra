# Repair: theory and checks (second theory agent, 2026-12-25)
Labels: measured / computed / fitted / derived. CPU only, exploratory, one coder seed, two model families. "Excess" = cross-entropy excess in nats on the
runs' own 20 validation windows (standard errors 0.02 to 0.05); "KL6" = KL on six windows of 1,024 tokens (3 validation, 3 train).
Names: Q06 = Qwen3-0.6B, SM = SmolLM2-360M, Q17 = Qwen3-1.7B. S = the map's sum of single-group KL, S_m and S_a its MLP and attention parts, A0 the
term of block 0's attention. E0 = everything compressed, no repair. SEQ* = `down` re-solved in sequence, no gradient (first agent's protocol). Z0 = the recipe
with zero gradient steps. T = after the block stage (56 steps).

## 1. The finding
The two families do not differ by how good their kept neurons are at repairing. They differ by WHERE the damage is. On Q06 one single matrix group, the
attention of block 0, makes a quarter to a third of all damage, and the closed forms take most of it back; SM has almost no damage there (A0 0.001 against 0.322).

| excess, 1.0 b/w, measured | Q06 | SM |
|---|---|---|
| E0 | 1.945 | 1.965 |
| MLP groups alone compressed, J_m | 0.708 | 1.243 |
| attention groups alone, J_a | 1.271 | 0.729 |
| J_m + J_a | 1.980 | 1.971 |
| J_m after sequential repair | 0.643 (9 % taken back) | 1.070 (14 %) |
| E0 - J_m after repair | 0.571 of 1.237 (54 % taken back) | 0.600 of 0.722 (17 %) |
| SEQ* / E0 | 0.624 | 0.849 |
| the same with block 0's attention left ORIGINAL | 1.109 / 1.381 = 0.803 | (not run; its A0 is 0.001) |
So removing that one group closes 79 % of the gap between families (0.803 - 0.624 over 0.849 - 0.624). Block 0's attention costs 0.564 before repair and 0.106 after:
81 % taken back. Everything else: 20 % on Q06, 15 % on SM. The threshold written before the ablation was read was "0.80 or more": 0.803 passes it by
nothing, so say "most of the gap", not "all".
Second finding, on the way: the joint losses of the two KINDS add (J_m + J_a = E0 within 2 % on both models). The compounding is inside each kind.

## 2. Repair, stated exactly
Block l, kept coded activations z' on the compressed stream, h' = stream after the block's own compressed attention, y = original block output, token weight 1/|y|^2.
P1 (known: least squares; CoreQ 2602.05902 states it for one layer). D* = argmin E|h' + D z' - y|^2. With r = h' + D0 z' - y the error with the matrix as it stands,
the gain is |P r|^2, P the L2(tokens) projection on span(z'), and (1 - P) r cannot be touched by any `down`.
P2 (derived). If D0 is already the least-squares matrix on the original stream, the block's own cut is orthogonal to span(z): on an unperturbed stream the closed
form gains nothing. All gain comes from (a) errors inherited, the block's own attention included, (b) code noise of the matrix it replaces. The MLP cut of block l can only be
taken back by a later block. Proof: normal equations, E (m - D0 z) z^T = 0.
P3 (derived, accounting; no assumption). K_l = KL read through the original tail after block l. fresh_l = K_l(before repair) - K_{l-1}(after repair of l-1),
rep_l = K_l(before) - K_l(after). Then SEQ = sum fresh - sum rep, exactly. With a frozen quadratic loss and transport by the original blocks, fresh
does not depend on the repairs, sum fresh = E0, and SEQ = sum_l fresh_l prod_{j>=l} (1 - a_j), a_j = rep_j / K_j(before).
What the measurement says (traj.py, KL6, everything coded): sum fresh 1.809 for E0 2.026 on Q06, 2.107 for 2.057 on SM. So the assumption is false on Q06 by 11 %: an early
repair also prevents later amplification. Direct repairs sum to 0.35 on Q06 and 0.32 on SM: THE SAME. Their place differs: first quarter of the depth 0.234 against 0.095.
At block 0 of Q06 the repair takes 0.104, and the two streams are 0.45 apart seven blocks later. Block 0 is where a repair is worth four times itself.
P4 (model). Split the damage by source s (group, block), each with its KL K_s and its repaired share phi_s: loss after repair = c sum_s (1 - phi_s) K_s, c the
compounding factor. Exact under a quadratic loss, linear transport, sources uncorrelated under the final Fisher metric; those hold only roughly (E0/S = 1.28).

Why the share depends on the source (pair.py, one source at a time on the ORIGINAL stream, Q06, KL6, closed form of the source only, measured):
| source | KL added, summed | taken back in KL | taken back in L2 |
|---|---|---|---|
| attention of block 0 | 0.304 | 35 % | 35 % |
| attention of blocks 1 to 27, by their own MLP | 0.362 | 10 % | 16 % |
| MLP of block l-1, by the MLP of l | 0.818 | 2 % | 14 % |
The same on SM: attention of block 0 adds 0.014 and nothing is taken back; attention of blocks 1 to 31 adds 0.357, 6 % taken back (18 % in L2); MLP of l-1 adds 1.184, 2 % taken back (14 % in L2).
The two MLP rows and the L2 columns are the same on the two families.
A least-squares fit takes back 14 to 16 % of the error energy of either kind, but for an MLP cut the part it takes back is not the part that costs loss.
35 % in one step, 81 % at the end: the rest of the 81 % is the later blocks and the amplification that does not happen.
Reading, not derived: at block 0 the stream is a table look-up, so much of the attention's error is a function of the present token, which the first MLP reads. The
original attention error of later blocks is not.

## 3. Candidates of the brief, tested
- Kept neurons over width (k/d 1.45 on Q06, 1.25 on SM), stream readability, canonical correlations: decod.py, second moments only, unrepaired compressed stream.
  Means over the blocks read, first and last left out (held-out, 64 fit half-windows of 1,024; error e of the stream entering the MLP, unrepaired model):
  | | R2(e given kept neurons) | R2(e given the stream itself) | both | R2(stream given kept neurons) | mean squared canonical correlation | energy gain of the solve |
  |---|---|---|---|---|---|---|
  | Q06, k/d 1.45 | 0.266 | 0.299 | 0.324 | 0.908 | 0.476 | 0.26 |
  | SM, k/d 1.25 | 0.236 | 0.305 | 0.318 | 0.905 | 0.429 | 0.27 |
  The two models are the same within a few percent, and SM is not worse in energy gain. REFUTED as the cause of 0.62 against 0.85. Two facts worth keeping: the kept neurons read the
  stream almost entirely (0.9 of its energy) and already get 80 to 90 % of what ANY linear map of the stream could remove; about 70 % of the inherited error is not linear in the stream
  at all, so no closed form of this kind can touch it.
- One number per model for "how good its neurons repair": ruled out by the ablation as the main cause.

## 4. The law of the level, fitted, and its tests
Block stage T against the maps, 8 trained points, 2 models, 4 rates (laws3.py, fitted on relative error):
| law | constants | rms error | worst |
|---|---|---|---|
| T = c S (yesterday's) | 0.759 | 12.0 % | 16 % |
| A: T = a S_m + b S_a | 1.034, 0.323 | 3.8 % | 7.7 % |
| B: T = a (S - A0) + b A0 | 0.863, 0.177 | 3.8 % | 6.0 % |
Fitted on Q06's four points ALONE and carried to SM, no refit: A is off by +8.6, +0.9, -2.5, -5.7 %; the single constant is off by -15 to -24 %. Warning: the attention share moves
only from 0.45 to 0.51 inside Q06, so with 2 % noise on its points the carried error has a standard deviation of 8 to 10 %; and B carried the same way is off by -6 to -16 %. The two laws cannot be told
apart on these points (A0 is most of the difference in S_a between the families). B is the one the ablation supports: its b/a = 0.21 says 79 % of A0 is repaired, the ablation, a
different measurement, says 81 %. The maps and the runs are not at the same exact rate (factors 0.975 and 0.937); with that correction B gives 0.918, 0.086, rms 4.3 %.
In one line: LOSS AFTER REPAIR = 0.86 (S - 0.8 A0). Why the old constant 0.71 looked constant across rates on Q06: A0/S and S_a/S hardly move with the rate there.

Predictions (hashes in PREDICT.sha256, PREDICT-2.sha256):
| run | PREDICT.md law A, best guess | PREDICT-2.md B, A | measured |
|---|---|---|---|
| Z0_SM_b1.0 (finished, unopened when hashed) | 1.50, 1.47 | used | 1.432 (-4.5 %, -2.6 % off) |
| Z0_Q06_b0.5 (finished, unopened at the second file) | 2.07, 2.20 | 1.947, 2.106 | 2.043 (+1.3, +7.7; -4.7, +3.1 %) |
| Z0_SM_b0.5 (running when the second file was hashed) | 3.14, 2.78 | 2.933, 2.988 | 2.506 (+25.3%, +10.9%; +17.1%, +19.2% off) |
The four others were not finished when this was written.
One clear MISS: SM at 0.5, every number 11 to 25 % too high. At that rate one group (the MLP of block 0, 0.89 alone, of S 3.12) carries 29 % of the map's sum, and single losses that large do not add at full
value. So the laws are linear in S and S is not a fair total when one group is near collapse: valid domain, about 0.75 b/w and up, or no group above about 0.5 nat (read after the fact).
Q06 at 0.5 also has a group of 1.01 nat, and holds, because that group is block 0's attention, which is repaired.
Z0/E0: 0.568 on Q06, 0.729 on SM. T/Z0: 0.963, 0.950 at 1.0, 1.017 and 1.013 at 0.5: the 56 gradient steps are worth 4 to 5 % at 1.0 and
nothing at 0.5, on both models. (Q06 ran on the Mac both times; SM trained on CUDA, Z0 on the Mac.)

## 5. Compounding
E0/S = 1.28 on both. By place (KL6, growth of the unrepaired stream's KL over the map's sum, by quarter of the depth): Q06 1.58, 2.04, 1.08, 0.85; SM 1.55, 2.84, 1.27, 0.66.
Same profile on both: damage is amplified by the blocks that follow it, in the first half, and saturates in the last quarter. Expected consequence: E0/S larger when damage is early, smaller
when late. Block 0's attention costs 0.322 alone and 0.564 on top of everything else (1.75 times).
By kind (excess): MLP J/S 0.86 and 1.07, attention 1.85 and 2.00.
NOT derived. With frozen transport the singles' Fisher Gram matrix (first agent's files) gives, for MLP and attention alike, sum over diagonal 2.2 and 2.2 on Q06, 3.4 and 2.7 on SM: it would make BOTH kinds
double or more, so orthogonality of the cuts and "attention is coherent, MLP is not" are both refuted as explanations. What is missing for the MLP is a negative term: the
inherited error crosses MLPs with half their neurons gone, so their response to it is reduced. Plausible, untested (experiment 4).

## 6. The global stage
Derived: scales theta, final error e, Phi = span of the logit derivatives in theta. Quadratic loss: K(theta) = 1/2 |e + Phi delta|_F^2, minimum 1/2 |(1 - P) e|_F^2, gain 1/2 |P e|_F^2 = 1/2 g^T H^+ g.
After n steps of size eta each eigendirection of H keeps a share (1 - eta lambda)^(2n) of its gain. If e keeps its direction when it grows, the share is constant and the exponent is exactly 1.
An exponent below 1 therefore means the error TURNS towards Phi as it grows. With e = t a + t^2 b, a random and b systematic, the share is s0 + s1 K to first order.
Measured on nine points (Q06 five, SM four): share 0.134 at 0.27 nat to 0.32 at 2.1 and 2.5: it flattens. Linear share: residuals up to 5 %. Power law 0.757 x start^0.884: residuals under 2 %, and
a quadratic term in the logs comes out at -0.014. So the first agent's linear share does not derive the exponent: THE EXPONENT IS A FIT. What is derived is only that it is 1 for an error of fixed direction.

## 7. Infinite budget
- Closed form: the ceiling is |P r|^2 with P the population projection. With N fit tokens and k regressors the held-out gain is about |P r|^2 - (k / N_eff)|(1 - P) r|^2 (derived for independent
  tokens; text gives N_eff < N). k/N is 0.073, 0.030, 0.012 at 10, 24, 60 windows on Q06; SEQ 1.363 and 2.023 at 10 windows (no dose), SEQ* 1.214 and 1.669 at 24 (dose), Z0 1.105 and
  1.432 at 60. Ordered as the formula says, but the protocols differ. Read directly (decod.py, energy gain of the solve, interior blocks, ridge 0.1): 0.152, 0.187, 0.224, 0.260 on Q06 and 0.185, 0.222, 0.260, 0.274 on SM
  at 4, 8, 16, 32 windows of 2,048. It has not settled at 32 windows on Q06; the 1/N form is only rough (gains shrink more slowly than 1/N).
- Block stage, infinite steps: the projection on the derivatives of ALL its scales, a span that contains the closed form's. Not known; 56 steps give 4 to 5 %.
- Global stage: 1/2 |(1 - P) e|_F^2. Known: 2,048 steps for 512 lower the held-out KL by 3.5 to 5.6 % more. Computable without training by conjugate gradients on (H, g).
- The law as a ceiling: final = |(1 - P_scales)(error after the infinite closed form)|^2. No number yet for the scales' part.

## 8. The score, for a stranger
Input: the weights, 32 calibration windows, 16 windows for KL, the coder and the rate.
1. Map: for each of the 2L groups, KL(original || that group alone compressed). S = the sum, A0 = block 0's attention. (Whole map of SM: 48 min on an L4 with all containers; only the two winning
   containers are needed.)
2. Repaired damage: S* = S - 0.8 A0. Block stage 0.86 S*, final 0.755 (0.86 S*)^0.882 with this recipe and budget.
3. Quantizability = S* / S, the share of its damage that a model cannot take back; S* itself is the score in nats.
   At 1.0 b/w (computed): Q06 S* 1.259 (S*/S 0.83), SM 1.522 (1.00), Q17 1.055 (0.90).
More general, not calibrated: phi_s of each source by pair.py's test (one closed form per group on the original stream), S* = sum (1 - phi_s) K_s. That removes the special role
of block 0, but the one-step share (35 %) is not the final one (81 %), so it needs a transport factor we do not have.
Theorem: P1, P2, P3; exponent 1 for an error of fixed direction. Model: P4. Fit: 0.8 (one model, plus an ablation on the same model), 0.86, 0.755, 0.882.
Weakest point: one model out of two has a large A0. The 0.8 rests on Q06 alone.

## 9. Known already
QEP 2504.09629, LoaQ 2509.06297, CoPE 2612.14972 (Proposition 1: shifted target): sequential compensation by a corrected least-squares target. CoreQ 2602.05902: the split of the mismatch into a part
reachable by the layer and a part orthogonal to it, and its closed-form strength; that is P1. 2607.14630: exact recursion e_{l+1} = A_l e_l + q_l. SaturQ 2607.12266: additive after a concave transform,
constants fitted per model. RCPU 2510.07782, COEC 2608.21142: least-squares compensation overfits small calibration sets. Self-repair of ablated components: 2307.15771, 2402.15390. Predicting
quantization damage before quantizing: scaling-law fits 2410.12119, 2411.17691, and a NeurIPS 2026 challenge that poses the question without a result. I found no index of how
repairable a model is, and no attribution of it to a source by depth and kind; search of a few queries, abstracts and extracts, not exhaustive.

## 10. Experiments, ranked (times are guesses scaled from the 0.6B's 25 to 36 min a zero-step run on the Mac GPU)
1. Q17 zero steps, Mac GPU, about 1.5 to 2 h: `~/llvq-sub1bit-runs/z0.sh Qwen/Qwen3-1.7B-Base ea980cb0a6c2ae4b936e82123acc929f1cec04c1 1.0`. Law B 0.956, A 1.012 (refuted outside 10 %);
   the family constant (Q06's Z0/S 0.728) says 0.86. Weak test alone: B and the family constant are only 10 % apart.
2. The ablation on Q17 and on Llama, CPU: untrained splices, then seqno0.py's protocol. A0 is 13 % of S on Q17. SEQ*/E0 without block 0's attention must land in 0.75 to 0.90 on both; outside, the claim that the rest of
   every model is equally repairable is dead. The sharpest test. The 0.6B took 10 min once its splices existed (16 min more to build them).
3. Llama-3.2-1B: its map first (S, A0), then one zero-step run. Law B: block stage 0.863 (S - A0) + 0.177 A0 within 10 %.
4. Why MLP cuts add: joint MLP loss with the inherited error passed through the ORIGINAL MLPs (cuts frozen as added vectors) against the true joint. If the first is not above the second by 1.5 times or more, the
   "reduced response" reading is dead. CPU, about 10 min.
5. Global stage ceiling: conjugate gradients on (H, g) of the scales at two starts; if the ceiling share is the same at 0.6 and 2 nat, the exponent is an effect of the 512 steps. Mac GPU, about 1 h, code to write.
6. A use, not a test: block 0's attention holds 1.4 % of the bits (computed: 0.40 of the budget over 28 blocks) and still costs 0.106 after repair on Q06. Bits moved by equal marginal KL per bit, read on the maps at two
   rates, is a rule with no hand setting. It gives nothing on SM's attention, and there it would point at the MLP of block 0.
