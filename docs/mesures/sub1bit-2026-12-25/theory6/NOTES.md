# Tied and free error: one decomposition? (sixth theory agent, night of 2026-12-25/26)
Labels: measured / computed / fitted / derived. CPU, untrained splices at 1.0 b/w, one coder seed, WikiText-2 validation, 4 windows of 1,024 (1,024 positions) for splices, 20 windows for the states. No error bars on the splice numbers.
Q06, Q17 = Qwen3 0.6B, 1.7B; SM = SmolLM2-360M. f = a group's fresh error (compressed minus original output) on the ORIGINAL stream. A0 = attention of block 0. L, N = theory5's split.
Predictions hashed in PREDICT*.md / PREDICT.sha256; every miss is in section 7.

## 0. Verdict
NO. The five facts are not one decomposition. "Tied" has three exact meanings, they are different numbers, and none of them carries the price c, the split L / N, and the repair at the same time.
The conjecture is true for ONE group: the first block's attention on Qwen3-0.6B (and by its shares, on the 1.7B). It describes A0, and was generalised from it.

## 1. What tied can mean, exactly
Second order in f: KL = 1/2 E sum_{s,t} f_s' M_st f_t, M(context) = output metric pulled back to the site, s and t positions.
D1 (linear): T = P f, projection of f on linear functions of the stream after the group, R = f - T, tau = |T|^2/|f|^2. This is what a closed-form refit can see.
D2 (token): E[f | token], share tt.
D3 (place): the part of the LOSS that disappears when f is moved to other positions: c - 1.
All errors are deterministic functions of the context, so "deterministic" separates nothing: tied is always relative to a class of functions (D1, D2) or to a metric (D3).

P1 (derived, second order). c = 1 + alpha + beta,
   alpha = E sum_t <M_tt - M', f_t f_t'> / E sum_t <M', f_t f_t'>  (own token: the error is larger, or points worse, where the network is more sensitive),  M' = E M_tt,
   beta  = E sum_{s != t} f_s' M_st f_t / the same                   (coherence between positions).
   Proof: a random sign a position kills s != t and nothing else: loss 1 + alpha. A roll by a random shift plus signs makes f_t independent of M_tt (up to the window): loss 1. []
P2 (derived). c is not a function of tau. If M does not depend on the context and positions do not interact, c = 1 for f = A h (tau = 1). If f is even in h, tau = 0 and c can be anything. []
P3 (derived). Moving f prices its WHOLE energy at the average metric: moved(f) = moved(T) + moved(R) + 2 tr(M' E[T R']); the refit's normal equations kill E[R h'], hence E[T R'] = 0. So the moved loss equals the free part's loss if and only if T = 0.
   "Free part = moved loss" is false by construction: moving converts the tied part into free error, it does not remove it. []
P4 (known: CoreQ, CORP). A refit on activations z removes exactly the linear projection of the error on z, in the refit's weighted L2, at that site. It removes exactly that share of the LOSS only if M is constant. []
P5 (derived, linear transport, quadratic loss). Let a = log p/u, e_k = -lambda_k a + n_k the transported logit error, E<n_k, a> = 0. Then N_joint = sum_k N_k iff sum_{j != k} E<n_j, n_k> = 0, and L_joint = V (sum lambda_k)^2 / 2 > sum_k L_k as soon as the lambdas have one sign.
   So even in the ideal case N is additive and L is NOT: L is a property of the assembly, not a part each group owns. []
P6 (derived). Write lambda(f) = odd + even in f. Lost signal is odd (put the removed part back twice and the model remembers more); an estimator meeting noise is even. -f in place of f reads which.

## 2. Is c the price of the linear part? No (measured, three variants a group: real; random sign in place; moved)
| | Q06 | SM | Q17 |
|---|---|---|---|
| c = real / moved, median over groups | 1.72 | 1.71 | 1.86 |
| 1 + alpha (sign in place / moved), median | 1.39 | 1.36 | 1.41 |
| real / sign in place, median | 1.21 | 1.24 | 1.28 |
| c of the linear part T, of the residual R (every third group) | 1.68, 1.58 | 1.61, 1.70 | 1.72, 1.78 |
| loss per unit of site energy, T over R, real / moved | 1.12 / .98 | 1.01 / .99 | 1.06 / 1.03 |
| T: share of the energy / of the loss, block 0 out | .33 / .27 | .30 / .22 | .26 / .24 |
| Spearman(c, tau), all groups | -.07 | -.30 | .00 |
| A0: loss of f, T alone, R alone, f moved | .267 .231 .019 .063 | .002 | .165 .135 .009 .024 |
| loss of -f over f: A0, median of the others | .34, .89 | .81, .89 | .17, .90 |
- c is made of both terms: own token (alpha, .3 to .4 in median, larger in the first and last quarters of depth) and coherence between positions (beta, .3 to .4, flat in depth). Relative site energy, real over moved: 0.97, so c is not an artefact of the stream's norm.
- The linear part and the residual part cost the same per unit of energy and carry the same c. Spearman(c, tau): about zero on three models (table); Spearman(c, token share): .48 (Q06), .37 (SM). The conjecture needs c = 1 for the residual. REFUTED.
- A0 on the two Qwen is the exception and fits the conjecture on every line: tau .85 and .83, c 4.3 and 6.9, T alone costs .87 and .82 of the loss, R alone .07 and .05, and -f costs .34 and .17 of f: that error is signal removed.

## 3. Is L the tied part? No
- Single groups have almost no L: sum of L(lambda_k) is 3.2, 2.5, 2.1 % of S (Q06, SM, Q17). The joint has 52, 52, 48 %. L appears at the assembly (P5). [measured]
- lambda is mostly EVEN in the error. Sum of lambda_k on a third of the groups, block 0 out: f .154, -f .070 (Q06); f .152, -f .144 (SM); f .136, -f .061 (Q17). The even part is 73, 97 and 72 %: that much of the forgetting of single groups does not come from missing signal: an error that AMPLIFIES what the cut removes makes the model forget too.
  This is F5 seen from the other side: the network treats any error at its input as noise and falls back on the prior. 
- The linear part does carry more lambda than its energy in the logit frame (56, 77, 45 % for 33, 30, 26 % of the energy; Q06, SM, Q17, block 0 out), and in the final-state frame 38 % on SM. Not a law.
- Moved errors, assembled, forget as well: L = .356 of 1.145 (Q06), .834 of 1.975 (SM), .258 of .943 (Q17). Free error is not "the N".
- WHAT SURVIVES of (ii), kind by kind. Joint of one kind of cut, linear part taken out at every site (map fitted on the clean stream):
  | L, real -> R only | Q06 | SM | Q17 | N, real -> R only | Q06 | SM | Q17 |
  |---|---|---|---|---|---|---|---|
  | MLP cuts | .067 -> .016 | .364 -> .156 | .065 -> .006 | | .706 -> .743 | .942 -> 1.596 | .872 -> .743 |
  | attention cuts | .483 -> .041 | .283 -> .056 | .269 -> .025 | | .646 -> .332 | .515 -> .355 | .554 -> .205 |
  L falls by 57 to 92 % in six cases of six. For MLP cuts N does not follow (that is F3 of the brief, reproduced without a refit); for attention N falls by 31 to 63 % too, so the linear part is not "L only".
  T alone does not make that L: it gives .69, .69, .45 of it for MLP and .22, .18, .14 for attention. So the linear part is NECESSARY to the assembled forgetting, not sufficient. Exploratory: this table was not predicted.
  With both kinds together: L .923 -> .651, 1.039 -> 1.927, .819 -> .163: no rule.

## 4. Is N the free part? No, and it is not additive
| N (nats, 4 windows) | Q06 | SM | Q17 |
|---|---|---|---|
| N of the joint, real | .849 | .954 | .903 |
| sum of N of the single groups, real (joint over it) | 1.381 (.61) | 1.624 (.59) | 1.199 (.75) |
| sum of the MOVED singles' loss (over N of the joint) | .623 (.73) | .791 (.83) | .505 (.56) |
| N of the joint of moved errors (over the sum of their N) | .789 (1.30) | 1.141 (1.48) | .686 (1.39) |
| moved errors, joint loss over sum of losses | 1.84 | 2.50 | 1.87 |
- Conjecture (i) asked N_joint = sum of moved singles within 15 %: .73, .83, .56. REFUTED. Real or moved, N does not add: the real N is SUB-additive, the N of moved errors SUPER-additive.
  The theorem behind "additive" (amplitude-independent gains) does not hold at this amplitude: moved errors assembled cost 1.84 to 2.50 times their sum.
- Why the closed form raises N (.89 to .94; .97 to 1.20) is not a change of price: the unrepaired model's N-error priced at the repaired model's lambda gives .76 and .84, below. So the repair does write new error (or uncovers it). My prediction G REFUTED.
  Read at lambda = 0 the picture is less clean than theory5's: Q06 .889 -> .812 (a fall), SM .857 -> .975 (a rise). "The closed form takes back L only" is right in sum, its N side depends on the convention.
- Fisher energy of the error, before and after repair: 3.07 -> 2.16 (Q06), 2.75 -> 2.76 (SM). On SM the closed form REPLACES a third of the error by as much new error pointing elsewhere (cosine .85); the loss falls because it points less towards the prior.
- Taking each group's linear part out with a map fitted on the CLEAN stream makes the assembled model worse: 1.77 -> 2.07 (Q06), 1.99 -> 5.75 (SM); on Q17 it helps, 1.72 -> .99. Part of what looks linear and tied is the damping of errors that come from upstream; a refit must be fitted on the compressed stream, block after block (which the recipe does). My prediction H fails on Q06 and SM, holds on Q17.

## 5. Repair and the tied fraction, group by group
theory2/pair_*.npy (one group cut, next `down` refit) against tau (theory4b/readable):
| | Spearman(tau, L2 share repaired) | Spearman(tau, KL share repaired) | Spearman(L2 share, KL share) | loss-weighted KL share |
|---|---|---|---|---|
| Q06 attention | .62 | .42 | .50 | .22 (A0: .35) |
| Q06 MLP | .11 | .39 | -.04 | .02 |
| SM attention | .69 | .25 | .09 | .05 |
| SM MLP | .48 | .13 | -.22 | .02 |
tau predicts what is repaired in ENERGY for attention (half true) and not what is repaired in LOSS. Away from A0, a refit of one group gives back 2 to 5 % of its loss: the 15 to 38 % given back on the whole model is, like L, a property of the assembly.
Token share of the error (centred, unbiased, pairs of equal tokens): block 0 attention .74, .40, .66 (Q06, SM, Q17), median of the other attentions .14, .11, .11; MLP: block 0 .58, .98, .57, median of the others .19, .20, .19.
So "A0 is a fixed function of the token" holds on three models (tau and tt above the other attentions), and it is why A0 leaves the level rule: without its linear part it keeps .07 and .05 of its loss (Q06, Q17). On SM A0 is .002 nat and the term is empty. That line of the conjecture HOLDS, but SM's first MLP is even more tied to its token (.98), and nothing special happens there (c 2.2, repaired 5 %).

## 6. The global stage
- Not "always a third". Share of the loss just before the stage that remains, one code path (CR runs, 0.6B, 512 steps): .682, .725, .758, .814, .868 at 0.5, 0.75, 1.0, 1.5, 2.0 b/w (measured, on disk). It rises towards 1 as the damage falls. The apparent constant .67 to .77 comes from rates of 0.5 to 1.5 and from dividing by Z0, two steps earlier.
  Fitted on the five: final = Z / (1.12 + 0.18 Z). Elsewhere: Q17 .772 for .748 measured, Q06 zero-step .758 for .772; older recipes within 8 %. A projection on a fixed span (R9) of an error of fixed kind would give a constant; along the rate it is not constant (the kind of error changes with the rate too, so R9 itself is not refuted).
- Not a few thousand numbers: 544,768 scales and 64,512 norm values on Q06, for a loss read on tokens that are deterministic functions of the text. N is not noise in the statistical sense: that is why tuning can reach part of it.
- Not shrinkage. Learned gains have mean log -0.002 to 0.005 and sd .02 to .035; Spearman with the least-squares gain of the same channel .01 and .02; putting those least-squares gains in the model (closed form, no gradient) takes KL from 1.046 to 1.950. So the L2-optimal scale of each group, in this form (target: the original output on the original stream), is ruinous.
- Not post-processing. Best offset, gain and offset, full linear map of the final state (held out): 9, 10, 19 % of the stage's gain. Even the linear map fitted on the tuned model's own states reaches 35 %. At least two thirds of the gain is made inside the body.
- What it does (Fisher energy): error after = .70 x error before + new error (new part .287 of 1.171), cosine .87; it moves the output by 25 % of the error's energy. Along the line from start to end (10 windows): s = .5 takes 83 % of the gain, s = 1.5 loses .04, s = -1 costs 3.3 nat.
  The same relative moves shuffled among the channels, clipped at 10 %, cost .38 nat (unclipped 12.2: a few large moves landing on the wrong channels). So the moves are not small for the network; the gain (.37) is what is left of an aligned gain of about twice that and a cost of the same size as a random move's (reading, one draw).
- The ratio is NOT derived. Refuted here: shrinkage (gains), confidence (theory5), linear post-processing. What is left is a balance between what the scales can align and what moving them costs, and a held-out loss that stops falling (CN_s0: .788 of the start at 512 steps, .760 at 2,048), so the budget of steps is not the main limit.
  The measurement that would tell: run the stage with a random half, quarter and eighth of the scales trainable, at 1.0 and at 2.0 b/w (no code change beyond a mask, about 6 min of GPU a run). Share returned growing with the count: it is degrees of freedom. Flat: a few directions do it, and they can be looked for.
- On Q17 at zero steps (blind repeat of the readout test): offset, gains, full linear map of the final state give -4, -4, +2 % of the loss, where the stage gives 25 %.
- "N only": the second pair (Q17 with its tuned model saved) did not exist when this was written. CN_s0 at twice the positions: L .137 -> .118, N .879 -> .597, as theory5.

## 7. Predictions against measures
| | predicted | measured | |
|---|---|---|---|
| A | sum of moved over N of the joint .50 to .85 (partly known before) | .73, .83, .56 | holds; refutes the conjecture's (i) |
| B | sum of L of the singles under 6 % of S, joint over 50 % | 3.2, 2.5, 2.1 %; joint 52, 52, 48 % | holds, Q17's joint a hair under |
| C | 1 + alpha in 1.2 to 1.5; both terms over 15 %; -f over f in .8 to 1.2 outside block 0 | 1.39, 1.36, 1.41; both over 15 %; .89, .89, .90 | holds |
| D | c of the residual over 1.3; Spearman(c, tau) under .5 | 1.58, 1.70, 1.78; -.07, -.30, .00 | holds |
| E | Spearman(tau, repaired share) .2 to .7 | L2: .62 .11 .69 .48; KL: .42 .39 .25 .13 | two of eight outside, below |
| G | N after repair = old noise repriced, within 10 % | .76 for .94, .84 for 1.20 | REFUTED |
| H | linear part removed at every site: L falls by half, N within 20 % | holds on Q17 only | REFUTED on two of three |
| I | linear map of the final state under 50 % of the stage's gain, gains under 25 % | 19 %, 10 % | holds |
| J | the stage as a projection within 25 % | .69 for 1 | MISSED (31 % off) |
| K | output gains shrink (mean log under -0.02) | -0.002 to -0.001 for o, down | neither: no shrinkage at all |
| L | learned against least-squares gain, Spearman .1 to .5 | .01, .02 | MISSED, below |
| M | least-squares gains take back 5 to 40 % | they cost .90 nat | MISSED; mechanism dead |
| N | fourth family, given its Z0: final = Z0 / (1.12 + .18 Z0) within 6 % | not read | open |
| P | A0's token share over .5 on both Qwen, others' median under .3 | .74, .66; medians .11 to .20; SM .40 over .11 | holds |
| Q | Spearman(c, token share) under .5 | .48, .37 (Q17, not predicted: .45) | holds, barely |
| R | T carries 60 % of lambda with 20 to 40 % of the energy; same price per unit | 56 %, 45 %; price 1.12, 1.06 | first half MISSED, second holds |
| S | attention joint, real over sign in place, over 1.4; MLP joint .75 to 1.15 | 1.95, 2.67; .86, .99 | holds |
| T | s = .5: 70 to 85 % of the gain; s = 1.5 within .03; s = -1 costs .35 to .8 | 83 %; .043; 3.3 | first holds, two MISSED |
| U | same moves permuted cost .02 to .15 | 12.2 nat; moves clipped at 10 %: .38 | MISSED |
| V | Q17 as the two others (T and R within 25 %; .5 to .85; N joint over sum N .5 to .7) | 1.72, 1.78; .56; .75 | two hold, the third MISSED |

## 8. The level (question d)
| 1.0 b/w | S - A0 (map) | after the closed forms: N | L | N / (S - A0) | KL / (S - A0) |
|---|---|---|---|---|---|
| Q06 (`down` alone) | 1.195 | .917 | .324 | .77 | 1.04 |
| SM (`down` alone) | 1.522 | 1.152 | .541 | .76 | 1.11 |
| Q17 (all closed forms, zero step) | 1.025 | .860 | .165 | .84 | 1.00 |
S - A0 predicts N better than the sum of the free parts does: N over the sum of the moved singles is 1.47, 1.46, 1.70. A0 drops for the reason the conjecture gives (its loss is its linear part); nothing else in the rule comes from tied and free.
0.94 does not come out. It is N's share (.76 to .84, a joint N below the sum because errors saturate and part of them is damped) plus what is left of L (.16 to .36, which depends on how many closed forms are applied): two measured numbers whose sum is steadier than either. Three points, read after the fact.

## 9. What the theory is this morning (ten lines)
1. A group's loss is c k E s: energy times a price read on the original model. Assumption: small error; it holds for single groups. [measured, derived for k]
2. c = 1 + alpha + beta: the error is larger where its own token is sensitive (.4), and it is coherent between positions (.3 to .4). It is the same for the part a refit can see and the part it cannot. [derived identity, measured on three models]
3. One group forgets almost nothing (2 to 3 % of its loss). Forgetting is produced by the assembly, and an error of the opposite sign produces three quarters or more of it: it is the network's answer to error, not the absence of what was cut. [measured]
4. The assembled forgetting needs the linear part of the errors: take it out and L falls by 57 to 92 % within each kind of cut. The linear part alone does not make it. [measured, exploratory]
5. The rest N of the assembly is .6 to .75 of the sum of the singles' N; the same errors moved add up to 1.3 to 1.5 times their sum. No additivity in either case. [measured]
6. The first block's attention is the one group whose error is a fixed linear function of its token, whose loss is that part, and which a closed form can give back. It leaves the level rule for that reason. [derived for the first block, measured on two Qwen]
7. Level: Z0 = .94 (S - A0): fitted, blind once. Not derived.
8. The global stage is a move of a few per cent of 609,280 scales, made inside the body; it is neither shrinkage, nor temperature, nor any linear map of the output; it leaves .68 to .87 of the loss, more when the damage is smaller.
9. Quantizability of a model: energy E s per group, sensitivity k, and whether the first block's attention is the whole stream. tau per group is not a fourth number: it adds nothing to the price and ranks poorly what is given back in loss.
10. The smallest true common statement: closed forms can only return what is a linear function of what is kept; at the assembly that part is where forgetting comes from; everything else about the level is energy times price.

## 10. Limits
One coder seed, one rate for the splices, 1,024 positions, no error bars on them; medians over 56 to 64 groups are steadier than any single group. alpha and beta are defined at second order and read at full size: at that size the odd terms are 5 to 10 % (-f over f), much more for A0.
The linear part uses the stream after the group, not the kept neurons (which add .02 to .05 of R2, theory2). The map is fitted on the clean stream.
Group-by-group repair is one `down` only. The stage's anatomy rests on ONE pair of models (CN_s0, older recipe).

## 11. What remains to measure
1. Q17 with its tuned model saved (PREDICTION-global-split-q17.md): N only or not. 12 min of GPU, then theory5/recon.py and `post.py b pyth`.
2. The degrees-of-freedom test of section 6 (three short GPU runs): decides whether the ratio is set by the number of scales.
3. Section 3's table again with the linear map fitted on the compressed stream block after block, predicted this time, on Llama: L down by half or more, N within 20 % for MLP cuts.
4. Prediction N on the fourth family.

## 12. Prior art
The split of a site's error into the part affine in what is kept, corrected in closed form, and an "irreducible affine residual": published, CORP 2602.05243 (html, first 100,000 characters read by a summarising reader); it says it recovers module outputs, not task loss, and has no noise control. Ridge compensation after pruning: GRAIL 2602.23795; inherited error corrected on the pruned stream: CoPE 2612.14972 (abstract), CoreQ 2602.05902.
Local objectives misaligned with the global loss at low precision: "Understanding the Difficulty of Low-Precision PTQ" (ICLR 2025 workshop); activation error, not weight error, follows perplexity: 2605.30836 (search summaries only). Additive against multiplicative error in linear regression: 2510.18259 (same).
Structured change far worse than a random one of the same norm: 2610.39415, one model, seen in a search summary; its abstract does not say it, not checked.
Not found in seven searches (not exhaustive): the split of the excess price into own-token covariance and coherence between positions by a sign and a roll; that the refit-visible part and the rest carry the same price; that forgetting is even in the error; that L2-optimal channel gains ruin a model the KL stage improves.

## 13. Files
split.py (real, sign, moved, T, R; joints), an6.py, an7.py, an8.py; pairs.py; tok.py; recon6.py, post.py (transplant, readout, pyth); gains.py; line.py, line2.py; logs of the same names; PREDICT*.md, PREDICT.sha256. The large state files (fin_*, maps_*) are deleted; recon6.py and split.py rebuild them.

