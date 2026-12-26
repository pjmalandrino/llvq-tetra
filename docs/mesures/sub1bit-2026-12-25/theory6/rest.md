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
| P | A0's token share over .5 on both Qwen, others' median under .3 | @@P@@ | @@P2@@ |
| Q | Spearman(c, token share) under .5 | .48, .37 | holds, barely on Q06 |
| R | T carries 60 % of lambda with 20 to 40 % of the energy; same price per unit | 56 %, 45 %; price 1.12, 1.06 | first half MISSED, second holds |
| S | attention joint, real over sign in place, over 1.4; MLP joint .75 to 1.15 | 1.95, 2.67; .86, .99 | holds |
| T | s = .5: 70 to 85 % of the gain; s = 1.5 within .03; s = -1 costs .35 to .8 | 83 %; .043; 3.3 | first holds, two MISSED |
| U | same moves permuted cost .02 to .15 | 12.2 nat; clipped at 10 %: @@U@@ | @@U2@@ |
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
9. Quantizability of a model: energy E s per group, sensitivity k, and whether the first block's attention is the whole stream. tau per group is not a fourth number: it adds nothing to the price and does not rank what is given back.
10. The smallest true common statement: closed forms can only return what is a linear function of what is kept; at the assembly that part is where forgetting comes from; everything else about the level is energy times price.

## 10. Limits
One coder seed, one rate for the splices, 1,024 positions, no error bars on them; medians over 56 to 64 groups are steadier than any single group. alpha and beta are defined at second order and read at full size: at that size the odd terms are 5 to 10 % (-f over f), much more for A0.
The linear part uses the stream after the group, not the kept neurons (which add .02 to .05 of R2, theory2). The map is fitted on the clean stream.
Group-by-group repair is one `down` only. The stage's anatomy rests on ONE pair of models (CN_s0, older recipe).

## 11. What remains to measure
1. Q17 with its tuned model saved (PREDICTION-global-split-q17.md): N only or not. 12 min of GPU, then theory5/recon.py and `post.py b pyth`.
2. The span test of section 6: decides whether the ratio is geometry or the 512 steps.
3. Section 3's table again with the linear map fitted on the compressed stream block after block, predicted this time, on Llama: L down by half or more, N within 20 % for MLP cuts.
4. Prediction N on the fourth family.

## 12. Prior art
The split of a site's error into the part affine in what is kept, corrected in closed form, and an "irreducible affine residual": published, CORP 2602.05243 (html, first 100,000 characters read by a summarising reader); it says it recovers module outputs, not task loss, and has no noise control. Ridge compensation after pruning: GRAIL 2602.23795; inherited error corrected on the pruned stream: CoPE 2612.14972 (abstract), CoreQ 2602.05902.
Local objectives misaligned with the global loss at low precision: "Understanding the Difficulty of Low-Precision PTQ" (ICLR 2025 workshop); activation error, not weight error, follows perplexity: 2605.30836 (search summaries only). Additive against multiplicative error in linear regression: 2510.18259 (same).
Structured change far worse than a random one of the same norm: 2610.39415, one model, seen in a search summary; its abstract does not say it, not checked.
Not found in eight searches (not exhaustive): the split of the excess price into own-token covariance and coherence between positions by a sign and a roll; that the refit-visible part and the rest carry the same price; that forgetting is even in the error; that L2-optimal channel gains ruin a model the KL stage improves.

## 13. Files
split.py (real, sign, moved, T, R; joints), an6.py, an7.py, an8.py; pairs.py; tok.py; recon6.py, post.py (transplant, readout, pyth); gains.py; line.py, line2.py; logs of the same names; PREDICT*.md, PREDICT.sha256. The state files (fin_*.npz, maps_*.pt) are deleted; recon6.py and split.py rebuild them.
