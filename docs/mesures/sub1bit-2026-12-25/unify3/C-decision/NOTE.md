# Lead C. From the final gap to KL, top-1 and accuracy on a TARGET text: what closes, what does not, what it costs (lines 2 to 17 are the summary)
1. OBJECTS. A target is a law mu over (context, read position) and a readout of K candidates (K = 4 answer letters; K = the vocabulary for running text). z, zh in R^K the original's and the candidate's logits, p, ph their softmax, m the original's margin between its two best, f its density, flip = the best changed. K_mu = E KL(p||ph), TV_mu = E (1/2) sum |p - ph|, phi_mu = P(flip), Lam_mu = accuracy lost. MMLU is one such target, not a goal.
2. THEOREM (T1; first half PUBLISHED 2610.00694 eq. 6, the closed form of the ratio OURS as far as the audits go). For a small gap zh - z = s xi: phi = s f(0) E[X+ | m = 0], TV = (s/2) E sum p_i |xi_i - mean_p xi|, so phi / TV -> R_K, a number of the ORIGINAL on the target: R_2 = f(0) / E[sech^2(m/2)/2] for ANY noise law independent of the margin (a token-dependent scale cancels; R = 1 for a locally flat margin density), R_K = sqrt(2) f(0) / E sum p_i sqrt(1 - 2 p_i + sum p^2) for an isotropic Gaussian gap. *Computed*: R_4 = 1.147, 1.085, 1.060 on MMLU (4B, 8B, 14B originals alone) for 1.116, 1.080, 1.076 *measured* on the three AWQ arms; 1.475 on the 0.6B's running text for 1.51 and 1.55 on its two 4-bit arms.
3. SEALED S2, HOLDS: phi / TV over the four letters is in [.96, 1.12] on all 33 census arms of three sizes (AWQ 4 bits to IQ2, flips 6 to 58 %), where 100 phi / sqrt(K) runs from 25.7 to 55.5. The floor on agreement of the compass is a ceiling on the target's total variation.
4. THEOREM (T2; the calibrated case is the second mathematician's Theorem 6; the form without calibration OURS; KNOWN UNDER ANOTHER NAME: excess risk under a margin condition). If the coded readout carries no information on the truth beyond the original's, and the stake of a flip (P(best right) - P(second right)) is rho m near m = 0, then Lam = (rho/2) f(0) s^2 E[(X+)^2], hence Lam / phi^2 -> rho pi / (2 f(0)) for a Gaussian gap: two numbers of the original with labels. *Computed* post hoc: 1.04, 1.46, 1.90 for *measured* medians 1.06, 1.41, 2.02 (33 arms); accuracy from flips within .66 point in mean.
5. SO THE LINK CLOSES LIKE THIS (OBSERVATION plus T1, T2): on a target, agreement and accuracy of a candidate are functions of ONE number of the candidate read ON THAT TARGET (its total variation, or its flips) and of f(0), R_K, rho read on the original. The KL needs a second number and is NOT closed by pooled moments: two arms with the same (amplitude, noise) = (.49, .38) and (.50, .38) have K4 .622 and .543, flips 35.3 and 30.6 % (*computed*). M3's negative stands; I found no parametric law of the residual (it is additive, sd 1.75 logit a letter, plus a part proportional to the letter's own evidence, .15 to .28 of it).
6. WHAT OF THE TARGET IS READ ON THE ORIGINAL ALONE. The margins: SEALED S1a HOLDS, 71 % (median, 34 arms) of the between-subject variance of the flips of MMLU's 57 subjects from the subject's own margins and the arm's flip curve read on the 56 others. The token map on running text: SEALED S4a HOLDS, the candidates' spread in unembedding space over the squared norm of the final state ranks a token's noise size at .34 (median, 8 arms of the 0.6B; .40 without the norm; .49 for a map read on other coder families); a synthetic coder on the original halves the decision error (4.8 to 2.4 points; S4b, S4c miss their bands, not killed). NOT carried by the original: a subject's KL (S1b KILLED, median -.37), a subject's accuracy loss (S6 KILLED, .04).
7. TRANSFER, THEOREM (T4; KNOWN UNDER ANOTHER NAME: correlated response to selection, the breeder's equation). Under additive values, a budgeted choice made with a score lam_hat earns on the target the share r(lam_hat, lam_target) of what the target's own values earn: regret share 1 - r, and r multiplies along the chain predictor -> proxy text -> target. A law perfect on running text has regret 1 - r_text on the target.
8. WHY THE 4B PICK DID NOT TRANSFER (OBSERVATION, *computed* on dumps of September, sealed S3a, S3b HOLD, S3c just outside). Per 100 M weights moved to int4, MMLU prices o_proj .0124, down_proj by thirds .0006, .0270, .0079 nat of K4; the running-text singles price them .0060, .0180, .0053, .0189: r = -.80 over the four classes (bootstrap se .05). The pick took int4 out of the two classes the target prices highest. On the letters it kept MORE amplitude (.580 to .624: worth -9 % of K4, what running text showed) and added 8 % of residual; noise over amplitude .617 and .620, equal, hence equal flips: the null is a tie of two opposite moves.
9. r BEFORE ANY CANDIDATE IS RUN: COMPUTABLE, NOT TRUSTWORTHY AS IT STANDS (SEALED S8, then S9). Second-order price of a move at the original, v_j = (1/2) E Var_p(dz_j), K backward passes a prompt (KNOWN: Fisher metric, Gauss-Newton sensitivity). 0.6B, 192 single moves (3-bit rounding of one matrix), ARC-Challenge zero shot against running text: r = .23 (bootstrap se .04; .24 disattenuated; my band [.50, .95] missed from BELOW); S8b HOLDS, the middle third of down_proj weighs 3.3 times more on the task (95 % [2.3, 4.6]). Reliability of ONE question .34, of one window of 512 with 6 probes .46: the r OF THESE PRICES is known to +-.1 from about 30 questions and 4 windows (150 prompt passes and 28 window passes of the original). Line 10 says why that is not yet the r the theorem needs.
10. THE CRITERION IN MINIATURE (SEALED S9): MY PREDICTOR IS KILLED. Six assembled allocations of the 0.6B, half of the weights at 3 bits, 63 held-out ARC questions, 8 other windows. Choice by the target's second-order prices: K4 .247; by the running-text prices: .211 (paired difference +.036, se .034; flips 46 against 37 %); three random draws .26, .33, .34; everything rounded .76. The claimed 20 % advantage is excluded at 2.3 se. On running text the running-text choice wins by 27 % (S9b HOLDS). The running-text price left ranks the six target K4 at Spearman 1.00, the target's own price at .77 (S9d misses), and the target price of its own choice is 2.2 times too low. So a second-order price of a K = 4 readout at the ORIGINAL does not choose at 3 bits, and on this model and menu the running-text prices served the task at least as well as the task's own. A diagnostic after the fact (S10): with one third of the depth rounded alone the price is already off by depth, .55, .91, 1.76 times on the task and 1.58, 1.67, .86 on running text, while the MEASURED shares of the three thirds are close on the two texts (.27, .42, .31 and .29, .32, .38): the price vectors exaggerate the difference between the texts.
11. SAMPLE SIZE (formula, checked on 12 pairs within 10 %). To resolve a relative difference r of the KL between two candidates at z standard errors: n = z^2 CV^2 c (1 - rho^2) / r^2, CV the spread of the per-item KL (1.4 to 1.8 at 2 bits on the 4B, 3 to 4 for AWQ), c = 4/3, rho = 1 - (d / phi)^2 / 2, d the discordance of answers between the two. *Computed*: 140 to 2,100 questions for 8 % at 2 se over 12 pairs; for the pick against the sealed file 1,233, the total variation 1,435, flips 5,400, accuracy 18,900 (more than the census). SEALED S5 FAILS as written (CV 1.73 for [1.9, 2.5]): I fed it the wrong discordance.
12. KILLED ALSO: S7 (my conjecture "writers lose amplitude, readers make the residual"): restoring gate_proj, up_proj, q_proj at int4 RAISES the residual (+1, +6, +12 %) and the amplitude; no type owns the residual.
13. FOR THE COMPASS. f(targets, existing, KL, top-1): the target enters through four numbers of the original (f(0), R_K, rho, the margin law) for the DECISION link, which is closed; and through the vector of what each move is worth there for the CHOICE, which is open. Two facts of tonight are not reconciled: MEASURED gains on the 4B disagree between running text and MMLU (r = -.8, four classes, two families), and on the 0.6B the running-text prices chose as well on ARC as anything (S9, 63 questions). The KL objective and the agreement floor are two functionals: total variation carries the floor, and a contraction of the logits moves the first alone.
14. FOR THE CRITERION. Still no. Nothing here predicts a candidate's damage on a target without running it, and the one cheap target-specific score I built (second order at the original, 290 passes for a menu of 192) lost to the running-text price on its own target. What stays: (i) the regret of a proxy has the closed form 1 - r (T4), with r the correlation of TRUE values, to be read on measured or anchor-tangent values, not on second-order prices at the original; (ii) the decision link costs nothing; (iii) the size of a direct measurement is a formula, and on a one-position readout it is 1,200 prompts a pair against two windows of running text: the room for a predictor is on task targets.
15. PREDICTIONS: 22 lines in four files hashed before the arrays (22:08, 22:18, 22:22, 22:30): held 10, missed their band without being killed 6, killed 6 (S1b, S6, S7a, S7b, S9a, S9c). The table is section 10.
16. FIRST EXPERIMENT (0 dollar, Mac, no download; section 11): read the TRUE r on the 0.6B. From the all-3-bit model restore one class at a time (7 types x 3 thirds of depth): 21 coded passes on the 1,100 ARC questions and on 16 windows; r between the two texts' measured gains, bootstrapped. Frozen before: three price vectors (second order at the original, tangent at the assembled anchor, running-text singles) and which of them tracks the measured gains on the target. It decides between the 4B's r = -.8 and S9's transfer, and says whether an anchor-tangent price repairs what S9 killed.

Labels: IDENTITY, THEOREM (proof below), APPROXIMATION, OBSERVATION, CONJECTURE; OURS, PUBLISHED (identifier), KNOWN UNDER ANOTHER NAME. Numbers: *measured* (a run of the lab), *computed* (my scripts on arrays on disk or on my own passes), *estimated*. I read no paper: every reference is taken from `priorart/C-decisions.md` and the notes, with their caveats. Mathematician of lead C, 2026-12-28, from 22:00.

---

## 0. What was read and run

Read: COMMON.md; SYNTHESIS.md (first 110 lines); DOSSIER.md; M3/NOTE.md in full; `encoder-law/B/NOTE.md` sections 5, 9 to 12; `priorart/C-decisions.md`; journal points 222, 223, 252, 253; the tables `encoder-law/B/d/{ladread,mmlu_square,mmlu_margin,sqrt4b}.txt`; `tetra4b/full/{PICKS.json,table.csv}`, `full-reading.txt`, `t7/mmlupair.txt`, `LINES.md`. Not read: M1, M2, CRIT, the second reader's report beyond the journal's account of it, any other lead of unify3.
Run, CPU, nice 10, 2 threads, scripts in `code/`, outputs in `out/`:
- On dumps (seconds each): `s_mmlu.py`, `s3.py`, `s7.py`, `posthoc_mmlu.py`, `posthoc2.py` to `posthoc5.py`, `positions.py`, `generic.py`, `explore_thin.py`.
- With the ORIGINAL Qwen3-0.6B-Base under the lock `unify3/CPU-MODEL`: `s4_pass.py` (two forward passes, 8 windows of 512, 18 s), `s8_pass.py` (58 ARC prompts with 4 backward passes each, 8 windows of 512 with 6 probes each, 273 s). With rounded weights computed on the fly from the original: `s9_pass.py` (seven forward passes on about 4,000 tokens of ARC and 8 windows of 512, 315 s) and `s10_pass.py` (four more, 163 s). The two slots were held by other leads for most of an hour; S9 waited 45 minutes and S10 twenty.
- No GPU, no download, the WikiText-2 test split never read. ARC-Challenge's test file was on disk (HF cache).
Deviation from the letter of the rules: S8 and S9 each use two texts of at most 4,096 tokens (8 windows of 512 of running text and about 4,000 tokens of ARC prompts) in one model load, where the rule says 8 windows of 512. The load was under the lock, 2 threads, nice 10, memory free above 70 %.

## 1. The exact functionals (question 1)

Target: mu, readout S of K candidates, z and zh in R^K at each item t, delta = zh - z, A(z) = log sum exp z.

**I0. IDENTITY (KNOWN: Bregman divergence of the log-partition function; three-point identity).**
`KL(p || ph) = A(zh) - A(z) - <p, delta> = int_0^1 (1 - u) Var_(p_u)(delta) du`, `p_u = softmax(z + u delta)`.
For any intermediate logits y, q = softmax(y): `KL(p || ph) = KL(p || q) + KL(q || ph) + <q - p, zh - y>`.
With y = alpha z: the KL is the cost of a contraction (computable on the original alone), the divergence from the contracted original, and a cross term. With y the logits of an anchor model and zh those of a candidate, it is the second reader's split (slope, cost of the step). Nothing new.

**Agreement and accuracy (definitions).** `phi = P(argmax zh != argmax z)`; `Lam = P(argmax z = y) - P(argmax zh = y)`, y the truth. Exact identity (elementary; in print as 2606.19558 eq. 1): `Lam = E[1{flip} (1{y = best of z} - 1{y = best of zh})]`. So K_mu and phi_mu are functionals of the joint law of (z, zh) under mu, and Lam_mu of the joint law of (z, zh, y).

**T1. THEOREM (flips, total variation and their ratio at small gap).**
Hypotheses. (H1) m has a density f on [0, inf), continuous at 0. (H2) delta = s xi, and the law of xi given z depends on m continuously at m = 0, with X = xi_second - xi_best having a dominated tail. (H3) three candidates within eps of each other have probability o(eps).
(a) `phi = s f(0) E[X+ | m = 0] + o(s)`.
(b) `TV = (s/2) E sum_i p_i |xi_i - mean_p xi| + O(s^2)`.
(c) `K = (s^2/2) E Var_p(xi) + O(s^3)`.
(d) K = 2, X symmetric and independent of m: `phi / TV -> R_2 = f(0) / E[k(m)]`, `k(m) = sech^2(m/2) / 2`, a probability density on [0, inf). R_2 = 1 when f is constant where k has its mass (m under about 4). If X = g X0 with a scale g that varies from item to item independently of m, g cancels: the ratio does not see the heavy tail of the item scale. By (a) and (c), phi / sqrt(K) does: it carries E[g] / sqrt(E[g^2]) < 1.
(e) Any K, xi isotropic Gaussian: `phi / TV -> R_K = sqrt(2) f(0) / E sum_i p_i sqrt(1 - 2 p_i + sum_j p_j^2)`.
*Proof.* (a) Given (m, X) the best changes iff s X > m (H3 removes third candidates at this order). `phi = int f(m) P(X > m/s | m) dm = s int_0^inf f(s u) P(X > u | m = s u) du`, and dominated convergence gives `s f(0) int_0^inf P(X > u | m = 0) du`. (b) The derivative of the softmax: `ph_i - p_i = s p_i (xi_i - mean_p xi) + O(s^2)`. (c) I0 at second order. (d) `ph_1 - p_1 = s p_1 p_2 X`, `p_1 p_2 = sech^2(m/2)/4`, so `TV = s E|X| E[sech^2(m/2)]/4` and `phi = s f(0) E|X| / 2`. With X = g X0 both carry E[g]. (e) `xi_i - mean_p xi` is Gaussian of variance `sigma^2 (1 - 2 p_i + sum p_j^2)`, `E|N(0, v)| = sqrt(2 v / pi)`; X is N(0, 2 sigma^2), `E X+ = sigma / sqrt(pi)`. []
Status. (a) is PUBLISHED (2610.00694 eq. 6, for a symmetric shift); (c) is the published square-root argument. The audit says that paper reports phi / TV as an observation (median 1.05) and runs an isotropic model on the dense distributions; whether it writes (d) and (e) I do not know. I label them OURS with that reserve.
What (a) and (c) say about the square root (question 1, "conditions"): `phi / sqrt(K) -> f(0) E[X+ | m = 0] / sqrt(E Var_p(xi) / 2)` holds along a SCALE FAMILY (the shape of the joint law of (m, xi) fixed, s moving). Between two candidates it holds when they differ by a scale only: allocations of one coder family on one text (the 4B's seven sets: exponent .42, journal). It fails across families through three numbers: the amplitude (a contraction adds KL, `(1 - alpha)^2 V / 2`, and no flip), the tail of the item scale (E[g] / sqrt(E[g^2])), and across texts through f(0) and the p-weights. The total variation is immune to the second and reads the first less.

**T2. THEOREM (accuracy lost is second order; no calibration needed).**
Stake of a flip at z from candidate i to j: `r_ij(z) = P(y = i | z) - P(y = j | z)`.
Hypotheses. (H4) given z, zh carries no further information on y. (H5) between the two leaders, `r = rho m + o(m)` as m -> 0. H5 holds when P(y = . | z) is differentiable in z and symmetric under the exchange of the two leaders (then r is odd in the signed margin). Calibration at temperature tau is the case rho = 1/(2 tau) for K = 2.
Then `Lam = (rho / 2) f(0) s^2 E[(X+)^2 | m = 0] + o(s^2)`, and with T1 (a): `Lam / phi^2 -> rho E[(X+)^2] / (2 f(0) (E X+)^2) = rho pi / (2 f(0))` for a Gaussian X, times `E[g^2] / (E g)^2` for an item scale g.
*Proof.* By H4, `Lam = E[1{flip} r(z)]`; by H5 and (a)'s change of variable, `int_0^(s X+) f(m) rho m dm = rho f(0) s^2 (X+)^2 / 2`. For a centred Gaussian of variance v, `E[(X+)^2] = v/2`, `(E X+)^2 = v / (2 pi)`. []
Status. The calibrated case and its test (exponent 1.90 on 29 dumps) are the second mathematician's. Added here: calibration is not needed, a slope of the stake is; that slope is read on the original with labels; the constant follows. The argument is the classical one for the excess risk of a plug-in rule under a margin condition.

**What is a legitimate reduction (the brief's list).**
- Per-item scale mixtures: legitimate for phi / TV (they cancel, T1 d), not for phi / sqrt(K). On running text the item scale is real and heavy (M3; here the top tenth of positions carries .56 to .60 of the 4B's KL, *computed*, `out/positions.txt`).
- Dependence of the noise on the margin: T1 needs continuity at m = 0 only. Away from zero it is not small on a task readout: the flip rate at margins over 6 logits is 7.5 to 13.6 % on the 2-bit 4B arms (second mathematician), which no Gaussian of the pooled size gives.
- Geometry of the unembedding: section 4 (T3).
- Pooled (alpha, b, Sigma): not legitimate (M3; confirmed in section 3).

## 2. The decision link on a target: checks (all *computed* from *measured* logits; `out/s_mmlu.txt`, `out/posthoc2.txt`, `out/posthoc5.txt`, `out/generic.txt`)

Census dumps: 14,042 MMLU questions, four letter logits, originals Qwen3-4B, 8B, 14B, 34 arms of which two are the same file (the sealed 4B under two names), so 33.

| size | f(0) | R_2 | R_4 | AWQ arm, phi / TV4 measured | rho | rho pi / (2 f(0)) | Lam / phi^2 measured, median (min, max) | arms |
|---|---|---|---|---|---|---|---|---|
| 4B | .188 | 1.323 | 1.147 | 1.116 | .124 | 1.04 | 1.06 (.89, 1.31) | 21 |
| 8B | .134 | 1.230 | 1.085 | 1.080 | .125 | 1.46 | 1.41 (1.36, 1.52) | 8 |
| 14B | .127 | 1.209 | 1.060 | 1.076 | .153 | 1.90 | 2.02 (1.86, 2.11) | 4 |

- f(0) = share of margins under .5 logit, divided by .5. rho = slope through the origin of (original right) - (second letter right) on margins under 3 logits. Both from the f16 dump and the answers only.
- **phi / TV4, sealed S2.** All 33 arms in [.962, 1.116]. 2-bit arms 1.00 to 1.10 on the 4B, 1.01 to 1.05 on the 8B, .96 to 1.02 on the 14B; no 2-bit arm above its size's AWQ arm (S2c). 100 phi / sqrt(K4): 25.7 (14B AWQ) to 55.5 (4B IQ2), a ratio of 2.16. S2b as sealed used R_2: the AWQ arms sit at .84, .88, .89 of it (band [.75, 1.00], held). R_4, computed after the scoring, is within 3 % of the three AWQ arms with no fitted number.
- **Accuracy.** `Lam = c0 phi^2`, c0 = rho pi / (2 f(0)) of the size: mean absolute error .66 point over 33 arms, median relative error 5 %, worst +4.3 points on IQ2 (flips 58 %, far outside any small-gap regime). From TV4 instead of flips (phi = .85 R_2 TV4): 1.10 points, 8 %. POST HOC as a constant: I had seen the 29 ratios of `mmlu_square.txt` before deriving it. Why the temperature version of the second mathematician was a factor 2 off: with four letters and a miscalibrated original the stake's slope is .124, not 1/(2 x 2.46) = .203.
- A nonparametric check of H4 and H5: `Lam` against `mean of [flip curve by margin bin] x [stake by bin]`: ratio 1.01 (.83 to 1.11) on the 4B, .99 (.91, 1.11) on the 8B, .90 (.82, 1.07) on the 14B. The sealed files and two AWQ arms sit at .82 to .90: there a flip costs 10 to 18 % less than the stake says, so H4 fails a little (the coded readout knows something of the truth that the four original logits do not say).
- Where the flips go (4B sealed): 64 % to the original's second letter, 25 % to the third, 11 % to the fourth; the original was right on 49 % of the flipped questions, the new letter on 25 %.

**Large K (the coordinator's question: what survives).** 0.6B, running text, readout = the original's four best tokens of the vocabulary, eight ladder arms, 8,192 positions (`out/generic.txt`, B).
- T1 survives: R_4 of the original = 1.475 (f(0) = .60, three to four times MMLU's); measured phi / TV 1.51 (GPTQ 4 bits) and 1.55 (rounding 4 bits), then 1.36, 1.33, 1.28, 1.29, 1.23, 1.24 as the damage grows (flips 32 to 54 %). The limit is right; the finite-gap fall is 20 %, against 5 % on MMLU.
- T2 survives in order of magnitude: constant from the original and the next tokens .66 (1,024 tokens, so +-.1); measured Lam / phi^2 = .73, .56, .42, .47, .55, .50, .57, .56.
- What does not survive. (i) The regime: the four best tokens are noise-dominated (noise over amplitude .7 to 4.3, M3), the letters signal-dominated (.3 to .85); so the amplitude is half of the story on a task and a detail on running text. (ii) Escapes outside any fixed candidate set (second mathematician). (iii) The candidates change with the token, so the readout's gain A_t does (section 4); on a task it is one number. (iv) Cost: every position of running text is an item; a task gives one item a prompt (section 7).

## 3. No closure in pooled moments on a task readout, and what a move does there (OBSERVATION, post hoc; `out/posthoc2.txt`, `posthoc3.txt`, `posthoc4.txt`, `s7.txt`, `explore_thin.txt`)

Pooled fit of M3: `C zh = alpha C z + (letter intercept) + eps`, `n = sqrt(E|eps|^2 / E|C z - mean|^2)`. 4B, the q5 family (one Tetra file; one type, or part of it, restored at int4), census:

| arm | K4 | alpha | n | flips % |
|---|---|---|---|---|
| base (q5) | .6240 | .443 | .375 | 35.65 |
| down_proj 0-11 at int4 | .6221 | .487 | .378 | 35.33 |
| down_proj 12-23 | .5431 | .504 | .379 | 30.55 |
| down_proj 24-35 | .6003 | .438 | .373 | 35.25 |
| o_proj, all | .5770 | .485 | .383 | 32.87 |
| down_proj, all | .4989 | .550 | .377 | 29.44 |
| o_proj and down_proj | .4460 | .582 | .370 | 27.03 |

- **(alpha, n) is not sufficient**: rows 2 and 3 have (.487, .378) and (.504, .379), and K4 .622 against .543, flips 35.3 against 30.6. The pooled amplitude is weighted by the questions of large spread, which do not flip; per margin bin the amplitude kept is .385 to .40 (row 2) and .43 to .44 (row 3).
- **Every type restored at int4 raises the amplitude; none lowers the residual.** Six writer moves above: n in [.370, .383], alpha from .44 to .58. On the 2,280-question dumps (S7, sealed, KILLED): gate_proj +.057 of alpha and +1.3 % of n; up_proj +.123 and +6.0 %; q_proj +.076 and +11.9 %; k_proj +.020 and -2.5 %; o_proj +.044 and +2.2 %; down_proj +.103 and +.4 %. My conjecture that the residual belongs to the readers is dead. What the numbers do say: the residual of the letters is not a sum of per-matrix noises (restoring a sixth of the matrices never removes its share); it behaves like a quantity already saturated at 2 bits. Trained row scales are the one thing on disk that lowers it (M3: -12 to -21 %).
- **A one-number account of a writer move** (the base arm plus the change of amplitude along the clean pattern, residual untouched) gives flips within 1 point and K4 within 5 % on four of the six moves (o_proj: 32.8 for 32.9; down 12-23: 31.5 for 30.6; down all: 28.7 for 29.4; both: 26.9 for 27.0), and fails on down 0-11 (32.7 for 35.3: amplitude restored on questions that were not going to flip). It is an account, not a closure.
- **Exploration of a parametric residual.** Letter minus the original's lowest letter, coded against original: the residual has an additive part of sd 1.75 logit (2-bit 4B and 8B; 1.25 on the 14B, 1.10 on 8B AWQ) and a part proportional to the letter's own evidence, sd .15 to .28 of it (.07 on AWQ). A per-letter thinning alone does not fit. I stop there: no minimal parametric object for the KL on a task readout. The minimal object that works is nonparametric and cheap to state: the candidate's flip curve by margin and its mean KL, read on the target.

## 4. What must be known about the target, and what the original alone gives (question 2)

**The margin law (S1, sealed).** For each arm, the flip rate of subject s predicted by the arm's flip curve by margin bin on the 56 other subjects, averaged over the ORIGINAL's margins on s. Share of the between-subject variance of the flips explained, binomial noise removed: median .71 over 34 arms (min .39 on IQ2, max .85); 4B .39 to .81, 8B .66 to .85, 14B .71 to .81. S1a HOLDS (band .60). The same for the per-question KL: median -.37, worse than the pooled mean on 28 arms of 34. S1b KILLED. Reading: the flips of a new text of the same readout are two thirds a matter of its margins; its KL is not, because a KL is large where a large margin is lost, and which large margins are lost is the text's own.
**What is left after the margins is partly a property of the text, not of the coder** (post hoc, `out/posthoc_mmlu.txt`): the subjects' excess flips after the margin correction are rank-correlated between coders: .31 to .58 between AWQ and Tetra-type arms of one size, .54 to .90 inside the Tetra lineage, .24 to .50 with IQ2, and .40 to .64 between sizes for the same coder. The sd of that excess is 16 to 40 % of a subject's flips. So a target has a fragility map that another coder's run, or another size's, reads in part. The same statement as M3's token map on running text, one level up.
**The stake and f(0), R_K**: original with labels; section 2.

**T3. The token map from the original alone (S4, sealed; one pass of the original 0.6B).**
IDENTITY (PUBLISHED: 2609.11716 eq. 6; M3 3.2): `zh_t = cos(theta_t) z_t + sin(theta_t) P_(S_t) u_t`, u_t the unit direction of the gap orthogonal to the final state, `P_S = sqrt(n) C U_S diag(Gamma)`.
COROLLARY (elementary, OURS as a reading). If u_t is uniform on the sphere of the complement of the state, `E|eps_t|^2 = sin^2(theta_t) (n/(n-1)) |C U_(S_t) diag(Gamma) (1 - hh')|_F^2`, about `sin^2(theta_t) A_t` with `A_t = |C U_(S_t) diag(Gamma)|_F^2`, the spread of the token's candidates in unembedding space. For an absolute gap of one size, `sin^2(theta_t)` goes as `B_t = 1/|h_(N,t)|^2`. A_t and B_t cost one pass of the original. For a FIXED answer set A_t is one number: on a task the item map reduces to the angle, on running text the candidates' geometry adds a second source of spread.
*Measured* (`out/s4_read.txt`; 1,024 tokens, the eight ladder arms; my pass reproduces the ladder's original logits to 1e-4):

| map | Spearman with the arm's residual energy, median (min) | four-token change, mean absolute error, points |
|---|---|---|
| one size | | 4.81 |
| A_t B_t (original, one pass) | .337 (.275) | 3.82 |
| A_t alone | .398 (.316) | 4.42 |
| B_t alone | .119 (.018) | |
| clean spread of the four logits | .133 (.000) | |
| synthetic coder on the original (isotropic vector of norm .3 of each group's output; one more pass) | .257 (.215) | 2.39 |
| other coder families' residual energy (M3's P2) | .490 (.421) | 1.38 |
| the arm's own residual energy, random direction | | 2.34 |

S4a HOLDS (.25 asked). S4b misses (.257 for .30, kill .15). S4c misses (ratio .795 for .65, kill .90); the synthetic coder would have passed (.498). So: the step M3 left open is half done. A map of the original alone exists and ranks as well as two thirds of what a foreign coder's run gives; as a noise model for decisions the synthetic coder halves the error and the foreign coders still do better. The isotropy assumption is false in level (the real gap has 2.6 to 5.6 times the readout gain of the signal on the four best tokens, M3), which is why the map ranks and does not calibrate.
**The answer subspace of a task.** For K letters it is the span of the K - 1 centred rows through the final norm. I could not measure anything in it: no hidden state of the 4B is on disk, and on the 0.6B I only took its Fisher form (section 6). What the dumps say: on the letters the state points at the answer far more than a gap does (M3), and a move's effect is an amplitude, not a noise (section 3).

## 5. Transfer between texts (question 3)

**T4. THEOREM (correlated response to selection; KNOWN UNDER ANOTHER NAME: the breeder's equation for indirect selection).**
Items j (matrices, moves) with costs c_j; on text mu a selection x in {0,1}^J is worth `sum_j v_j^mu x_j` (additivity is the hypothesis); density `lam_j^mu = v_j^mu / c_j`. A rule selects by a score lam_hat at a budget. Its gain on mu over the mean feasible selection is `G_mu(x) = C Cov_c(x, lam^mu)`, Cov under the cost-weighted law of j, C the total cost. If the regression of lam^mu on lam_hat is linear, `Cov(x, lam^mu) = r(lam_hat, lam^mu) sd(lam^mu) Cov(x, lam_hat) / sd(lam_hat)`, hence
`G_mu(x(lam_hat)) / G_mu(x(lam^mu)) = r(lam_hat, lam^mu)`: **the share kept is the correlation; the regret share is 1 - r.**
If the score's error is uncorrelated with the target's density given the proxy's, `r(lam_hat, lam^target) = r(lam_hat, lam^proxy) r(lam^proxy, lam^target)`.
*Proof.* x is a function of lam_hat; write `lam^mu = a + b lam_hat + e` with e uncorrelated with functions of lam_hat; `Cov(x, lam^mu) = b Cov(x, lam_hat)`, `b = r sd(lam^mu)/sd(lam_hat)`; divide by the same expression for the score lam^mu itself. The product rule is the vanishing of a partial correlation. []
Consequences. (i) A predictor of running-text damage, however exact, has regret 1 - r_text on a target; the three failed attempts were scored at r_text = 1. (ii) r_text is a property of (model, proxy, target, menu), not of the law. (iii) Additivity is where it can break: on MMLU the sum of the thirds' gains is .85 of the gain of all down_proj and (o) + (down) is .97 of (o and down) (S3a, sealed, HOLDS; the first by .001).

**The 4B pick (journal 222, 223) re-read** (`out/s3.txt`; S3 sealed before the three thirds' dumps and the singles were read).
Gains of K4 on MMLU, q5 family, September's census dumps (paired se): down 0-11 .0019 (.0056), 12-23 .0808 (.0046), 24-35 .0237 (.0011), all down .1251 (.0065), all o_proj .0470 (.0041), both .1780 (.0069). Running text, the 4B job's singles (each group alone, Tetra against int4, 32 validation windows): o_proj (blocks 1 to 35) .0220, down thirds .0539, .0159, .0563.

| class | MMLU, nat of K4 per 100 M weights moved to int4 | running text, nat per 100 M weights |
|---|---|---|
| o_proj | .0124 | .0060 |
| down_proj 0-11 | .0006 | .0180 |
| down_proj 12-23 | .0270 | .0053 |
| down_proj 24-35 | .0079 | .0189 |

- r = -.80 over the four classes; bootstrap over questions and windows: se .049, 95 % [-.88, -.70]. S3b HOLDS: MMLU ranks the middle third first, running text ranks it last.
- The pick moved int4 from (36 o_proj, down 12-23) to (11 o_proj; down 0, 3-13, 25-34). MMLU's class accounting, scaled to the sealed family by the one move both families have (down 12-23: .0462 for .0808): +.045 nat, +10.3 % of K4 (S3c: band [-6, +10] missed by .3; not killed). *Measured*: -.0005 (se .0052). So September's dumps said the pick would LOSE on MMLU, and it tied.
- Where the tie comes from, on the letters (post hoc): sealed to pick, alpha .580 to .624, n .358 to .387, n / alpha .617 and .620. The amplitude alone, applied to the sealed file's logits, gives flips 25.85 % and K4 .397 (-9.3 %): the gain running text showed (-8.1 % in the served form) is there. The residual rose 8 % and took it back. Flips depend on n / alpha only (second mathematician's proposition 10), so they did not move.
- What I cannot say: which matrices carry the +8 % of residual (no single-type restoration lowers or explains a residual, section 3), and how much of the +10 % of the class accounting is undone by the choice of matrices inside a class (on running text that choice is worth 10.8 % against a random draw of the same counts, .2760 for .3093).
- Caveats. Two families (q5 on MMLU, the sealed family on running text); singles are groups alone in the original network, the MMLU gains are removals from the fully coded model; one running-text single is negative (down_proj 16, -.0136). Four classes. The sign and the order of the thirds do not depend on the scale factor.

**What the theory predicts on a task prompt, given a gap law fitted on running text.** In order of what I can defend:
1. Given the candidate's FLIPS or TV on the target, everything about decisions (T1, T2). That is not a transfer.
2. Given the candidate's flip curve by margin on ANOTHER text of the same readout, the flips of the target through the original's margins: 71 % of the between-text variance (S1a).
3. From running text to a task readout: nothing I can test with logits. The 4B has no logits on running text on disk, the 0.6B had no task dump until tonight. The second-order prices of section 6 are the only bridge I could build, and they say the two texts price the same moves with r = .23.

## 6. r before any candidate is run (the coordinator's second point; S8, sealed)

**Definition.** For a move j (replace matrix W_j by W_j + dW_j) the second-order price on a text, at the original, is `v_j = (1/2) E_t Var_(p_t)(dz_(t,j))`, `dz_(t,j) = <d z_t / d W_j, dW_j>` (I0 at second order; KNOWN: the Fisher metric of the readout, the Gauss-Newton sensitivity of HAWQ and GuidedQuant type). At an assembled anchor the price is slope plus cost of the step: `<q - p, dz> + (1/2) Var_q(dz)`, same passes. Cost: one forward and K backward passes a prompt for K answers; for the vocabulary, sign-and-sample probes (y drawn from p_t, random signs over positions; the squared gradient is unbiased for the sum of the variances), one backward a probe. No coded model.
**Run** (`out/s8_read.txt`): Qwen3-0.6B-Base, 192 moves (each matrix to its 3-bit rounding), ARC-Challenge zero shot (58 four-choice questions, 4,025 tokens, original's accuracy 55 %) and 8 windows of 512 of WikiText-2 validation with 6 probes each. 273 s on two CPU threads.
- **r = .225** (Spearman of the two densities over 192 moves; bootstrap over questions and windows se .044; Pearson of the logs .204). Split-half reliabilities, Spearman-Brown: ARC .968 (ONE question .34), running text .873 (ONE window .46). Disattenuated r = .244. S8a: I had sealed [.50, .95]; the value is BELOW the band (not the kill line, which was "at or above .97"). The texts differ more than I thought.
- By depth (S8b HOLDS): share of down_proj's price in the thirds of depth: ARC .46, .24, .30; running text .18, .07, .75. Middle third 3.3 times heavier on the task, 95 % [2.3, 4.6]. Every type shows the same tilt: the last third carries .29 to .75 of a type's price on running text and .08 to .30 on the task. By type: down_proj is .37 of the running-text price and .21 of the task's; k_proj .06 and .13.
- T4 on these prices (additive by construction): at the budget "half the weights left original", the running-text choice removes .403 of target price, the target's own .594, a random one .350: transfer .217 for r = .225.
**How many prompts make r known to +-.1.** `r_hat = r sqrt(rel_1 rel_2)`, `rel(n) = n rho_1 / (1 + (n - 1) rho_1)`; `n(rel) = rel (1 - rho_1) / ((1 - rel) rho_1)`. With rho_1 = .34 a question and .46 a window: reliability .90 from 17 questions and 10 windows; .94 and .78 from 30 questions and 4 windows, which puts the attenuation under .04 at r = .23 and the bootstrap se near .06. So **about 30 target prompts and 4 windows: 150 short prompt passes and 28 window passes of the original** for this menu. With MEASURED prices instead (the 4B's four classes, each a coded census): se of r .30, .19, .12, .07 at 250, 500, 1,000, 2,000 questions (`out/generic.txt`, C); the 71 measured running-text singles of the 4B have a reliability of .31 a window of 1,024 and need 20 windows for .90.
**What this r is and is not.** It is the correlation of second-order prices at the original. S9 (section 9) shows that it is NOT the correlation of the true values of assembled candidates on this model: the running-text prices ranked the assembled allocations' target KL better than the target's own prices. The 4B's -.80 is of measured gains on four classes, in two families; the 0.6B's +.23 is of computed prices on 192 moves; S9's verdict is of six assembled allocations on 63 questions. Three objects, three answers. The r that T4 needs is the first kind, measured.

## 7. The minimum measurement and its size (question 4)

No score of a candidate on a target that needs no run of the candidate on the target is supported by anything here. What exists: the price vector of section 6 (it ranks moves, it does not give a level), and the direct measurement, whose size is a formula.
**Formula (elementary; the coupling is OURS).** Two candidates A, B, per-item KL of spread sd_1 and mean K. Paired difference: `sd_pair = sd_1 sqrt(c (1 - rho^2))`, `rho = 1 - (d / phi)^2 / 2` (d the discordance of ANSWERS between A and B, phi their flips against the original: for Gaussian margin shifts of correlation rho, `d / phi = sqrt(2 (1 - rho))`), c = 2 for one item scale and 4/3 in the heavy-tail limit (`Var(g^2 (X_A^2 - X_B^2)) / Var(g^2 X^2) = 4 (1 - rho^2) E g^4 / (3 E g^4 - 1)`). Then `n = z^2 CV^2 c (1 - rho^2) / r^2` items resolve a relative KL difference r at z standard errors.
*Computed* on 12 pairs of census arms (`out/posthoc_mmlu.txt`, B): measured sd_pair / sd_1 against the formula at c = 4/3: .820/.802, .742/.650, .625/.665, .541/.585, .619/.651, 1.190/1.087, .280/.246, .651/.601, .751/.748, .698/.706, .491/.533, .773/.796. Within 10 % on 11 of 12.
Sealed S5 FAILS as written: I predicted CV = 1.9 to 2.5 for the sealed 4B from the journal's 14.4 %, which is the discordance of CORRECTNESS; the discordance of answers is 20.6 %, the formula then brackets CV in [1.43, 1.75], measured 1.73. An error of mine in feeding the formula, found after scoring.

| readout on MMLU, pair pick against sealed 4B | items for 8 % of KL (4 % of flips) at 2 se |
|---|---|
| four-letter KL | 1,233 |
| four-letter total variation | 1,435 |
| flips | 5,406 |
| accuracy | 18,917 (the census has 14,042) |

Over twelve pairs the KL needs 140 to 2,100 items; the TV, on nine of them, the same within 40 %; flips 3 to 12 times more; accuracy 5 to 42 times more. So a candidate's benchmark accuracy is best read as `c0 (R TV)^2` from about 1,200 paired prompts, not counted.
Running text, 4B (`out/positions.txt`): 550 to 2,100 POSITIONS for 8 % of the KL at 2 se between the sealed set and each of six others (design effect of windows .5 to 1.4): two to eight windows of 1,024 read at one position in four. A 5-shot MMLU prompt is one item for several hundred tokens: at equal resolution the target costs two orders of magnitude more tokens than running text. A prefix cache shared inside a subject would take back a factor near 5 (engineering, not measured).

## 8. What this changes for the compass and for the criterion

**Compass.** `f(targets, existing, KL, top-1) = optimum` splits in two at the target:
- the DECISION link (from the candidate's divergence on the target to its agreement and its accuracy there) is closed by T1 and T2 with numbers of the original; the floor on agreement is a ceiling on TV, a metric, so `|TV(M, A) - TV(M, B)| <= TV(A, B)`: two candidates that agree with each other have the same agreement with the original;
- the CHOICE needs what each move is worth on the target, and a proxy text is worth the share r of it (T4). That r is open: -.8 on the 4B's four classes by measured gains, and a transfer that looks complete on the 0.6B's assembled allocations (S9).
The KL and the floor are not redundant: a contraction moves the KL and no decision (M3), and on the letters every restoration to int4 moves the amplitude first (section 3). An objective that wants decisions should constrain TV (or flips), and let the KL choose among the feasible.
**Criterion.** "At a cost below a direct measurement, lower regret than simple rivals, on a model not used to build it": my lead does not turn today's no into a yes, and S9 adds a fourth failed attempt to the three.
1. Where to score: on the target. T4 gives the regret of any proxy as 1 - r of TRUE values.
2. The cheap target-specific object I proposed, second-order prices at the original (5 passes a prompt on 58 prompts, 290 passes for a menu of 192, where the plain sum of measured singles costs 192 coded passes), was below the measurement in passes and lost in regret: its choice was no better on its own target than the running-text prices' choice (section 9). Cheap and wrong.
3. What "direct measurement" costs is now a formula (section 7): on a one-position readout, 1,200 prompts a pair at 8 %. That is the bar a target-specific predictor has to pass, and it is two orders of magnitude above running text's.

## 9. S9: the criterion in miniature (sealed 22:30 before any coded pass; `out/s9_read.txt`)

Qwen3-0.6B-Base. Menu: each of 192 matrices at 3 bits (grouped rounding) or original; budget: half of the weights original. Scores frozen in `out/s8_prices.npz` before the passes: second-order prices at the original on 58 ARC questions (target) and on 8 windows (proxy). Allocations: T keeps original the matrices the target prices highest per weight, W those the running text prices highest, R1 to R3 random, ALL rounds everything. T and W keep 100 and 103 matrices, 61 in common. Measured on 63 HELD-OUT ARC-Challenge questions (four letters, zero shot; the original is right on 65 %) and on 8 other windows of 512.

| allocation | target price left | running-text price left | ARC: K4 (se) | TV4 | flips % | accuracy % | running text: KL (se) | top-1 changed % |
|---|---|---|---|---|---|---|---|---|
| T (target prices) | .111 | .326 | .247 (.027) | .265 | 46.0 | 50.8 | .416 (.025) | 31.9 |
| W (running-text prices) | .302 | .210 | .211 (.024) | .260 | 36.5 | 47.6 | .305 (.021) | 27.3 |
| R1 | .409 | .561 | .260 (.032) | .276 | 41.3 | 46.0 | .650 | 40.7 |
| R2 | .333 | .580 | .327 (.025) | .336 | 58.7 | 42.9 | .582 | 39.0 |
| R3 | .376 | .598 | .335 (.048) | .300 | 54.0 | 41.3 | .671 | 42.5 |
| ALL | .705 | .996 | .758 (.072) | .477 | 82.5 | 25.4 | 1.561 | 57.2 |

- **S9a KILLED.** On the target, T minus W: K4 +.036 (paired se .034), +17 % of K4(W); TV4 +.005 (se .024); flips +9.5 points. The line asked T under W by 20 %: that is excluded at 2.3 se. "T is worse than W" is 1.1 se and I do not claim it.
- **S9b HOLDS.** On running text W minus T: -.111 (se .011), -27 %.
- **S9c killed on its point estimate, uninformative.** Transfer of W to the target 1.6, bootstrap 95 % [-8.6, 10.3]: the denominator (random minus T, .060) is one standard error wide.
- **S9d misses.** Spearman over the six allocations between the target price left and the measured K4: .77 (asked .80, kill .50). The RUNNING-TEXT price left ranks the measured target K4 at 1.00 and the running-text KL at .94.
- Level. Measured K4 over target price left: 2.22 (T), .70 (W), .64, .98, .89 (random), 1.07 (ALL). The price is right for the whole and wrong in its split: it underprices by half what T left rounded (mostly late blocks, which the four-letter Fisher form at the original finds cheap) and overprices what W left rounded. Running text: KL over price 1.28, 1.45, 1.16, 1.00, 1.12, 1.57.
- Both priced choices beat the random draws on both texts (target .247 and .211 against .307 in mean; running text .416 and .305 against .634).

**Reading (post hoc; CONJECTURE).** At this damage (running-text KL .3 to 1.6 nat) the task damage of an ASSEMBLED model follows its generic damage. A Fisher form of rank K - 1 = 3 taken at the clean state prices a move by the part of its error that lands in the answer subspace of the clean state; once the stream is displaced by the other 90 rounded matrices, that subspace is not where the answer is read, and the error of the late blocks, which the vocabulary's form of rank in the thousands does price, comes back. If so, the object that fails is "second order at the ORIGINAL for a low-rank readout", not the idea of a price on the target; a price at the assembled anchor (slope plus cost of the step, same passes) is the natural repair and is untested. The alternative reading is that on this model and task the two texts simply agree (true r near 1), against the 4B's measured -.8: I cannot tell them apart with six allocations and 63 questions.

**S10, a diagnostic run after S9 was read (POST HOC, not sealed; `out/s10_read.txt`).** One third of the depth rounded at 3 bits (all seven types, blocks 0-8, 9-18 or 19-27), the rest original; same held-out questions and windows.

| rounded alone | target price | measured K4 (se) | ratio | running-text price | measured KL | ratio |
|---|---|---|---|---|---|---|
| blocks 0-8 | .304 | .168 (.023) | .55 | .225 | .355 | 1.58 |
| blocks 9-18 | .291 | .265 (.027) | .91 | .234 | .392 | 1.67 |
| blocks 19-27 | .110 | .194 (.020) | 1.76 | .537 | .463 | .86 |
| sum of the three | .705 | .626 | | .996 | 1.211 | |
| all rounded (S9) | .705 | .758 | 1.07 | .996 | 1.561 | 1.57 |

- The second-order price is already wrong by depth when one third is rounded alone, so the failure of S9 is not an interaction between early and late blocks: on the task the early third is overpriced (.55) and the late third underpriced (1.76); on running text it is the reverse (1.58, .86).
- The MEASURED depth profiles of the two texts are close: shares of the three thirds .27, .42, .31 on the task and .29, .32, .38 on running text; the prices said .43, .41, .16 and .23, .24, .54. So the two price vectors exaggerate the contrast between the texts, in opposite directions, and the r of .23 between them understates the true agreement of the texts on this model. What is left of S8b in the measured values has the same sign and a third of the size: the middle third weighs 1.3 times more on the task (.42 for .32), the last third .8 times.
- The thirds' damages add up to .83 of the joint damage on the task and .78 on running text: for this coder (rounding, a noise-type error) the joint is ABOVE the sum of the parts.
- Not separated here: the finite size of one matrix's 3-bit error against the interaction of the 63 matrices of a third. Single moves were not measured.

## 10. The sealed lines and their verdicts

`PREDICTIONS.md` sha256 0430b66d..., Mon Dec 28 22:08:04 CET 2026; `PREDICTIONS-2.md` 3034642e..., 22:18:09; `PREDICTIONS-3.md` 7c431ff6..., 22:22:06; `PREDICTIONS-4.md` a6355903..., 22:30:55. Hashes are local, with no outside stamp. Each file says what I had seen before writing it.

| line | statement | verdict | number | needs |
|---|---|---|---|---|
| S1a | a subject's flips from the original's margins, median share >= .60, kill .35 | HOLDS | .71 | dumps |
| S1b | same for the KL, >= .45, kill .20 | KILLED | -.37 | dumps |
| S2a | phi / TV4 in [.80, 1.30] on 80 % of arms, phi / sqrt(K4) spread >= 1.5 | HOLDS | [.96, 1.12] on 33 of 33; 2.16 | dumps |
| S2b | AWQ arms at .75 to 1.00 of R_2 | HOLDS | .84, .88, .89 | dumps |
| S2c | no 2-bit arm above its AWQ arm | HOLDS | 0 above | dumps |
| S3a | thirds add up, [.85, 1.25]; o and down add up, [.90, 1.30] | HOLDS, the first by .001 | .850, .967 | dumps |
| S3b | MMLU ranks the middle third of down_proj first | HOLDS | .0808 against .0237, .0019 | dumps |
| S3c | MMLU's accounting of the pick in [-6 %, +10 %], kill +15 | MISSES by .3 | +10.3 % | dumps |
| S4a | Spearman(A B, residual energy) median >= .25, each >= .15 | HOLDS | .337, min .275 | one pass of the original |
| S4b | synthetic coder, median >= .30, kill .15 | MISSES | .257 | one more pass |
| S4c | decision error with A B at most .65 of one size, kill .90 | MISSES | .795 | same |
| S5 | CV of the sealed 4B's per-question KL in [1.9, 2.5], kill [1.6, 2.8] | MISSES (my input was wrong) | 1.73 | dumps |
| S6 | per-subject accuracy loss, weighted correlation >= .45, kill .20 | KILLED | .04 | dumps |
| S7a | gate_proj and up_proj at int4 lower the residual by 5 % | KILLED | +1.3 %, +6.0 % | dumps |
| S7b | q_proj, k_proj move little | KILLED | q: alpha +.076, n +12 %; k: K4 -10.6 % | dumps |
| S7c | o_proj, down_proj: residual within 4 %, alpha up .03 (not blind) | HOLDS | +2.2 %, +.4 %; +.044, +.103 | dumps |
| S8a | r of second-order prices in [.50, .95], kill "disattenuated >= .97" | MISSES from below | .225 (.244) | original, gradients |
| S8b | middle third of down_proj 1.3 times heavier on the task, kill .9 | HOLDS | 3.29 [2.29, 4.59] | same |
| S9a | on the target, the target-priced choice beats the running-text-priced one by 20 % of K4 | KILLED | +17 % (se 16 %) the wrong way | six coded passes |
| S9b | on running text the order is the other one | HOLDS | -27 % (se 3 %) | same |
| S9c | transfer of the running-text choice to the target in [-.2, .6], kill above .85 | KILLED on the point estimate, interval uninformative | 1.6 [-8.6, 10.3] | same |
| S9d | target price left ranks the six K4, Spearman >= .80, kill .50 | MISSES | .77 (running-text price: 1.00) | same |

On S6: the pooled level is right (ratio 1.0, section 2); per subject the loss of 100 to 1,500 questions is mostly sampling noise and my line had no power. I did not compute a noise-corrected share. It is dead as written.

## 11. The experiment I would run first, and what it costs

**E-C1: read the TRUE r between a task and running text on the 0.6B, and find the price that tracks it.** Mac, 0 dollar, no download. (The coordinator asked for the form that runs here: this is it. ARC-Challenge's test file is on disk; MMLU is not.)
- Model: Qwen3-0.6B-Base (then SmolLM2-360M as the model nothing was built on). Target: the 1,100 four-choice ARC questions, zero shot, four letters, split in two halves. Proxy: 16 validation windows of 1,024.
- Measured values, as September's dumps did on the 4B: from the all-3-bit model, restore ONE class at a time to the original, a class being a type in a third of the depth (7 x 3 = 21 classes). 21 coded passes on both texts, one more for the base. Gain of a class = K4 (or TV4) of the base minus K4 with the class restored; the same in KL on running text.
- Frozen before the coded passes: (a) second-order prices at the original on each text (tonight's code); (b) tangent prices at the assembled all-3-bit anchor on each text (slope plus cost of the step; 5 passes a prompt of the ANCHOR); (c) running-text measured singles (each class alone in the original).
- Readings. r_true = correlation over the 21 classes of the two texts' measured gains per weight, bootstrap over questions and windows (the 4B's four classes gave se .05 at 14,042 questions and .12 at 1,000, so 21 classes at 550 questions should give about +-.1). Then the correlation of each price vector with the measured gains ON THE TARGET.
- Lines to freeze: r_true above .7 (S9's reading: the texts agree on this model) or under .3 (the 4B's reading); (b) tracks the target's measured gains at .7 or more where (a) stays under .5 (the repair of S9); a choice by (b) at a budget has a lower measured target K4 than a choice by the running-text prices, at 2 se, on the held-out half. Kill for the whole lead's proposal: (b) no better than (a).
- Cost: 22 coded passes x (1,100 short prompts, about 77,000 tokens, + 16 windows) on the 0.6B: under an hour of Mac GPU, a few hours on two CPU threads; the anchor's gradients on 550 prompts: minutes. Outside tonight's cap of 8 windows a load, so not run.
**Its 4B form** (not runnable on this Mac): tangent prices of the 71 single moves at the q5 anchor on 1,000 MMLU prompts, scored against the six census dumps of September that already exist; about 1 to 2 dollars on one card, no candidate run. I would run the 0.6B form first: S9 says the price may be wrong, and it is free to find out.

## 12. What does not hold

- **A score of a candidate on a target without running the candidate on it.** None. And the cheap price vector I proposed (second order at the original on the target) does not even choose: S9, section 9.
- **"r of second-order prices is the r of the choice."** No: the prices of the two texts correlate at .23 and the running-text prices ranked the assembled allocations on the task at 1.00 (six allocations).
- **"The KL on the target closes with amplitude and noise."** No (section 3). Nor with a per-letter thinning.
- **"The writers' error is an amplitude, the readers' is the residual."** Killed (S7).
- **"A subject's KL follows its margins."** Killed (S1b). The flips do (S1a).
- **"The token map is one over the squared norm of the state."** The norm adds nothing (B alone .12; A alone .40 against A B .34): the map is the candidates' geometry.
- **My band for r** ([.50, .95]): the value is .23.
- **T1 at finite gap on running text**: phi / TV falls from 1.5 to 1.2 as the flips go from 18 to 54 %. The limit is the theorem; the band is an observation.
- **T2's hypothesis H4**: a flip costs 10 to 18 % less than the stake says on the sealed files and on two AWQ arms.
- **The -.80** is four classes, two families, singles against removals. Its sign is safe, its size is not a constant. And S10 warns against reading it as a law: on the 0.6B the measured depth profiles of a task and of running text are close, with the middle third 1.3 times heavier on the task, not 5 times.
- **"The pick did not transfer"**: on the letters its amplitude gain did; a rise of the residual, which running text did not price, cancelled it. I do not know which matrices carry that rise.

## 13. What I could not check

- Anything on the 4B's hidden states, its answer subspace, or its logits on running text: not on disk.
- Why the target's second-order price fails on its own choice (2.2 times too low): finite size of one matrix's 3-bit error, or interaction between rounded matrices. S9 is one model, one coder, six allocations, 63 held-out questions; S10 is three more points and does not separate them. No price at an assembled anchor was computed.
- The true r between ARC and running text on the 0.6B (measured gains): the first experiment.
- Whether T1's closed forms are in 2610.00694 (not read).
- The accuracy constant on a task other than MMLU; S9's runs give it on 63 questions, which is too few.
- The fragility map of the subjects from the original alone (I showed it is shared between coders and sizes; I did not try to compute it without a coded run).
- A second draw of the probes of S8 (one seed), and the dependence of r on the coder that defines the moves (3-bit rounding only).
- Position 0 and block 0's attention are left as the ladder leaves them in S4; S8 and S9 leave block 0's attention original and do not restore position 0 (no assembled gap is carried by hand there).

Files: `NOTE.md`, `PREDICTIONS{,-2,-3,-4}.md` with `.sha256` and `.date`, `code/*.py`, `code/run_s{4,8,9,9b,9c,10}.sh`, `out/*.txt`, `out/s_mmlu.json`, `out/s4_original.npz`, `out/s8_prices.npz`, `out/s9_runs.npz`, `out/s10_runs.npz`. Nothing outside `unify3/C-decision/` was written, except the lock file taken and released.
