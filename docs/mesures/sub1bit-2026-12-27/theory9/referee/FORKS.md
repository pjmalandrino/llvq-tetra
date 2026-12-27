# FORKS: what was tried, dropped, moved
Counts from the files; "estimated" where I had to judge.

## 1. Laws of the assembled damage tried in two days: 21 forms
- Before v1 (randvs/law.py): K0, scal, P, PN (= v1), B; then law2, law3 (randvs/NOTES section 3 and table of closures).  7
- synth: var.py A, An, S, J, Jn (5 forms on three 0.6B cells); v2 = A; v3 with modes m, f, 0 and "add".  5 + 3 new
- synth2: F (lam-free), K (surrogate), v3 with energy read.  3
- memory curves alone: c_N by n1, by n12, the tangent-kernel cT, c = n1^m, the kappa form.  not laws of the joint, 5 forms
Sum of the joint laws: 18; with the scalar sum and the 0.6B ratio as rivals, 20; with the train-window assembly, 21.
The predictor of the assembly factor: 3,304 subsets and 13 motivated forms on 30 arms, 27 of which share one attention coding (compose/NOTES.md). It failed when tested. That is what selection at this scale does, and the agent said it.

## 2. Frozen lines, tally (sub-lines grouped as the agents wrote them; my count, plus or minus 3)
| set | held | failed or missed | mixed |
|---|---|---|---|
| synth: A, M, V2, V3, certificate, D | 22 | 8 | 2 |
| synth2: PREDICT-0, lam, N, the four T arms, K, N2, R, PA, FA | 27 | 22 | 3 |
| derive: 28 predictions | 12 | 8 | 2, and 6 open when written |
| compose: A2, COMPOSE, KEY, BIAS | 10 | 7 | 0 |
| all | 71 | 45 | 7, and 6 open |
About six in ten hold. Failures are reported in the open. This is a healthy sign: there is no evidence of hidden losses.
Weak lines to discount: D13 (line 1.25 after 1.48 to 1.70 had been seen), PREDICT-A2 P1 (after the mass collapse was seen), E4 (.10 on medians), E3 (beat a sum already known to be far too low).

## 3. Choices that moved
- GPTQ arm: gate failed twice, then a hybrid. Decided before any memory reading or joint on it (DEVIATION-K, 22:31:47). Fair. But the hybrid is not "GPTQ", and it has the same attention as rounding.
- K5's line moved from 1.8 to 2.1 before reading, to keep the same margin. It failed anyway.
- Random twin: R dropped as chaotic, G added, 5 bits dropped, 2 bits and a container added. All after singles and before joints.
- "One curve" was the question of the night. After its refutation the headline became "same memory at a common displacement". That is a NEW claim found in the same data.
- "Training adds forgetting" (23:24) became "MLPs only" (00:14) after a split by kind.
- Point 155's sum 1.002 was to the symmetric KL; corrected in P162.
- Loading bug: F on four 1-bit arms, c_N, A and FA on one arm voided and rerun. The void run gave v3 1.47 against 1.07, so it was detectable. The bug can only hit a 1-bit kind loaded after a rounding kind, so F on the ordinary arms stands. One leftover: the checkpoint "c_N ranks .77 to .89" used void rows and was corrected in P167.
- The first swap script crashed (NameError, log/swap.log) before any reading. swap2 differs by its import only (diffed).

## 4. Order of freezing, checked against logs
- synth: PREDICT-D 20:32:10, meas_d.log 20:35:03; the hash is checked by the runner. PREDICT-V3 19:11:47; the first unread cell of v3_q.log prints 176 s into a run that ended at 357 s, 19:15:54, hence 19:12:53. Good by 66 seconds, with the job already running.
- synth2: each T and G file precedes its joint, by 38 to 170 s. PREDICT-lam was frozen about 35 s before the first lam printed, PREDICT-N while the 1-bit job was running, before its first memory line. Both orders are right.
- compose: PREDICT-A2 has time 23:02:19 and a1.log ended at 23:03:42, so it was written before a1 ended, not after it as it says. a2 started after. No harm.
- derive: the three files verify. The swap lines sit in FORM.md (23:08:47), which no hash covers.
- shasum: 24 of 24 in synth2, all in synth, 3 of 3 in derive, 4 of 4 in compose.
- Weakness: one machine, one account, agents that write both the clock and the hash. An outside referee will ask for an external timestamp. The repository already uses one (.ots).

## 5. How much of each headline can be selection
| headline | selection open to it | my reading |
|---|---|---|
| v3, 9.1 % on four ordinary arms | Form frozen before (v3.py has the same sha256 in synth and synth2). Not frozen: the choice of which mean to print and of "four arms" with a saturated one. Without 2 bits: 11.3 % (computed) | The level is honest. The rank "best law" is fragile: best on 7 of 15 subsets; F best on 4, K0 on 3, v1 on 1. State 9 to 11 %, not "best" |
| v3, 6.0 % blind on Danube | Form chosen on 2 models among about 15; frozen for this one. Arm set inherited | Little selection. Its weakness is size: one model, and the mirror gives most of the margin over v1. On the four kinds, 7.1 against 8.2 for the plain sum |
| same memory, .014 against .25 | Post hoc claim. Chosen after "one curve" died: among c, r, rho and new energy (4 quantities), 2 kinds of group, own, common or isotropic stream. The kind that works is MLP | The .25 is inflated by the first eight blocks. Fair number: .015 against .055 (blocks 9 on), or .014 against .047 left once a monotone curve in t is removed. The claim survives at 3 or 4 to 1. The 18 to 1 does not |
| GPTQ 2.276 to .680 | About 10 variants on three blocks, then ONE weight taken to the whole model and frozen. Same 4 windows for choice and test | Selection cannot make a factor 3.3 with a window interval 2.9 to 3.8. The risk is the baseline, not the choice |

## 6. What a clean replication needs
- v3: a new family, form and code untouched, six arms or more, none saturated (joint under .5 J), two of them calibrated, three coder seeds, 32 windows, all laws scored on the same table with F, "added" and the train-window assembly.
- Memory: three or more coders different on ATTENTION too, blocks 9 on scored apart, line in relative terms, two streams.
- GPTQ: see REPLICATION.md, experiment 1.
