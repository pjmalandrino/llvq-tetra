# DESIGN AMENDMENT 1: what changed from the drafts, and why

Written on 2026-12-30 before the seal. Where it differs from `DESIGN.md`, `COST.md` or `LINES-DRAFT.md`, this file and `LINES.md` win.

1. **Ambiguity.** The draft used a multiplier. A discrete knapsack need not have one that recovers its optimum. The rule is now a forced re-solve (rule A). The multiplier stays as rule B, and the two are compared.
2. **Noise of a decision.** Rule A uses the standard error of the price DIFFERENCE between the forced and the best allocation. It does not use the standard error of V* itself, which carries a common level that cancels.
3. **Recovery** is a non-inferiority test with a 3 % margin and three verdicts. The draft passed a noisy experiment.
4. **Two ways to win.** A tie at under half the selection cost is a win. S3 is judged that way. I added line A1b: S5 could win by (ii) through its first stage alone, so its exchanges get their own line.
5. **Bytes.** The draft's table charged 16 bits a row scale. `rtbits` charges 32. The accountant now matches it to the byte, and all budgets are recomputed. The draft's 218.4, 230.9 and 264.3 MB become 218,958,233, 230,891,520 and 264,581,120 B.
6. **Two categories.** Free, and production compatible. The draft's 264.3 MB is infeasible in the second, whose maximum is 255,549,440 B.
7. **Lots.** The drafts counted 256 validation chunks. The grid used by the earlier lots has 128 chunks of 2,048, and they read the first halves of all of them. The new lots are second halves. An audit then showed that 24 confirmation windows were already read by exploratory benches. They stay in, flagged, with a sign condition on the other 40.
8. **Bench form.** The draft said the older form would be printed beside (block 0's attention original, position 0 restored). It is dropped: it doubles the evaluation for a form nobody serves.
9. **Arms not coded**: pairwise prices, singles at the anchor, Fisher prices, inherited-error compensation, closed-form scales. The first experiment does not need them.
10. **First stage of the hybrid** is S3 and not S1, so that its cost can win.
11. **Costs** gain an amortized reading, for one more budget and for one more model.
12. **ARC** is a secondary reading on 300 questions already read by an earlier experiment.
13. **Seen before the seal.** The code check read coded models on the 4 DEV windows (train text): all Tetra 1.117 nat, all int4 rounded .294, one random half .773 (*measured*, `log/dev_cpu.txt`). The odds and numbers of `PREDICT.md` were written before and are not changed.
14. **The all-Tetra model predicted by the clean-map law reads 1.71 nat on those windows against 1.12 measured**, with a map fitted on 8 windows. The pilot fits on 16. This is known before the seal, and no odds moved.
