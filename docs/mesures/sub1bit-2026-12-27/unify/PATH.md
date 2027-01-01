# PATH: six experiments, by information per hour
Sun Dec 27 02:12:32 CET 2026. Costs are ESTIMATES built on the logs (145 to 270 s a prediction arm at 0.6B, point 168). All on the Mac, 0 dollar, unless flagged. Freeze and hash each file before the run.

| # | experiment | decides | kill line, fixed now | cost |
|---|---|---|---|---|
| 1 | **Token shuffle on the bench.** Every coded group alone, residual with its explained part removed, 8 windows. Displacements d, -d, d of another token, isotropic, at scales .25 and 1. Coders: rounding 3 and 4, GPTQ 3, one 1-bit container. Models: Qwen3-0.6B, then Danube or Pleias blind | U1, the only candidate that is a fact and not an accounting | dead if, on the second family's MLPs at 3 bits, shuffling takes back under half of the gap in ln p between d and isotropic; kappa dead if I2/t differs by over 25 % between coders at scale .25 | singles only. About 1 h a model |
| 2 | **Weighted Hessian under sequential grouped GPTQ.** 3 and 4 bits, Qwen3-1.7B and Llama-3.2-1B, two calibration seeds; ordinary against softmax weight for k and attention-averaged v. Score all positions, and positions beyond 64 | U4, the prescription | under 20 % gain at 3 bits on either model, either seed | about half a day. A rented L4 would cut it (a few dollars, to be approved). Read aespa and BoA first: 1 h, may cancel the novelty |
| 3 | **Offset and onset.** Rounding with a random grid offset per row (unbiased, 8 draws), S' at .02 and .1, on two models: joint over sum, t, c | the order-2 claim, and U2 | mean ratio over draws off 1 by more than .10 at S' .02, or interaction over source over .15 at t under .02 | joints plus singles at 2 levels; about 2 h |
| 4 | **What the blind draw misses.** On 4-bit and 3-bit rounding: joint, joint with the fresh part taken from another token, joint with a Gaussian one, and v4, all by window | whether v4's error IS the cross term (d). At 3 bits v4 is expected high while a blind draw should be low: one of the two readings is wrong | if the redraw is under 5 % at 4 bits, or if v4 minus redraw is not the same sign on both arms, gap 1 is not the level gap | about 1 h |
| 5 | **Second family, whole.** The model of experiment 1 not used for tuning, three GPTQ calibration seeds, six unsaturated arms, all laws frozen, 32 windows, errors by window | U3, and the seed question for everything | v4 over 15 % on two arms of six, or not better than F by 2 points paired: then publish the lam-free law and U1 only | about 4 h |
| 6 | **One 4B at 3 bits.** t, c, I2/t, loss by block | scope: small models only, or not | c over .9 in the middle third: the title says "small models or heavy damage" | needs a download (to be approved) and states on disk; half a day, or an L4 for a few dollars |
Stop rule: if 1 and 2 both die, there is no finding by 2027-01-04. Write the negative result: known recursion, a closure at about 10 %, and the reasons no block-level predictor can do better.
If 1 holds and 2 dies: a paper about how errors compose. If 2 holds and 1 dies: a short method note. If both hold: STATEMENT.md's statement, with 3 as its first figure.

## Waste, among what is planned or tempting
- Any new joint law or term. Eighteen forms have been tried.
- The duel against a predictor built from the recursion of 2608.08188 (rival/DUEL.md). The authors do not predict, so a win proves nothing.
- Its line V3 tonight: no arm under 2 bits is in the duel.
- 2-bit rounding and twin R: saturated. More 1-bit arms on the 0.6B: seen too often.
- A certificate; in-place ranking; a predictor of the assembly factor. All refuted.
- The sum of squared attention weights as the account of r2. Refuted at Spearman -.10.
- Chasing v4 from 7 to 5 % on the development arms: the window noise of a joint is 5 %.
- Reading energy or memory on more windows before the per-window errors of the laws are saved.
