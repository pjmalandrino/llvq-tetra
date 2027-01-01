# A-weights: the joint KL law V1 predicts for the six writer-only arms, sealed before I know any assembled value

Written 23:25 on 2026-12-28. I have not read `theory10/class/` nor any assembled result of the class test.
How obtained: `code/passv.py`, the ORIGINAL Qwen3-0.6B-Base only, CPU, 8 validation windows of 512 (the first 8 of
the duel's), KL on positions 1, 5, 9, ... of each window, one draw of the fresh term. Candidates exactly as
RECIPE.md (target = the sign code's clean error per MLP, median .43; MLPs of blocks 1 to 26). V1 as RECIPE.md 3.1
(map, intercept, residual and its covariance from L, W and the clean Gram; ridge .01), G the original group's
answer to the law's own gap. K0 = the clean errors carried by the original. No coded model was built or run.

| arm | V1: KL nat (se over 8 windows) | V1: top-1 agreement | K0: KL nat | K0 over V1 | final gap energy over the stream's, V1 |
|---|---|---|---|---|---|
| noise | 1.30 (.08) | .515 | 1.63 | 1.26 | .37 |
| rankA | 2.03 (.15) | .372 | 6.00 | 2.96 | .29 |
| del | 2.49 (.20) | .392 | 7.43 | 2.98 | .40 |
| prune | 3.04 (.15) | .293 | 8.67 | 2.85 | .53 |
| rank | 5.66 (.12) | .022 | 19.89 | 3.52 | .54 |
| sign | 6.09 (.28) | .146 | 10.71 | 1.76 | 2.27 |

WARNING on the regime, said before the result: at this level the law's own gap has .3 to 2.3 times the energy of
the stream, the top-1 agreement is under .52 everywhere, and V1 has never been scored there (its ten containers
had KL 1.2 to 3.2 with coded attention). Two of the six numbers (rank, sign) describe a model that no longer
predicts text.

Lines (the assembled joint on the experiment's own windows; mine are 8 windows, so levels carry a window noise of
about 6 to 8 %):
K1. The noise arm has the LOWEST joint KL of the six. KILL: it is not the lowest. My odds .80.
K2. The two highest joints are rank and sign. KILL: either is among the three lowest. Odds .55.
K3. Level: this V1 is within 25 % of the joint on at least 4 arms of 6. KILL: 3 or fewer. Odds .35 (within 15 %
    on 4 of 6: odds .20). If it fails on rank and sign only, the failure is of the regime, not of the class.
K4. K0 is too high by a factor of at least 1.6 on rankA, del, prune, rank; by less than 1.5 on noise.
    KILL: two of the five statements false. Odds .60.
K5. Top-1 agreement: noise above .40; rank under .15. KILL: either false. Odds .65.

What this table already says about the rivals, before any assembly. At EQUAL clean error energy in every MLP the
transport alone spans 1.6 to 19.9 nat over the six classes: the direction and the coherence of the clean error
decide, not its energy. So the sum of clean ENERGIES is not a rival at all, and the single-group KLs will already
rank the classes: C1 = 1.135 x their sum is the rival V1 has to beat, on the level of each arm.
My three conjectures J1 to J3 of RECIPE.md stand as sealed; J1's reading "noise highest ratio to K0" is what V1
itself gives here (.80 against .28 to .57), so J1 is not independent of V1.
