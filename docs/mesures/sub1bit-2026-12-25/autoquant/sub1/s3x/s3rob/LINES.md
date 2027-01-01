# LINES of the S3ROB arm, sealed by the main session before the build

Operator's go, 2026-12-31: "Envoie sur ça", on agent 2's kit `AutoQuant-S3x-Claude.zip` (kept whole in
`agent2-2026-12-31/AutoQuant-S3x-Claude/`, his `SHA256SUMS` all OK). Status: exploratory. One model, one seed, no training.
The table was developed by agent 2 on results already read (F included, through the stored arms). Nothing here is a
confirmation. The WikiText-2 test split and the AutoQuant confirmation lot stay closed; `eval_lots.py` refuses both.

**What is built.** One arm, `S3ROB`, seed 0, from `S3_ROBUST.json` (sha256 36a6b499...9272, a byte copy of his
`candidates/S3_ROBUST.json`), with the historic launcher `build/run_arm.sh`, the historic builder and its options, the
cap of 427,198,208 bits. Read on V20 (gate), F, C4 and the ARC subset by `build/eval_lots.py`, as HAND, S2, S3 and X were.

**Checked before the seal, no model pass on F.**
- His `verifier.py` replays the selection from his 308 prices: same table byte for byte (minimum fraction .9511701).
- The builder's `--account-only`: 427,143,296 bits, unused 54,912, .969894 b/w. Passes.
- The table differs from S3 on 20 groups (3 q+k, 10 v+o, 7 MLP), from S2 on 28, from S1 on 22. Last MLP: 2,280
  neurons, as S2, against 1,128 in S3. Value channels of block 27: 360, against 720 in S2.

**Lines, agent 2's, taken as he wrote them** (his `compare.py`, copied here and sealed; 44 windows of F and of C4,
paired, 4,000 resamplings, 95 % bracket):
- M1. KL(S3ROB) - KL(S3) on F: upper bound below 0.
- M2. Mean KL on F below .865651, the midpoint between S3 (.87749) and S2 (.85381).
- G1. Top-1 on F against S2: lower bound above -.50 point.
- G2. KL on C4 against S3: upper bound below +.020 nat.
- G3. Top-1 on C4 against S3: lower bound above -.50 point.
- "Prioritise a replication" if the five hold. Reported apart: upper bound of KL on F against S2 below 0.
- ARC: diagnostic only, no part in the decision.
The thresholds are his development choices. The earlier thresholds of the PR are untouched.

**Known before the build** (stored arms, `build/eval/`): KL on F HAND .94391, S2 .85381, S3 .87749; top-1 on F 56.85,
58.72, 57.96 %; top-1 on C4 39.00, 41.02, 41.67 %; KL on C4 1.78158, 1.56072, 1.55689.

**My forecasts, as odds, written before the build.**
- Mean KL on F: central .861, between .840 and .875. From S2's price (gain over HAND: S3 .138, S3ROB .219, S2 .274)
  and the realised shares read so far (S2 33 %, S3 48 %).
- M1 holds 55 %. M2 holds 50 %. Both 45 %.
- G1 holds 45 %. G2 holds 80 %. G3 holds 70 %. The five together 25 %.
- Upper bound against S2 below 0 (S3ROB beats S2): 8 %. S3ROB above S2 with a separated bracket: 45 %.
- Under the hand recipe on F, separated: 97 %.

**What these lines cannot say.**
- One seed; the bracket covers the windows only. Rebuild noise is unmeasured.
- F has now been read by seven arms, and the table was designed after six of them. A pass is a reason to replicate the
  whole selection on a second calibration draw, not a result.
- The table changes 20 groups against S3. A win cannot be credited to the last MLP alone.
- The selector did not open `R.npz`, but REP and S3's price come from runs whose own cost is not counted here.

**A correction of mine, taken from his report before this run.** "S2's price overstates by about three wherever it
was read" (point 424) was selective. The S3 arm realised 48 % [40, 56] of S2's predicted gain and the control arm X
105 %. The share is not a constant.
