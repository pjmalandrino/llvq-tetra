# S3ROB with the local training: lines sealed before any measurement (main session, 2027-01-01)

Operator's word (2027-01-01, about 00:30): research phase, replications wait for the frozen method; use the Mac until
06:30, zero spend, test and confirmation closed; "S3ROB avec entrainement local: verifier si son avantage survit".

## What runs
1. `train/run_ref.sh`: the hand recipe with the Mac training (CH48_s0 and CH48_s0_g2048, point 194, built by
   rcompile_ch.sh) read on V20, F, C4, ARC. Names HANDT_s0 and HANDT_s0_g2048.
2. `train/run_train.sh S3ROB S3_ROBUST.json 0`: the S3ROB table (sha256 36a6b499...) built by `recipe_alloc.py` with
   `--steps0 128 --steps 192`, then `sink_global.py` for 2,048 steps on 2,048 windows, seed 0, then the four lots after
   each stage. Names S3ROB_s0 and S3ROB_s0_g2048 in `train/eval/`.
Lot F (validation chunks 20 to 63) is exploratory. Chunks 64 and after and the WikiText-2 test split stay closed.

## Known before the run (*measured*, journal points 377 to 426)
Untrained, F KL: HAND .94391, S2 .85381, S3ROB .84721. Trained on an L4 card (same step counts), F KL: HAND .6040,
S2 .5618, so S2 kept 47 % of its untrained gain. V20 perplexity: Mac HAND 20.277, L4 S2 19.498.

## Limits written before
- The Mac reference was built by rcompile_ch.sh and the arm by recipe_alloc.py; gate 28 showed the two agree at zero
  steps, not at these steps. S2 trained exists on the L4 only: any comparison to S2 is cross-device and indicative.
- One seed. The S3ROB table was designed after six arms were read on F.

## Lines
- T1 (the advantage over the hand recipe survives training). Paired on the 44 windows of F, KL(S3ROB_s0_g2048) minus
  KL(HANDT_s0_g2048): upper bound of the 95 % interval under zero. HOLDS or FAILS.
- T2 (at S2's level after training, indicative). Mean F KL of S3ROB_s0_g2048 at most .5718 (S2 on the L4 plus .010).
- T3 (beats trained S2, indicative, cross-device). Paired F KL against S2L4_s0_g2048: upper bound under zero.
- T4 (out of domain). Paired C4 KL against HANDT_s0_g2048: upper bound under zero.
- T5 (top-1). Paired F top-1 against HANDT_s0_g2048: lower bound above zero.
Reading: if T1 fails, the allocation gain does not survive this training and the search for a better untrained
allocation says nothing about the trained model. If T1 holds, the share kept is (HANDT - S3ROB) trained over .0967.

## My forecasts (main session)
- HANDT_s0_g2048 on F: KL .604, range [.590, .620] (the L4 value, device change small).
- S3ROB_s0_g2048 on F: KL .559, 80 % range [.540, .580]; share of the untrained gain kept 47 %, range [30 %, 65 %].
- V20 perplexity of S3ROB_s0_g2048: 19.6, range [19.3, 19.95].
- T1 holds 85 %. T2 holds 60 %. T3 holds 15 %. T4 holds 80 %. T5 holds 75 %.

## Disk
38 GB free at the seal. The block-stage recon of this arm (1.6 GB) may be deleted after reading; evaluations are kept.
