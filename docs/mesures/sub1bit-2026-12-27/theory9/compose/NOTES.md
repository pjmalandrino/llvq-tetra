# theory9/compose: notes (2026-12-26 22:57 to 2026-12-27)
## Verdict
1. GPTQ paradox solved on this model: the damage is in the KEY OF POSITION 0, read by about half of the attention and counted as one token in 1,024 (measured, by intervention).
2. The ordinary Hessian is the wrong quadratic form for k and v. With tokens weighted by the attention they receive, the same coder beats rounding 4 to 8 times on the three groups tested.
3. Whole 0.6B at 3 bits: joint 2.276 (ordinary GPTQ), .680 (k and v recoded, position 0 weighted 1,024), 6.933 (rounding), 1.049 (rounding at 4 bits).
4. The reversal is not general: on Pleias-350m GPTQ beats rounding on all three groups. The wrong weight is general in form and costs where few tokens hold the attention.
5. Composition factor: 298 values on disk, .05 to over 5.9. It is not a property of a format.
6. Lost response raises transport and lowers the answer; the two offset best for least-squares codes (23 arms, correlations).
7. The two-constant predictor: +10 % on Qwen3-1.7B, +105 % on the sequential arm (failure announced), +229 % and +58 % on Pleias rounding, 2 of 7 within 25 % on the key arms. REFUTED as a tool.
8. My idea that the key of 0 also explains the bad composition of rounding is REFUTED (4.11 to 5.91 at 3 bits).
9. The constant part of the error is large in plain rounding and nearly absent in fitted codes. Removing it helps on 2 models of 3 at 4 bits, but no more than losing the same energy in any direction.
10. Composability is a diagnosis, not an objective.
## Limits
- One coder seed. My runs: 4 train windows, positions 1::4; se given is over windows. Block 0's attention never coded in my arms.
- Assemblies of the repair on one model, one bit rate, original-stream calibration, no refit. The softmax weight was run on three groups a model, not on a whole model.
- The predictor was chosen among 13 forms after a look at 3,304 feature subsets on 30 arms, 27 of which share one attention coding.
- The factors of the table come from benches that differ (4 or 8 windows, 1,024 or 2,048 positions read, block 0 in or out).
- post.log, account.log, a1rank.log, kn.log, sbias.log and the 0.6B rows of the bias test are post hoc.
## Not verified
- The source notes' figures (theory7a, theory7b, synth, synth2) were read from their files, not rerun. rtn3 and rtn4 on the 0.6B were rerun on other windows: factors 4.11 and 2.41 against 4.09 and 2.52.
- No paper was read for this. aespa, BoA, the attention-sink and massive-activation papers and bias correction are cited from memory.
- The argument that the balance point is the centroid condition is not proved.
- The cause of the high factor of rounding on the 0.6B (attention and MLP together) is not found.
## Next experiment (GPU, not run)
Attention-weighted GPTQ on the whole model. Arms: ordinary, position 0 weighted, softmax weight for k with attention-averaged v; each on the original stream and on the damaged stream. Qwen3-1.7B and Llama-3.2-1B, 3 and 4 bits, two calibration seeds, 8 validation windows, joints only.
Kill line: under 20 % gain on the joint over ordinary sequential GPTQ at 3 bits on either model. It decides whether the finding survives normal practice (damaged stream) and a model without q and k norms.
## Files
calc/: bench.py, a1.py, a2.py, a3.py (Pleias), a1rank.py, kn.py; table.py, table.csv, mktab.py; fitk.py, fitk2.py, feat.py, predict.py, account.py; prtn.py, recode.py, key.py, post.py, bias.py, sbias.py; their logs. calc/w/: attention recoded (regenerable). PREDICT-A2 is in calc/ with its hash; PREDICT-COMPOSE, PREDICT-KEY, PREDICT-BIAS here. DEVIATION.md.
