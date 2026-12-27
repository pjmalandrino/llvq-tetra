# REPLICATION: the minimal clean set, in order
Common rules. Hash and external timestamp before each assembled pass. 32 validation windows, per-window values of every joint and every law on disk. Primary unit: the model. Secondary: the coder seed. Never the group. Saturated arms (joint over .5 J) are plotted, not scored. No change to v3.py. Every table shows the 32-train-window assembly.

## 0. Repairs before any run (no compute)
Save per-window arrays. Save d_law and d_true summaries: cosine, energy ratio, by group. Correct "K0 = no memory" (TAUTOLOGY 12). Hash FORM-type lines.

## 1. The weighted Hessian under normal practice (highest value, clearest outcome)
- Models: Qwen3-1.7B and Llama-3.2-1B; Pleias-350m as the case of low mass. Coder: grouped GPTQ (128, zero point, damping .01, true sequential), 3 and 4 bits. Two calibration seeds.
- Arms: ordinary; position 0 excluded; position 0 weighted; softmax weight for k with attention-averaged v. The primary arm is the softmax one, since it has no constant to choose.
- Score: assembled KL, all positions and positions beyond 64. The second guards against an artefact of cut windows.
- Line: geometric gain at least 20 % at 3 bits on BOTH large models, each seed. Kill: under 20 % on either (the agent's own line).
- Before: read aespa and BoA. If they already do this, it is a confirmation, not a claim.

## 2. Is the excess over the sum a matter of damage level?
- Qwen3-0.6B, Pleias, one 4B if allowed. Rounding with groups of 128 and GPTQ; steps so that the sum runs from .02 to 2 nat.
- Line: at a sum of .1 nat, joint over sum within 1.0 +- .15 on all coders gives "damage level". A coder that departs by more than .3 at equal sum gives "format".

## 3. Memory on a second trained family
- Pleias-350m or Danube. Coders: rounding 4, rounding 3, grouped GPTQ 3 on MLP AND attention, one 1-bit container. Three seeds for the last two. Two common streams (from rounding 3 and from GPTQ 3).
- Frozen, MLP and attention apart, blocks from one third of depth on: relative spread of c between coders at most 10 %, and at most a third of the spread between groups. Probe against assembly: rms at most .04, and at most a quarter of the error under an isotropic stream.
- Stop: if attention fails on this family too, drop attention from the claim for good.

## 4. The law on unseen arms, with one term changed at a time
- Models: the family of 3, and SmolLM2 or Llama. Six unsaturated arms each, joints from .1 to 4 nat.
- Contestants, all frozen: sum, K0, v2, "added", v1, F, v3, v3 with the energy read (the primary), the train-window assembly.
- Lines: primary mean error at most 10 % and at most 15 % on 10 arms of 12. Memory supported if v3 beats "added" and v2 on both models, paired interval clear of zero. Fitted memory supported if it beats F by 3 points.
- Refuted if the mean is over 15 % on either model, or if F is as good: then write the lam-free law.

## 5. Only if 3 and 4 hold: size
One 4B at 3 bits, c and t by block. Line: c under .9 in the middle third. If not, the paper says "small models or heavy damage".

Order of cost, estimated: 1 and 2 are joints only. 3 is singles plus one pass an arm. 4 costs about 4 minutes an arm on the Mac at 0.6B by the logs (pred 145 to 270 s). I give no total: grouped sequential GPTQ is not written here.

## Three claims to drop from any write-up today
1. **"c and rho are coder-independent" for attention.** The disk says .041 against .050 beyond block 8.
2. **"v3 is the best law on ordinary quantizers".** Say "within 13 % on each, 9 % on average, on one model"; name F and K0 beside it.
3. **"The excess forgetting of trained MLPs is learned" and every sentence on what training adds.** One trained model, one draw of each twin, unmatched displacements, a reading corrected once already.
Next in line: the assembly factor as a concept, and the certificate.
