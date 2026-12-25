# What the container map of Llama-3.2-1B should show, written before it is run

Written 2026-12-25 at 16:00 CET, before any splice on this model. Model: unsloth/Llama-3.2-1B, revision
9535bd9b1d1dea6acafbdc4813b728796aeb28da (same weights as meta-llama's, sha256 of model.safetensors 68a2e4be76fa7094...),
16 blocks, hidden 2,048, MLP 8,192, 32 query heads on 8 key-value heads. Map: carto_any.py at 1.0 b/w asked, on one L4.
The rule comes from the two Qwen3 maps and from blocks 0 and 16 of SmolLM2-360M; the full SmolLM2 map is running
and has not been read.

1. MLP, body of the model (blocks 3 to 15): whole neurons win at least 12 blocks of 13, coded. Refuted at 10 or fewer,
   or if products win any of them by more than 2 paired standard errors.
2. MLP, exceptions: only in blocks 0 to 2; with the first position restored (the second pass of the job, blocks 0 to
   4), no container is ahead of neurons there by more than 2 standard errors.
3. Attention: products have the lower summed KL over the 16 blocks and win at least 11 of them against heads. Heads may
   win the last block (15), as on Qwen3.
4. Order of magnitude: the summed coded KL of the MLP in neurons is under 0.75 of the MLP in products over blocks 3 to
   15 (0.54 on the Qwen3 0.6B at this rate).
This model has no first-position start token in our windows; if its first-position state does not become a constant
(no S found), claims 1 and 3 still stand and claim 2 is void.
