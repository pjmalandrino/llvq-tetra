# Part D, written after reading the four 0.6B models and before any SmolLM2 or 1.7B number of theory5. THE TWO-VARIABLE LAW.
Exact split with one lambda for the whole text: KL(p||q) = L(lambda) + rest, L read on the original, rest = KL(p_lambda||q). Seen on the 0.6B: untrained 1.102 + 0.869, after closed-form `down` 0.324 + 0.917;
CN_s0 0.136 + 0.879, after its global stage 0.118 + 0.583. So: the closed forms remove FORGETTING and leave the rest; the global stage removes the REST and leaves the forgetting.
Predictions, to be read on models not seen:
1. SmolLM2, splices -> closed-form down: the rest changes by less than 15 %; at least 80 % of the fall of the KL is in L(lambda).
2. Qwen3-1.7B, zero-step -> after its 512 global steps: at least 70 % of the fall of the KL is in the rest.
3. SmolLM2 zero-step -> after global (if the reconstruction can be read): the same 70 %.
Refuted for a line if the share is under one half.
4. Specificity: on every unrepaired model the unigram path takes at least twice the true KL that the pure temperature path takes.
