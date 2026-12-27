# DEVIATION-K, beside PREDICT-K.md (unchanged). Written before any memory reading on a GPTQ arm
1. The GPTQ gate failed twice on attention (A3, A26). The arm is the hybrid gptqh8: GPTQ on the MLPs, 3-bit rounding on attention.
2. The Hessians now include position 0, so the S of law K changes: (damped H)^-1 with position 0 in H. The surrogate is computed with that H (surr_h.py). No surrogate had been computed before.
3. K1, K2 are read on the 28 MLP groups only. K3, K4: v3 with lam replaced on the MLP groups only; attention keeps v3's own lam.
4. K5 is read on MLPs at the common displacement: rounding's MLP value is 1.82, so the line becomes over 2.1 (same margin, 1.8/1.55).
