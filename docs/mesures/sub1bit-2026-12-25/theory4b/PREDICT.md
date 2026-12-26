# Predictions of theory4b (stream accounting), 2026-12-25
Read before writing: every note up to FINDINGS 120, all maps, Z0 of Q06 at 0.5, 1.0, 1.5 and of SM at 0.5, 1.0, E0 and SEQ* of both; my own profiles (prof.py, three
models) and joint paths (inject.py, Q06 and SM). NOT opened: any Z0 of the 1.7B, Z0_SM_b1.5, Z0_SM_b0.75, Z0_Q06_b0.75. SPOILED: the coordinator's message gave me
Llama's Z0 (1.391) before this file was written, so nothing said here on Llama's Z0 counts as a prediction.
Nothing on a compressed 1.7B (joint) has been read by me.

## A. Joint loss, no repair, Qwen3-1.7B at 1.0 b/w (coded splices, KL, windows of theory/common.py)
Two factors, equal on Q06 and SM: relative error of the final stream, joint over sum of singles, 0.716 and 0.722; KL per unit of that error, joint over singles, 1.84 and 1.74.
1. E0/S = 1.29, refuted outside 1.15 to 1.45. With S = 1.175 (map): E0 = 1.52 nat.
2. Joint error over sum of single errors: 0.72, refuted outside 0.62 to 0.82.
3. KL per unit of relative final error, joint over singles: 1.79, refuted outside 1.5 to 2.1.
4. By kind, KL: attention groups 1.9 (refuted under 1.5), MLP groups 1.0 (refuted above 1.25).
5. Mean stream cosine of fresh errors of two different blocks under 0.03 in absolute value, both kinds; cosine of the inherited error, passed through the ORIGINAL block,
   with the fresh frozen error between +0.05 and +0.20 (mean over sites after the first quarter).
6. All fresh errors injected as constants (frozen) lose at least 2 times what the compressed model loses.

## B. Zero-step loss (excess in nats, 20 validation windows)
Rule: Z0 = 0.93 (S - A0), groups that write the whole stream (share near 1) being counted by what later blocks cannot read: attention of block 0 on Qwen counts 0; the MLP of block 0 on
SM (share 1.0) counts K/(1+K) in place of K. 0.93 is a FIT on the five points read (0.96, 0.925, 0.92, 0.94, and SM 0.5 where the cap is needed), not derived.
This is close to law B of theory2; it is not an independent confirmation of the accounting if it holds.
| run | predicted | refuted outside 10 % |
|---|---|---|
| Qwen3-1.7B 1.0 | 0.95 | 0.86 to 1.05 |
| SM 1.5 | 0.82 | 0.74 to 0.90 |
| SM 0.75 | 1.79 | 1.61 to 1.97 |
| Q06 0.75 | 1.43 | 1.29 to 1.57 |

## C. Llama-3.2-1B, from its map alone
S 1.536 (first position restored), so E0 = 1.98 (1.77 to 2.23), attention doubling and MLP additive as above. Z0: spoiled (the rule gives 1.38; not counted).
