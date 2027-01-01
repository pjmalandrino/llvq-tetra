# Equal error, opposite ranking: sealed predictions (2027-01-01, 01:23). Not run.

Two coders with the same clean error energy at every group (within 2 to 10 %, on the first window): the real one, and white Gaussian noise on the
original weights. .5 b/w container on the 16 windows of N/lot.json, then .970 container on the 16 of V/lot2.json. One noise draw.
Known: coder .5: sum of solos 2.128, joint 2.556, fixed 7.249. Coder .970: 1.424, .950, 2.935. Noise .5, ONE window: joint 2.65 (coder 2.15),
fixed 3.06, no response .40 (coder 1.03). No solo loss of the noise coder has been read, and nothing of it at .970.

| line | .5 | .970 | confidence .5 / .970 |
|---|---|---|---|
| D1. Sum of solos, noise minus coder: bracket below 0 | yes | yes | 80 / 70 % |
| D2. Joint loss, noise minus coder: bracket above 0 | yes | yes | 70 / 60 % |
| D3. (joint / sum of solos) of noise over that of the coder: bracket above 1.5 | yes | yes | 65 / 60 % |
| D4. Half dose, crossed networks: response effect R of the coder in [-1.5, -.7] at .5, below -.3 at .970; of the noise in [-.35, .2] | yes | yes | 65 / 55 % |
Rival 1, "near-additivity belongs to the network or to the size of the error": D3 at 1 (bracket covers 1, upper end under 1.3).
Rival 2, "the coder's errors are just better placed": D1 fails, noise dearer alone too.
The derivation is refuted if D3's upper end is under 1.3 on either container, or if R of the noise is under -.7.
If D1 and D2 hold: at equal clean error, an isolated price prefers noise and the assembled model prefers removal. Then S1 misprices any choice
between fewer structures and coarser rounding. It says nothing on the present menu, which only trades structure for structure.
Brackets: 4,000 resamplings of the 16 windows. Calibrated noise is not a real rounding coder.
