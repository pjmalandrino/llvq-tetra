## 8. Sealed predictions and their verdicts

Six files, hashed with `shasum -a 256` and dated with `date` before the arrays or runs that decide them; hashes are
local, not stamped outside. PREDICTIONS.md cb84c6a5 (22:06:23), -2 d3f4a7f1 (22:14:00), -3 e451f855 (22:53:10),
-4 1d0f36f6 (23:41:44), -5 0744f889 (23:44:26; its text says 23:46, the date file is right), -6 3c40ab9a (00:45:38, replication lines,
not blind to my CPU copy).

| line | what it said | read | verdict |
|---|---|---|---|
| B1 (disk, 4B) | a per-option transmission constant is not separated from the anchored plain sum (within 1 point) | 22.9 % against 1.85 %; Spearman .39 against .964 | FAILS: the closure is far worse |
| B2 (disk, 21 arms) | the rival wins; rival in [4, 12] %, closure in [10, 35] % | 12.8 and 24.0 | holds; the rival's clause missed by .8 |
| B3 a (CPU) | slope of ln(B_m/s_m) on the block index +.15, line [+.07, +.25] | -.0007 (0.6B), +.0065 (SmolLM2) | FAILS |
| B3 b | Spearman(B, s e^(.15 block)) - Spearman(B, s) >= .10 | +.09 against -.10 | holds by the letter, means nothing (both at zero) |
| B4 | KL(blocks 14..27 only)/KL(A) >= .80, plain share + .15 | .591; plain share .556 | FAILS |
| B5 | sigma x original beats the original on 60 % of 36 groups, net gain; premise a >= .10 | 42 %, net loss .27 nat; a = .114 | FAILS (premise holds) |
| S2-a | sum of block benefits / KL(A) in [.10, .45] | 1.09 | FAILS |
| S2-b | median B_l/s_l <= .35 | 1.33 | FAILS |
| S2-c | the energy closure ranks blocks better than the singles | .37 against .68 | FAILS |
| S2-d | half allocation in [.65, .81]; halves sum >= 1.15 KL(A) | .591; 1.128 | FAILS (by .01 and .02) |
| S2-e i | the gradient ranks best, Spearman >= .85 | .919; next best +.10 | HOLDS |
| S2-e ii, iii | angular closure >= plain sum + .10; angular >= energy | +.10, -.10, -.13 | hold by the letter, mean nothing |
| S2-f (SmolLM2) | at least two of the last four blocks restore under 25 % of their single KL | .58, .76, .79, .19 | FAILS its line; not refuted by its kill line |
| R1 (SmolLM2) | gradient >= .85 and single KL <= .40 | .945 and .021 | HOLDS |
| R2 | sum of block benefits / KL(A) in [.85, 1.35] | .625 | FAILS |
| R3 | attention's B_m/s_m at least 1.5 times the MLPs' | 1.58 against .29 | HOLDS |
| R4 | thinning of the MLPs: K0/sum >= 2.5, superposition in [1.2, 2.6]; whole thinned network under .15 nat | 4.33, 2.04, .014 | HOLDS |
| PREDICTIONS-3 (class test, first factor) | SUP/PS 1.08, 1.38, 1.50 x 4; K0/PS 1.0, 2.9, 3.3 x 4; C1 to C4 | the class test's table | OPEN there |
| PREDICTIONS-5 (classes, the joint) | J/PS .80 to 1.05; J/K0x in [.80, 1.20]; thinned network under .25 J; order of J/K0 | my CPU copy and the class test | CLASSCOPY |

Count: of 17 lines scored on the containers, 5 hold with content (B2, S2-e i, R1, R3, R4), 3 hold emptily, 9 fail;
on my copy of the class test the two files of class numbers fail. Every line that was derived from the energy
closure or from a first-order coherence fails. The lines that hold are about the gradient, the type effect and the
K0 instability.
