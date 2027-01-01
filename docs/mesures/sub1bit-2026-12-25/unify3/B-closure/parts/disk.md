## 5. Scores on disk (no run)

### 5.1 The size of what a scalar closure drops (disk/d1_terms.txt; block arrays of 25 arms, three models; *computed*)

Medians over blocks 5 to n - 3, pooled energies, position 0 out.

| arms | ghat/gam - 1 (coded transport) | Xh / Qc (clean error against the carried gap) | geff/gam - 1 (net) | e - 1 | X / (e Qc) |
|---|---|---|---|---|---|
| containers .5 b/w (0.6B, SmolLM2) | -.053, -.067 | -.02, -.26 | -.055, -.089 | -.31, -.46 | -.75, -.94 |
| GPTQ 3 bits (9 arms, 3 models) | +.036 to +.082 | -.32 to -.61 | -.013 to +.015 | -.13 to +.20 | -.10 to +.02 |
| rounding 3 bits (0.6B; SmolLM2) | +.102; +.008 | -.95; -1.18 | +.005; .000 | +.18; +.14 | -.07; +.04 |
| 4 bits and more (12 arms) | +.001 to +.048 | -.01 to -.29 | -.009 to +.002 | -.04 to +.04 | -.06 to .00 |

Reading. (i) For an additive coder the coded block's response has 4 to 10 % MORE energy a block than the original's
(the unexplained response n), and the clean error overlaps the carried gap by MINUS a third to the whole of its own
energy (the memory, 2 <eps, n>): two terms five to ten times their sum. The natural frame there is M2's: the source
is the error at the displaced stream (e within .2 of 1, X small). (ii) For a container the natural frame is the
other one: the transport loses 5 to 7 % a block and the clean error is nearly orthogonal to the carried gap; in M2's
frame the same arm shows an error of .54 to .69 of its clean energy and an overlap of -.75 to -.94 of it. The two
zeroth orders are two groupings of one identity; each makes the other's terms large. (iii) The net number geff is
within 1.5 % of the original block's gain on every additive arm and 5.5 and 8.9 % under it on the containers.

### 5.2 Path lengths (level sensitivity, theorem E1; same file)

sum_j w_j = 5.0 to 8.0 (Llama, four arms), 6.7 to 10.8 (0.6B), 8.9 to 12.3 (SmolLM2), 26 on the one saturated arm
(SmolLM2 rounding 3 bits, R = 1.2). sqrt(sum w_j^2) = 1.6 to 2.7. sum_l v_l^2 = .039 to .085, square root .20 to .29.
Hence, for 15 % on the KL: a COMMON relative error on the gains under 1.2 to 3.0 %; INDEPENDENT errors on the gains
under 5.6 to 9.4 % a block; a common error on the sources under 15 %, independent ones under 52 to 75 %; the readout
constant to 15 %. In the lost response of a container (net -.055 and -.089 a block for kappa near .45): a common
error of .05 on kappa is 5 to 9 % of level.

### 5.3 Class constants across the two models (sealed B2; disk/b2_cross.txt)

Closure SC (reference gains of the original, clean sources, the class's interaction rate read on the OTHER model) against
the plain sum times the class's constant read on the other model, 21 arms, mean absolute error of the joint KL:

| class (arms) | closure SC | rival | plain sum | K0 | v4 |
|---|---|---|---|---|---|
| containers (2) | 82.8 | 12.1 | 11.6 | 176.2 | 4.5 |
| GPTQ independent 3 bits (3) | 11.7 | 30.2 | 27.7 | 27.4 | 9.3 |
| GPTQ sequential 3 bits (4) | 5.2 | 13.5 | 11.7 | 24.7 | 9.3 |
| rounding 3 bits (2) | 72.0 | 12.0 | 56.5 | 21.7 | 5.6 |
| 4 bits and more (10) | 13.8 | 7.5 | 8.4 | 3.8 | 1.2 |
| all 21 | 24.0 | 12.8 | 16.7 | 29.3 | 4.6 |

B2 as sealed: "the rival wins, rival in [4, 12], closure in [10, 35]": the rival wins (12.8 for 24.0); its clause is
missed by .8. The closure is the better of the two on the seven GPTQ arms at 3 bits (8.0 for 20.7) and fails by a
factor 5 to 8 on containers and 3-bit rounding, where the KL per unit of gap energy is 6.3 to 8.1 nat instead of 3.

### 5.4 The 4B's seven allocations (sealed B1; disk/b1_4b.txt)

| predictor, one number read on the sealed set | error on the six others | Spearman over the seven | pairs ordered right |
|---|---|---|---|
| plain sum x .617 (the rival) | 1.85 % | .964 | 20 of 21 |
| ST1: Tetra candidates transmit (1 - .047) | 22.9 % | .393 | 13 of 21 |
| ST1b: int4 candidates transmit (1 - .025) | 14.4 % | .429 | |
| ST1c: every later group transmits the same, whatever its version | 1.88 % | .964 | 20 of 21 |

B1 as sealed ("not separated, within 1 point"): FAILS, and on the wrong side: the closure with a per-option
transmission is 21 points WORSE. Reason, read on the table: joint / sum is .605 to .635 on sets that hold 24 to 45
Tetra candidates; the discount does not follow the candidates' class. Every group of that model is Tetra-coded
whatever the choice, so all seven sets share the lossy class's depth profile.

### 5.5 Ladder containers, positional against constant (disk/b3_ladder.txt)

Four blind arms (.6 and .9 b/w, two models), one number read on the model's own .5 b/w arm: constant 8.5 %,
positional (1 + a)^(groups after) 8.9 %, plain sum 15.0, F 3.1, v4 3.7. A position-dependent factor adds nothing
when every group has the same class.

### 5.6 The factor joint / plain sum as a product (disk/d3_factor.txt)

joint/sum = (K0/sum) x (joint/K0). Containers, eight arms: 2.86 to 3.78 times .33 to .37. The 4B: .91 to .94 times
.65 to .69. GPTQ 3 bits: .83 to 1.60 times .76 to 1.53; the second factor is above 1 on 11 arms of 25.
