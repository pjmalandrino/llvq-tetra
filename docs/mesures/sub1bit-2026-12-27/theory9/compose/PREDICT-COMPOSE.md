# PREDICT-COMPOSE, frozen before the held-out arms are opened
Factor = joint KL of the assembly / sum of the single-group KLs. Predictor (calc/predict.py), two constants, single groups on the original stream only:
  ln(factor) = (N/55) (A + B sat),  sat = mean over coded groups, weighted by their single KL, of |delta|/(|delta| + .2),  delta = <e, g+e>/|g|^2 = e2 - q.
g output of the group, e its error, N number of coded groups. delta = 0 when the coded output is a centroid (least-squares projection) of the true one. Positive: the coded group adds or inflates. Negative: it shrinks without repair.
A = .0560, B = 1.7428, fitted on 30 development arms (four models, seven kinds; rounding at 3 and 4 bits; hybrid GPTQ). 13 forms and about 3,700 feature subsets were looked at on those arms before choosing this one; the .2 was not fitted finely. Error left out by model on them: 22 %, against 37 % for a constant. Residual sd of ln .25.
What I have read before freezing: every development joint; the other sequential refits (factors .76 to .98); point 150's remark on Pleias and Llama. NOT read: the joints below. The singles of all of them are read.
| arm | sum of singles | predicted factor (one sd) | predicted joint | constant rival, joint |
|---|---|---|---|---|
| H1, on disk, held out: Qwen3-1.7B, coded neurons, all 56 groups (theory6/split_b) | 1.2243 | 1.55 (1.21 to 2.00) | 1.901 | 1.992 |
| H1b, same source, MLP groups only | .8184 | 1.30 (1.01 to 1.68) | 1.067 | 1.331 |
| H2, on disk, held out: Pleias products, sequential refit of half the columns (theory7a) | 2.4910 | 1.68 (1.30 to 2.16) | 4.178 | 4.052 |
| H3, never run by anyone: Pleias rounding 4 bits, 4 held-out train windows | .8275 | 2.19 (1.70 to 2.82) | 1.814 | 1.346 |
| H4, never run: Pleias rounding 3 bits | 2.9121 | 2.39 (1.85 to 3.07) | 6.950 | 4.737 |
Lines
 C1 H1 within 25 %. C2 H3 within 25 %. C3 H4 within 25 %.
 C4 I EXPECT H2 TO FAIL, much too high: a sequential refit answers the inherited error, which delta on the original stream cannot see. The rival "geometric mean of the five other sequential arms", .85, will win there (joint 2.12).
 C5 nearer than the constant rival on at least 3 of H1, H2, H3, H4.
 The predictor is refuted as a tool if two of H1, H3, H4 are outside 25 %.
