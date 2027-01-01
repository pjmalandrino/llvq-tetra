# Frozen before toyM2.py (net0; group 1 = MLP of block 0, which alone holds 60 to 90 % of S, is LEFT OUT, as the real rule leaves A0 out)
Reason: in toyM0 the N singles already contain their least-squares refit, the P singles do not. A repair then returns to P something that S had counted.
Q1 kappa_P(repaired, S from refitted P singles) comes within 5 % of kappa_N at the same S; with unrefitted singles it is lower by more than 5 %.
Q2 without the dominant group: sum L_i / S under 5 % and joint L/Z at least 4 times that, at S above 0.5.
Q3 Z/lambda of raw and repaired joints stays in [J/2, J] and within +-15 % of its median.
Q4 sign-randomised (24 draws) sat / S_even = J(1-exp(-S/J))/S within 8 %.
Q5 (toyV) errors moved to other sequences: joint/sum at most 1.05 (toy R). Real models read 1.84 to 2.50, so a "held" here means the toy lacks that fact.
Additivity table (no line): KL, -ln(1-KL/J), Bhattacharyya, -ln(1-lambda), N: joint over sum of singles, sign-randomised.
