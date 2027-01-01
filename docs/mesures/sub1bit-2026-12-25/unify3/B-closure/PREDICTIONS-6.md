# B-closure: replication lines for the class test's own table (theory10/class), stage 6

NOT blind in substance: written after my own CPU copy of the same design (cpu/cls1.npz, cls2.npz: Qwen3-0.6B, 26
MLPs, six classes tuned to the sign code's clean error in MY metric, 8 validation windows of 512), whose table I
have read: J/PS = 1.35 (N), 2.38 (P), 4.37 (R), 5.20 (S), 1.36 (RA), 1.48 (M); K0/PS 1.61, 6.92, 14.7, 9.41, 3.91,
4.59. On that copy my sealed PREDICTIONS-3 and -5 fail almost entirely (too low by 2 to 5 times; one clause of 12
holds). Blind only in this sense: I have not opened any result file of theory10/class (at this minute its directory
shows no RESULTS file to me), and its run differs from my copy (32 windows of 1,024, targets on 32 train windows
with weights 1/|h|^2, its own builder).

For the class test's table (its J, PS, K0, SUP by class, and its from-weights kappa by class):
Q1 (the factor is not a constant across classes). J/PS: N, RA and M each in [1.1, 1.9]; P in [1.7, 3.3]; R and S each
   above 3.0. Its line L5 holds. Odds .65.
Q2 (ORDER, what the original alone says). Among the five classes with a coherent loss (S, P, R, RA, M), J decreases
   as the from-weights lost response kappa increases: Spearman(kappa, J) <= -.8. (On my copy: S .35, R .42, P .42,
   M .47, RA .66 against 5.92, 5.90, 2.97, 2.39, 2.10: -1.0.) Odds .55.
Q3 (ORDER, the rivals). Over the six classes: Spearman(PS, J) <= .5; Spearman(K0, J) >= .8; Spearman(SUP, J) between
   them. (On my copy: -.03, .94, .60.) Odds .55.
Q4. J/K0 is highest for N (above .7) and between .25 and .65 for the five others. Odds .65.
Each line is refuted by its own bounds.
