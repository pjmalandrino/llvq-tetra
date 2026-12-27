# Addendum 2 to LINES-THRESHOLD.md, written Sun Dec 27 09:37:09 CET 2026, before any run. Earlier files are not edited.
From the second reader's reply to point 182. Free readings on the nine cells of addendum 1, plus two displacements.
1. Two-way split of each 3 x 3 matrix C_ij = -L(.25)/t (upstream coder i, coded group j): C_ij = mu + a_i + b_j +
   gamma_ij with marginal means and centred effects, no fit. Reported: the share of the sum of squares carried by
   mu, by a, by b, by gamma; for the matrix of medians AND block by block (median and range of the shares over
   blocks), MLPs and attention apart.
2. X3 of addendum 1 is weak as written: a matrix of nine close positive numbers looks rank one because its mean
   dominates. X3 stays as frozen and is reported, but the line that counts is
   X3b on the DOUBLY CENTRED matrix (mu, a, b removed): the interaction gamma carries under 20 % of the centred sum
   of squares (a + b + gamma), for the matrix of medians, MLPs. My odds: .45.
   X4 the downstream effect b carries more of the centred sum of squares than the upstream effect a, MLPs. My
   odds: .60.
3. Mean against token-specific alignment, by finite differences (L is linear in d at first order, so no gradient
   is needed): two more displacement kinds on the diagonal cells, the part of d common to all tokens of a window
   (its token mean) and d minus that part, each at its own norm, scale .25. Then L(d) is compared with
   L(common) + L(own).
   X5 additivity: |L(d) - L(common) - L(own)| under 20 % of |L(d)| in median over groups, MLPs, each coder.
   X6 the token's own part contracts: L(own) < 0 on at least 2/3 of the groups, MLPs and attention, each coder,
      GPTQ attention included. My odds: X5 .70, X6 .75.
