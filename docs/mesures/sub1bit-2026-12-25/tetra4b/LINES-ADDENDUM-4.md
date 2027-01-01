# Addendum 4 to tetra4b/LINES.md: the ceiling. Frozen before any KL of the 4B

Main session, 2026-12-28. Operator's words, after being told that the full job would take about 85 min in plain
f32 on the A100, that the main session chose TF32 products to stay under 70 min, and that the ceiling stayed at
5 dollars: "Osef go a100 affiche nouvelle Cible De coût".
Read as: go on the A100, the cost is not the constraint, show the new cost target.
1. The plan of addendum 3 stands (TF32 products in the groups, the three guards, 70 min, a100-large).
2. If guard b stops the job (TF32 too slow on the card), the fallback is the same job in plain f32 on
   a100-large with a 100 min timeout (4.17 dollars at the timeout), with the main session's approval and
   without a new question to the operator.
3. New ceiling: 6 dollars, counted as in addendum 2 (ended jobs at their bill, the others at their timeout).
   Worst case: .47 spent + about .25 for a stopped TF32 attempt + 4.17 + 1.05 (T7) = 5.94 dollars.
   Expected (*estimated*): .47 + about 1.7 (40 min) + .7 (T7, only if it opens) = 2.2 to 2.9 dollars.
