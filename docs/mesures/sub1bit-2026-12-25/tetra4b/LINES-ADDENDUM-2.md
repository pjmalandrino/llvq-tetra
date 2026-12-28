# Addendum 2 to tetra4b/LINES.md. Frozen before any KL of the 4B (the first smoke stopped in setup, no KL computed)

Main session, 2026-12-28, after the first smoke (job 6b32308716600d2fc6ecad7b, a100-large, 84 s billed, about
.06 dollar *computed*, stopped by an assertion on a byte constant; every gate before it passed).

1. Candidate space: EIGHT count pairs, not nine. A graft adds 2,775,048 B (o_proj) and 6,906,888 B (down_proj)
   by whole records (the earlier figures left out 24 bytes a record). With them (33, 13) is 32 bytes outside the
   .1 % of LINES.md, which is kept strictly. Allowed (o_proj, down_proj): (36,12) (31,14) (26,16) (21,18)
   (16,20) (11,22) (6,24) (1,26). Point 1 of addendum 1 said nine from PLAN.md; this replaces that count.
2. The ceiling of 5 dollars, said precisely: a job that has ended counts for what it was billed; a job not yet
   ended counts for its timeout. So the worst total spend never passes 5 dollars. Today: .06 (first smoke,
   ended) + .50 (second smoke, 12 min) + 2.92 (full job, 70 min) + 1.05 (T7, 35 min) = 4.53 dollars. The
   operator is told of this reading in the next message to him.
