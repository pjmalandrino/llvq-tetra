# Addendum to the sealed predictions of lead C: readers and writers on the letters

Written after S1, S2, S3, S5, S6 were scored and after the post hoc readings `out/posthoc{2,3,4}.txt` (census dumps
only). Not yet read: any dump with `limit=40` (2,280 questions; I read their header lines only), and S4 has not run.

Post hoc fact that motivates it (census, q5 family, six moves): moving WRITER matrices (o_proj, down_proj, or a
third of down_proj) from Tetra to int4 leaves the pooled residual of the letters at n = .370 to .383 and moves
the amplitude kept from .44 up to .58. Conjecture: on a task readout the error of a writer shows as a loss of
amplitude; the residual belongs to the READERS (gate_proj, up_proj, q_proj, k_proj).

Definitions as in M3's note: pooled least squares C zh = alpha C z + (letter intercept) + eps over the questions,
n = sqrt(E|eps|^2 / E|C z - mean|^2). Base: `mmlu-shipped.csv`; original: `mmlu-4b-f16.csv`; arms:
`mmlu-{gate_proj,up_proj,q_proj,k_proj,o_proj,down_proj}.csv` (the q5 file with that type restored at int4).

- S7a. Restoring gate_proj lowers n by at least 5 % of the base's n, and so does restoring up_proj. KILL: both
  leave n within 3 % of the base's (then the residual is not the MLP readers' doing). Odds .50.
- S7b. Restoring q_proj or k_proj moves alpha by less than .02 and n by less than 3 %. KILL: either moves the
  four-letter KL by more than 5 %. Odds .50.
- S7c (replication on the small set, NOT blind: same arms as two census dumps): o_proj and down_proj each move
  n by less than 4 % and raise alpha by at least .03.
Needs: arrays on disk.
