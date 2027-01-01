# OUT: price read at the output of a rehearsed build. Hypotheses, written before any computation (2027-01-01)

## Object
REHEARSAL: the build of the recipe, block after block, WITHOUT the coder and without any HAND file. Each matrix gate, up, v
is the original plus a random error white in the metric of its input, of the relative energy the coder really makes (measured on
the stored cells, isolated, train windows). Dropped neurons and channels are those of least output energy. The writers `o` and
`down` are solved in closed form on the DAMAGED stream, as the builder does, then get their own error of the logged relative size.
q and k are the stored cells; another q+k level multiplies their error by sqrt(S1 ratio).
OUT_i(m) = KL on the train price windows of the rehearsed network with group i alone moved to level m (its own writer solved
again on the damaged stream, optionally the next writers too), minus the KL of the rehearsed base. It is a finite change read
at the final distribution: slope, own second order (the variance term of agent 2) and curvature are all inside.
Why not Lost Response's covector as proposed: M2 measured that LR stays 33 % too high in level because the writers are solved
on the clean stream, and that R - GN/2 gives the true fall within 14 % where R is twice too large. Both corrections come for
free here. Nothing assembled from codes, no HAND weight, no validation token is read by the price.

## Gate G (decides whether OUT deserves a build). Uses stored lot F KLs of arms ALREADY read (HAND .944, S2 .854, S3 .877,
S3ROB .847, X 1.029, S2vo .918, PAIRvo .923) only to judge the instrument, never to fit a number.
- G1: the rehearsed KL of these 7 tables on train price windows ranks them with Spearman >= .75 against F. Refuted under .5.
- G2: X is the worst of the full-menu tables and HAND second worst; S3ROB and S2 are both under S3 or within .01 of it.
- G3: level, rehearsed KL of HAND between .8 and 1.4 on price windows (real 1.029).
- Forecast: G1 65 %, G2 55 %, G3 75 %.

## What OUT should change against S3ROB, and why
- P1: block 27 v+o goes up from 360 channels (S2 keeps 720): the last blocks have no later repair. 60 %.
- P2: MLP 27 stays at 2280 (80 %); early MLPs (blocks 2, 3, 4) get fewer neurons than S3ROB's 2280, because their in-place
  value is near zero (X/inplace: TRUE .003, .000 for blocks 2, 3). 60 %.
- P3: q+k stays at rank 240 on 25 blocks or more. 85 %.
- P4: against the isolated price S1, OUT is smaller in sum by a factor 1.5 to 3 (in-place value a quarter to half of isolated). 65 %.

## Candidates, fixed now
- OUT1: exact knapsack on OUT read at the base "all HAND level". OUT2: the same with OUT read again at the rehearsal of OUT1.
- MM4: max-min of normalised gains over {S1, S3, REP, OUT1}.
- RULE. The MAIN arm is the candidate of lowest rehearsed KL among {OUT1, OUT2, MM4} on the price windows, if it is under the
  rehearsed KL of S3ROB; the SECOND is the next lowest among them. If none is under S3ROB, or if G1 is refuted (< .5): MM4 is the
  only candidate and OUT alone is not to be built. No KL/top-1 weight. Rehearsed top-1 is reported, not used.

## On lot F, what would refute the idea
- The main arm's KL is not under S3ROB's (.8472): paired 95 % bracket of the difference includes 0 or is above 0.
- Strong refutation: above S3 (.877). Forecast for the main arm: F KL .835 (.815 to .860); under S3ROB separated 35 %; under .80, 5 %.
- Top-1 F: 58.7 % (57.9 to 59.4); above 60 %, 5 %.
