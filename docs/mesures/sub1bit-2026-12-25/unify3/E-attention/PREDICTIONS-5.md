# Lead E (attention): fifth sealed file. The sink and the value-path formula

Written at the time below, after the passes q one1, q r3, q g3i0 (second version) were read: GPTQ's coded pattern
loses weight on position 0 (.53 to .35), its pattern part has kappa -.058, and the formula written at 22:15 in
`body_deriv.md` (item gamma: for a gap independent from position to position the value path loses 1 - <Ahat,A>/<A,A>)
read -.101 for -.104 measured (GPTQ), +.025 for +.010 (rounding), +.136 for +.091 (container), +.028 for +.013
(SmolLM2 rounding). Not seen: the key of position 0 under GPTQ, any SmolLM2 GPTQ pass, the third version's fields.

- F1 (cause of the lost sink, 0.6B GPTQ 3 bits). The cosine between the coded and the original normalised key of
  position 0 is below the median cosine of the keys of the other positions in at least 22 blocks of 27, and the
  coder's logit error on position 0, minus its pattern-weighted mean on the other positions, is negative in at
  least 22 blocks. Kill: the key of position 0 is the better kept one in more than half the blocks (then the lost
  sink comes from the queries, not from the one key).
- F2 (SmolLM2-360M, GPTQ 3 bits, never passed by me). The sign of the pattern part's kappa on the value path
  (median over groups) is the sign of 1 - <Ahat,A>/<A,A> (median), and the two differ by less than .04. If the sink
  weight falls by more than .05 (median), kappa of attention is negative (median). Kill: opposite signs.
- F3 (all arms of the third series). Over groups, the Spearman rank between 1 - <Ahat,A>/<A,A> and the measured
  kappa of the pattern part on the value path is at least .6 on at least 4 arms of 5. Kill: under .3 on 3 arms.
