# PREDICT-STACK: lines A0 to A3 of wgptq/LINES-STACK-DAMP.md, and my forecast. Written before run A starts and before
# SIGc's result or any control reading was known.

Forecast first: A0 holds (.95), A1 likely (.75), A2 near even (.55), A3 unlikely (.12). Central final 20.8.

## Lines, verbatim (wgptq/LINES-STACK-DAMP.md, section A, hash checked at 14:15)
## A. Stacked run (KILLS.md, branch of K1): ~/llvq-sub1bit-runs/rcompile_ch.sh 0, unchanged, against the base of
## point 169 (rcompile.sh 0: 27.687292 then 22.106464, held-out KL .90759 then .70078, .9699 b/w printed)
 A0 gate: the printed rate is at most .975 b/w and the log names value channels in v and o.
 A1 E(stacked) at most E(base) - .03 after the global stage (perplexity at most 21.45). My odds: .75.
 A2 perplexity after the global stage at most 21.0. My odds: .50.
 A3 perplexity after the global stage under 20.0. My odds: .12.
 My central forecast: 20.9 (80 %: 20.1 to 21.8); before the global stage 24.5 (23.0 to 26.3). Reason: K1 carried
 .575 of its gain through 512 steps; the stacked budget trains four times longer and the base already takes part of
 what the channels take.

## Run
~/llvq-sub1bit-runs/rcompile_ch.sh 0, unchanged (outputs CH48_s0, CH48_s0_g2048), nice 10, one GPU job.
Base, *measured*, journal point 169: CR48_s0 27.687292, then CR48_s0_g2048 22.106464; held-out KL .90759 then .70078;
.9699 b/w printed. E = ln(ppl / 11.817640).

## Forecast (*estimated*)
Before the global stage: 24.6 (80 %: 23.3 to 26.3), dE -.12 (-.05 to -.17).
After the global stage: 20.8 (80 %: 19.8 to 21.7), dE -.06 (-.02 to -.11).
Odds: A0 .95, A1 (dE at most -.030) .75, A2 (dE at most -.052) .55, A3 (dE under -.100) .12.
Reasons: K1 (small budget) gave -.209 before and -.120 after, .575 carried. A container change kept its size from the
small to the stacked budget in the journal (points 68, 77), a coding brick halved per fourfold (point 45); the
channel arm is mostly a container change, but part of K1's gain may be the closed-form refit of o, which the base
lacks, and the base's longer block stage already repairs part of what the channels repair. The rate of the channel
arm at .973 asked should print near .970, as the base did.
