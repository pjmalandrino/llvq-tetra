# Blind arm 2: SmolLM2-360M at .7 b/w, a second model (H-curve, frozen before the container is built)

## SAID BEFORE ANYTHING: what the builder's rule gives at this rate on this model
By the bit count that reproduces the known SmolLM2 arms (720 kept neurons and ranks 144/72/72/144 at .6 b/w; 888 and
192/96/96/192 at .75, both as in the build logs), .7 b/w gives 888 kept neurons of 2,560, THE SAME COUNT AS THE .75 ARM
(the MLP budget moves in steps of one rank of 24, and .7 and .75 fall in the same step), and attention ranks
168/72/72/168: q and o between the two neighbours, k and v as at .6. Each group is coded alone on the original stream,
so the 32 MLP containers of this arm should be the .75 arm's own. The arm is still a model nobody assembled (new q and
o in every block), by the same builder, commit and arguments. But the log-linear interpolation is then a poorly
informed free rival, and I add the one a person who reads the builder would use. The rate with new MLPs on this
model would be .65 b/w (816 kept, 168/72/72/168); the coordinator named .7 and I keep it.

## The free rivals, written before the build
PRIMARY (as instructed): the log-linear interpolation of the neighbours' joints, 2.800 nat at .6 b/w and 2.357 at .75:
2.496 nat. Beside it, the informed one: the .75 arm's joint itself, 2.357 nat (same MLPs).

## Procedure
As `blind/` and as arm 1: `build_sub1.py s 0.7 neurons`, then `blind.py predict s n0.7`, predictions hashed in
`windows/clock.txt` before `blind.py joint s n0.7`. GPU lock released between the build and the run. PRIMARY statistic:
the mean over the 32 validation windows; the window median beside it.

## Lines
- S1: MC within 10 % of the joint. KILL above 15 %.
- S2: MCv within 12 %. KILL above 20 %.
- S3, THE POINT: MC is nearer the joint than the primary free rival (2.496), and so is V1, with the paired interval
  over windows; reported against 2.357 too. A "beat" of the interpolation alone is weak here if the .75 joint is
  nearer than the law: I will say which of the two free rivals is the nearer one and judge the laws against it as well.
  My odds: MC nearer than 2.496: .30; V1 nearer than 2.496: .40; either one nearer than BOTH free rivals: .25.
- S4: MC is HIGH (it is high on the five known SmolLM2 arms, +3.1 to +6.4): between +2 and +8 %. Odds .65.
- My numbers, for the record: joint 2.45 nat; MC +4 %; MCv +2 %; V1 +3 %; F +1 %; 1.135 x sum -5 %; MC0 +22 %; MA +31 %.
