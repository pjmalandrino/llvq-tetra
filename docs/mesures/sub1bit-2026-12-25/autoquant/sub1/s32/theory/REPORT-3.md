# Which side moves, and the .970 container (2027-01-01)

## Verdict
There are **two effects, and both are real**. Neither sentence replaces the other.
- **Orientation, O**: how harmful the FROZEN error is depends on where it points against the block's own clean answer. It sets the level of both networks.
  It is what makes fixed sources go from 2.10 to .33 nat in the mirror.
- **Response, R**: what the change of the error with the damage does. It is the only difference between fixed and live at a given sign. It is
  the lost response. It makes the gap.
- In the mirror the live sides look alike because O and R nearly cancel: +.93 and -1.11 in log on .5 b/w.
So "fixed sources overstate because the frozen error is aligned with what the network then amplifies" is right about their LEVEL. "The coded block answers
less" is what the data support for the GAP.

## Where the supposition had to be corrected
"The cross terms change sign with e" is not true by itself. If blocks answered linearly, flipping e flips d and DF too, and the products <d, e>, <DF, e>
stay as they are. Only the EVEN part S of the answer can split the two fixed networks (*proved*). Damage of either sign makes a block lose part of its clean
answer F*: <DF, F*> <= 0 whenever |F(h)| <= |F*| (*proved*, Cauchy-Schwarz). The removal error points against F* too. They add up. The mirrored error repairs.

## The decisive runs (*measured*, CPU, 2 train windows each, KL in nat)
Network: h + F(h) + t (s e + r DE). s: sign of the frozen error. r: sign of the moving part, 0 = fixed sources.
| s, r | .5 b/w, t .5 | .970, t .5 | .970, t 1 |
|---|---|---|---|
| +, + live | .756 | .352 | 1.081 |
| +, 0 fixed | 2.097 | .896 | 3.267 |
| +, - crossed | 6.973 | 3.680 | 14.914 |
| -, + crossed | .208 | .237 | 2.161 |
| -, 0 fixed | .329 | .291 | 1.315 |
| -, - live | 1.082 | .914 | 5.488 |
| fixed / live, + and - | 2.77, .30 | 2.55, .32 | 3.02, .24 |
| O, R (half log) | +.93, -.97 | +.56, -.92 | +.46, -.89 |

- "Only the frozen alignment matters" predicted the crossed networks at their fixed values (2.10 and .33 at .5). They read 6.97 and .208. Dead.
- "Only the response matters" predicted .76 for (-,+) and 1.08 for (+,-). Dead as well.
- **Direct test of orientation** (.5 b/w, t .5, equal norm at every token): error along F*, 3.41 with the coder's own sign (it shrinks the answer at most tokens), **.079** with the sign flipped.
  Orthogonal to F*: 1.18 and 1.70, slightly the other way. So O is carried by the part along F*.
- **Our product has the same mechanism.** At .970 the response effect is as large as at .5 and the orientation effect about 60 % of it.

## Predictions (HYPOTHESES-3.md, hashed first)
| | result | outcome |
|---|---|---|
| Q1 blocks forget their clean answer | 54 of 54, both roads | held |
| Q2 share of <DF, e> through F*, fixed road, [.4, 1.1] | .58 and .70 raw, .66 and .77 by token | held |
| R1 cosine of d+ and d- in [-.95, -.5] | -.47, -.48 raw; -.51, -.51 by token | **missed raw, by little**: less linear than I said |
| R1 even part against F* | 54 of 54 | held |
| R2 along F* at least twice the orthogonal part | +1.88 against -.18 | held |
| R3 crossed above 3.5 and under .22 | 6.97 and .208 | held |
| T1 four ratios at .970 | 3.02, 2.55, .24 held; .318 under its interval (.35) | 3 of 4, signs all right |
| T2 O > 0, R < 0, crossed (-,+) under fixed (-) at t .5 | +.56, -.92, .237 under .291 | held |

## What does not hold
- **The additive form is not a law.** R is -1.11 at s = + and -.83 at s = - (.5); -1.31 and -.47 (.970, full dose).
- **At full dose on .970, (-,+) costs MORE than fixed (-)**: 2.16 against 1.32. Crossed networks also inject a larger error, about 2e - E(h) in place of e. At
  half dose the response wins over that size; at full dose it loses. So the clean reading of (-,+) is at half dose only.
- On the .970 container `o` and `down` were re-fitted on the damaged stream, so its e also holds a correction for upstream damage. Not separated.
- Two windows, no brackets, one container a rate.

- Orientation is a statement about frozen errors. It gave no lever (next section).

## The lever tried, and refuted (`gainlever.out`, HYPOTHESES-4.md)
If enlarging repairs, one number g on every coded answer, live, should help: I predicted a best g above 1. *Measured* on .970, 2 windows, base 1.0812 nat:
g .9 -0.3 %, .95 -0.2 %, 1.05 +0.4 %, 1.1 +0.9 %, 1.2 +1.9 %. Best is .9: G1 is refuted, G2 (g .9 worse than 1.1) fails too. By kind: MLP .9 +4.7 %, 1.1 +1.0 %;
attention .9 +0.9 %, 1.1 +4.7 %. The fitted scales are at their optimum within .3 %. Nothing to build.

## Rules
- Hash times are the clock's: 01:21:57, 01:45:11, seal 01:53:50. The times typed in the headers of HYPOTHESES-3, -4 and PREDICTIONS run up to a minute ahead.
- The load rule was not kept strictly: `cross.py half` began loading at load 7.23 (the gate sat between networks, not before the load), and load passed 8 during some networks.

## The duel (`duel/`)
`launch_duel.sh` sources `build/lock.sh`, takes `s32-theory`, checks `SEAL.sha256`, runs .5 then .970. About 7 min (*estimated*), each capped at 345 s, results saved a
window at a time. `PREDICTIONS.md` is sealed. Both containers pass a CPU dry run that prints no value. NOT started. The GPU path itself is untested.
