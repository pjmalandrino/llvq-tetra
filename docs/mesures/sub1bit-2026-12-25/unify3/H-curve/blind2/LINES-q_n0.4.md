# Blind arm 1: Qwen3-0.6B-Base at .4 b/w, OUTSIDE the known range (H-curve, frozen before the container is built)

## Why
On the blind arm at .7 b/w (`blind/`, a rate between two known ones) MC read -0.37 % and was not separated from V1
(+1.58) nor from the free interpolation of the neighbours (+1.89). The coordinator's synthesis: on the six interior
known arms the interpolation is at 1.94 % against 2.84 to 2.97 for the laws; a rate between two known ones is where
the free rival is strongest. This arm is below the lowest known rate (.5 b/w): the free rival must EXTRAPOLATE.

## The arm and its builder
`build_sub1.py q 0.4 neurons` (the copy used in `blind/`: `theory10/mask/build_sub1.py` with two path lines changed),
the same `carto.py` (commit b386e636, unmodified), the same arguments as every known arm under 1 bit. By the bit count
that reproduces the known arms (1,128 kept at .75, 1,056 at .7, both checked): 528 kept neurons of 3,072, attention
ranks 144/96/96/144 (q/k/v/o). The rule builds it: no rank and no count hits a floor (the step is 24). If the build log
says otherwise, the log wins and I say so. Never built, never assembled: no joint exists.

## The free rivals, written before the build
PRIMARY: the log-linear extrapolation of the two nearest known joints, 2.402 nat at .5 b/w and 2.015 at .6: 2.863 nat.
Beside it: the extrapolation from .5 and .75 b/w (1.694): 2.762 nat.

## Procedure
As `blind/`: `blind.py predict q n0.4` (MA, MC0, MC, MCv of `mc/mc.py` unchanged; V1 and F as `theory10/mask` runs
them; the single-group KLs), every law's KL, top-1 and cross-entropy by window written and hashed in
`windows/clock.txt` BEFORE `blind.py joint q n0.4`, which refuses to start without that file and that hash. The GPU
lock is released between the build and the run. PRIMARY statistic: the mean over the 32 validation windows; the
window median is reported beside it.

## Lines
- A1: MC within 10 % of the joint. KILL above 15 %.
- A2: MCv within 12 %. KILL above 20 %.
- A3, THE POINT: MC is nearer the joint than the primary free rival (2.863), and so is V1, on the primary statistic;
  with the paired interval over windows of |law's error| - |rival's error| (10,000 resamples of the 32 windows). A
  law "beats" the rival if it is nearer; "separated" if the interval excludes zero. Reported against 2.762 too.
  My odds: MC nearer .35; V1 nearer .35; either one separated .15.
- A4: MC0 below MA, and both below their values at .5 b/w (-5.3 and -0.3 %): the removed response alone reads LOW
  under .5 b/w. Odds .6.
- My numbers, for the record: joint 2.90 nat; MC -4 %; MCv -3 %; V1 -3 %; F -8 %; 1.135 x sum -6 %; MC0 -9 %; MA -5 %.
