# Blind arm 2, ADDENDUM: SmolLM2-360M at .65 b/w INSTEAD of .7 (H-curve, frozen before the container is built)

## Why this addendum
`LINES-s_n0.7.md` (sha256 6fce6b54, hashed 04:01:57) stays on disk as written. Its arm is NOT RUN AS ARM 2, REPLACED:
at .7 b/w the builder's rule gives SmolLM2 the .75 arm's own 888 kept neurons, so that arm would test the attention
ranks only. Coordinator's decision at 04:05, before any build: run .65 b/w, where the MLP containers are new. If
both arms are done before 05:50 and the lock is quiet, .7 b/w may run as a THIRD arm under its frozen lines,
labelled as what it is (attention ranks only). Nothing of either arm was built when this was hashed.

## The arm and its builder
`build_sub1.py s 0.65 neurons`, same copy, same `carto.py` (commit b386e636), same arguments as every known arm. By
the bit count that reproduces the known SmolLM2 arms (720 kept and 144/72/72/144 at .6 b/w; 888 and 192/96/96/192 at
.75): 816 kept neurons of 2,560 (MLP product rank 240), attention ranks 168/72/72/168 (q/k/v/o: q and o between the
neighbours, k and v as at .6). If the build log says otherwise, the log wins and I say so. Never built or assembled.

## The free rivals, written before the build
PRIMARY: the log-linear interpolation of the neighbours' joints, 2.800 nat at .6 b/w and 2.357 at .75, at .65: 2.644
nat. Beside it: the linear interpolation, 2.652 nat.

## Procedure
As arm 1: `blind.py predict s n0.65`, predictions hashed in `windows/clock.txt` before `blind.py joint s n0.65`. GPU
lock released between the build and the run. PRIMARY statistic: the mean over the 32 validation windows; the window
median beside it.

## Lines (those of `LINES-s_n0.7.md`, with this arm's numbers)
- S1: MC within 10 % of the joint. KILL above 15 %.
- S2: MCv within 12 %. KILL above 20 %.
- S3, THE POINT: MC is nearer the joint than the primary free rival (2.644), and so is V1, with the paired interval
  over windows of |law's error| - |rival's error|; "separated" if the interval excludes zero.
  My odds: MC nearer .30; V1 nearer .40; either one separated .10.
- S4: MC is HIGH (it is high on the five known SmolLM2 arms, +3.1 to +6.4): between +2 and +8 %. Odds .65.
- My numbers, for the record: joint 2.63 nat; MC +4 %; MCv +1 %; V1 +2.5 %; F 0 %; 1.135 x sum -2 %; MC0 +15 %; MA +23 %.
