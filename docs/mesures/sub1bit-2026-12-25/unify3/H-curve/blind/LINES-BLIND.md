# A blind arm for the corrected mask law: Qwen3-0.6B-Base at .7 b/w (H-curve, frozen before the container is built)

## Why, and the status of what came before
`mc/` (LINES-MC.md dd39e81e): on the ten known container arms MC reads 3.09 % of mean absolute KL error (worst +6.4) and
MCv 4.22 (worst +8.2), for F 3.30, V1 3.34 and 1.135 x plain sum 4.60. That was a frozen law on joints its author knew,
and its author had sealed that it would fail. This arm has never been built or assembled by anyone: no joint exists.

## The arm and its builder
Qwen3-0.6B-Base at .7 b/w, the neurons container. Built by `build_sub1.py q 0.7 neurons` in this directory, a copy of
`theory10/mask/build_sub1.py` that differs by two path lines (the caches' location, the output under this directory).
It calls the SAME builder as the nine known arms under 1 bit (`ops/sub1bit/carto.py` in the sub1bit worktree, commit
b386e636 of 2026-12-25, files unmodified since, `git status` clean), with the same arguments (calibration 32 windows,
default seed, attention product, MLP neurons, energy criterion). The 1.0 b/w arms came from the same `carto.py` run
directly. Expected from the bit count that gives 1,128 kept neurons at .75 b/w and 1,488 at 1.0: 1,056 kept of 3,072;
attention ranks 240/192/192/240 (q/k/v/o). If the build log says otherwise, the log wins and I say so.

## Procedure, nothing to tune
`blind.py predict q n0.7`: the laws of `mc/mc.py` unchanged (MA, MC0, MC, MCv), then V1 and F exactly as
`theory10/mask` runs them (`laws.step`, `fit3`), then the single-group KLs for the constant rival. Every law's KL,
top-1 agreement and cross-entropy by window go to `windows/pred_q_n0.7.npz`, whose sha256 is written with the date in
`windows/clock.txt`. No assembled pass is run in that stage. `blind.py joint q n0.7` refuses to start unless that
file is there with that hash; then it assembles. Bench: `theory10/mask`'s (32 validation windows of 1,024, positions
1::4, position 0 restored, block 0's attention original, 2 draws). Mac GPU under `encoder-law/GPU-BUSY`.
PRIMARY statistic: the mean over the 32 validation windows of the KL (predicted, both draws averaged, over measured),
as in `mc/judge2.py`. Reported beside it, not deciding: the same with the median over windows, and with the mean
taken without the window of largest measured KL.

## Lines
- BL1: MC within 10 % of the joint KL. KILL above 15 %. Its top-1 agreement within 2 points of the measured one.
- BL2: MCv within 12 %. KILL above 20 %.
- BL3: the MLP share of MC (median over MLPs of <L, G>/|G|^2 on its own stream) within .02 of F's probe on this arm.
  F's share is not computed by this script (it would need `mask.py`'s `kprobe`); BL3 is judged only if F's share
  is read separately, and is otherwise reported as not judged. Beside it, expected from the neighbours: MC's share
  between .33 and .38 (it is .381 at .6 and .332 at .75).
- BL4, the rival any curve against the size must beat: the log-linear interpolation of the two neighbours' measured
  joints, 2.015 nat at .6 b/w and 1.694 at .75, gives 1.795 nat at .7 b/w. MC "beats" it if |MC - joint| < |1.795 - joint|
  on the primary statistic. I expect the interpolation to be within 3 % and MC NOT to beat it: odds .25 that it does.
- BL5: MC0 (the removed response alone) between +5 and +28 % (it reads +5.9 at .6 and +23.7 at .75); MA above MC0.
- Beside MC and MCv, with no line of mine: F, V1 and 1.135 x plain sum on the same arm; the paired difference of
  absolute errors over windows (the bootstrap of `mc/judge2.py`) for MC against each.
- My numbers, for the record: joint 1.80 nat; MC +1 %; MCv +3 %; MC0 +18 %; MA +24 %; F -5 %; V1 +2 %; 1.135 x sum -4 %.

## What each outcome means
BL1 holds: on a rate nobody had assembled, the lost response of every MLP is the original's removed neurons plus a
clean reading of the kept part, and the KL follows with no probe in the MLPs. It stays one arm of one model.
BL1 killed: the agreement on the known arms came from choices frozen with the joints in view; MC returns among the
fitted surrogates.
BL4: if the interpolation is nearer, as I expect, MC explains a container and does not yet tell its damage better
than its neighbours do; the compass criterion is not met by it.
