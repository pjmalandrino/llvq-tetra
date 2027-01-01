# The mask route corrected: lines frozen before any number of MC0, MC, MCv (H-curve, 2026-12-28)

## Status: NOT blind
I have read `theory10/mask/RESULTS.md` (the ten joints, MA's errors, the shares) and `theory10/mask/windows/run_*.npz`
(fields `kappa_*` only). The ten container arms are known arms for these lines. What a blind arm could be, in order:
(1) a rate never assembled on a known model (say .4 or .7 b/w on the 0.6B: one build, one assembly, blind for everybody);
(2) the 1.7B's 1.0 b/w container (`theory4b/untrained/b17`): its joint is on disk in `theory10/direction/d/b_one1.npz`,
field `kl`, which I have not opened; the bench does not load that model yet (file names `mlp.coded`, `attn.coded`).

## The corrected law, and why this one
For a container MLP the coded group is (kept neurons, coded gate and up, refitted and coded down). EXACTLY:
    E(x) = Fhat(x) - F(x) = -F_r(x) + C(x),   F_r the removed neurons' part of the original, C = Fhat - F_K,
so the interaction is I = -G_r + [C(h + d) - C(h)]: the removed response, whole (its part along G AND its leftover, with
their true covariance and their true correlation with the gap), plus the interaction of the KEPT coder alone.
- MA carries -G_r and then adds law F's residual term (rho eps + a draw of energy |G|^2 |eps|^2/|g|^2) with eps the
  residual of the WHOLE clean error on g. The mask's own leftover is in eps, so it is counted twice; and the kept coder's
  mean loss (the kept neurons answer less) is not in MA at all.
- Chosen: "the removed response with ITS OWN residual". MC0 drops F's term. MC puts back only what belongs to the kept
  coder, in V1's clean form on the kept part: c = f + g_r = -Q_c g_K + b_c |h| + eps_c fitted on the train windows,
  clean stream; I_C ~ -Q_c G_K + rho_K eps_c + sqrt(|G_K|^2/|g_K|^2 - rho_K^2) |eps_c| z, G_K = G - G_r, rho_K = <g_K, G_K>/|g_K|^2.
- Not chosen: "F's map with the mask's share". Where the two shares agree (.5 and .6 b/w) it changes nothing, and F is
  already at 3.3 %; it would test nothing about the mask.
- MCv: MLPs as MC, attention by its clean map (V1's step). No coded group is run on a displaced stream and no train
  displacement exists. Coded passes a group: 2 (clean, validation and train), as V1.
Script: `mc.py` (a copy of `theory10/mask/mask.py` with `rem`, `fitC`, `stepC` added; it reruns MA and checks it against
the stored one to .5 point). It could not be run by me (GPU closed; 32 train windows exceed the CPU envelope). Syntax
checked only: expect a first run to need a fix.

## What I sized before freezing (first order, the 0.6B, `../an4.out`, own masks, a crude attention twin)
- F's residual draw built on the mask's OWN clean residual, added to the exact thinned network: KL x 1.028, 1.034,
  1.032, 1.049, 1.052 at .5, .6, .75, .9, 1.0 b/w. Its energy is .08 to .15 of |G_r|^2.
- Kept neurons answering 6 % less: KL x .94, .92, .91, .90, .89.
- So the two faults I named in my checkpoint are worth, at first order, +3 to +5 % and (for the share gaps read in the
  table, F minus MA: -.011, +.007, +.045, +.061, +.029 on the 0.6B) -2 to +14 %. They do NOT add up to MA's +29 to +47 %.
  My checkpoint's sentence "counted twice, hence the failure" is therefore NOT supported by this sizing; MA's draw also
  holds the kept coder's residual, which I could not size.

## Lines (KL error against the joint, 32 validation windows, 2 draws; ten arms)
Predicted errors, %, from MA's measured errors and the factors above (SmolLM2 with the 0.6B's factors):
| arm | MA measured | MC0 predicted | MC predicted |
|---|---|---|---|
| q .5 | -.3 | -3 | -1 |
| q .6 | +11.4 | +8 | +6 |
| q .75 | +29.3 | +25 | +13 |
| q .9 | +38.6 | +32 | +14 |
| q 1.0 | +41.0 | +34 | +25 |
| s .5 | +7.5 | +5 | +16 |
| s .6 | +18.7 | +15 | +21 |
| s .75 | +32.4 | +28 | +26 |
| s .9 | +41.1 | +35 | +32 |
| s 1.0 | +47.2 | +40 | +33 |
- C1 (my expectation): MC0's mean absolute error is between 16 and 28 % on the ten arms (predicted 22): the mask route
  is NOT rescued by removing the double count. If MC0 is at 12 % or less, my first-order sizing is wrong and the
  checkpoint's diagnosis was right: say so.
- C2: MC0 is nearer the joint than MA on at least 8 arms of 10 (the double count has the sign I say). KILL: fewer than 6.
- C3: MC's mean absolute error is between 12 and 25 % (predicted 19); within 15 % on 3 to 6 arms. If MC is at 8 % or
  less, the two named faults close the route and the mask law stands as a law that needs no displaced coded pass in
  the MLPs.
- C4: MCv within 6 points of MC in mean absolute error.
- C5 (stage 1 alone, the three arms on disk: q 1.0, s 1.0, s .75): MC0 +34, +40, +28; MC +25, +33, +26; each within 10 points.
My odds: C1 .55, C2 .80, C3 .50, C4 .60, C5 .40.

## What each outcome changes
- MC0 or MC under 10 %: for a deletion the lost response needs NO probe and no fitted map in the MLPs; the curve of
  H-curve (response shares read on the original) then feeds a law directly. The compass gets a predictor whose MLP half
  is read on the original.
- Both above 15 % (what I expect): an exact removed response plus a clean model of the kept coder still misses; then
  what F's fitted map holds and the mask does not is not the leftover outside G. Next suspect, readable on arrays this
  run writes (`kept_q`, `kept_e2`, `kappa_*`): the kept coder's interaction is not small (its energy is about half the
  mask's at 1.0 b/w if the container's chi of .80 is right) and is not of the clean-map form.

## Cost
Stage 1 (`main.sh stage1`): q 1.0, s 1.0, s .75, no build: about 15 min of Mac GPU. Stage 2 (`main.sh stage2`): the seven
other arms, each rebuilt under `mc/w/` and removed: about 1 h 30. Then `judge.py` (CPU, seconds).
