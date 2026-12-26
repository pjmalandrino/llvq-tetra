# What sets the loss of a compressed model: theory and checks (2026-12-25)
Labels: measured / computed / fitted / derived. All new measurements are CPU, untrained, exploratory, one coder seed. Scripts and logs here.

## 1. The problem
p = original next-token law, q = compressed, z = log p/q, pi = law of the text. Exact identity:
  (cross-entropy of q) - (cross-entropy of p) = E_pi z = KL(p||q) + E sum_v (pi - p)(v) z(v).
The second term is linear in z, is zero only if p is calibrated on that text, and has no sign. It must be read on the same tokens.
Second order: each group i of blocks makes a final-state error d_i; KL_i = 1/2 <d_i, d_i>_F, F = diag(p) - p p^T pulled back by the token table.
Frozen (linear) transport gives J = 1/2 sum_ij <d_i, d_j>_F = S + cross terms. J = S needs (a) small errors, (b) Fisher-orthogonal errors.
Block stage: min over scales theta of |f(x) - fhat_theta(xhat)|^2 / |f(x)|^2, block by block. Linearised, the residual is (1 - P) r, P the
projection on the span of the derivatives in theta; `down` is the exact case (ridge regression of target minus incoming stream on the kept
activations). r contains the inherited error xhat - x, so the stage is a sequential regression of old errors on new activations. Its gain is
the share of inherited error LINEARLY READABLE from the kept activations: a property of the model's activations, no reason to be universal.
Global stage: the same projection, all blocks at once, under F itself.

## 2. The level (R1): where 0.71 and 0.95 come from
At 1.0 b/w, chain of measured factors (E0 = all groups compressed, untrained, one pass):
| | Qwen3-0.6B | SmolLM2-360M |
|---|---|---|
| S of the map | 1.517 | 1.523 |
| E0, KL, 6 windows of 1,024 (S same windows) | 2.051 (1.570), ratio 1.31 | 2.065 (1.666), ratio 1.24 |
| E0, excess cross-entropy, the runs' own 20 validation windows | 1.945 +- 0.046 | 1.965 +- 0.045 |
| E0 / S | 1.28 | 1.29 |
| cross-entropy excess / KL of E0, same tokens | 0.978 | 0.977 |
| SEQ: only `down` re-solved on the compressed stream, 10 fit windows, no gradient step | 1.363 | 2.023 |
| SEQ*: same, as the run does it: 24 fit windows, ridge on 2 held out, dose by tail KL | 1.214 +- 0.033 | 1.669 +- 0.044 |
| after the block stage (runs; at 0.99988 and 0.9963 b/w) | 1.064 | 1.360 |
So the two models are the SAME up to E0; composition, units and quadratic regime do not separate them. The block stage does.
SEQ* is what carries: block stage over SEQ* = 0.876 and 0.815 raw, 0.899 and 0.870 once SEQ* is brought to the run's exact rate with the map's
own S (factors 0.975 and 0.937); the same ratio over S reads 0.719 and 0.953, over E0 0.561 and 0.739. The spread between the families falls
from 32 % to 3 %. SEQ / E0: 0.62 on Qwen, 0.85 on SmolLM2: the inherited error is much more linearly readable from the kept neurons of
Qwen. SEQ was first run with 10 fit windows (1.363 and 2.023: right direction, 11 % too far); 24 windows and the dose were then taken from
the recipe, not tuned on the outcome, but this was a second try. Two models, one rate, one seed.
Refuted: my P1 (PREDICT.md), which had E0/S near 1.7 on SmolLM2; it is 1.24 on the same windows.

Why E0/S is 1.3 although errors are nearly orthogonal (measured, 384 tokens): mean Fisher cosine between two groups 0.052 (Qwen), 0.062
(Smol); with 56 / 64 groups this small positive bias makes 1/2 sum_ij = 4.58 against 1.33 on the diagonal (Qwen), 7.49 against 1.60 (Smol).
True joint: 1.92 and 2.04. So adding the full-size single errors overstates the joint loss 2.4 to 3.7 times, and adding the single losses understates
it by 1.3. Amplitude scan (tscan.log, output error times t): joint over S is 1.40 at a quarter of the amplitude and 1.35 at full amplitude
(same 3 windows), so the 1.3 is already in the linear response, a cross-term ratio and not a large-damage effect; the joint loss goes as t^2.1 to t^2.3 from t = 1/8 to 1, so it is close to quadratic and
does NOT saturate along t; the aligned part of the single errors is what fails to add. NO clean additivity theorem is behind S; the 1.3 is measured,
equal on both models, not derived. By group kind: MLP groups alone
0.97 / 1.06, attention groups alone 1.92 / 2.10, both models alike.
Within the 0.6B the constancy of 0.71 across rates is a cancellation: KL after the stage over S = 0.716, 0.774, 0.819, 0.860 while excess
over KL = 0.994, 0.916, 0.878, 0.817. SmolLM2 with its own measured S: 0.811, 0.906, 0.981, 0.989.
Along depth (runs' own tail KL, 1.0 b/w, train windows): from block 3 to the end the KL grows by 0.915 of the map's sum on Qwen and 0.909
on SmolLM2; blocks 0 to 3 hold 0.75 on Qwen and 1.13 on SmolLM2. (Cut at block 3 chosen after looking; at 2: 0.89 / 0.94, at 4: .91 / .90,
at 6: .86 / .96. Not a constant across rates on Qwen: 0.77, 0.87, 0.915, 0.87.)

## 3. The global stage (R2): carries between families
Fitted on the 0.6B's five points only: final excess = 0.755 x start^0.882. SmolLM2's four points, no refit: +1.3, -0.1, +0.2, +1.2 % (measured
against law). On held-out KL: 0.784 x start^0.878, off by +3.5, +0.7, +0.8, -0.2 %. Noticed after both were known. It is a function of the
starting loss alone, not of S nor of the family. Why a power below 1: recovered share = 0.134 + 0.076 K0 (fitted, four points), a constant
share (projection of a random error on the scale span) plus a share growing with the damage (systematic shift, second order in the error).
Form derived, both numbers belong to the recipe (512 steps), not derived. Longer: 2,048 steps lower the final KL by a further 3.5 to 5.6 %.

## 4. Rate function (R3): derived up to one map
Per block: KL(rate) = KL_float(1) tail(rate)/tail(1) + KL_code(1) (1-tail(rate))/(1-tail(1)); tail = energy share lost by the cut after the
least-squares refit, from second moments of the original activations (spectrum.py), no KL and no fit.
SmolLM2, predicted before its maps were read (PREDICT-2.md): S = 2.935, 2.029, 0.855 at 0.5, 0.75, 1.5; measured 3.121, 2.029, 0.887 (-6.0,
0.0, -3.6 %). On the 0.6B (retrodiction, blocks 3 to 27) the MLP sum is off by +27, +12, -12, -2 % at 0.5, 0.75, 1.5, 2.0, attention by +13,
+5, -1, +7 %. Carrying the 0.6B's measured rate function to SmolLM2 does as well (+1, +3, -3 %). The spread of per-block exponents is NOT
predicted (correlation -0.13).
Exponent: by the envelope theorem d ln KL / d ln rate = -(elasticity of the tail) x (share of the cut in the KL). Computed elasticity at half
the neurons 2.16, share 0.69: 1.5; at 0.5 b/w 0.90 x about 0.85: 0.77. The measured slope runs from 0.77 to 1.01 to 1.44: 1.1 is the chord of
a curve, not an exponent. Attention: 1.75 x 0.51 = 0.89 for 0.77. Separability is likewise not a law: the 5 % residual is what a spread of 0.12
of the exponents over a factor 3.3 of rate gives (0.0507 of 0.0534 rms comes from the slopes).

## 5. KL as E^1.21 (R4): empirical, two partial causes
Cut alone, KL goes as E^1.06 to E^1.11 at blocks 3, 9, 20 (and 0.77, 0.65 at 26, 27, whose E is not a fair unit). Changing the rate also changes the mix of cut and
code; with two linear coefficients read at 1.0 b/w the mix gives 1.07 and 1.14 at blocks 9 and 20 for 1.13 and 1.33 measured. For products
the mix would push the other way (cut cheaper than code) and the exponent is still 1.27. Departure from the quadratic regime is not the cause
in the middle of the network: scaling a given error by t gives t^1.99 to t^2.13 at blocks 9, 15, 20 (both groups), that is E^1.0; it is one
in the first blocks (t^2.1 to t^2.9 at block 0, t^2.4 for the MLP of block 2). What is left: the direction of the error changes with the rate,
the next units deleted being worth more loss per unit of energy. Measured, not derived.

## 6. Best precision (R5): derived, with one measured constant
KL(b) = C(k(b)) + c D(b), k(b) b = budget, D(b) the coder's error at width b. Additivity checked: code part / D constant within 10 to 30 % from
1.5 to 3 bits (it rises by 20 to 50 % at 1 bit). Stationarity, with D ~ 2^(-2b) and s = -d ln C / d ln k:
    KL_code / KL_cut = s / (2 ln2 b).
c from the 2-bit arm alone and the float cut curve C: best scalar width right or tied on blocks 9, 20, 26; block 3 said 1.6 for 2 measured; block 27 said 1.6, tied with 2.
Lattice at 0.5 and 1.5 b/w: 1.46 then 2 bits, right on 4 cases of 4, including the shift with the budget (smaller budget, bigger cut, fewer bits).
3 and 4 bits: predicted KL within 3 % of the measured. The energy-only formulas of point 102 failed because they price cut and code alike.
The asymmetry: per unit of E, cut over code 1.0 to 1.9 over blocks 3 to 26 on neurons, 5.5 at 27, but 0.7 to 1.2 on products. The cut of a neuron removes a feature that a few tokens need,
the code spreads its error; this is a reading, not a derivation. It is measured per block by one float splice.
Generic by construction: the form, and "between 1 and 2.5 bits". Per model: c and the tail.

## 7. R6
S equal on SmolLM2 and the 0.6B is a coincidence: MLP / attention 1.158 / 0.365 against 0.828 / 0.689, and the 1.7B reads 1.175.

## 8. Prior art
SaturQ (arXiv 2607.12266): damage saturates, joint loss = c (1 - prod(1 - a_i)), isolated sums overstate the joint loss by 71 to 376 %
(activation quantisation, no training; it says weight-only quantisation does not saturate). Ours go the other way: the joint untrained loss
exceeds the sum. IMPQ (2509.15455): interactions between layers matter below 4 bits. Additivity of output distortion under small errors:
2308.10438. Read through search summaries only (SaturQ through a reader), not in full.

## 9. Not done
E0 and SEQ* at other rates; a third family; a second coder seed; the mutual-information ceiling (mi.py, stopped: the joint loss does not
saturate in t). compose.py and spectrum.py use 6 and 10 windows.
