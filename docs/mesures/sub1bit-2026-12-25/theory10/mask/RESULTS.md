# RESULTS: the lost response from the mask, and the smaller law beside it
**The mask route FAILS: M1 to M5 all fail. MA, the response computed from the removed neurons, is within 15 % on 3 containers of 10 (mean error 26.8 %, F 3.3). But the law V1, which reads the response on the CLEAN stream only, is within 6 % on the ten: M6 and M7 hold, 3.34 % against F's 3.30. Under 1 bit, on these two models, the displaced probe adds nothing that can be seen.** One constant times the plain sum (C1) does about as well: M8 holds, 4.2 % on the eight arms it was not fitted on. Neither F nor v4 is separated from V1 or from C1.

| line | verdict | numbers | draws holding | my odds |
|---|---|---|---|---|
| M1 MA within 15 % on 8 of 10 | **fails** | 3 of 10 | .00 | .45 |
| M2 MA at most F + 5 points | **fails** | 26.75 against 3.30 | .00 | .35 |
| M3 true mask nearer than the random one on 9 of 10 | **fails** | 4 of 10 (second seed 3) | .00 | .75 |
| M4 MB, no attention probe, within 15 % on 5 of 10 | **fails** | 0 of 10, +94 to +162 % | .00 | .10 |
| M5 MA's top-1 within 3 points on 8 of 10 | **fails** | 3 of 10 | .00 | .45 |
| M6 V1 within 15 % on 8 of 10 | **holds** | 10 of 10, worst +5.9 % | 1.00 | .80 |
| M7 V1 at most F + 3 points | **holds** | 3.34 against 3.30 | 1.00 | .65 |
| M8 C1 within 15 % on 6 of the 8 other arms | **holds** | 8 of 8, worst -12.2 %; 6 were known before | 1.00 | .97 |

*Measured* Mon Dec 28 2026, 19:18 to 22:15 CET, 2 h 37 of Mac GPU for the M laws and about 15 min for V1, 0 dollar. NOT blind: the joints were known, except SmolLM2's 1.0 b/w on 32 windows (1.979 nat; 8 windows gave 1.936). PREDICT-MASK.md hashed 17:53:19, PREDICT-MASK-2.md 19:29:21, each before the numbers it covers. 32 validation windows, 2 draws. Test split never opened; Llama and Pleias not opened.

## KL, signed error in %
| arm | joint, nat | C1 | V1 | F | v4 | MA | MAd | MA1 | MB | MR | MR1 | NS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q 0.5 | 2.402 | -5.7 | -2.0 | -6.9 | -7.5 | -0.3 | +15.4 | +107.6 | +93.9 | -27.6 | -27.4 | -36.2 |
| q 0.6 | 2.015 | -4.2 | +2.0 | -6.0 | -6.5 | +11.4 | +21.3 | +126.5 | +105.4 | -24.5 | -23.8 | -37.3 |
| q 0.75 | 1.694 | -4.3 | +1.6 | -4.6 | -5.0 | +29.3 | +27.6 | +129.1 | +119.6 | -24.8 | -21.4 | -38.4 |
| q 0.9 | 1.389 | +2.5 | +5.9 | -5.2 | -5.9 | +38.6 | +29.9 | +129.5 | +139.4 | -20.1 | -16.3 | -38.1 |
| q 1.0 | 1.243 | +1.6 | +5.2 | -6.8 | -8.0 | +41.0 | +28.4 | +119.9 | +141.7 | -20.1 | -16.1 | -38.7 |
| s 0.5 | 3.212 | +6.4 | +4.1 | -0.1 | -1.5 | +7.5 | +21.7 | +45.0 | +119.1 | -26.7 | -20.4 | -31.8 |
| s 0.6 | 2.800 | -0.4 | +1.3 | -0.2 | -0.8 | +18.7 | +30.6 | +47.6 | +125.8 | -19.5 | -13.2 | -29.1 |
| s 0.75 | 2.357 | -4.6 | +4.4 | +1.0 | +0.5 | +32.4 | +38.0 | +55.2 | +137.6 | -12.9 | -8.2 | -27.8 |
| s 0.9 | 2.098 | -12.2 | +1.8 | +0.8 | +1.7 | +41.1 | +40.2 | +58.0 | +144.5 | -7.5 | -3.6 | -27.1 |
| s 1.0 | 1.979 | -4.2 | +5.1 | +1.4 | +4.6 | +47.2 | +44.0 | +66.9 | +161.8 | +5.4 | +9.3 | -22.0 |

q Qwen3-0.6B-Base, s SmolLM2-360M, then the rate in b/w. C1 = 1.135 x plain sum; its constant was read on the two .5 b/w arms, **in sample there**. MA, MAd, MA1: response from the mask (real displacement; kept neurons through the coded down; first order). MB: MA with attention's loss at zero. MR, MR1: random mask, two seeds. NS: share of neurons removed.
| mean absolute error | C1 | V1 | F | v4 | MA | MAd | MA1 | MB | MR | MR1 | NS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ten arms | 4.60 | **3.34** | **3.30** | 4.18 | 26.75 | 29.72 | 88.53 | 128.88 | 18.92 | 15.96 | 32.65 |
| 0.6B | 3.65 | 3.33 | 5.90 | 6.55 | 24.12 | 24.54 | 122.53 | 120.00 | 23.43 | 20.98 | 37.73 |
| SmolLM2 | 5.56 | 3.34 | .69 | 1.82 | 29.39 | 34.91 | 54.54 | 137.76 | 14.40 | 10.94 | 27.56 |

## Top-1 agreement with the original, in %
| arm | measured | V1 | F | v4 | MA | MAd | MA1 | MB | MR | MR1 | NS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q 0.5 | 33.2 | 33.0 | 34.9 | 35.7 | 36.6 | 31.1 | 24.5 | 22.7 | 39.6 | 39.5 | 41.9 |
| q 0.6 | 37.9 | 36.7 | 38.9 | 39.6 | 37.8 | 34.3 | 26.7 | 24.6 | 41.5 | 40.8 | 45.3 |
| q 0.75 | 43.0 | 42.1 | 43.7 | 44.3 | 39.6 | 37.9 | 30.2 | 27.0 | 47.1 | 45.0 | 50.0 |
| q 0.9 | 47.9 | 46.3 | 49.1 | 49.3 | 43.5 | 42.9 | 34.9 | 30.2 | 51.1 | 48.0 | 54.6 |
| q 1.0 | 50.0 | 49.5 | 52.3 | 52.6 | 45.7 | 45.8 | 38.3 | 32.5 | 54.2 | 51.2 | 57.7 |
| s 0.5 | 28.2 | 26.9 | 28.2 | 29.0 | 29.5 | 25.2 | 28.1 | 13.1 | 36.8 | 33.8 | 37.4 |
| s 0.6 | 32.0 | 31.2 | 33.3 | 33.3 | 31.4 | 27.8 | 30.4 | 15.1 | 38.9 | 35.5 | 40.2 |
| s 0.75 | 35.4 | 33.6 | 35.3 | 34.7 | 32.0 | 29.0 | 33.0 | 18.4 | 39.1 | 38.0 | 42.7 |
| s 0.9 | 38.0 | 37.9 | 38.5 | 37.8 | 33.6 | 32.0 | 34.5 | 19.7 | 40.9 | 40.0 | 44.9 |
| s 1.0 | 40.9 | 40.0 | 41.7 | 40.4 | 34.5 | 34.4 | 34.4 | 19.5 | 41.0 | 39.1 | 46.0 |

Mean absolute gap, points: V1 .91, F .95, v4 1.29, MR1 2.80, MA 3.16, MR 4.37, MAd 4.60, MA1 7.15, NS 7.42, MB 16.37. C1 is a scalar and has none.

## Excess cross-entropy on the true next token, nat
| arm | measured | V1 | F | v4 | MA | MAd | MA1 | MB | MR | MR1 | NS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q 0.5 | 2.282 | 2.234 | 2.124 | 2.110 | 2.284 | 2.658 | 4.874 | 4.527 | 1.666 | 1.657 | 1.454 |
| q 0.6 | 1.907 | 1.946 | 1.792 | 1.782 | 2.148 | 2.343 | 4.464 | 4.023 | 1.457 | 1.465 | 1.198 |
| q 0.75 | 1.599 | 1.618 | 1.532 | 1.524 | 2.102 | 2.065 | 3.797 | 3.619 | 1.208 | 1.269 | 0.985 |
| q 0.9 | 1.305 | 1.382 | 1.238 | 1.229 | 1.846 | 1.722 | 3.101 | 3.236 | 1.056 | 1.102 | 0.808 |
| q 1.0 | 1.152 | 1.209 | 1.071 | 1.054 | 1.662 | 1.496 | 2.633 | 2.907 | 0.926 | 0.966 | 0.694 |
| s 0.5 | 3.163 | 3.273 | 3.141 | 3.105 | 3.401 | 3.848 | 4.634 | 7.056 | 2.332 | 2.537 | 2.180 |
| s 0.6 | 2.766 | 2.784 | 2.740 | 2.726 | 3.294 | 3.627 | 4.136 | 6.335 | 2.223 | 2.405 | 1.964 |
| s 0.75 | 2.292 | 2.391 | 2.320 | 2.311 | 3.073 | 3.194 | 3.628 | 5.592 | 2.021 | 2.138 | 1.671 |
| s 0.9 | 2.053 | 2.077 | 2.064 | 2.087 | 2.921 | 2.889 | 3.291 | 5.122 | 1.909 | 1.996 | 1.496 |
| s 1.0 | 1.931 | 2.030 | 1.957 | 2.020 | 2.881 | 2.816 | 3.299 | 5.195 | 2.080 | 2.159 | 1.524 |

Mean absolute relative gap: V1 3.1 %, F 3.4, v4 4.3; all the others over 15.

## Why the mask route fails
Lost share <L, G>/|G|^2, medians over groups, on each law's own validation stream:
| arm | neurons removed | F, MLP | MA, MLP | MAd, MLP | MA1, MLP | MR, MLP | NS, MLP | F, attention | MA, attention | rank MA against F, MLPs |
|---|---|---|---|---|---|---|---|---|---|---|
| q 0.5 | 0.77 | 0.429 | 0.440 | 0.388 | 0.417 | 0.775 | 0.773 | 0.608 | 0.625 | 0.97 |
| q 0.6 | 0.71 | 0.380 | 0.373 | 0.333 | 0.361 | 0.711 | 0.711 | 0.570 | 0.563 | 0.97 |
| q 0.75 | 0.63 | 0.327 | 0.282 | 0.276 | 0.311 | 0.635 | 0.633 | 0.511 | 0.499 | 0.97 |
| q 0.9 | 0.57 | 0.295 | 0.234 | 0.248 | 0.285 | 0.572 | 0.570 | 0.490 | 0.455 | 0.96 |
| q 1.0 | 0.52 | 0.265 | 0.236 | 0.228 | 0.253 | 0.516 | 0.516 | 0.444 | 0.436 | 0.87 |
| s 0.5 | 0.77 | 0.480 | 0.526 | 0.454 | 0.601 | 0.779 | 0.775 | 0.568 | 0.592 | 0.98 |
| s 0.6 | 0.72 | 0.434 | 0.453 | 0.395 | 0.521 | 0.722 | 0.719 | 0.554 | 0.561 | 0.96 |
| s 0.75 | 0.65 | 0.392 | 0.385 | 0.342 | 0.465 | 0.653 | 0.653 | 0.486 | 0.500 | 0.96 |
| s 0.9 | 0.56 | 0.341 | 0.334 | 0.293 | 0.384 | 0.557 | 0.559 | 0.512 | 0.513 | 0.95 |
| s 1.0 | 0.53 | 0.331 | 0.313 | 0.285 | 0.364 | 0.531 | 0.531 | 0.483 | 0.472 | 0.95 |

- **The share is right, the KL is not.** MA loses about what F loses in every MLP (.44 for .43, .33 for .34; rank .87 to .98 over MLPs), and still reads 29 to 47 % too high from .75 b/w up. So the size of the lost response along G does not fix the KL. *Not tested:* what does. Two candidates: the part of L that is not along G, and the mix of sources, since F's residual is defined by its own clean map while MA's response is not (point 220 saw such a mix fail).
- The error grows with the rate, as V2's did: MA -.3 to +41.0 on the 0.6B, +7.5 to +47.2 on SmolLM2. Its hits at .5 b/w are the start of a drift, not a success.
- Neither variant named in advance repairs it, so no choice after seeing is made.
- **On the second reader's control (M3): the random mask is nearer the joint on six arms of ten, but not because it is right.** It loses .52 to .78 of the response where F loses .27 to .48. The two laws miss on opposite sides (MA too high, MR too low on nine arms of ten). The identity of the neurons does set the lost share; this table cannot show it through the KL.
- MB: attention loses .44 to .63 of its response. Setting that to zero is what costs 94 to 162 %.

## Under 1 bit, the cheapest predictor within 15 %
| predictor | arms within 15 % | mean error | what it needs |
|---|---|---|---|
| **V1** | 10 of 10 | 3.34 | 2 clean passes of each coded group; no displaced pass, no assembled model, no constant |
| C1 | 8 of 8 out of sample | 4.24 | the singles, and TWO assembled models to read its constant |
| F | 10 of 10 | 3.30 | 3 passes, one displaced |
| v4 | 10 of 10 | 4.18 | 5 passes, three displaced |

If assembled models of the family are at hand, C1 is the simplest. If not, V1 is the cheapest: it is the only one of the four that reads neither a displaced pass nor an assembled model.
| difference of mean absolute errors, points | value | 95 % over windows | 95 % over arms | |
|---|---|---|---|---|
| F - V1, 10 arms | -.04 | [-1.36, 1.37] | [-1.94, 1.91] | not separated |
| v4 - V1, 10 arms | +.85 | [-.52, 2.11] | [-.97, 2.66] | not separated |
| F - C1, 8 arms | -1.00 | [-3.86, .37] | [-4.57, 1.97] | not separated |
| v4 - C1, 8 arms | -.13 | [-3.00, 1.11] | [-3.75, 2.88] | not separated |

By model they differ: F is nearer on SmolLM2 (.7 against 3.3), V1 on the 0.6B (3.3 against 5.9).

## The referee's third point: I agree
For neurons deleted and nothing else changed, "what the removed neurons answered in the original at the displaced stream" is G minus the pruned block's own answer there. MA and MB therefore compute the coded MLP's displaced answer under another name; they leave out the coding of the kept neurons and the refit of down. My first sentence, that the objection does not apply to MB, was wrong and is corrected below. It costs nothing now, since both laws fail. The objection does not reach V1.

## Accounting
Asked on 2026-12-28 at about 18:00 (prior-art reading, journal 234), after PREDICT-MASK.md was hashed; it changes no line. Corrected at 19:30 after LINES-MASK-ADDENDUM-1.md. Read from the code (*computed*, not timed). One "pass" = one coded group (attention or MLP) on 32 windows. "Displaced" = the stream moved by the law's OWN predicted error; no law ever sees the true error.
| law | coded, clean stream, validation | coded, clean stream, train | coded, displaced stream, train | coded, displaced stream, validation | passes a group | over the assembled model's one pass a group |
|---|---|---|---|---|---|---|
| assembled model | | | | 1 (its true stream) | 1 | 1 |
| plain sum | 1 | | | | 1 | 1, plus about N/2 passes of the original a group |
| K0 | 1 | | | | 1 | 1 |
| V2 | 1 | 1, plus one second-order derivative there | | | 2 and a derivative | 2 and a derivative |
| **V1** | 1 | 1 | **none** | | 2 | 2 |
| C1 | 1 | | | (2 assembled arms, once, for the constant) | 1 | 1, plus about N/2 passes of the original a group |
| F | 1 | 1 | **1, every group** | | 3 | 3 |
| v4 | 1 | 1 | **3, every group** | | 5 | 5 |
| MA, MA1, MR, NS | 1 | 1 | **1, attention only; MLPs none** | | 3 attention, 2 MLP | 2.5 |
| MAd | 1 | 1 | 1, attention; and the coded DOWN matrix on displaced activations of the original | | 3 attention, 2 MLP and one matrix | about 2.7 |
| **MB** | 1 | 1 | **none** | | 2 | 2 |
- **MA and MB: no coded MLP is run on a displaced stream, but that sentence does not say much.** I first wrote that the reviewer's objection does not apply to MB. **That was wrong** (referee, unify2/CRIT/NOTE.md, attack 2). For neurons deleted and nothing else changed, G minus the removed neurons' answer IS the pruned block's answer at the displaced stream. MA and MB therefore compute the coded MLP's displaced answer under another name, from the original weights and the mask; they leave out only the coding of the kept gate and up and the refit of down. They are closer to an assembled pass of the MLPs than F, whose probe is boiled down to one linear map read on other windows.
- MB still runs nothing of the coded ATTENTION on a displaced stream, but it gets there by putting its loss at zero.
- **V1 is the law that evaluates neither the coded nor the pruned block on a displaced stream**, on any window. It was missing from the first version of this table.
- C1 needs two assembled models to read its constant, then one pass a group and the singles.
- F's one probe is taken at the displacement of v3's train stream, not of its own (as in the duel). MA's is taken at MA's own.
- Counted once: the code runs some clean passes twice for convenience; that is not a need of the law.
- No law runs a coded group on a displaced VALIDATION stream. All of them but the plain sum run the ORIGINAL model on it (one pass a group and a draw, 2 draws), and on the train stream too when they have one.
- The reviewer's point holds for F and v4 too: they read the coded group at a displacement computed by recursion. With the exact error in place of the law's, that recursion IS the assembled forward pass. What keeps them apart from it: the windows (train, not validation) and the summary (one linear map, one or two numbers a group). It is a difference of degree. It does not hold against V1, V2 or K0.
- None of the laws is cheaper than assembling the model: their use is to explain, not to save passes.

## The form proposed for freezing: V1
    d' = d + G - Q G + E + rho eps + sqrt(|G|^2/|g|^2 - rho^2) |eps| z,        rho = <g, G>/|g|^2 a token,
Q, b, eps and the covariance shape read on the clean stream (ridge of the coded group's clean error on the original's clean answer, 32 train windows), G the original group's answer to the law's own d.
- **My pinned rule gave another sentence:** if MA and its variants fail, "the lost response still needs its probe under 1 bit". V1 contradicts that sentence, so I do not write it. What the data say is: the response is not given by the mask, and it does not need a DISPLACED probe; it needs the clean map of the coded group.
- **This choice counts against the blind test.** V1 was fixed in the duel, before any of these arms, and nothing in it was tuned; but it is picked here after seeing ten arms, over F.
- The blind test must carry C1 beside it. A law not separated from one constant has shown little; a family where joint/sum is far from 1.07 to 1.29 would separate them.
- V1 is a law for this regime: on the duel's 25 arms it is at 7.7 %, and at 14 to 20 % too low on 3-bit rounding and independent GPTQ.
- No family is virgin for it: Llama-3.2-1B is in the duel, and Pleias has a 1.0 b/w container assembled on 2026-12-26 (journal 144, 150).

## Not checked
1. Why MA misses with the right share (above).
2. Whether V1's clean map works because these coders are projections; the referee's random stack says a deletion alone gives such a map. Table E1 (next) bears on it.
3. Another container builder, seed or family. One draw of each container, two models: the interval over arms is optimistic.
4. The assembly on train windows on these arms: in E1.

## Checks and deviations
- Code check: F and v4 on s n0.6 within .0002 point of ladder/table.csv. V1 on the two .5 b/w arms equals the duel's file, gap 0. Weights hash the same between mask/, v1/ and ladder/ on every shared arm, and the joints agree.
- ACCOUNTING.md was asked for after the hash and corrected after addendum 1. The first arm's M numbers and V1 were opened at 19:38, after E1's file was hashed.
- MA's one attention probe is at its own train displacement, F's at v3's.
Files: table.csv, windows/, v1/windows/, log/judge.txt, judge.py. Written Mon Dec 28 22:16:19 CET 2026.
