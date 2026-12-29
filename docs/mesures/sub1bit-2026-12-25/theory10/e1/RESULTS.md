# RESULTS E1: the referee's control table on the ten known containers
**(a) FIRES: with Q' fitted at an isotropic displacement of the same norm, F is 25 to 32 % too low on 10 arms of 10. (b) does NOT fire: V1 is within 5 points of F on 6 arms of 10, for 8. (c) FIRES by the point, not decided: the constant is at 4.17 % against F's 3.30. (d) does NOT fire: rank 8 is at 212 %.**

| kill line | verdict | numbers | share of draws in which it fires: windows, arms | my odds |
|---|---|---|---|---|
| (a) Q' off the trajectory over 15 % on 5 arms of 10 | **fires** | 10 of 10, -25.1 to -32.1 % | 1.00, 1.00 | .35 |
| (b) V1 within 5 points of F on 8 of 10 | **does not fire** | 6 of 10; gaps 1.0 to 11.9 points | .00, .17 | .70 |
| (c) constant within 2 points of F | **fires, not decided** | 4.17 against 3.30, +.88 [+.17, +4.63] over windows, [-1.78, +3.84] over arms | .79, .78 | .55 |
| (d) rank 8 within 2 points of the full map | **does not fire** | 212.5 against 3.3 | .00, .00 | .15 |

*Measured* Mon Dec 28 2026, 22:15 to 23:31 CET, 57 min of Mac GPU, 0 dollar. NOT blind. PREDICT-E1.md hashed 19:38:44, before any number. 32 validation windows, 2 draws; test split never opened. Nothing was changed after the table was read.

## What the four verdicts change, in the referee's words and against the table
- **(a)** "The claim holds only as a description of the assembled trajectory, and the probe-free claim is dead for containers." The line fires without doubt. **But its consequence, as worded, does not fit two other columns.** V1's map is fitted on no displacement at all, only on the clean answers, and is within 6 % on the ten arms. And the map fitted at ANOTHER arm's displacement stays within 14 % on the four arms where it exists. What fails is a map fitted on NOISE of the right size. So the map depends on what kind of input it is fitted on: a real signal or a real error, not a random direction. *That is my reading; the line stands as fired.*
- **(b)** V1 and F are equally good in mean (3.34 and 3.30) but miss on opposite sides: F is low on the 0.6B, V1 is high there. Their gap reaches 11 and 12 points. **So this line does not make the displaced probe redundant; what mask/ showed is weaker: the two are not separated in accuracy.**
- **(c)** One constant, 1.166 for the 0.6B and 1.157 for SmolLM2, each fitted on the other model, is within 10.5 % on the ten arms. Whether a law is needed under 1 bit on these two families for the KL is not settled by ten arms. The constant says nothing of top-1 or cross-entropy, where F and V1 are within 1 point and 3.4 %.
- **(d)** Few DIRECTIONS do not do it: rank 8 is as bad as losing nothing, rank 64 little better. **One NUMBER a group does far more:** the scalar is within 11.2 % on the ten arms (7.0 in mean), the diagonal within 12.2 % (7.6). Neither passes the bar of 2 points (+3.7 and +4.3), and both read top-1 too high, by 4 to 9 points for the scalar.

## KL, signed error in %
| arm | joint, nat | F | V1 | constant | scalar | diagonal | rank 8 | rank 64 | isotropic | other arm's displacement | other arm's map | assembled, train windows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q 0.5 | 2.402 | -6.9 | -2.0 | -3.2 | -9.4 | -10.6 | +207.5 | +153.1 | -32.1 | -13.9 | +50.3 | +0.8 |
| q 0.6 | 2.015 | -6.0 | +2.0 | -1.6 | -9.8 | -10.8 | +212.5 | +156.6 | -30.9 |  |  | +0.8 |
| q 0.75 | 1.694 | -4.6 | +1.6 | -1.7 | -9.3 | -10.5 | +208.4 | +156.6 | -30.3 |  |  | +1.8 |
| q 0.9 | 1.389 | -5.2 | +5.9 | +5.2 | -9.6 | -10.2 | +211.3 | +157.8 | -26.9 | -0.5 | -32.7 | +0.0 |
| q 1.0 | 1.243 | -6.8 | +5.2 | +4.4 | -11.2 | -12.2 | +199.9 | +145.7 | -27.4 |  |  | +0.4 |
| s 0.5 | 3.212 | -0.1 | +4.1 | +8.4 | +2.2 | -6.2 | +193.2 | +140.6 | -29.6 | -8.7 | +52.8 | -0.3 |
| s 0.6 | 2.800 | -0.2 | +1.3 | +1.6 | +2.6 | -5.5 | +200.5 | +150.1 | -30.1 |  |  | -0.3 |
| s 0.75 | 2.357 | +1.0 | +4.4 | -2.8 | +4.4 | -3.8 | +222.3 | +158.2 | -28.1 |  |  | +1.8 |
| s 0.9 | 2.098 | +0.8 | +1.8 | -10.5 | +1.8 | -4.5 | +218.6 | +152.3 | -29.1 | +3.4 | -32.7 | +0.9 |
| s 1.0 | 1.979 | +1.4 | +5.1 | -2.4 | +9.5 | +1.9 | +250.5 | +170.8 | -25.1 |  |  | -1.2 |

q Qwen3-0.6B-Base, s SmolLM2-360M, then the rate in b/w. F, V1: mask/'s. Constant: c x plain sum, c fitted on the other model's five arms. Scalar to rank 64: cuts of F's fitted Q', taken in the metric of the response it was fitted on. Isotropic: Q' fitted again at a random direction with |d| of the law token by token. Other arm: .5 with .9 b/w and back.
| mean absolute error | F | V1 | constant | scalar | diagonal | rank 8 | rank 64 | isotropic | assembled, train windows |
|---|---|---|---|---|---|---|---|---|---|
| ten arms | 3.30 | 3.34 | 4.17 | 6.98 | 7.62 | 212.5 | 154.2 | 28.97 | **.83** |
| 0.6B | 5.90 | 3.33 | 3.21 | 9.86 | 10.86 | 207.9 | 154.0 | 29.55 | .76 |
| SmolLM2 | .69 | 3.34 | 5.13 | 4.10 | 4.39 | 217.0 | 154.4 | 28.39 | .90 |

On the four arms with both: F 3.25, other arm's displacement 6.62, isotropic 29.4, other arm's map 42.1.

## Top-1 agreement with the original, in %
| arm | measured | F | V1 | scalar | diagonal | rank 8 | rank 64 | isotropic | other arm's displacement | other arm's map | assembled, train windows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q 0.5 | 33.2 | 34.9 | 33.0 | 40.6 | 38.9 | 11.8 | 17.0 | 41.9 | 36.4 | 25.6 | 32.6 |
| q 0.6 | 37.9 | 38.9 | 36.7 | 44.0 | 42.7 | 14.3 | 19.1 | 45.6 |  |  | 36.3 |
| q 0.75 | 43.0 | 43.7 | 42.1 | 48.0 | 47.1 | 18.2 | 22.8 | 49.7 |  |  | 40.9 |
| q 0.9 | 47.9 | 49.1 | 46.3 | 52.3 | 51.2 | 24.0 | 28.5 | 53.8 | 47.8 | 54.9 | 47.0 |
| q 1.0 | 50.0 | 52.3 | 49.5 | 55.7 | 55.1 | 27.6 | 32.5 | 56.5 |  |  | 49.5 |
| s 0.5 | 28.2 | 28.2 | 26.9 | 37.0 | 37.5 | 6.5 | 10.9 | 36.9 | 30.4 | 19.5 | 28.5 |
| s 0.6 | 32.0 | 33.3 | 31.2 | 39.7 | 40.4 | 8.8 | 13.7 | 40.6 |  |  | 32.9 |
| s 0.75 | 35.4 | 35.3 | 33.6 | 42.0 | 43.0 | 12.0 | 18.3 | 43.3 |  |  | 35.3 |
| s 0.9 | 38.0 | 38.5 | 37.9 | 44.4 | 44.6 | 14.7 | 20.5 | 46.6 | 38.1 | 47.7 | 38.7 |
| s 1.0 | 40.9 | 41.7 | 40.0 | 44.8 | 45.5 | 13.3 | 20.4 | 48.0 |  |  | 42.1 |

Mean absolute gap, points: assembled on train .89, V1 .91, F .95, diagonal 5.96, scalar 6.21, isotropic 7.66, rank 64 18.3, rank 8 23.5. The constant has none.

## Excess cross-entropy on the true next token, nat
| arm | measured | F | V1 | scalar | diagonal | rank 8 | rank 64 | isotropic | other arm's displacement | other arm's map | assembled, train windows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q 0.5 | 2.282 | 2.124 | 2.234 | 2.061 | 2.029 | 7.220 | 5.916 | 1.532 | 1.958 | 3.481 | 2.366 |
| q 0.6 | 1.907 | 1.792 | 1.946 | 1.715 | 1.694 | 6.153 | 5.032 | 1.306 |  |  | 1.970 |
| q 0.75 | 1.599 | 1.532 | 1.618 | 1.449 | 1.427 | 5.093 | 4.232 | 1.103 |  |  | 1.675 |
| q 0.9 | 1.305 | 1.238 | 1.382 | 1.174 | 1.163 | 4.200 | 3.468 | 0.946 | 1.297 | 0.880 | 1.338 |
| q 1.0 | 1.152 | 1.071 | 1.209 | 1.017 | 1.003 | 3.596 | 2.930 | 0.823 |  |  | 1.195 |
| s 0.5 | 3.163 | 3.141 | 3.273 | 3.212 | 2.941 | 9.391 | 7.681 | 2.189 | 2.863 | 4.864 | 3.208 |
| s 0.6 | 2.766 | 2.740 | 2.784 | 2.797 | 2.570 | 8.387 | 6.955 | 1.890 |  |  | 2.824 |
| s 0.75 | 2.292 | 2.320 | 2.391 | 2.383 | 2.191 | 7.560 | 6.035 | 1.619 |  |  | 2.401 |
| s 0.9 | 2.053 | 2.064 | 2.077 | 2.064 | 1.933 | 6.658 | 5.257 | 1.420 | 2.120 | 1.360 | 2.126 |
| s 1.0 | 1.931 | 1.957 | 2.030 | 2.119 | 1.971 | 6.925 | 5.332 | 1.435 |  |  | 1.971 |

Mean absolute relative gap: V1 3.1 %, assembled on train 3.2, F 3.4, scalar 6.8, diagonal 8.3, isotropic 30, rank 64 160, rank 8 220.

## What the maps look like (medians over groups, by arm)
- **Q' is spread over many directions.** Of the energy of Q' G in MLPs, rank 8 leaves out .85 to .92, rank 64 .61 to .68, the best scalar .45 to .60. In attention: .63 to .85, .36 to .60, .35 to .52. A coded group loses a part of nearly everything it answers, which one number describes better than 64 directions.
- **The isotropic map loses too much:** its share <Q'G, G>/|G|^2 on the law's own response is .32 to .55 in MLPs, .05 to .07 over F's own lost share on validation, and .53 to .70 in attention. That is the side on which its KL misses. Its distance to F's map is .35 to .49.
- The other arm's displacement gives a nearer map (.20 to .31).
- The other arm's own map fails as expected (-33 to +53 %): it carries another rate's loss.

## Not checked
1. Why noise gives a larger lost share than a real error. Whether a clean map, a real error and noise order themselves the same way outside containers.
2. V1's map cut to a scalar: it would be a law with one clean number a group and no displaced pass. **Not run, and it is the natural next column.**
3. The scalar's top-1 miss: what the cut takes away that the KL does not see.
4. disp and swap exist on four arms. One seed for the isotropic direction. Two models, one builder.
5. The random-weight twin of the referee's section 1.6.
6. The interval over arms treats ten arms of two models as independent; it is optimistic.

## Checks and deviations
- F equals mask/'s run on the ten arms, gap 0 on every window. The containers are mask/'s own, kept compressed: weights hash the same; none was built again.
- The off-trajectory line is read two ways in LINES-E1.md; "isotropic" was scored, as pinned, and both other-arm versions are shown.
- No column was cut; the run ended before 01:00.
- keep/ still holds the eight containers (6.1 GB) for a later run; it can be deleted.
Files: table.csv, windows/, log/judge.txt, judge.py, e1.py. Written Mon Dec 28 23:32:47 CET 2026.
