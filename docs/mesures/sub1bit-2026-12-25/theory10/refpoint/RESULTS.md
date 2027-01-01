# RESULTS. Does the switch between the gradient and the plain sum happen at the same remaining-damage fraction on the two new anchors? NO: [.304, .344] on N1 (SmolLM2-360M, GPTQ 3 bits) and [.591, .675] on N2 (Qwen3-0.6B-Base, 1.0 b/w container)

**The switch itself replicates: on both new anchors it happens once, the gradient G better before, the plain sum PS better after. The proposed variable does not: the two crossings in r = KL(G's set) / KL(anchor) differ by .28 (paired windows bootstrap, 95 %: .09 to .40). Counted in groups restored they are at .302 to .349 and .236 to .309, not separated ([-.18, +.15]).** Six anchors together: one threshold on r puts 6 points of 47 on the wrong side, one threshold on the number of groups puts 1.

*Measured* Tue Dec 29 2026, 0 dollar, Mac GPU under the lock, 1,833 s. Seal 14:54:02 (LINES.md 74483c7d, PREDICT.md 684df9ad, refpoint.py ba2581fc, judge.py a54de9f3, lots.json 48255a73), ADDENDUM-1 14:56:27 (b0d92c9b), both before any restored set of either anchor was read. N1: DECISIONS.json dabc77bf 14:58:33, evaluation opened 14:58:49, eval.npz ad5e41d9. N2: 76fc4f38 15:11:34, opened 15:11:57, eval.npz 5e95478a. All seal hashes recheck. Test split never read.

Code check: N1 .69660 nat for .69660 stored; N2 1.24341 for 1.24341, weights' hash identical to the stored run's. Slope over finite difference 1.000 on both; gates at 1 equal the restoration by weights to five decimals.

## Part 1: the four known anchors (from stored arrays, NOT blind; `part1.txt`, `part1b.txt`)
Bracket = the two sizes around the change of sign of the window median of KL(PS) - KL(G). In parentheses, the interpolated crossing.
| anchor | sizes | r | groups restored | weights restored (G's set) |
|---|---|---|---|---|
| Qwen .5 b/w container | 12, 27 | [.396, .668] (.42) | [.218, .491] (.47) | [.188, .471] (.45) |
| SmolLM2 .5 b/w container | 6, 12 | [.610, .691] (.64) | [.095, .190] (.16) | [.063, .126] (.10) |
| Qwen GPTQ 3 bits | 12, 27 | [.239, .454] (.35) | [.218, .491] (.35) | [.174, .428] (.30) |
| Qwen rounding 3 bits | 12, 27 | [.273, .505] (.46) | [.218, .491] (.27) | [.232, .493] (.29) |
| largest / smallest midpoint | | 1.88 | 2.48 | 3.83 |

Two corrections to the first reading. SmolLM2's switch lies between 6 and 12 groups, at r about .64, not between 12 and 31 (at 12, median -.039, 19 windows of 32; the mean, -.009 [-.067, +.049], is not separated). On the Qwen container the switch is not established: PS is ahead at 27 by .026 [-.064, +.013], and 57 % of the window draws cross on the median.
Which variable puts the four closest? r by the ratio asked for. That ratio favours a variable that lives near 1: written as the fraction LEFT coded, groups give 1.33 and weights 1.42. By the best single threshold, which no change of scale moves, r, groups and weights (G's set) all miss 1 point of 18. The known anchors do not separate the variables.

## Part 2: the new anchors
32 windows, KL in nat, 4 random sets a size. GMIX = G's order forced to PS's count of attention and MLP groups.

N1, SmolLM2-360M, independent GPTQ 3 bits, 63 groups, anchor .6756.
| k | groups restored | weights G / PS | KL G | KL PS | KL random | r (G) | PS - G, mean [CI95] | window median | KL GMIX | PS - GMIX, mean [CI95] |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.016 | 0.008 / 0.008 | 0.5687 | 0.5687 | 0.6508 | 0.842 | +0.0000 [+0.0000, +0.0000] | +0.0000 | 0.5687 | +0.0000 [+0.0000, +0.0000] |
| 3 | 0.048 | 0.024 / 0.039 | 0.4949 | 0.5010 | 0.6281 | 0.732 | +0.0061 [+0.0015, +0.0107] | +0.0060 | 0.4954 | +0.0056 [-0.0012, +0.0124] |
| 6 | 0.095 | 0.063 / 0.063 | 0.4088 | 0.4194 | 0.5769 | 0.605 | +0.0106 [+0.0072, +0.0139] | +0.0107 | 0.4088 | +0.0106 [+0.0072, +0.0139] |
| 10 | 0.159 | 0.110 / 0.110 | 0.3361 | 0.3404 | 0.5295 | 0.497 | +0.0043 [-0.0011, +0.0097] | +0.0052 | 0.3361 | +0.0043 [-0.0011, +0.0097] |
| 14 | 0.222 | 0.157 / 0.173 | 0.2889 | 0.2905 | 0.4516 | 0.428 | +0.0016 [-0.0029, +0.0061] | +0.0035 | 0.2934 | -0.0030 [-0.0077, +0.0017] |
| 19 | 0.302 | 0.197 / 0.260 | 0.2326 | 0.2416 | 0.3955 | 0.344 | +0.0090 [+0.0025, +0.0155] | +0.0139 | 0.2430 | -0.0013 [-0.0086, +0.0060] |
| 22 | 0.349 | 0.236 / 0.299 | 0.2051 | 0.1997 | 0.3691 | 0.304 | -0.0054 [-0.0106, -0.0002] | -0.0019 | 0.2122 | -0.0125 [-0.0207, -0.0044] |
| 25 | 0.397 | 0.291 / 0.354 | 0.1790 | 0.1701 | 0.3108 | 0.265 | -0.0090 [-0.0148, -0.0031] | -0.0026 | 0.1859 | -0.0158 [-0.0228, -0.0088] |
| 28 | 0.444 | 0.362 / 0.409 | 0.1585 | 0.1492 | 0.2891 | 0.235 | -0.0093 [-0.0148, -0.0038] | -0.0053 | 0.1550 | -0.0059 [-0.0107, -0.0010] |
| 31 | 0.492 | 0.417 / 0.465 | 0.1340 | 0.1290 | 0.2672 | 0.198 | -0.0050 [-0.0098, -0.0002] | -0.0029 | 0.1351 | -0.0062 [-0.0115, -0.0008] |
| 34 | 0.540 | 0.488 / 0.504 | 0.1164 | 0.1049 | 0.2219 | 0.172 | -0.0115 [-0.0158, -0.0072] | -0.0104 | 0.1133 | -0.0084 [-0.0123, -0.0045] |
| 38 | 0.603 | 0.583 / 0.583 | 0.0923 | 0.0851 | 0.1954 | 0.137 | -0.0072 [-0.0110, -0.0034] | -0.0062 | 0.0923 | -0.0072 [-0.0110, -0.0034] |
| 42 | 0.667 | 0.661 / 0.661 | 0.0730 | 0.0651 | 0.1646 | 0.108 | -0.0079 [-0.0103, -0.0055] | -0.0070 | 0.0730 | -0.0079 [-0.0103, -0.0055] |
| 47 | 0.746 | 0.748 / 0.748 | 0.0468 | 0.0432 | 0.1032 | 0.069 | -0.0036 [-0.0045, -0.0027] | -0.0034 | 0.0468 | -0.0036 [-0.0045, -0.0027] |
| 53 | 0.841 | 0.890 / 0.858 | 0.0256 | 0.0240 | 0.0671 | 0.038 | -0.0016 [-0.0023, -0.0008] | -0.0014 | 0.0246 | -0.0006 [-0.0019, +0.0007] |

N2, Qwen3-0.6B-Base, 1.0 b/w container, 55 groups, anchor 1.2151.
| k | groups restored | weights G / PS | KL G | KL PS | KL random | r (G) | PS - G, mean [CI95] | window median | KL GMIX | PS - GMIX, mean [CI95] |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.018 | 0.022 / 0.022 | 1.1746 | 1.1986 | 1.1911 | 0.967 | +0.0240 [+0.0106, +0.0374] | +0.0238 | 1.1746 | +0.0240 [+0.0106, +0.0374] |
| 3 | 0.055 | 0.051 / 0.065 | 1.1028 | 1.1459 | 1.1329 | 0.908 | +0.0432 [+0.0329, +0.0535] | +0.0400 | 1.1036 | +0.0424 [+0.0261, +0.0586] |
| 6 | 0.109 | 0.101 / 0.130 | 0.9949 | 1.0346 | 1.0885 | 0.819 | +0.0397 [+0.0257, +0.0537] | +0.0413 | 1.0205 | +0.0141 [+0.0005, +0.0277] |
| 9 | 0.164 | 0.152 / 0.196 | 0.9128 | 0.9558 | 1.0064 | 0.751 | +0.0430 [+0.0288, +0.0573] | +0.0410 | 0.9347 | +0.0212 [+0.0081, +0.0342] |
| 13 | 0.236 | 0.225 / 0.275 | 0.8206 | 0.8269 | 0.9176 | 0.675 | +0.0063 [-0.0121, +0.0248] | +0.0165 | 0.8355 | -0.0086 [-0.0203, +0.0032] |
| 17 | 0.309 | 0.290 / 0.355 | 0.7179 | 0.7006 | 0.8118 | 0.591 | -0.0173 [-0.0377, +0.0032] | -0.0026 | 0.7290 | -0.0284 [-0.0400, -0.0168] |
| 20 | 0.364 | 0.341 / 0.413 | 0.6777 | 0.6314 | 0.7509 | 0.558 | -0.0463 [-0.0694, -0.0232] | -0.0372 | 0.6592 | -0.0278 [-0.0411, -0.0144] |
| 22 | 0.400 | 0.377 / 0.449 | 0.6171 | 0.5676 | 0.7113 | 0.508 | -0.0495 [-0.0748, -0.0242] | -0.0321 | 0.5938 | -0.0262 [-0.0384, -0.0139] |
| 25 | 0.455 | 0.435 / 0.507 | 0.5277 | 0.4895 | 0.6143 | 0.434 | -0.0382 [-0.0587, -0.0177] | -0.0300 | 0.5098 | -0.0203 [-0.0270, -0.0136] |
| 27 | 0.491 | 0.464 / 0.543 | 0.4845 | 0.4448 | 0.5872 | 0.399 | -0.0397 [-0.0594, -0.0200] | -0.0308 | 0.4572 | -0.0124 [-0.0176, -0.0072] |
| 30 | 0.545 | 0.522 / 0.587 | 0.4177 | 0.3766 | 0.4980 | 0.344 | -0.0412 [-0.0594, -0.0230] | -0.0215 | 0.3863 | -0.0098 [-0.0157, -0.0039] |
| 33 | 0.600 | 0.587 / 0.645 | 0.3602 | 0.3147 | 0.4320 | 0.296 | -0.0454 [-0.0622, -0.0286] | -0.0367 | 0.3177 | -0.0030 [-0.0080, +0.0021] |
| 37 | 0.673 | 0.667 / 0.703 | 0.2765 | 0.2359 | 0.3610 | 0.228 | -0.0406 [-0.0510, -0.0303] | -0.0343 | 0.2551 | -0.0193 [-0.0249, -0.0137] |
| 41 | 0.745 | 0.754 / 0.775 | 0.1838 | 0.1726 | 0.2619 | 0.151 | -0.0113 [-0.0143, -0.0082] | -0.0110 | 0.1834 | -0.0109 [-0.0150, -0.0067] |
| 47 | 0.855 | 0.855 / 0.877 | 0.0977 | 0.0845 | 0.1474 | 0.080 | -0.0132 [-0.0169, -0.0095] | -0.0133 | 0.0954 | -0.0110 [-0.0140, -0.0079] |

Interpolated crossings, windows bootstrap 95 %: r .308 [.232, .508] and .602 [.577, .692]; groups restored .344 [.157, .442] and .299 [.232, .316].

## Six anchors
| variable | Q .5 | S .5 | Q GPTQ3 | Q round3 | N1 | N2 | largest / smallest | sd of logs | points on the wrong side of the best threshold, of 47 |
|---|---|---|---|---|---|---|---|---|---|
| r | .532 | .650 | .347 | .389 | .324 | .633 | 2.01 | .308 | 6 (6.1 % of the summed difference) |
| groups restored | .355 | .143 | .355 | .355 | .325 | .273 | 2.48 | .358 | 1 (.9 %) |
| weights restored, G's set | .330 | .094 | .301 | .362 | .217 | .257 | 3.83 | .491 | 1 (.9 %) |
| groups left coded | .645 | .857 | .645 | .645 | .675 | .727 | 1.33 | .113 | 1, same split |
| weights left coded | .670 | .906 | .699 | .638 | .783 | .743 | 1.42 | .126 | 1, same split |

The rule "PS once about 30 % of the groups are restored" (threshold at .305) is right at 46 points of 47; the miss is SmolLM2 .5 b/w at 12 groups. It was fitted on these points.

## Lines
| line | my odds | verdict | numbers |
|---|---|---|---|
| (a) one switch on each, G first, PS last | .55, kill .12 | **HOLDS** | one change of sign in the median on both. On N1, G's lead is not separated at 10 and 14 groups. PS separated ahead at all 9 sizes after the switch on N1, at 9 of 10 on N2 (not at 17) |
| (b) both brackets inside [.25, .55] | .38, kill .12 | **FAILS, not killed** | N1 inside; N2 [.591, .675] entirely outside; the kill needed above .70 or under .15 |
| (c) r closer together than groups or weights restored | .68 | **HOLDS as written, and must not be used** | 2.01 against 2.48 and 3.83; but 1.33 and 1.42 for the fractions left, and r is the worst of the variables on the threshold count. The sealed condition for writing "r is the variable" is not met |
| (d) type mix explains at least half of PS's lead after the switch | N1 .40, N2 .35 | **N1 no; N2 yes, on the edge** | N1 -.125 [-.466, .100]; N2 .507 [.255, .655], not separated from .5 (post hoc bootstrap) |

On (d): on N2 the type mix enlarges PS's lead but does not create the switch. Against GMIX, PS still loses at 1 to 9 groups and still wins from 13 on (separated at 9 of the 10 sizes after the switch). The volume reading by single benefits is false: PS's sets have the smaller summed single benefits at 18 of those 19 sizes.
Beside: anchor KLs inside my ranges; PS lower at the largest size on both (.85 each); groups left closer than r by the same ratio (.65), yes; r strictly best on the threshold count (.35), no. My interpolated guesses for r* were .45 and .47, for .31 and .60 measured.

## What does not hold
- "The winner changes at a fixed functional distance to the original": not in this unit, KL remaining. On six anchors r* runs from .31 to .64.
- "About .4": two anchors of six sit above .59, one at .31.
- The number of groups is not a law either: SmolLM2 .5 b/w switches at .12 to .21 of the groups (bootstrap), outside N2's .23 to .32.
- The gain at stake is small on N1: PS's largest lead is 1.7 % of the anchor's KL, G's 1.6 %. On N2, 4.1 % and 3.6 %. The choice between G and PS matters less there than choosing at all: at 31 groups on N1, random removes 60 % of the damage, G 80 %, PS 81 %; at 27 on N2, 52 %, 60 %, 63 %.
- The plain sum is a poor price for small moves: on N2 the mean of the random sets beats it at 1 and 3 groups.

## What the reference-point idea keeps
The order of the two winners, G near the anchor and PS near the original, is now seen on six anchors of six (one of them not separated after the switch), and neither volume nor type mix removes it on the two where that was tested. The idea is alive as a direction, not as a fixed distance. Post hoc, not a finding: the three 3-bit anchors switch at r .31 to .46, the three containers at .42 to .64.

## Limits
Two model families, both already in the known set; N1 and N2 share their 32 validation windows; one draw of the price lot; nested sets, so the sizes are not independent tests; the four known brackets are wide (three of them run from 22 % to 49 % of the groups), so the six-anchor comparisons lean on N1, N2 and SmolLM2 .5 b/w. The threshold counts are weighted toward N1 and N2, which bring 29 of the 47 points. The distance in weights or in activations was not measured: only KL was.

## Deviations
- **N2's file.** The order named `theory/untrained/b1.0` and the value 1.243; that file reads 1.39599 on the bench. The value belongs to `theory7a/w/Q06`, same builder and rate, 32 calibration windows instead of 12. The sealed check stopped the first; ADDENDUM-1 replaced it before any price. Nothing else changed. `refpoint_n2.py` is `refpoint.py` with that path and a hash comparison.
- The MPS driver reported up to 18.4 GB allocated during N2's check (12.4 on N1). If the 4 GB limit meant memory and not disk, it was not respected. Disk: 30 MB, no weights built, nothing to remove.
- `posthoc.py` (bootstrap of (d), GMIX as a switch, difference of the crossings) was written after `judge.txt` was read.
