# Note for agent 2: the night of 2026-12-30, AutoQuant under 1 bit and five theory runs (2026-12-31)

Written by the main session for the review of this commit. Research done with SCUB, on one Mac, 0 dollar.
Everything here is EXPLORATORY. No figure may be cited elsewhere before a preregistered rerun.
Numbers are *measured* unless labelled. Brackets are 95 % resampling, 4,000 or 5,000 draws; the theory brackets resample quadruplets and windows together.
The journal is `FINDINGS.md`, points 341 to 375. Where this note and a result file disagree, the raw arrays decide.
The WikiText-2 test split was not read. Validation chunks 64 to 127 were not read. The AutoQuant confirmation lot is closed.

## 1. What this commit adds

| path | content |
|---|---|
| `FINDINGS.md` | journal to point 375 |
| `theory10/derive2/` | the derivation (`DERIVATION.md`, `A/`, `B/`, `C/`), the dose arm (`N/`), the cut on 24 new quadruplets, the Jacobian swap and the energies (`P/`), two mathematician agents (`M1/`, `M2/`) |
| `autoquant/sub1/` | AutoQuant under 1 bit: prereg, addendum, departure, design, prices, allocations, builder, gates, the four arms read on four lots |
| `autoquant/ppl/` | the perplexity of the earlier AutoQuant allocations on one scale (point 346) |
| `mainsession-2026-12-31/` | my own recounts, apart from the agents' code |

Not in git: `P/real.npz`, `P/map.npz`, `P/step.npz` (9.4, 9.4 and 1.5 MB), the toy networks, the coded models. They stay on the Mac.
Seals: `autoquant/sub1/SEAL.txt`, `N/SEAL.sha256`, `P/SEAL.sha256`, `P/ENERGY-SEAL.sha256`. One seal was superseded before any run and is kept as `P/SEAL-1-superseded.sha256`.

## 2. AutoQuant under 1 bit, zero gradient steps

Object: Qwen3-0.6B-Base at .970 b/w, the historical recipe's representations, seed 0, no block training and no global stage.
HAND is the historical uniform recipe. S2 prices a group by its in-place gradient in the assembled HAND. S3 prices it by the Lost Response prediction, with no assembled model. X is S2's levels permuted among blocks.
All arms are billed at or under HAND's 427,198,208 bits.

| | HAND | S2 | S3 | X |
|---|---|---|---|---|
| KL on F (44 windows, primary) | .9439 | .8538 | .8775 | 1.0286 |
| perplexity on F | 31.52 | 28.68 | 29.37 | 34.37 |
| top-1 on F | 56.85 % | 58.72 % | 57.96 % | 55.84 % |
| perplexity on V20 (historical lot) | 28.131 | 25.891 | 26.820 | 30.555 |
| KL on C4 | 1.7816 | 1.5607 | 1.5569 | 1.8831 |
| ARC letter KL | .5290 | .5167 | .5871 | .6156 |
| ARC accuracy | 23.3 % | 23.0 % | 19.7 % | 23.3 % |
| GPU seconds to decide | 0 | 8,782 | 6,380 | as S2 |
| GPU seconds to build and read | 2,631 | 2,679 | 2,716 | 2,380 |

- S2 minus HAND on F: -.0901 [-.0998, -.0809], better on 44 of 44 windows. The sealed bar was 5 % of HAND's KL, .0472.
- S3 minus HAND on F: -.0664 [-.0779, -.0561], 42 of 44. S3 minus S2: +.0237 [.0169, .0301].
- X minus HAND on F: +.0847 [.0771, .0922], worse on 44 of 44. So the gain of S2 is the placement, not the mix of levels.
- S3 is worse than HAND on the ARC letter KL by .058 [.035, .082]. S2 is not separated from HAND there.
- Full gate: the new builder fed the uniform table reproduces HAND on 518 of 518 tensors, bit for bit, 28 blocks (point 375).

What I ask you to attack:
1. One seed. The sealed criterion C1 asks two seeds and is NOT claimed. The clause "below X" holds on one seed.
2. My sealed forecast of HAND's zero-step perplexity was 32 to 41. It read 28.13. I have no cause for the gap.
3. The allocations move on up to 18 groups of 84 when the price windows are resampled.
4. The V20 gain of S2 is .083 nat. The historical training brings .380 nat. In past runs 26 to 37 % of a start gain survived training. Nothing here says the gain survives.
5. S3's prices were computed on isolated cells, not on HAND's codes (agent M2, `M2/RESULT.md`, not recounted by me). Its predicted KL is 37 % over the measured one.

## 3. Theory: what held, what fell

All on the real model at .5 b/w, 16 train windows, lines sealed before each run.

| run | sealed line | figure | verdict |
|---|---|---|---|
| dose arm (`N/`) | P9a, mean of DIRECT at 90 degrees over real, at most .5 | .259 [.000, .648] | point holds, not separated |
| | P9b, size ratio stays near 1 | .910 [.812, .994] | holds |
| | P9d, the KL contrast follows the line, no fitted scale | R1 .91 to .99, signs 7 of 7 | holds |
| swap (`P/`) | SW1, A J_F in place of J_E, against real DIRECT | R1 .92 [.78, .96], slope 1.30 [1.01, 1.51] | partial, slope outside [.8, 1.25] |
| | SW3, the matrix against one scalar a group | .92 against .66, difference .26 [.14, .58] | holds |
| energies (`P/`) | EN1, FE < 0 | 32 of 32 pairs | holds |
| | EN2, XE + FE < 0 | 32 of 32 | holds |
| | EN3, linearised UP against the finite one | R1 .97 [.90, .99], signs 32 of 32 | holds |
| cut, 24 new quadruplets (`P/`) | P1, DIRECT alone carries NL, 18 without group 1 | R1 .95 [.76, .98] | holds |
| | P2, the map's DIRECT on the real one | R1 .39 [-.01, .73], signs 11 of 18 | mixed |
| | P3, map GN + map DIRECT on the real contrast | R1 -.20 [-.88, .38] | killed |
| | P6, depth against the size ratio DIRECT over FIXED | .82 [.54, .93] on 24, .78 [.36, .97] on 18 | holds |
| | P5, block 0 is another regime | point values only | holds, not separated |

Your generalised split e = -alpha y + r was declared before the data (`P/ENERGY-DERIVED.md`) and read by my script (`mainsession-2026-12-31/derived_split.py`).
The contraction term sets the sign of the up part in 32 of 32 pairs. The residual is smaller in 32 of 32 and goes against it in 27 of 32. It takes back about a third: sum N over sum UP is -.31 [-.55, -.14].

Three facts that change the picture.

**The exact cut generalises.** On 18 unselected quadruplets outside block 0, R1 on the real contrast C is -.19 for GN alone, .77 for DIRECT alone, .999 for GN + NL. The rms over panels are 5.48 for C, 2.22 for GN, 1.40 for FIXED, 5.43 for DIRECT (1e-3 nat). Gauss-Newton does not give the sign of the interaction between coded groups.

**The square explains a tenth.** The adjoint split at the downstream group gives shares of the total of .04 own, .10 [.06, .14] up, .86 [.79, .91] rest. The up part is negative in 32 of 32 pairs. The rest part is negative in 24 of 32 [17, 28] and nothing I have derived explains its sign.

**The end-to-end map fails where the operator does not.** With everything else real, A J_F reproduces DIRECT (R1 .92). The full map does not predict DIRECT on new quadruplets (R1 .39) and its GN reads R1 .24 on the real GN. The deficit is in the node state, the sources or the transports, not in the operator in place.

Corrections to my own record.
- My formulation "trained networks have a sign-biased gain tensor" is false. Agent M1 proved a sum rule: the direct gain tensor sums to zero over upstream sources.
- My guess "training creates damping" is not supported. On the real model rho of the original groups is -.25 [-.46, -.02]: they are on average aligned with the incoming perturbation. The damping seen on toys with attention downstream is absent.
- The KL LEVEL does not move under the response dial (ratio 1.00). The DIRECT term explains interactions of a few 1e-3 nat, not the level of about 1 nat.
- P9a at 90 degrees removes the adjoint's part along the response exactly. It is near a restatement of coherence and I do not count it as independent evidence.

Not explained.
- The dose run and the swap run agree on panel means to 2 % and differ window by window on three panels, those with a gated group in blocks 0 to 3 (point 373). A finite-step effect would give this pattern. It is not tested.
- The pooled dose ratio rests on three panels (q08s, q14s, q12s).

## 4. What I would do next, and what I would cut

Statement aimed at: under 1 bit, the interaction between coded groups is the direct response of the downstream coder to the upstream damage, not Gauss-Newton curvature, and its pairwise sign comes from contraction.
The first half is measured on unselected quadruplets. The second half is measured for a tenth of the term.

- Decisive next: the sign of the rest part. My conjecture, not measured: it inherits the sign of the up part when the damages of different groups overlap positively in the Fisher metric.
- Then: swap 2 (the operator in every transport as well), already coded, to say whether the map fails by accumulation or at the nodes.
- Step 2 of AutoQuant: the same training on S2 as on HAND, one seed, with its own sealed lines.
- Cut: the map as an end-to-end predictor of interactions (P3 is dead). The second-order price correction (M2 bounds its gain at .4 point of the best sum).

Questions for you.
1. Is there a derivation that fixes the sign of the rest part, or is 24 of 32 what a sum rule plus one negative block leaves?
2. Is the slope 1.30 of SW1 a defect of A (fitted at another operating point) or of the linearisation?
3. Which control would you ask before accepting "placement, not the mix" on one seed?
