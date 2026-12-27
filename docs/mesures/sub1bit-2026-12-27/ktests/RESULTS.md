# RESULTS: K0 and K1 (design2/R/KILLS.md), 2026-12-27, Mac GPU, 0 $

## Verdicts
- K0, L1 final(S0) <= final(U) - 0.10: **HOLDS** (-0.288 nat).
- K0, L2 final(S) <= final(U) - 0.03: **HOLDS** (-0.075 nat).
- K1, keep CH only if E(CH) <= E(U) - 0.03: **HOLDS** (-0.120 nat). CH is kept.
- K1, carried share of the before-global gain in 0.3 to 0.85: **HOLDS** (0.575).

All perplexities *measured*, all E and differences *computed* from them. Qwen3-0.6B-Base, seed 0, 20 validation windows
of 2,048, E = ln(ppl / 11.817640). One seed per arm. The test split was not read. Seed gap for reference: 0.016 to
0.026 nat.

## K0, zero block steps then 512 global steps
| arm | f | ppl before | E before | dE before | ppl after | E after | dE after | b/w printed |
|---|---|---|---|---|---|---|---|---|
| U | 1 | 35.667167 | 1.1046 | | 27.717936 | 0.8525 | | 0.9999 |
| S0 | 0 | 24.302254 | 0.7210 | -0.3837 | 20.786567 | 0.5647 | -0.2878 | 0.9999 (*) |
| S | 0.857 | 32.741320 | 1.0190 | -0.0856 | 25.708250 | 0.7772 | -0.0753 | 0.9999 (*) |

(*) The rate of the code that was replaced. S0 and S are oracles, not formats; no file at 1.0 b/w holds them.
Share of the gain left after the global stage: S0 0.75, S 0.88.

Gates: PASSED. U was run at f = 1 through the new option. Its block log equals Z0G_Q06_b1.0.log in every line but
timings, and both result.json files differ only in paths, times and memory. S = 3, 1,482 neurons and 364 coder outputs
in every arm. Block 20, down: coded error 0.0310 at f = 1, 0.0238 at 0.857 (0.0228 expected at a fixed target), 0 at 0.

Director's reading that applies: "Both hold: a better code is worth a decoder discussion; rerun A's B4/B5 arithmetic
on the assembly, not singles."

Limits.
- L2 does not show that such a code exists. f = 0.857 is the limit of an ideal Gaussian code; design2/A/METHOD.md
  writes "no such code exists" for it. A real code gets part of the 0.075 nat.
- Neuron choice, refit and dose are recomputed in each arm on its own stream, and the chosen doses differ. The gains
  include those choices; they are not the coding error alone at frozen structure.

## K1, small trained budget (56 block steps, then 512 global steps)
| arm | ppl before | E before | dE before | ppl after | E after | dE after | b/w, account |
|---|---|---|---|---|---|---|---|
| U = CR_b1.0_s0 (on disk) | 34.254675 | 1.0642 | | 26.469651 | 0.8064 | | 0.999885 |
| CH = CH_b1.0_s0 | 27.784982 | 0.8549 | -0.2093 | 23.467381 | 0.6860 | -0.1204 | 0.999782 |

Held-out KL after the global stage: U 0.94116, CH 0.80956.
Gate: PASSED. The rates differ by 0.0001 b/w, CH the lower. Seed, windows, steps and learning rates are equal.

Audit of the CH file, done because the gain is far above the forecast (check_ch.py, blocks 0, 3, 20, 27): 492 nonzero
rows of v, 984 nonzero columns of o, 1,511 neurons, ranks 336 (q) and 264 (k), as billed; the global stage changed each
matrix by row and column scales only (residual under 2e-4). No unpaid value was found in those blocks.

Director's reading that applies: "CH <= U - 0.03: the one addition with a measured single-group gain above 15 %
survives training; run it stacked (rcompile_ch.sh against rcompile.sh, both at 0.973 b/w) as the first stacked arm."

Limits.
- CONFOUND: channels.py also solves the kept columns of o in closed form just before coding o ("refit o" in the log).
  U has no such step. The gain belongs to the CH arm as built; the share due to the channels alone is not measured.
- One seed. The gain is 4.6 to 7.5 seed gaps.

## Forecasts against results
| quantity | forecast (80 %) | measured |
|---|---|---|
| S0 - U, final | -0.15 (-0.08 to -0.22) | -0.288, outside |
| S - U, final | -0.035 (-0.015 to -0.06) | -0.075, outside |
| CH - U, before the global stage | -0.04 (-0.01 to -0.07) | -0.209, outside |
| CH - U, final | -0.015 (+0.005 to -0.04) | -0.120, outside |

All four were too small, and I gave K1's line 0.25. STACK.md's lines were also low on this budget: V central -0.025
(best -0.05). Those are for the nine-times budget, so this run does not test them directly.

## Deviations
- z0.sh and z0g.sh run recipe_any.py, so the K0 option is a new wrapper, ktests/recipe_twin.py (a new file of 71
  lines), not an edit of recipe.py. It acts after `_settle`, on every output of sandbox.Stage.matquant. The rule that
  finds S keeps the true coder in all arms. No existing file was edited; the git worktree is clean.
- S0, S and CH were chained by ktests/queue.sh, so CH started one second after K0 ended.
- The K0 launcher deletes its own block-stage recon directories after the global stage, as z0g.sh does. Nothing else
  was deleted. CH_b1.0_s0 and CH_b1.0_s0_g512 are kept (3.3 GB).

## Not done
- No second seed, no control separating the o refit from the channels, no stacked run, no other model or rate.
- K2, K2b and K3 were not run. The journal FINDINGS.md was not edited.
