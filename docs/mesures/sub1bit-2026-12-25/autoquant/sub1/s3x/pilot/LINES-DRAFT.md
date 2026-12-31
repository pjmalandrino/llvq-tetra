# LINES of the v+o pilot (draft: becomes LINES.md, then the seal, before stage `prices`)

Status: exploratory. One seed.

**Stop rule**, applied by `tables.py`, enforced by `run_arm.sh`. The builds are not run if PAIRvo's table differs from S2vo's on fewer than 5 blocks, or if S2's own summed price separates the two allocations by less than .010 nat. The pilot then ends with "no testable disagreement".

**P1.** PAIRvo's arm has a lower KL on F than S2vo's arm. Paired difference, 44 windows, 4,000 resamplings, 95 % bracket.
- HOLDS: the bracket is entirely below 0.
- KILLED: the bracket is entirely above 0.
- NOT SEPARATED: otherwise.

**P2** (reported, no verdict). Each of the two arms against the hand recipe on F, same bracket.

Also reported: top-1, cross-entropy and perplexity on the same positions; both arms against the stored S2 arm, which had the full menu; the tables, ranks and summed prices of SOLO, ORIG and FROZEN; PAIRvo under the reviewer's normalisation.

**What these lines cannot say**
- One seed. The bracket covers the windows only. The noise of a rebuild (ridge, dose, neurons that flip) is unmeasured.
- F is exploratory: four arms have been read on it.
- The menu is v+o only. Nothing follows for q+k or for the MLP.
- A win of PAIRvo does not credit Lost Response or the re-fit. That needs the FROZEN and ORIG arms built.
- PAIRvo uses HAND's coded prefix, so an assembled hand model, as S2 does. It is not a price without assembly.
- The stop rule does not guarantee power. S2's arm realised a third of its predicted gain on F. At that ratio a .010 nat gap becomes .003, and the smallest half-width seen between two arms is .0067.
