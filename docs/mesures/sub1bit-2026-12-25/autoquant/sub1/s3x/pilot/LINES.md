# LINES of the v+o pilot for S3.x, sealed by the main session before the stage prices

Sealed on 2026-12-31, hashes in SEAL.sha256 beside this file. Source: the Opus agent's LINES-DRAFT.md, copied below without
change. Operator's go: "Go", then "Ta variante" (journal point 421). The stop rule and the line P1 were fixed by the main
session in point 421, before the agent wrote any code. No local price has been read; F has not been read by this pilot; the
two gates printed identity gaps only. Known: S2vo's table, which is arithmetic on stored prices.
Main session's notes, written before the stage prices:
- My forecasts, as odds. The stop rule ends the pilot with no build: 30 %. If the two arms are built: P1 holds 20 %, is
  killed 20 %, is not separated 60 %. Each arm under the hand recipe's KL on F (.9439): S2vo 85 %, PAIRvo 75 %. Neither
  arm reaches the stored S2 arm (.8538), which had the full menu: 85 %.
- A second seal, `SEAL-2.sha256`, will be written after the stage tables and before any build: it will hold the two
  tables, their summed prices, and nothing else new. No line is changed then.
- If P1 is not separated I will say that this menu and one seed cannot tell the two prices apart, and nothing about
  agent 2's architecture. If P1 is killed I will say that the local price as built here (float, one following group,
  the builder's loss) chooses worse than S2 on this menu.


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
