# stack2: the findings put back in the recipe (Qwen3-0.6B-Base, 2026-12-26). All ppl measured, validation, 20 windows, ONE seed (0).
Launchers q1.sh, q2.sh (command lines of rcurve.sh / rfloor.sh, in lib.sh); lines in PREDICT.md, hashes in predict.sha256; clock in lanes.log.
Lever B has no option in recipe.py (ranks follow from --bpw): stack_recipe.py replaces that one function in memory.
- 12:34 GATE PASSED: global stage from CRK_b0.5_s0 reads 48.715545, the reference to the last digit (GATE_b0.5_g512.log).
- 12:46 D05 (0.5 b/w, down x 1.10; 0.499566 b/w): 94.307 -> 90.671 before the stage, 48.855 after (reference 48.716), dE +0.0029. Line HELD (47.7 to 49.5; before 88 to 96). The stage absorbs the factor: E gains 0.039 before, nothing after (D05_g512.log).
- 13:10 A (MID, 1.46-bit lattice, 1,012 neurons, 0.499823 b/w, 0.5 b/w): 94.307 -> 90.401 before the stage, 46.974 after (reference 48.716). E 1.3799 for 1.4163, dE -0.0364 (-2.6 %). Line HELD (45.6 to 49.6). Over the 0.03 line, but not by much: DECIDED by the frozen rule, on one seed (A_b0.5.log, A_b0.5_g512.log).
- 13:50 B15 (attention bits x 1.153, 1,320 neurons, 0.997979 b/w): 34.255 -> 34.993 before the stage, 26.666 after (reference 26.470). E 0.8138 for 0.8064, dE +0.0074 (+0.9 %). Line HELD (25.9 to 27.4). UNDECIDED, and no sign of a gain (B15.log, B15_g512.log).
