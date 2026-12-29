
Labels: IDENTITY, THEOREM (proof written, hypotheses stated), APPROXIMATION, OBSERVATION (file, number of arms and
models), CONJECTURE; OURS, PUBLISHED (identifier), KNOWN UNDER ANOTHER NAME. Numbers: *measured* (a run, here on CPU
unless said), *computed* (from arrays on disk), *estimated*.

## 0. What was read, what was run

Read in full: unify3/COMMON.md; unify2/SYNTHESIS.md, DOSSIER.md, M2/NOTE.md and its scripts c1, c3, c6; journal points
222, 223, 226, 232, 236, 239, 240, 252 and, as they came, 254 to 261; the second reader's report, sections 1 to 4, 7,
8; the code of duel/ and theory10/ladder; theory10/class/LINES-CLASS.md, build.py, cbench.py (design only). Not read:
the other seven leads' directories, the papers, M1, M3 and CRIT beyond the synthesis.
Disk, CPU scripts in disk/ (seconds each): b1_4b.py, b2_cross.py, b3_ladder.py, d1_terms.py, d2_stage2.py,
d3_factor.py, on duel/windows, unify2/M2/c1_block_terms.npz, theory10/ladder, tetra4b/full.
Models on CPU, under the slots unify3/CPU-MODEL and CPU-MODEL-2, 2 threads, nice 10, 8 VALIDATION windows of 512,
no download, no GPU, the test split never read: Qwen3-0.6B-Base with the coded weights theory10/chen/w (q_n0.5,
g3i0), 22:42 to 23:41 on 2026-12-28; SmolLM2-360M with theory10/e1/keep/s_n0.5.tar.gz (untarred into my
directory), 23:43 to 00:03. Code cpu_exp.py; logs log_*.txt; a smoke on 2 windows of 64 tokens before each new phase.
The shared Python environment was emptied by the system at 00:00 and rebuilt at 00:03 (coordinator's message). Every
0.6B number of sections 6.1 to 6.8 and SmolLM2's anchor, allocations, block and group moves, singles and gradient
were computed BEFORE (files dated 22:49 to 23:59). SmolLM2's zero-order passes and thinning (cpu_s/zero.npz 00:01,
thin.npz 00:03) come from a process started at 23:58:37 that was running through the incident and ended with return
code 0. The copy of the class test (6.10) and two more phases (movesG, singlesX) were computed AFTER the rebuild.
Check of the rebuilt environment: the container's 55 single KLs recomputed after it equal those computed before to
7.7e-8 nat (cpu/singlesX.npz against cpu/singlesN.npz).
The first 0.6B table (thin, classq) used an earlier launch at 22:42; one launch failed at once on a missing helper
(22:09) and one SmolLM2 phase on a shape assertion (23:54, an option that model does not have); both reran clean.
