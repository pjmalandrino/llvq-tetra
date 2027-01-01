
## 0. Reading guide
Read in full: `unify3/COMMON.md`, `unify2/SYNTHESIS.md`, `unify2/DOSSIER.md`, `unify2/M1/NOTE.md`, `unify2/M3/NOTE.md`,
journal points 210 to 212 and 249 to 253, `theory10/mask/RESULTS.md` (after the coordinator's message on journal
255), `priorart/B-compensation.md`, the scripts of `theory10/direction/`. Not read: M2's and the referee's notes
beyond the synthesis, the other leads of `unify3/`, `theory10/class/`, `theory10/e1/`, any paper, the test split.
Run by me: the ORIGINAL Qwen3-0.6B-Base on CPU (2 threads, nice 10, 8 validation windows of 512, under the CPU
locks), six passes (`passw` 22:31, `pass2` 22:50, `passv` 23:20 and again at level 2 at 23:36, `pass3` 23:41, `pass1`
23:47 on the MLPs of odd blocks only, in two parts, to stay inside the ten minutes of the short slot); as DIAGNOSTICS, the walk of three assembled coded
models already on disk (containers 1.0 and .5 b/w, 3-bit GPTQ) to have real gaps, and Jacobian products of their
coded MLPs at the clean stream. Rounding at 3 bits and the six candidates of the class test exist in memory only,
as matrices; none of them was assembled or run. One toy without a model (`toy_gptq.py`).
Deviations, declared. (1) The brief's "check on the stored maps and their spectra": I did not reopen `rot/fit/*.pt`;
M1's reading of them is quoted. (2) After the coordinator's three messages the order of work changed: RECIPE.md
first, then the mask failure, then the transfer ratio. (3) From 22:31 on I had seen my own numbers on the six
candidates; RECIPE.md's section 4 was sealed after them and is a prediction of the PROBE and of the joint, not of
the predictor. (4) Seven rows of `by_block_k.csv` were seen before PREDICTIONS.md was hashed (said in that file).
The incident of 00:00 (the shared Python environment emptied, rebuilt at the same path at 00:03): every model
pass above ran before midnight on the old environment, except the last three MLPs of `pass1` (blocks 23, 25, 27),
started at 23:58:10 and ended at 00:01:46 across the incident with no error, its modules already in memory.
After the rebuild: only the readers of my own files (`read1.py` on the merged pass, 00:04) and the assembly of
this note. No number here was computed twice on the two environments, so no comparison of them is offered.
Figures sent at the 22:25 checkpoint from block 1 on two windows are superseded where this note differs: the
transfer ratio of fitted coders is 1.8 to 2.4 (not 2.4 to 3.3), a large unbiased noise on the gate loses .035 (not
.12, which is block 1), the container's scalar clean loss is .17 (not .12).
