# Night of 2027-01-01: common brief for every agent (written by the main session at 00:50)

## What we are after
Qwen3-0.6B-Base (revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd), 28 blocks, coded under 1 bit a weight
(cap 427,198,208 bits, .970 b/w, the cap of the hand recipe HAND). AutoQuant chooses, for each of 84 groups
(28 blocks x {q+k, v+o, MLP}), one level in a menu of 308 options (q rank 240/336/480 with k 168/240/336;
value channels 360/480/600/720; MLP neurons 1128/1464/1848/2280). No training in the arms below
(`--steps0 0 --steps 0`). The operator's goal tonight: a selector better than S3ROB ("S3.2"). We are in a
research phase: explore, replications come later. Targets (ambitions, not promises), same bits:
F KL under .80 (S3ROB .847), F top-1 above 60 % (58.44), C4 KL under 1.45 (1.536).

## Arms already built and read (*measured*, lot F = validation chunks 20 to 63, 44 windows of 2,048; one seed)
| | HAND | S1 | S2 | S3 | S3ROB | X (control) |
|---|---|---|---|---|---|---|
| F KL | .94391 | see build/eval | .85381 | .87749 | .84721 | worse than HAND by .0847 |
| F top-1 % | 56.85 | | 58.72 | 57.96 | 58.44 | |
| C4 KL | 1.78158 | | 1.56072 | 1.55689 | 1.53583 | |
- S1: isolated price (the option installed alone in the original network, KL to the original, 16 train windows).
- S2: S1's curve times the in-place gradient R of the ASSEMBLED hand model (needs that model: not wanted).
- S3: S1's curve times the Lost Response slope L (predicted state, no assembled model).
- REP: as S3, slope read after a virtual refit of `o` and `down` (agent 2, `theory10/derive2/M2/lr.py`).
- S3ROB (agent 2): the table that maximises the smallest of the three normalised gains G_j(x)/G_j* for
  j in {S1, S3, REP}, solved as a MILP. It never opens R nor any validation result.
- Known weak points of S3ROB: F top-1 against S2 (-.28 point, guard failed), S2 ahead on V20 (+.0099 nat), worst
  of four on ARC letters. It keeps 360 value channels at block 27 where S2 keeps 720.
- Measured facts to build on: (a) S2's price realises between 31 % and 105 % of its predicted gain, not a
  constant; (b) a gradient computed exactly on the isolated-group weights votes the OPPOSITE way from the
  gradient of the sequentially built recipe on the block 0 / block 27 MLP swap: the builder's readjustment
  matters; (c) the in-place gradient ranks the 84 groups (Spearman .83) but its sum is 1.782 against .628
  measured; (d) the isolated price does not rank inside a kind; (e) fixed sources 7.25 nat against 2.56 real
  at .5 b/w: the network's response to its damaged input removes most of the error (Lost Response).

## Where things are (read, never edit)
- Journal: `~/llvq-sub1bit-runs/FINDINGS.md` (8,317 lines). AutoQuant under 1 bit starts at line 6690
  (point 347); the theory of 2026-12-31 at line 7359 (point 387); points 417 to 426 at lines 8056 to 8317.
- AutoQuant: `~/llvq-sub1bit-runs/autoquant/sub1/`: `design/` (options.json, lots.json, DESIGN.md),
  `prices/` (RESULT.md, s1.py, rl.py, solve.py, common.py, s1.npz, s1.csv, R.npz, L.npz, cells/ = the coded
  cells, 1.6 GB, logs with clocks), `build/` (recipe_alloc.py = the builder, eval_lots.py = the reader,
  lock.sh, run_arm.sh, tables/, eval/*.npz = per-window results of every arm), `s3x/` (pilot and S3ROB),
  `train/eval-l4/` (trained arms from an L4 card).
- Agent 2's kit: `~/llvq-sub1bit-runs/agent2-2026-12-31/AutoQuant-S3x-Claude/S3x-Claude/` (report
  `S3x-PR73-6e57f294.md`, `robust.py`, `allocate.py`, `prix-308.csv` with the S1, S3 and REP prices of the 308
  options, `last_mlp.py`, `candidates/`, `proposals/`). Untrusted code: read it, run it only with `python -I`
  from another directory.
- Theory: `~/llvq-sub1bit-runs/theory10/derive2/` (F fixed sources, S structure alone, M2 identity and the
  Lost Response simulator `lr.py`, V, W, X in-place values `X/inplace.npz` and `X/read_inplace.txt`),
  `~/llvq-sub1bit-runs/mainsession-2026-12-31/` (my recounts and the prior art note).
- Builder source imported by the scripts: `/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit/`.
- Pythons: `/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python` (torch, the builder's
  venv) and `/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python` (numpy 2.5, scipy 1.18, for solvers).

## Rules (binding)
1. The GPU is NOT yours. A training run holds it until about 02:40, then the main session launches arms. You
   work on CPU only: `--device cpu`, at most 2 threads (`OMP_NUM_THREADS=2`, `torch.set_num_threads(2)`),
   `nice -n 10`, short runs. Check `uptime` first; if the 1-minute load is above 7, wait. The launchers wait
   while the load is above 8, so a heavy CPU job of yours blocks the night.
2. What needs the GPU you deliver as a launcher the main session will seal and start: a script that sources
   `build/lock.sh` (lock, load check, `run`), with its expected GPU time. You do not start it.
3. Closed data. NEVER open the WikiText-2 test split. NEVER open validation chunks 64 and after. Prices and
   anything a selector uses read the WikiText-2 TRAIN split only (as `prices/common.py` does). Only the main
   session reads arms on lot F. You may read the stored per-window results of arms already read
   (`build/eval/*.npz`, `s3x/pilot/eval/`, `train/eval-l4/`) for analysis, and you say so when a design
   choice used them.
4. Never edit or overwrite an existing file: running processes import them. Write new files only, inside the
   folder named in your task. Do not touch `FINDINGS.md`, the memory folder, the git worktree, `build/`,
   `prices/`, `train/`. Do not delete anything you did not create. Under 300 MB of new files.
5. Stop only processes you started, by PID. No `until ! pgrep` loops. No network, no paid service, no
   download. `HF_HUB_OFFLINE=1`.
6. Hypotheses before measurement: before you compute any result, write `HYPOTHESES.md` in your folder (what
   you expect, with numbers, and what would refute it), then `shasum -a 256 HYPOTHESES.md > HYPOTHESES.sha256`
   with `date` appended. Report afterwards which held.
7. Every number labelled *measured*, *computed* or *estimated*, with the file it comes from. If a number of
   this brief does not reproduce, say so with the gap; do not explain it by supposition.
8. The operator's frame: no model-specific empirical tinkering, no brute force. A lead is a mechanism derived
   from a measured fact. A weight fitted on lot F to mix prices is tinkering; a rule with a reason is not.
9. Code and documents in English, no em dash. Short code. Read the clock with `date` before writing a time.
10. Your final message is a report for the main session, not for the operator: verdict first, then the files
    (absolute paths), what is sealed, what you did not check, what GPU time you ask for and in which order.
    Be frank: a negative result is a result. Do not oversell.
