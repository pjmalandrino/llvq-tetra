# NOTES: running log of K0 and K1 (ktests)

- 09:19 read KILLS, STACK, REFEREE, the launchers, recipe.py, recipe_any.py, sandbox.py coders, neurons.py, metric_ls.py.
  Every coder output goes through sandbox.Stage.matquant (products, whole neurons, dense). The K0 option is
  ktests/recipe_twin.py, a NEW file that wraps recipe_any.py from outside: after Recipe._settle (so after the rule that
  finds S, which keeps the true coder), Stage.matquant returns W + f (W_hat - W), float64 arithmetic, cast to float32.
  No file in the worktree or in ~/llvq-sub1bit-runs was edited. Launcher ktests/k0.sh = copy of z0g.sh with that entry
  point and run names K0<arm>_Q06_b1.0[_g512].
- 09:19:53 PREDICT-K0.md hashed (clock.txt).
- My mistake in PREDICT-K0.md: U's E written as 1.1048 / 0.8526; the computed values are 1.1046 / 0.8525. Not edited
  (frozen); the lines themselves are differences and do not depend on it.
- 09:20:02 launched k0.sh U 1 (PID 36862).
- 09:2x U arm reproduces Z0G_Q06_b1.0.log line for line through block 0 (S = 3, 1,482 neurons, every coded E).
- 09:26:19 PREDICT-K1.md hashed (second line of clock.txt; the first line is K0's). K1 launcher ktests/k1_ch.sh is an
  unchanged copy of rcurve_ch.sh. My mistake: PREDICT-K1.md says "written at 09:4x"; the `date` stamp is 09:26:19.
  Not edited (frozen).
- ktests/logdiff.sh: diff of two block logs with times, clocks and GPU memory stripped. Checked on the two existing
  logs Z0_Q06_b1.0.log and Z0G_Q06_b1.0.log: they differ only in timings.
- 09:59:25 U arm done. GATES PASS: block log equal to Z0G_Q06_b1.0.log in every line but timings; 35.667167 then
  27.717936, held-out KL 1.25807 -> 0.98858, all equal. 364 coder outputs went through the option (13 a block).
- 09:59:43 launched queue.sh (PID 40589): S0 (f 0), S (f 0.857), then K1's CH arm. Sequential.
- 11:17:05 K0 done (k0_done.txt). S0 24.302254 -> 20.786567, S 32.741320 -> 25.708250. S = 3, 1,482 neurons and 0.9999
  b/w in all arms; 364 coder outputs scaled in each. Block 20 check: down E 0.0000 at f = 0, 0.0238 at 0.857, 0.0310
  at 1 (0.0310 x 0.857^2 = 0.0228): the option does what it says.
- My forecast was too small for both arms: S0 -0.288 (band -0.08 to -0.22), S -0.075 (band -0.015 to -0.06).
- The refit dose is chosen per arm by the recipe and differs between arms: the gains include that re-decision.
- 11:17:06 K1 arm CH started by queue.sh.
- 11:58:44 CH done: 27.784982 -> 23.467381. Gain far above forecast, so the file was audited (check_ch.py, CPU): clean.
  Found while reading channels.py: CH has a closed-form refit of o that U lacks. Reported as a confound.
- Sun Dec 27 11:59:46 CET 2026 RESULTS.md written. Hashes of both PREDICT files recheck OK. Worktree clean.
- My mistakes: forecasts too small on all four numbers; several redundant waiters started on the U arm (harmless).
- GEOMETRY phase 1, CPU only, 12:00 to 12:21: recipe_geom.py, k_geom.sh, check_geom.py, check_geom2.py, PREDICT-GEOM.md (hashed). CPU
  smoke of SIG on 2 blocks OK; its scratch directory deleted. No GPU job. Found: equal distortion a call is not equal
  distortion on the products (U 8 to 25 % higher). recipe_geom.py sha256 4bccaa051155d4ce.
- GEOMETRY deviation 1, CPU only, 12:22 to 12:31: recipe_geom2.py, k_geom2.sh, check_geom3.py (+ .out), g4.py,
  g4_preview.py (+ .out), PREDICT-GEOM-2.md hashed. Auto mode refused one command because it ran the new launcher to
  test its GPU guard; the launcher was not run again. g4.py first failed (the recon holds the stored-position factors:
  the stored position must be installed before load_recon, as sink_global.py does); fixed in my own new file.
  Scratch deleted: g4_smoke.json.
- 12:33:48 coordinator's go received; queue_geom.sh launched (PID 49113): ID, gate, ROT, SIGc.
- 12:35:02 first launch exited at once (k_geom2.sh lacked its execute bit, my mistake; nothing had run); relaunched, PID 49234.
- 13:12:35 ID gate PASS; block log equal to K0U's but timings and the option's lines. ROT started.
- 13:51:32 ROT done: 32.911696 -> 25.879664, held-out KL 1.16901 -> .91268. SIGc started. Coordinator's extra readings: readings.py and
  damp.py written before SIGc's result, to run on the CPU after it.
- 14:15 to 14:20, while SIGc runs: LINES-STACK-DAMP read (hash OK). PREDICT-STACK.md hashed 14:17:20, PREDICT-DAMP.md
  14:20:02. recipe_damp.py, check_damp.py (+ .out), k_damp.sh, b5.py written. FOUND: the coder's damping is the Rust
  binary's own 1e-2 (extq.rs), not factor_duel.DAMP, which only enters two solves; part B sets the former, through the
  H handed to the coder. Slip in PREDICT-STACK.md: A2 written "dE at most -.052", the exact value is -.0513.
- 14:40:57 RESULTS-GEOM.md written; run A launched (PID 55812).
- 14:47:43 B5 read (b5.out, b5.json) while A runs.
- 14:56 deviation 1 of part B read; no damping arm had started; PREDICT-DAMP-2.md hashed (levels 1 and 10).
- 15:13 swap done: D_all +.068, C1 and C3 fail. RESULTS-SWAP.md written.
- 15:14:10 queue_damp.sh started (PID 61476): waits on run A's PID, then damping 1, then 10.
- 17:04:32 damping 1 done; damping 10 cancelled 17:00:28 (rule). RESULTS-DAMP.md written 17:09. No process of mine left.
