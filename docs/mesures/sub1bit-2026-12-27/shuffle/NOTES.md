# NOTES of shuffle (experiment M of wgptq/LINES.md)
Bench built. The verdict is in RESULTS.md once it exists; this is only the log.
- Sun Dec 27 07:41:34 CET 2026: start of the code (LINES.sha256 verified OK just before). Both models load through carto_any's wiring check. Danube's splices of the 1-bit container and its train ids are already on disk (synth/), so nothing is built there but GPTQ.
- Sun Dec 27 07:46:12 CET 2026: development queue dev1.sh running on the 0.6B (r3 t3 g3i0 r4 one1 t4 t5). probe.py is not edited while it runs.
- 07:51 first reading of r3 on the 0.6B: the shuffled displacement keeps an odd part of opposite sign, so p(other) can be negative at scale .25. After that reading: the rule for p(other) <= 0, the balanced share, the odd over even column.
- 07:55 GPTQ 3 bits independent coded for the 0.6B: under rounding in the Hessian metric on 192 of 192 matrices, median ratio .263.
- PREDICT-M.md hashed (time in clock.txt), then blind1.sh launched: it waits for dev1's PID, checks the hashes, then runs Danube, then an extra on the 0.6B (probe2.py, post hoc: is the odd part of the shuffled error its mean over tokens?).
- My mistake: several sleeps sent in one batch run at the same time; no effect on the runs.
- Sun Dec 27 08:18:26 CET 2026: coordinator's request received: secondary odd/even and rho readings, lines O1 to O4 of wgptq/PREDICT-ODD.md. No new run, no frozen file touched.
- 08:24 dev1 done, hashes checked, Danube queue started; all Danube coders on disk by 08:52. First reading of Danube r3: see clock.txt.
- 08:52 M1, M2, O1 to O4 judged. O3 fails. The share with the sign of the shuffled error flipped is under .5 at scale .25: written in RESULTS.md, it is a real limit of line M1.
- 08:58 to 09:15 extra runs without the token mean (probe2.py, mean.py), both models: the overshoot goes away.
- My mistakes: sleeps batched twice; mean.py called before its file existed (no effect); clock.txt has two entries for the first reading of the 0.6B, the 07:51 one was typed from a date output one call earlier.
- Sun Dec 27 09:15:58 CET 2026: RESULTS.md written. No process of mine is left running.
