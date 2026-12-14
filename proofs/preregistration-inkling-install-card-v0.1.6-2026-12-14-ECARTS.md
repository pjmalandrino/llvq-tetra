# Deviations from the prereg of the v0.1.6 install test

The prereg [`preregistration-inkling-install-card-v0.1.6-2026-12-14.md`](preregistration-inkling-install-card-v0.1.6-2026-12-14.md)
(sha256 `32c4a12d6304db92ccdbe2d87ce60883421f3c92489e8ae892e8ec722db9613a`, commit d75ade4a, OpenTimestamps) is
stamped. It is not edited.

## E1. The criterion failed by the letter, and the release was made Latest

The job (6b1fe051cc12545d656a38c0, L4, 442 s running) read 16 correctness checks of 17 and exited 1. The prereg
asked for 17. The check that failed is `spec-on`. The release v0.1.6 was made Latest on 2026-12-14 on the
operator's go, with this check failed by the letter.

## E2. What the check asked, and what the log holds

`spec-on` asked for exactly one options line of the served model, and exactly one line
`speculative: on for greedy answers`. The job loads the same pulled file under two names. `llvq run
inklingmini-2-tetra`, the alias the job tests, loads it as `inklingmini-2-tetra:latest` (server.log lines 7 to 37).
The requests then name `inkling2:mini`, which loads it again (lines 40 to 69). Each load writes its own options line
and its own drafter line. The log holds two drafter lines, and the check counted two where it wanted one.

## E3. Why the raw files answer the prereg's question

The question was whether the released binary, on pulled files, decodes through the speculative loop by default.

- Both options lines read `speculative on (sampled answers on)`.
- Both drafter lines read `drafter 0.636 GB in BF16 on the fused path` and `sources copy-gate+head`.
- No line reads `speculative: off`, the line of a fall back to the plain loop.
- `greedy-identity` passed: the 6 greedy answers, thinking and content, equal those of the server started with
  `--speculative off`. That server's options line reads `speculative off` and it loaded no drafter (`spec-off`
  passed).
- The other 15 correctness checks passed.

The failure is a fault of the check, which did not foresee one server loading one file under two names. It is not a
fault of the server. The files are in `docs/mesures/llvq-release-0.1.6-2026-12-14-brut/install-card-l4-s/`
(`summary.txt`, `server.log`, `server-plain.log`, `g0.json` to `g5.json`, `p0.json` to `p5.json`).

## E4. The check is fixed for the next release

`ops/inkling/serve_checks.py` now reads one options line per load of an Inkling file, and with the loop on one
drafter line per load. Every load must say on, every drafter line must be on the fused path with `copy-gate+head`,
and no fallback line may appear. `spec-off` reads every load the same way. On the logs of this job and on fakes made
from them: the two-load log and a one-load log PASS; a log missing one drafter line, a log whose second load says
off, a log with a fallback line, and the `--speculative off` log FAIL `spec-on`; the `--speculative off` log PASSES
`spec-off` and the two-load log FAILS it.

## E5. Against the signed predictions

- 17 of 17 at 0.75: missed, 16 of 17. The failure was none of the three the prereg named.
- `greedy-identity` 6 of 6 at 0.95: held.
- The pull, 20 to 60 s: 43 s. Store 8.2 GB.
- nvidia-smi after the load, 7,600 to 8,800 MiB: 8,850 MiB, 50 MiB above the range. After the 8,791-token prompt,
  10,800 to 12,400 MiB: 11,698 MiB.
- First token of the 8,791-token prompt, 65 to 95 s: 82.43 s. Of its repeat, under 0.5 s: 0.13 s.
- Decode, default server: reasoning 66.14 (52 to 72), code 58.75 (46 to 64), chat 47.01 (38 to 52) tok/s.
  `--speculative off`, 34 to 46: 44.76, 45.13, 37.84 tok/s. All inside, one round, not a benchmark.

## Cost

442 s of an L4 at $0.80 an hour: $0.10, *computed* from `running_secs`, against $0.16 estimated.
