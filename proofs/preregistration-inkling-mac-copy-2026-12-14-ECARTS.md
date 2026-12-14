# Deviations from preregistration-inkling-mac-copy-2026-12-14.md

E1 (03:24). More process pairs than the one pair the prereg named. The first pair (plain, then copy-only, 3 timed
rounds each) put reasoning, code and chat at x0.945 to x0.967 and the edit at x1.236, with one slow round in the
plain process (30.5 tok/s where its other rounds read 35.6 to 37.8). Between two processes of the same binary the
spread is several per cent, so the plain and copy-only processes were alternated again (plain2, copy2, plain3,
copy3, 2 timed rounds each). Every pair is reported; none is dropped for its value.

E2 (03:42). copy3 ran under a one-minute load of 13 to 29 (other processes on the machine, outside the guard),
over the limit of 8. It is kept in the raw files and read nowhere. The driver of the remaining runs now waits for a
load of 8 or less before each process, and skips the run otherwise.

E3 (03:46). The remaining runs (plain4, copy4, the uncapped edit) use binary bin-c2 (sha256 9388064f...), which
differs from bin-c1 (f2c65166...) only in the copy-only log line: it adds the mean time of the one-row steps, of the
rows passes, and the time the loop spends between passes, to locate the cost the first pairs showed on the kinds
where the gate stays closed. The decode code is the same. bin-c1 also predates a lint attribute on `Cmd` in
`llvq-runtime/src/main.rs` (07abc27a), which changes no code.

E4 (04:04). plain4 started at a load of 7.88 and ran at 10 to 26: invalid, kept in the raw files, read nowhere.
copy4 ran at 5.8 to 7.4 (valid). Its log line puts the loop's host work between passes at 1 to 3 ms an answer and its
one-row steps at 26.8 to 28.2 ms: the gap of the first pairs is not in the loop. One more pair (plain5, copy5) was
added to pair copy4's process with a valid plain one.

E5 (04:19). The uncapped edit (2,400 tokens, one timed round a process) ran copy-only at a load of 5.7 to 8.5 and
plain at 7.4 to 8.5: both cross 8 for a few samples of 20 s. Reported with that label.
