# CPU model slots (main session, 2026-12-28 22:30)
Two agents may hold a model on CPU at the same time: slot files `unify3/CPU-MODEL` and `unify3/CPU-MODEL-2`.
Take whichever is free, atomically (`set -o noclobber; echo $PID > file`); if both exist, wait on either PID with
`kill -0`, never on a process name. Same limits as before for each holder: 2 threads, nice 10, 8 windows of 512 at
most, `memory_pressure -Q` above 40 % free before starting, release as soon as the pass is done.

Added 23:35: a third slot `unify3/CPU-MODEL-3` for SHORT jobs only (10 minutes of model at most), same rules.
