# Deviations from `preregistration-inkling-spec-r2-mac-2026-12-12.md`

## 1. The drafter's token table back on the device; S1d and S2d rerun as S1e and S2e (2026-12-12, 04:15)

On commit `cf3c447d`, S1d, the plain footprint, S2d math and S2d code ran as written.
- S1d: 36 of 36 lists equal.
- Added peak: 0.78 GB.
- S2d math: `auto` x0.929, k3 x1.073.
- S2d code: `auto` x0.912, k3 x0.944.

Both S2d runs are kept and reported as they are. S2d chat was not run.

The drafter's time per generation had tripled against S2c. The suspected cause was the recurrent head's token table,
kept on the host by this lot's change 2. A dev A/B in one guard hold (`dev7-host`, `dev7-dev`) tested it on one math
prompt, 200 tokens, one round:
- drafter seconds: 2.99 with the table on the host, 0.86 with it on the device (`auto`);
- `auto` decode: 24.3 against 31.1 tok/s.

The table is back on the device in commit `e5bc99e4`. The one-copy conversion of change 2 stays. The steps then run
again on `e5bc99e4` as S1e (identity and drafted peak) and S2e (three kinds), with the same commands. The plain
footprint of `plainmem-d` stands, since the plain path does not load the drafter. The decision rule is read on S1e and
S2e, and the journal gives S2d beside them.

The coordinator changed the guard rule at 04:05: one hold of this agent, then one hold of the other agent's, never two
of this agent's in a row while the other waits. The steps run in that alternation.
