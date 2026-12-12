# Deviations from `preregistration-inkling-spec-mac-2026-12-11.md`

The prereg is timestamped and is not edited. Each deviation is written here before the run it affects.

## 1. Development runs (2026-12-11, before and after S1)

The prereg allows short development runs of `inkspec ident`. None of them is a result:

- `dev1`;
- `dev2`;
- `diag-margin`;
- the `inkverify xident` runs `xident0` to `xident4`, with their mutants;
- `xverify0`.

All of them are in `docs/mesures/inkling-spec-mac-2026-12-11-brut/`.

## 2. S1 ran with the prompt path and failed (2026-12-11, about 22:30)

S1 ran as written, at level 2, with the verify rows read through the prompt path (`--verify prompt`, the code of
commit 21be8321). 18 of the 27 drafted lists differ from their plain list. The first difference is at token 114 of
`gsm8k-test-0001`, at every K. The cause is the one the prediction named: the logits of the several-row path differ
in their low bits from those of the one-row step, so a near tie can flip. Under the decision rule, no speed from that
path is reported as a gain of a lossless path. The run is `s1.json` and `s1.log`.

## 3. A new verify path, exact by construction

The operator asked for a lossless path, so the verify call changes. It is `Inkling::forward_rows_exact` (`--verify
exact`). Each row goes through the one-row step's own components, so each row's logits are, by construction, those of
the one-row step at its position.

The rows of a pass then go to the several-row kernels, behind `--rows-kernels on`:

- `ad_products_rows`, `ad_finish_rows` and `ad_out_rows`;
- `attn_rows`;
- `moe_tetra_down_sg_rows_metal`, beside the slot-generic rotation and gate-up launches;
- the `glue_*_rows` kernels;
- `LayerWeights::forward_fused_stacked`.

These are new entry points beside the served kernels, and the served kernels do not change.

On a refusal, the pass is not read again. `InklingCache::advance_rows` rebuilds the convolution states from the mark
and the rows' inputs, and the keys and values stay where the pass wrote them.

Gate, before any timing: `inkverify xident`. It requires the following to be equal to the bit:

- the f32 logits of 2, 4 and 8 rows, against as many one-row steps;
- the step after them;
- the step after a cut to 1 row and to `t - 1` rows.

It runs at contexts 0:500 and 0:8190. Mutants are applied to the code to check that the gate fails.

S1 and S2 run again, unchanged otherwise, with `--verify exact --rows-kernels on --level 2`.

## 4. Drafter in f16

The measured peak footprint of S1 was 16.07 GB with the drafter in f32, above the 16 GB class limit. The drafter is
therefore loaded in f16 (`--dtype f16`), and its small tensors stay in f32. The drafts do not decide which tokens are
emitted; only the target's picks do. So the dtype can change the speed through acceptance, but not the tokens.

## 5. Memory step

The footprint is measured as the `peak memory footprint` that `/usr/bin/time -l` reports. Plain decoding is measured
with the same binary, run as `inkspec ident --k none`, which does not load the drafter. The drafted run's footprint is
measured beside it.

## 6. Rings committed after the pick, no mark (2026-12-12, 00:20)

The first exact S1 passes: 27 of 27 lists are equal (`s1x`). Its pass still costs far more than the verify call
alone. On every pass it takes a mark of every slot, and on a refusal it rebuilds the cache from that mark. Rebuilding
the key and value rings reads their state back to the host, so each slot costs a host sync.

The several-row kernels now read the convolution rings without writing them. A row's history comes from the ring for
its older part and from the call's own inputs for the rest. After the pick, `InklingCache::commit_rows(a + 1)` pushes
the kept rows' inputs into the four rings of every slot, with one launch per ring. It forgets the keys and values of
the refused rows by moving the slot's length back. No mark is taken. `--rows-kernels on` uses this path in `inkspec`.

Its gate is `inkverify xident`, with the cut checks made through `commit_rows` (`xident5`). Two mutants of the new
code must fail it: a ring commit one row off, and a history read that takes the ring one entry too far.

S1 and S2 then run again on this code (`s1y`, `s2y`). The S2 run on the code before this change (`s2x`) is kept and
reported as the first table.
