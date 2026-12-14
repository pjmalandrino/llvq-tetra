# Prereg: the rows levers under q8+five, old rows against new in one job (2026-12-12)

Status: timestamped on 2026-12-12 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-headline-levers.sh`, L40S first, L4 if no L40S: 17 to 21 minutes on `l40sx1`, $0.51
to $0.63; 20 to 25 minutes on `l4x1`, $0.27 to $0.33 (*estimated*). Hard cap: the 35-minute timeout, $1.05 / $0.47.
It needs a new image, published at the commit that adds this file. The Space build itself costs nothing.
Measured code: commit cf92dabf (`debit/inkling-nuit-integ-2026-12-12`) and the commit that adds this file.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-rows-levers-2026-12-12-ECARTS.md`.

## Why

On the L4, auto under q8+five read 57.6 tok/s on reasoning against 58.6 under base, though plain is 17 % faster
(`docs/mesures/inkling-nuit-cuda-2026-12-12.txt`, section 8, *computed*). The int8 attention rows kernels
dequantize each chunk once a row: their products went from 6.26 ms a pass at four rows to 12.51 at eight, while the
BF16 rows stay near 8.3 to 9.0. And the rows took none of `five`'s one-row levers.

## Object

Switch `fused_cuda::set_rows_levers`, off by default; `inkrun --rows-levers on` under `--spec`, arm `o<T>` of
`--rows-ab` (`s<T>` with the switch on).

1. `ad_products_rows_q8d`, `ad_out_rows_q8d`: each chunk's sixteen weights formed once into registers, then each row
   runs the same sixteen fmas in index order. Host replay `llvq-cuda/tests/ink_rows_q8_matches_q8.rs`: every row's
   bytes equal the one-row `ad_products_q8` and `ad_out_q8`, 7 cases, 9 new mutants killed (23 in all), each
   applied exactly once.
2. `rotreg` of `five` in the rows' down rotation: `moe_rot_p1` in registers on the T * k slots, no prefetch block.
   Host replay `p1_rotations_match_moe_rot`, now with a 64-slot case. The rows' input rotation (`moe_rot_rows`),
   `gate1` and `bf16w` stay on their served rows kernels: no rows form proven on the host yet.

## Job

`ops/jobs/inkling-headline.sh` unchanged, plus:

- `spec-q8five-levers`: the six held-out prompts, q8+five, `--rows-levers on`, plain, s3 and auto (rule
  5,0.8,0,0,8,0), round 0 the token gate, one timed round. Same card, after `spec-q8five`.
- `--rows-kinds w,s,o` in both rows-ab runs (500 tokens of w0, rows 1, 4, 8, two rounds): o against s in one rotated
  process, with the bit check against the one-row reference and the commit check for each kernel set.

## Signed predictions (this agent, L4; L40S decode steps within 0.15)

- Bits: every o row bit-identical to the one-row reference, every o commit check green, the levers' spec gate passes
  (probability 0.9). Under base, o equals s in time within noise (no q8, no rotreg).
- Rows under q8+five, decode steps at 500 tokens (trace job: w4 2.098, w8 3.570): o4 1.80 to 2.05, o8 2.95 to 3.35.
  o4 below s4 by 0.04 to 0.12; o8 below s8 by 0.25 to 0.50.
- Census under q8+five: `attn-dense-products-rows-q8d` 4.8 to 5.6 ms a pass at four rows and 5.0 to 7.0 at eight
  (q8w: 6.26 and 12.51); `attn-dense-out-rows-q8d` 1.9 to 2.4 and 2.0 to 3.0.
- Auto on reasoning under q8+five with the levers: 59 to 63 tok/s on the L4 (57.6 tonight); new over old in the same
  job 1.02 to 1.09. Code and chat move less: new over old 1.00 to 1.05.
- On L40S the same ratios new over old within 0.03.

Basis (*estimated*): the q8 rows near the one-row q8 kernel's 4.94 ms whatever T, plus the extra activation loads;
`rotreg` saved 12 % of the one-row rotation time, worth 0.1 to 0.3 ms a pass; auto passes on reasoning hold 4 to 6
rows, where the saving is 2 to 4 ms of 50 to 60.

## Decision rule

- The levers are kept, as the default of `--rows-levers` under `--spec` with `--attn-q8 on`, if every o row and o
  commit check is bit-identical, the levers' gate passes, and auto on reasoning with the levers is at least 1.02 times
  auto without them in the same job. If bits hold and the ratio is under 1.02, the switch stays off and the reading
  is written down.
- The diagnosis of section 8 is refuted if o8 is not below s8 by at least 0.15 decode steps under q8+five.
- A bit or gate failure stops the reading of every speed; the fault is looked for first.
