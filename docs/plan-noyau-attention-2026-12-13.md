# The int8 attention kernels of Inkling 2 Mini on CUDA: what bounds them, and the lever built (2026-12-13)

Stage 2 of lowering the plain step. The int8 g64 attention of Inkling 2 Mini runs two kernels a layer and a step: the
products (`ad_products_q8`, q, k, v and the gate, about 8,600 weight rows of width H = 2,304) and the out projection
(`ad_out_q8`, 2,304 rows of width 3,072). A rows pass runs their wide forms (`ad_products_rows_q8w`,
`ad_out_rows_q8w`). This note says what bounds them today, weighs four options, and records the one built: four weight
rows a warp, bit for bit today's values, behind the lever `--attn-quad` (`Levers::attn_quad`), off by default.

## 1. Where the time goes

The census of the L40S (`docs/mesures/inkling-rows-2026-12-13-brut/inkrun-rows.json`, context 500, *measured*), a
launch:

| kernel | 1 row | 2 rows | 4 rows | 8 rows |
|---|---|---|---|---|
| products, plain `q8` | 44.6 µs | | | |
| out, plain `q8` | 20.2 µs | | | |
| products, rows `q8w` | 37.4 µs | 37.5 µs | 42.8 µs | 75.2 µs |
| out, rows `q8w` | 17.9 µs | 18.2 µs | 23.9 µs | 39.3 µs |

A plain step runs 48 of each: 2.14 ms of products and 0.97 ms of out, 3.11 ms of a 12.55 ms step.

The L4 census, today's served form (job `6b1f1d9483f78225c4a36194`, drained kernels, *measured*), summed over the 48
launches of a step or a pass, and a launch in brackets:

| kernel | plain | rows 1 | rows 2 | rows 4 | rows 8 |
|---|---|---|---|---|---|
| products | 4.87 ms (101 µs) | 4.49 ms (93 µs) | 4.54 ms (95 µs) | 6.20 ms (129 µs) | 12.10 ms (252 µs) |
| out | 1.94 ms (40 µs) | 1.84 ms (38 µs) | 1.98 ms (41 µs) | 2.68 ms (56 µs) | 4.68 ms (97 µs) |
| scores | 1.55 ms | 1.55 ms | 2.78 ms | 4.66 ms | 8.82 ms |

The plain step is 24.64 ms of wall on the L4. The operator's target is a 16 GB consumer card, close to the L4, so the
L4 is the card these figures are read on.

The floor is the weight read (*computed*). A products launch reads 8,600 rows of 2,304 code bytes and 36 pairs of four
bytes, 21.1 MB; 48 launches read 1.012 GB a step. At 864 GB/s that is 24.4 µs a launch on the L40S, 70 µs on the L4
(300 GB/s; 3.37 ms a step). An out launch reads 7.5 MB: 8.7 µs on the L40S, 25 µs on the L4 (1.20 ms a step). Today's
plain products run at 55 % of the L40S's bandwidth and 69 % of the L4's (x1.44 of the floor); the out projection at 43 %
and 62 %.

So the two regimes differ. On the L4's plain step the products are within x1.44 of the floor: a restructuring can gain
at most 1.5 ms there, and the bytes are the next lever (section 5). In a rows pass the weights are read once whatever
T, yet the products grow by about 1 ms a row (31 µs a launch from 4 to 8 rows) and the out projection by 0.5 ms a row:
there the cost is per row, and the rows form is the first target.

## 2. Today's inner loop, instruction by instruction

One warp takes one weight row. Lane l takes the 16-weight chunks l, l + 32, ... in ascending order, in one fma chain,
then `wsum` (butterfly at 16, 8, 4, 2, 1). A chunk costs a lane:

- one 16-byte load of codes (`LDG.128`); the warp's 32 loads are 512 contiguous bytes, 4 lines;
- one 4-byte load of the group's pair (scale, bias as two f16), shared by 4 chunks;
- the activations: in `ad_products_q8`, sixteen 4-byte loads from global memory; in `ad_out_q8`, sixteen from shared
  memory; in the `q8w` rows forms, four 16-byte loads (`x16_load`), once per activation row;
- 16 byte extractions and int-to-float conversions, 16 `fma(s, q, b)` and 16 chain `fma`.

The activation loads are the cost. Lanes sit 64 bytes apart (16 floats each), so one warp-wide load touches 16
different 128-byte lines: about 16 L1 wavefronts where a contiguous load takes 4. In shared memory the same stride puts
lanes l and l + 2 on one bank: a 16-way conflict. A chunk of the plain products costs 16 loads x 16 wavefronts = 256
wavefronts of activation, against 4 for the weights it multiplies (*computed*).

Three readings agree that this, and not the arithmetic, is the bound:

1. The dequantize-once lever (`q8d`, `RowsLevers::once`) removes 15/16 of the conversions and fmas of a multi-row
   chunk. It gave x1.001 to x1.010 on the L40S and the L4 (*measured*, `docs/mesures/inkling-rows-2026-12-13.txt`).
2. The 1-row `q8w` products (four 16-byte loads) run at 37.4 µs against 44.6 µs for the plain kernel (sixteen 4-byte
   loads), on the same bytes of weights.
3. The rows forms grow with T by the activation reads: 75.2 - 37.4 = 37.8 µs for 7 more rows, 5.4 µs a row, while the
   weights are read once whatever T.

A rough count (*estimated*): the plain products issue 8,600 rows x 4.5 iterations x 256 = 9.9 M activation
wavefronts. At one wavefront a cycle per SM, 142 SMs at 2.5 GHz, that is 28 µs, more than the 24 µs DRAM floor, and the
two compound through latency to the 44.6 µs measured. On the L4 (58 SMs at 2.0 GHz) the same count gives 84 µs against
a 70 µs DRAM floor: 101 µs measured.

The rows products (`q8w`, 16-byte loads) issue 4 loads x 16 wavefronts = 64 a chunk and an activation row: at T = 8,
8,600 x 4.5 x 64 x 8 = 19.8 M wavefronts, 171 µs on the L4, against 252 µs measured and a 70 µs DRAM floor
(*estimated*). The alternative, the per-row arithmetic, does not fit: the int-to-float conversions are 158 M at T = 8,
85 µs at the L4's quarter rate, and the dequantize-once lever (`q8d`), which removes 7/8 of them, measured x1.001 to
x1.010 on the L4. An integer inner sum (dp4a) or one unpack for N row accumulators would cut that arithmetic, which is
not the bound; reading each chunk's activations once for four weight rows cuts the loads, which are.

## 3. Options

Exactness classes: A, the same bits as today's kernel on every input; B, other bits within a tolerance.

**(b) Restructure the loop: four weight rows a warp ("quad"). Class A. Chosen.**
A warp takes four consecutive weight rows. Each chunk's activations are loaded once, by 16-byte loads, and feed the
four rows' chains. Each row keeps its chain: lane l, chunks l, l + 32, ... ascending, the same `q8_dot16`, the same
`wsum`. Only which warp computes a row and how the operands reach the registers change, so every value is today's.
The activation wavefronts of a weight row fall from 256 a chunk to 64 / 4 = 16 (plain products), and from 64T to 16T in
the rows forms (*computed*). The weight read is unchanged. A block of 128 threads covers 16 rows: 538 blocks for the
products, one wave on the L40S.

Saved, *estimated* (the arithmetic):

- plain products, L40S: from 44.6 µs to 30 to 33 µs, near 0.8 of the DRAM floor's bandwidth. 11.6 to 14.6 µs x 48 =
  0.56 to 0.70 ms a step.
- plain out, L40S: the gate product is staged in shared memory as float4, read by 16-byte loads; from 20.2 µs to 11 to
  13 µs. 7.2 to 9.2 µs x 48 = 0.35 to 0.44 ms a step.
- plain step, L40S: 0.9 to 1.1 ms of 12.55 ms, x1.08 to x1.10 if every microsecond reaches the wall; with the house
  record (kernel predictions 1 to 2 points too high), x1.05 to x1.08.
- plain step, L4: products from 101 µs to about 78 to 85 µs (the DRAM floor is 70), 0.8 to 1.1 ms a step; out from
  40 µs to 30 to 33 µs, 0.3 to 0.5 ms; 1.1 to 1.6 ms of a 24.64 ms step, x1.05 to x1.07 before the house discount.
- rows, L4 (the first target): the activation term falls by 4. T = 8: products from 252 µs to 90 to 110 µs, out from
  97 µs to 40 to 50 µs, 8.9 to 10.1 ms of the 16.8 ms a pass spends in them. T = 4: products from 129 to 80 to 90 µs,
  out from 56 to 32 to 38 µs, 2.7 to 3.2 ms. T = 2: products from 95 to 75 to 82 µs, out from 41 to 30 to 33 µs,
  1.0 to 1.4 ms (*estimated*).
- rows, L40S, T = 8: products from 75.2 µs to 30 + 37.8 / 4 = about 40 µs, out from 39.3 to about 16 µs; (35 + 23) x 48 =
  2.8 ms a pass of 8 rows. T = 4: about 0.9 to 1.1 ms a pass. T = 2: about 0.6 ms, mostly from the one-row term.

**(a) dp4a (int8 dot of four bytes, int32 accumulate). Class B.** It needs the activation in int8 or a different
summation order (int32 partial sums, then one scale a group), so the chain changes: other bits. It cuts the conversions
and fmas, which reading 1 says are not the bound. Expected gain without the load restructuring: about q8d's, x1.00 to
x1.01. Not built.

**(c) Rows sharing beyond the warp (the T activation rows read once per block, from shared memory).** Already half
built: `q8w` shares the weight load across T, and `q8d` shares the dequantization. What it does not share is the
activation read across weight rows, which is what (b) does. As a separate lever it adds nothing (b) does not; folded
into (b) it is the rows form of the quad kernels (`ad_products_rows_q8q`, `ad_out_rows_q8q`). Class A in that form.

**(d) Tensor-core MMA (`mma.sync` m16n8k32 s8, or f16 m16n8k16). Class B.** Possible under NVRTC by inline PTX on sm_89
(no CUTLASS needed). It needs int8 or f16 activations and a different summation order: other bits. At T <= 8 a weight
tile of 16 rows meets 8 activation columns at most, half an n8 tile in the plain step; the kernel is bound by bytes and
L1 wavefronts, not by fma issue, so the tensor cores have nothing to save until T is in the tens. Not built; to
reopen only for a rows pass of 16 or more rows or a prefill path.

**Choice.** (b), plain and rows forms, class A. It attacks the measured bound, keeps every bit, and so needs no
tolerance: the keep rule of a class A lever applies. On the L4 the rows form is where it pays (up to 10 ms a pass of 8
rows, 3 ms at 4), the plain form second (1.1 to 1.6 ms a step).

## 4. What was built

- `llvq-llm/kernels/ink_attn_quad.cu`: `ad_products_q8q`, `ad_out_q8q`, `ad_products_rows_q8q`, `ad_out_rows_q8q`.
  Rows past `rows` are clamped onto the warp's first row and never written. The plain products fall back to 4-byte
  loads when an input is not on 16 bytes; a warp whose four rows straddle the q/k or k/v boundary loads each row's input.
  A unit of its own, `AttnUnit::Quad` (pin `475adddf`, at the end of `units_are_pinned`); no served unit changes.
- The lever: `Levers::attn_quad`, `--attn-quad on|off` in `llvq serve` and `inkrun` through `inkling::options`
  (`parse_attn_quad`, default `ATTN_QUAD_SERVED = false`). Refused by name on another build, with `--attn-q8 off`, with
  `--fold-packs on` (the folded and quad kernels are not built together), and on a load that reads BF16. Off, every
  load line and every option line reads as before. Kernels only, so the prefix key does not name it.
- Proof, `llvq-cuda/tests/ink_attn_quad_matches_q8.rs` with `host_ink_attn_quad.cpp`: the four kernels against
  today's (`ad_products_q8`, `ad_out_q8`, `ad_products_rows_q8w`, `ad_out_rows_q8w`), byte for byte, on real 32-lane
  host warps, with a Rust replay of today's kernel as a third witness. Cases: widths 2,304, 2,112, 1,088, 64 and 3,072;
  row counts that are not multiples of 16 and warps that straddle the q/k and k/v boundaries; an input off 16 bytes;
  T = 1 to 8; row strides wider than the width. The generator hits ungraded groups, groups of all 0 and all 255 codes,
  and subnormal scales. 14 one-site mutants, each verified applied, each seen.

## 5. Narrower codes: int6 and int4 g64 (not built)

The KL ladder measured on the Mac on 2026-12-13 (`docs/mesures/inkling-attn-ladder-2026-12-13.txt`, branch
`mesures/inkling-attn-ladder-2026-12-13`, *measured* there) reads int6 g64 at KL 0.0040 against 0.0026 for int8, and int4
g64 at 0.016. A narrower code is class B: other weights, so a quality gate first, then the kernel.

Bytes, *computed*. int8 g64 is 8.5 bits a weight (8 code bits, 32 bits of pair a group of 64); int6 g64 is 6.5, int4 g64
4.5. The products read 1,011.8 MB a step today: 773.7 MB in int6, 535.6 MB in int4. The out projection reads 361.0 MB:
276.1 and 191.1 MB. At the L4's 300 GB/s the floors fall by 0.80 + 0.28 = 1.08 ms a plain step (int6) and 1.59 + 0.57 =
2.15 ms (int4): x1.046 and x1.095 of a 24.64 ms step if the kernels ran at their floors, which they do not.

Decode arithmetic, a chunk of 16 weights:

- int8 today: one 16-byte load, 16 byte extractions (`prmt` or shift-and-mask), 16 int-to-float conversions, 16
  dequantizing `fma` and 16 chain `fma`.
- int6: 12 bytes a chunk, not a power of two: three 4-byte loads, and each weight straddles a word boundary one time in
  four, so about two integer operations a weight (shift, mask, a funnel shift at the straddles) before the conversion:
  about 1.5 times today's integer work.
- int4: 8 bytes a chunk, one 8-byte load; two weights a byte by one `lop3` and one shift; the conversion can be the
  f16 magic-number trick (`0x6400 | q`, one `hsub2` for two weights) instead of `I2F`: about today's work or less.

The caveat. The lattice-coded attention of 2026-12-11 read fewer bytes and was bound by its decode work, so a smaller
code is worth its bytes only if the decode stays under the load. On the L4's plain step the products run at x1.44 of
their floor: int4 is the form most likely to turn its bytes into time; int6's straddling words make it the riskier one.
Both should be built on the quad structure, where the activation reads no longer hide the decode, and timed beside it.
Neither is built tonight.

## 6. What only a card can say

The bits are proved on the host. The time is not: the wavefront count is a model, and the house record says kernel
predictions run 1 to 2 points high, with two losses in six. The card job is `ops/jobs/inkling-attn-mma.sh`, prereg
`proofs/preregistration-inkling-attn-mma-2026-12-13.md`, on one L4.
