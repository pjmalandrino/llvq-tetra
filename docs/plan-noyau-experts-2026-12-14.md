# The routed-expert kernels of Inkling 2 Mini on CUDA: what bounds them, and the lever built (2026-12-14)

Stage 3 of lowering the step. On the L4 the routed experts take 8.6 ms of a 24.64 ms plain step and about 4.3 ms of
every extra row of a verify pass. This note says what bounds them, weighs six options, and records the one built:
`--experts-lead`, which runs the plain step on the wide kernels and lets the first slot naming an expert decode it
once for every row of a pass that picked it. Both forms keep every bit of today's kernels.

## 1. Where the time goes

The L4 census of job `6b1f1d9483f78225c4a36194` (drained kernels, context 500, *measured*, raw files of
`docs/mesures/inkling-l4-base-2026-12-13-brut/` on the integration branch) reads, summed over the 48 launches of a plain
step or of one call of a rows pass:

| family | plain step | w1 | w2 | w4 | w8 |
|---|---|---|---|---|---|
| gate/up | 3.598 ms (`moe_tetra_gu`) | 3.002 (`moe_slots_wide`) | 5.449 | 10.552 | 20.984 |
| down | 2.647 ms (`moe_tetra_down`) | 2.058 (`moe_slots_wide`) | 3.641 | 7.135 | 14.399 |
| combine | none | 0.370 (`moe_union_combine`) | 0.349 | 0.383 | 0.415 |
| rotations (96 launches) | 2.043 | 2.084 | 2.088 | 2.249 | 3.605 |
| activation | 0.362 | 0.360 | 0.361 | 0.377 | 0.406 |

A drained launch carries one host round trip, about 7 µs: the activation and the combine are that floor and little
more. A whole w1 call costs 28.17 ms and a w8 call 84.04, against a plain step of 24.16 in the same job.

Two facts frame the choice. The plain step does not run the wide kernels that the rows passes run since 2026-12-12,
and those read the same slots faster: gate/up 62.5 µs a launch against 75.0, down 42.9 against 55.1 (*computed* from
the table). And the rows form pays almost the same per slot at every row count: 7.8 µs a slot of gate/up at one row,
6.8 at eight.

## 2. What bounds the expert kernels

The rows form is bound by work a slot, not by DRAM. At eight rows the 64 slots of a visit name about 30 distinct
experts (section 3), so the gate/up words a launch touches are about 40 MB, 154 µs at the L4's usable 261 GB/s
(the ratio measured on the L40S, `inkling-phase1-l4-2026-12-11.txt`). The launch takes 437 µs, x2.8 that floor. An
expert named by two slots is read twice, the second time from the 48 MB L2, and decoded twice: the repeated decode,
not the repeated read, is what the per-slot cost tracks.

The plain kernels are bound by latency, as the phase 1 journal found: gate/up reads at 59 % and down at 39 % of the
usable bandwidth. `moe_tetra_down` walks the eight experts of a row in series, each behind two `__syncthreads`
around a shared tile; `moe_tetra_gu` runs one weight row a warp, three blocks a lane, with the activation staged by
every block. The wide kernels already are the fix that journal sketched: two weight rows a warp with independent
chains, the activation read through L1, no shared memory and no barrier.

The inner loop of a wide warp, one Tetra block of 24 weights a lane and an iteration, two weight rows:

- the code: two 4-byte loads a row (`f1r_load`), 192 contiguous bytes a warp and a row;
- the decode, once a row: six table gathers (`prefixes`, `branches`, `suffixes`, three rows of the 16 KB rank table),
  about 140 integer instructions (`f1r_v3_quads`), the shell sum by six `__dp4a`, the gain bit and two scale loads;
- the activation, once for both rows: six 16-byte loads (`x24_load`), lanes 96 bytes apart;
- the product, per row: 24 `prmt` and 24 `fadd` to build the floats, 24 chained `fma`, then `(a * gs) * iv` added.

A rough count of L1 wavefronts a row and an iteration (*estimated*): the gathers touch about 28 lines in each of the
three rank-table loads and about 14 in `branches`, about 103 in all; the activation, 24 lines a 16-byte load shared by
two rows, about 72 a row. The decode is about 60 % of the L1 work of a slot and most of its integer work. The
activation reads cost what the attention agent found on its side (16 lines a warp load where contiguous loads touch
4), but here they are already 16-byte loads shared by two weight rows, so they are the second term, not the first.

## 3. How many distinct experts consecutive rows pick

Measured on recorded routing: `routing_600_c256.json` (600 consecutive WikiText-2 tokens through the served model on
Metal, 48 visits, top 8), disjoint windows of T consecutive tokens (*computed*, the script is
`/private/tmp/claude-501/s/606012945781/scratchpad/experts/distinct.py`; `routing_600_c0.json` gives the same figures):

| rows T | slots | distinct experts, mean | p10 / p50 / p90 | distinct over slots | most rows on one expert |
|---|---|---|---|---|---|
| 2 | 16 | 12.61 | 10 / 13 / 15 | 0.788 | 1.95 |
| 4 | 32 | 19.81 | 15 / 20 / 25 | 0.619 | 3.59 |
| 8 | 64 | 29.98 | 22 / 30 / 39 | 0.469 | 6.57 |
| 16 | 128 | 43.15 | 32 / 42 / 57 | 0.337 | 12.28 |

Consecutive rows share most of their experts, and nearly every window holds one expert picked by almost every row.
A verify pass checks consecutive positions of one answer, so its rows are such a window. These are prose tokens: no
routing of the reasoning or code prompts is recorded, so the share on them is not measured.

Decoding an expert once for at most G of its slots, the decodes a slot fall to (*computed*, same data):

| rows T | G = 1 (today) | G = 2 | G = 4 | G = 8 |
|---|---|---|---|---|
| 2 | 1 | 0.788 | 0.788 | 0.788 |
| 4 | 1 | 0.718 | 0.619 | 0.619 |
| 8 | 1 | 0.656 | 0.513 | 0.469 |

G = 4 keeps most of the gain at every T the loop runs, with a quarter of the accumulators of the union kernels.

## 4. Options

Exactness classes: A, the bits of today's kernels on every input; B, other bits within a stated bound.

**(a) The plain step on the wide kernels. Class A. Built.** Gate/up through `moe_slots_wide`, down through
`moe_slots_wide` then `moe_union_combine`, on the one row's eight slots. The wide kernels compute each slot's sum in
the served order (lane l, blocks l, l + 32, ... ascending, for every tile that is a multiple of 32 blocks, which every
served tile is), and the combine adds a row's slots in ascending order from +0 with `__fmul_rn` and `__fadd_rn`, as
`moe_tetra_down` does. The host replay proves it (`ink_rows_matches_served.rs`, command `M`), and every `--rows-ab`
commit check on a card since 2026-12-12 compared w1 with the one-row step, bit for bit. Saved, *computed* from the
census: 0.596 ms of gate/up and 0.589 of down, less the combine's in-flow cost, about 48 x 2.5 µs = 0.12 ms: about
1.06 ms of a 24.64 ms step, x1.045 before the house discount, x1.02 to x1.04 after it.

**(b) Each expert decoded once for the slots naming it, the union found in the kernel ("lead"). Class A. Built.**
The shared form of fd82b622 had the right idea and two costs. Its union is built by one thread scanning the slots
(`moe_union_build`, 0.39 ms a pass on the L40S at one row), and its kernel carries eight accumulators a weight row and
an eight-way unrolled slot loop whatever T, which read 1.6 times the wide kernel's time at one row, where nothing is
shared (`inkling-rows-2026-12-13.txt`). The lead kernels drop both. Every warp keeps the wide grid (two weight rows
of one matrix of one slot); it reads the slots' ids, two a lane, and one ballot gives the mask of the slots naming its
expert. A warp whose slot is not the first in that mask returns at once; the first decodes each block once for up to
G slots, G a template parameter chosen by the host from T (2 at two rows, 4 above). An expert named by more than G
slots is taken G at a time, in ascending slot order. Each slot's sum is the wide kernel's chain, operand for operand;
only where the decoded values come from changes, which `moe_shared_wide` already showed keeps the bits on a card.
No table, no extra launch, no serial step. One-row passes stay on the wide kernel.
Saved, *estimated*, with s the decode's share of a slot's time (0.3 to 0.6, section 2) and the decodes a slot of
section 3: experts of a pass x s x (1 - decodes a slot). At four rows on the L4, 17.69 ms x s x 0.381 = 2.0 to 4.0 ms
of 49.28, x1.04 to x1.09; at eight rows, 35.38 x s x 0.487 = 5.2 to 10.3 ms of 84.04, x1.07 to x1.14; at two rows,
9.09 x s x 0.212 = 0.6 to 1.2 ms of 34.28, x1.02 to x1.035. Less a few registers a warp and the ballot, which can
cost occupancy: the shared form's lesson. The job prints each kernel's register count.

**(c) The activation reads regrouped, as the attention quad kernels did. Class A. Not built.** Four weight rows a
warp would cut the activation wavefronts a row from about 72 to 36, but the decode stays per row and is the larger
term (section 2); with two rows a warp already, the gain is about a fifth of the L1 work of a slot (*estimated*),
paid in registers. Worth building on top of (b) only after a card has measured (b)'s registers and time.

**(d) The rotations (96 launches, 2.04 ms). Not built.** Each launch is one block an expert, eight blocks on 58 SMs,
21 µs drained. Two forms are closed leads. The rotation's stages in registers (`rotreg`) is one of the five phase 1
levers of `ETAT.md` §6, closed until a server A/B reads x1.01 on two kinds. Folding a rotation into its neighbour
(the input rotation's f32 cast, A2, and the activation into gate/up, A5) belongs to the visit folds of stage A, closed
until a fold set saves 0.66 ms a step on the L40S. A third form is open and left for its own study: the mixing
of `rot_mix` runs k = 9 chains of 32 terms a thread; one chain a thread would shorten the block's
critical path without moving a bit, but where the 21 µs go inside the launch (the mix, the first touches of `small`
in L2, or the round trip) is not measured.

**(e) Fewer, larger launches (one launch for gate/up and down, or a persistent expert kernel). Not built.** K11:
fewer launches did not make this step faster, and the folds that recompute shared work in every block lost. The
activation and the down rotation sit between gate/up and down, so a merged launch needs a grid-wide barrier or
recomputation.

**(f) An integer dot (`__dp4a` on the lattice coordinates, int8 activation, residual pass). Class B. Not built
tonight.** The coordinates are small integers (|y| <= 10) and the activation could be quantized per block with a
residual term, the idea of ExLlamaV3's int8 GEMV. It changes the sum's order and its rounding, so it needs a bound and
a quality gate, and on the 4B it measured x1.143 against a x1.15 bar on verify rows (B1, `spec-micro-2026-11-08.txt`).
It cuts the product's arithmetic, which is not the first term here; behind (b), with the decode shared, the
per-slot product becomes the larger share, and (f) is the lever that would follow.

**Choice.** (a) and (b), one lever, `--experts-lead on|off`, off by default: (a) is the plain form, (b) the rows form.
Both are class A, so the keep rule of a class A lever applies: the plain step at x1.03 or more, or the 4-row pass at
x1.08 or more, no server kind under x0.99, identity and digests complete.

## 5. What was built

- `llvq-llm/kernels/moe_lead.cu`: `moe_lead_wide2` and `moe_lead_wide4`, the body `moe_lead_body<G>`. A unit of its
  own (the rows unit's parts, then this file), pinned by the file's sha256 at the end of `units_are_pinned`; no served
  unit changes. Compiled on first use, only when the lever is on.
- The lever: `Levers::experts_lead`, `--experts-lead on|off` in `llvq serve` and `inkrun` through `inkling::options`
  (`parse_experts_lead`, default `EXPERTS_LEAD_SERVED = false`). Refused by name on another build, on a load without
  the fused stack, and with `--spec-rows shared` (the lead kernels replace the wide ones). Off, every load line reads
  as before, and the options line ends `experts per slot`. `inkrun` refuses it off CUDA or under `--moe one`.
- Proof, `llvq-cuda/tests/ink_rows_matches_served.rs`, command `L` (`host_ink_rows.cpp`): the plain form and the lead
  kernels against the served `moe_tetra_gu` and `moe_tetra_down` run a row at a time, byte for byte, on real 32-lane
  host warps: T = 1 to 8, G = 1 (the plain form), 2 and 4, widths with a tail, routings where every row names the same
  experts, where rows are disjoint, where one expert is in every row, and 40 slots (the mask's second half); then the
  model's shapes (2,304 and 1,152, top 8) at one, two and four rows. Eight one-site mutants (the leader test, the
  mask's second half, the group count, the slot of the activation, the slot of the output, the second weight row, the
  order of the two scales, the second row's tail), each applied at exactly one site and seen red. Leaving the first
  slot on the mask was tried as a ninth and survives by design: it recomputes that slot with the same chain.

## 6. What only a card can say

The bits are proved on the host, but not what NVRTC contracts. The time is not proved at all: the decode share s is
an estimate, the register count of the lead kernels is unknown until NVRTC compiles them, and the house record says
kernel predictions run 1 to 2 points high, with two losses in the last eight. The card job is
`ops/jobs/inkling-experts.sh`, prereg `proofs/preregistration-inkling-experts-2026-12-14.md`, on one L4.
