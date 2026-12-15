# Deviations from prereg LEWM-G (2026-12-15)

The prereg (`preregistration-lewm-granularite-2026-12-15.md`, commit `d01930ed`, `.ots` in `ce1930bd`) is not
edited. Each entry is dated and written before the step it concerns, unless it says otherwise.

## E1. Analysis code written after the timestamp (2026-12-15, before any campaign measurement)

The prereg names the measured code at commit `64965761`. Two analysis scripts that read the measured outputs did not
exist then and are written for this campaign: `ops/lewm/success_report.py` (§5.3, controls 1 and 4, table B; tested
by `ops/lewm/tests/test_success_report.py` on hand-built dumps, mutants applied) and `ops/lewm/quant_report.py`
(rates, control 2 on bits, control 3 medians, the weight-side ratio of row A2). Neither touches a model or a
measurement; both compute what §5, §6 and §8 already define.

Choices the prereg leaves open, fixed here before any number exists:
- Control 3 is read as the prereg writes it, "in median over matrices": per seed, median over the 96 matrices of
  `proxy_rel` (matquant's `tr(ΔW H ΔWᵀ) / tr(W H Wᵀ)`), order leech1c12 <= tetra < gptq2g192 on each seed. The
  count of matrices in that order is reported as description.
- Weight-side reference of row A2: median over matrices of the per-matrix ratio `proxy_rel(tetra) /
  proxy_rel(leech1c12)`, same seed with same seed; reported per seed and pooled over the 3 x 96 pairs.
- Control 2 on bits: per matrix and seed, `|bpw(tetra) - bpw(leech1c12)| <= 1e-4`.
- Table B: B1 and B2 are read in order; B3 and B4 are then read independently, as §8 says; B5 is stated for each
  of the two comparisons that settles nothing.
- Noise floor: d = share of the N episodes whose success differs between f32 planner seed 0 and planner seed 1;
  per-seed paired SE `sqrt(d / N)`; 90 % half-width of a three-seed average `z_0.95 * sqrt(d / (3 N))`. The paired
  intervals of table B themselves are the t intervals over episodes that §5.3 names, not this approximation.
- McNemar (tetra vs leech1c12, per seed): exact two-sided binomial test on the discordant episodes.

## E2. A stale label in `lewm_quant.py`'s manifest (2026-12-15, noted before the campaign)

`manifest.json` carries `tail_policy: "... kept exact in f32 by matquant ..."`. Since `64965761` matquant rounds
the tail to f16 and charges 16 bits, as the prereg §2 states. The label predates that commit; the binary that runs
is the pinned `64965761` one, so the tails are f16. The label is not corrected in the measured code.

## E3. Minimum detectable effect, from the noise floor (2026-12-15 15:25, before any quantized evaluation)

Written as §8 requires, after the floor and before step 5. Source: `docs/mesures/lewm-granularite-2026-12-15-brut/floor-report.json`
(*measured*, M3 Max, MPS, N = 500 eval episodes, episode seed 0).

- f32 planner seed 0: 429 / 500 = 85.8 % (Wilson 95 % [82.47, 88.59]). f32 planner seed 1: 434 / 500 = 86.8 %
  (Wilson 95 % [83.55, 89.49]).
- Discordance d = 57 / 500 = 0.114 (prediction §9: 6 %, interval [2, 15]).
- Per-seed paired SE sqrt(d / N) = 1.51 points (*computed*).
- Three-seed average: 90 % half-width z_0.95 sqrt(d / (3 N)) = 1.43 points, 95 % half-width 1.71 points
  (*computed*). Under that approximation B4 (90 % interval inside [-5, +5]) is reachable when |D| stays under
  about 3.5 points.
- Control 4, pilot: the f32 planner-seed-0 rerun on the first 20 episodes gives bit-identical action hashes and
  identical (start, goal, planner seed) triples to the main run. Pass.

## E4. Control 1 fails by 0.2 point (2026-12-15 15:25, recorded before step 5)

f32 success at planner seed 0 is 85.8 %, under the [86 %, 100 %] of control 1 (§6). Not a deviation: a control
result. By §8 B it fires row B1 (void) for table B, whatever the quantized runs give; §6 says no number gets
published while it fails. Table A does not read control 1 (row A1 names controls 2, 3, 5, 6). The campaign
continues to step 5 as ordered, at $0, so that the coordinator holds every run; the success numbers stay unpublished
under B1. The threshold is not moved.
