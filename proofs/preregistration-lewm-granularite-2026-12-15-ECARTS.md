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
