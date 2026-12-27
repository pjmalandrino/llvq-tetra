# STACK: every candidate addition, before and after absorption, and three plans (design2/R, 2026-12-26)

Unit: nat of final excess on the TEST split, E = ln(ppl / 12.66). Under 20 is E = 0.457; ShamAN-Q's 22.96 is E =
0.595. Negative = gain. "Before" = the gain as its evidence states it (single group untrained, small budget, or a
paper); "after" = my estimate on the final at the nine-times budget, after the global stage. All gains *estimated*
by me unless a source is given.

## Base (C5)
Measured: CN_s0 test 26.19, E 0.727 [77] (896 steps a block, 128 windows, 2,048 global, 0.983 b/w, no stored
first-token state, one seed, not preregistered). Nine times the block steps at 512 windows: factor 0.85 to 0.97 a
fourfold over 1.585 fourfolds (REFEREE.md C5): E 0.57 to 0.68, central 0.62, test 23.4 (80 %: 22.3 to 25.1).

## Additions

| line | before absorption (source) | after, on the final | overlaps with | evidence grade |
|---|---|---|---|---|
| R0 current recipe instead of CN_s0 (stored first-token state from S = 3, dose rule, 48-bit word everywhere) | about -0.05 of ppl at small budget for the state alone [70]; N1 0.892 against CR 0.806 at 56 steps, but with +1.7 % bits [68, 107] | 0 to -0.05, central -0.025 | none; it is the base the others should start from | measured in assembly at small budget only |
| W more calibration windows beyond the 512 the base already assumes (C import 1) | overfit gap 0.20 nat after the global stage, products (diag3: 0.755 / 0.730 against 0.954); NanoQuant -0.125 nat for 4x (reported); first two blocks -0.006 [62] | 0 to -0.04, central -0.01 | the base (512 windows is its precondition [64]); the long stage (fresh tokens on moving weights repair block overfit) | measured in assembly on products; not on neurons |
| V value channels on attention (D2) | -21 to -25 % of attention single KL, untrained [89, 95, A/GAP] | +0.005 to -0.05, central -0.025 | allocation (both move rate inside attention) | measured on single groups, never trained |
| P allocation priced in place (D1, C import 2) | at most -0.11 before the global stage, guess -0.04 after [153 USE]; ShamAN-Q -0.10 at 0.6B (reported) | +0.02 to -0.04, central -0.01 | widths (both are rate allocation); V | one assembled arm on disk, B15, predicted -0.15, measured +0.021 [153]; bits to attention worse [156] |
| T tempered two-sided metric (C import 3) | ShamAN-Q -0.095 at 1.7B (reported) | +0.01 to -0.02, central -0.003 | P (both reweight coding error) | contrary evidence: [66] closed, A's P6 0 %, [71] -1.7 %; coding bricks halve per fourfold [45] |
| D widths per matrix (gate, up 1.46 b, down 2 b) | -4.4 % mean single, -1.7 % on the 0.6B (A/GAP) | +0.005 to -0.015, central -0.003 | P | measured on single groups; needs a second word width |
| L7 long stage, 1e7 tokens, kept words moving (Design A) against scales only | B: -0.05 to -0.12 (estimate) | works with p = 0.55: 0 to -0.08, central -0.03; else 0 to -0.015 (G alone); then x 0.6 to 0.9 for overlap | the base's extra block steps, W | estimated; [26, 31, 47, 58] point down |
| L8 the same at 1e8 tokens | B: -0.12 to -0.25; C: -0.15 to -0.30 (from reported QAT ratios) | works with p = 0.55: -0.01 to -0.18, central -0.07; then x 0.6 to 0.9 | as L7 | reported, on other models and protocols |
| bits: compare at ShamAN-Q's 0.973 b/w instead of 0.983 to 1.000 | 1/28 of the budget is about 0.04 nat (B/ARITH section 0) | +0.01 to +0.03 | none | computed |

Stacking rule (mine): the cheap lines summed, times a factor 0.5 to 1.0 for overlap and non-additivity (no stacked arm
has ever been run [156]; target.py multiplies remaining loss, which is the same order).

## Three plans (Monte Carlo of the table, 400,000 draws, triangular lines, uniform factors; scratchpad
stack_mc_wide.py; the spread is my judgement made explicit, not data)

| plan | E median (80 %) | test ppl median (80 %) | P(under 20) | P(under 22.96) at the run's bits | P(under 22.96) at 0.973 b/w |
|---|---|---|---|---|---|
| base alone (nine times the steps, 512 windows) | 0.63 (0.57-0.68) | 23.7 (22.4-25.1) | 0.00 | 0.26 | 0.13 |
| P1 = base + R0, W, V, P, T, D | 0.56 (0.50-0.63) | 22.2 (20.9-23.7) | 0.01 | 0.73 | 0.59 |
| P2 = P1 + 1e7 tokens moving kept words | 0.55 (0.48-0.61) | 21.9 (20.5-23.3) | 0.04 | 0.83 | 0.71 |
| P3 = P1 + 1e8 tokens moving kept words | 0.53 (0.45-0.60) | 21.4 (19.8-23.1) | 0.13 | 0.87 | 0.79 |

My stated probabilities, rounded for model error the simulation does not hold (a wrong base, a line that fails):

| plan | P(test under 20) | P(test under 22.96, equal bits 0.973) |
|---|---|---|
| P1 | 0.02 | 0.6 |
| P2 | 0.05 | 0.7 |
| P3 | 0.15 | 0.75 |

Agents for comparison: C 0.2 (imports alone), 0.5-0.6 (with 1e8); B 0.03 (no stage), 0.07 (1e7), 0.30 (1e8); A 0.03.

## What the table says
- Under 20 needs the base at its optimistic end AND a long stage that works AND little overlap. Each is near a coin
  flip or worse; their product is the 0.15.
- Beating ShamAN-Q at equal bits is the realistic claim, and most of it comes from R0 and V, both cheap and both
  measured somewhere. W matters mostly as a condition for the nine-times run not to overfit.
- Two lines in C's stack (T, D) are each worth less than one seed gap (0.016 to 0.026, [156]) after absorption.
