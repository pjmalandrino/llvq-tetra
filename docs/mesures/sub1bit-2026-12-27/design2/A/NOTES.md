# NOTES, design2/A: how far is one group from the best possible at about 1 b/w (2026-12-26)

## Verdict (ten lines)
1. Current single damages, 0.6B at 1.0 b/w: S' = 1.194 nat; deletion or rank cut alone 57 %, coding the survivors
   31 %, blocks 0-2 13 %; MLP 69 %, attention 31 % (BUDGET.md, from the map).
2. MLP floor (best float point found + ideal water-filled Gaussian code with the metric basis free): 12 to 26 % under
   the current container in single KL (blocks 3, 20, 26). Measured arms take 0 to 7 % with the served word; widths
   per matrix (down 2 b, gate and up 1.46 b) -4.4 % on average over five groups, -12.9 % at best (1.7B block 20).
3. The rest of the MLP floor is the word's gap to Shannon (1.34 dB, 6-10 % of the single) and rate allocation over
   the metric's directions (4-9 %), which needs a per-block transform whose side cost (about 0.13 b/w) exceeds its gain.
4. Attention: value channels (already in the journal) take 21-25 %; nothing else measured takes 15 %.
5. Ceiling: about -10 % of S' with any one-word decoder, about -23 % with an ideal coder; under 20 at equal steps
   needs -22 to -49 %. Under 20 cannot come from a better container at fixed training.
6. The 48-bit word costs at most 0.05 nat at the end against an ideal code, 0.005-0.02 against real alternatives;
   fixed-rate scalar and sign codes are worse. Leaving Tetra is not the lever.
7. The lattice makes long latent training slower and coarser, not impossible; switching to scalar to ease QAT spends
   1.4-1.6 dB first.
8. What is left: training of another order that moves kept weights (10^8 tokens, one to two days of Mac GPU).
9. Probability that anything in the 90 % (container, selection, refit, code) reaches under 20 at equal steps: 0.03.
10. Cheapest decisive runs: the noise-scaled oracle of METHOD.md section 5 (closes or opens "leave Tetra" in the
    assembly), and the value-channel trained arm already specified in the journal [97].

## Predictions frozen and how they scored (PREDICT-1 to 7, sha256 beside each)
- P1 (deletion): gate HELD (within 1 % on 4 blocks); OBS -5 to -20 % REFUTED (-1.7 to -4.0 %); random at least 1.8x
  REFUTED on block 3 (1.72x), held on 9, 20, 26.
- P2 (block 20 arms): gate HELD; obs HELD (-1.0 %); orac float E -8 to -20 % REFUTED by a hair (-6.9 %); orac coded
  0 to -6 % REFUTED, larger (-7.3 %, 6.4 se); wf240 within 5 % REFUTED (+21 %); wfd480 REFUTED (+12 %); no arm -15 %
  HELD.
- P3 (blocks 3, 26): gate HELD; orac -3 to -10 % held on 26 (-3.8), REFUTED on 3 (+1.7); obs 0 to -4 % REFUTED on
  both by the letter (-6.2 at 1.6 se, +0.5 at 0.9 se); mix within 6 % HELD; wfdall +5 to +30 % HELD; no arm -15 % HELD.
- P4 (attention): gate HELD on 3 blocks; float oracle gain REFUTED (no better point found); output-rank share under
  0.05 REFUTED on blocks 3 and 14 (0.061, 0.064), held on 26 (0.038).
- P5 (two-sided-metric products): reproduction within 15 % held on 3 and 20, REFUTED on 26 (+17 %); gain 10-35 %
  REFUTED on 3 and 26 (-7, -8 %), held on 20 (-14 %); "still above cur coded" HELD on all three.
- P6 (diagonal scaling): gate HELD; gain 0 to 15 % held only at its lower edge: no exponent improves the sum.
- P7 (Qwen3-1.7B, block 20): gate HELD (MLP 0.02182 / 0.01539, attention 0.01024 / 0.00441 against the map's
  0.0219 / 0.0154, 0.0100 / 0.0044); coding shares HELD (MLP 29.5 %, attention 57 %); orac coded HELD (-1.4 %);
  mix within 6 % REFUTED (-12.9 %, 10 se).
- P8 (follow-ups): 0.6B block 20 mix HELD (-3.5 %); mixd7 within 5 % REFUTED (+11.7 %), not better than mix HELD;
  1.7B block 9 mix -6 to -15 % REFUTED (-4.2 %), mixd7 and mix3 worse than mix HELD.
My bands on sizes were wrong about as often as right; the direction calls (no arm reaches 15 %, residual words lose,
products stay above neurons) all held.

## Limits and what I did not check
- One coder seed, untrained single-group splices, 16 KL windows of the train split. The single-group unit is the
  map's; the whole-model consequences go through the journal's laws (level rule, start-to-final law), not through
  runs of mine.
- Three MLP blocks and three attention blocks of the 0.6B, two MLP blocks and one attention block of the 1.7B; blocks 0-2 not studied (first-token
  regime), block 27 not studied.
- The float oracle is an upper estimate of E*_k: Adam overfitted (held-out windows of the fit worsened on 2 of 3 MLP
  blocks) and found nothing on attention. A better optimiser could lower B1; with the gap as measured, B1 would have
  to fall by more than twice what it did to change the verdict.
- The ideal-coder floor (B4 ii) uses the linearised metric for gate and up; it matched the measured coding increment
  within 2 % on two blocks and was 26 % low on block 26, so that block's floor is optimistic.
- The format-free surrogate (B3) is not a bound; I did not derive a side-information-paid version beyond the cost
  argument for one rotation per block.
- The Gaussian distortion values of scalar and entropy-coded quantisers in BOUNDS.md B5 are textbook values, not
  measured here; the lattice values are the journal's.
- The noise-scaled oracle and the trained value-channel arm are specified, not run (no GPU tonight).
- Prior work: I did not search the literature beyond what the journal and design2/C hold.
