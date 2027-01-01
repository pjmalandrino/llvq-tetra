# Frozen lines, part 2 (theory7b). No file of Z0G_Pleias-350m-Preview at 0.75 or 1.5 b/w exists or was read when this is written.
The input allowed is the measured Z0 = ln(ppl/ppl_FP) of the zero-step run; the output is final (512 global steps, same script z0g.sh).
P1. final = Z0 (0.755 - 0.094 ln Z0) (fit on the 24 pairs of forms.py). Refuted outside 5 %, at either budget.
P2. final / Z0 at 1.5 b/w is between 0.76 and 0.82. Under 0.75: the constant-ratio rival is better and P2 is refuted.
P3. ratio(0.75 b/w) < 0.728 (the 1.0 b/w ratio on disk) < ratio(1.5 b/w). Refuted if either inequality fails.
P4 (non-identification). At both measured Z0 the forms Z/(1.12+0.18Z), P1, 0.754 Z^0.878, 0.837Z-0.077Z^2, 2.871 ln(1+0.304Z), 0.65Z+0.291Z exp(-Z) give finals within 4 % of one another (max over min);
    hence the two runs cannot select one. Refuted if the spread is over 4 %.
P5 (split at high damage; Qwen3-0.6B, 0.5 b/w, CRK_b0.5_s0 before, CR_b0.5_s0_g512 after, theory5/an.py split, positions 1 in 8, validation 20 windows). After is known: KL 1.481 = L 0.520 + N 0.962. Before is not read by me.
    "Constant retentions" (L keeps 0.86, N keeps 0.74, read on the 1.7B at 1.0 b/w) would give before = L 0.60 + N 1.30 = 1.90. I predict it FAILS: L before at least 0.72 (L keeps at most 0.72).
    Best guess L 0.85, N 1.25. Refuted if L before is under 0.68 (L keeps over 0.76).
    Consequence frozen with it: if L keeps LESS than N does at 0.5 b/w, "the global stage lowers N about twice as much as L" is a statement about 1.0 b/w and not about the stage.
