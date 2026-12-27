# PREDICT-R: rotation of the residual on the output side. Frozen before any joint under R1, R2 or R3
Written Sun Dec 27 14:53:29 CET 2026. Lines: wgptq/LINES-CONTEXT.md part (b), hash checked at 14:50.

## Lines, verbatim
 O1 R1 moves the joint KL by less than 5 % on each of the three arms: v4's description is sufficient for what it
    keeps. My odds: .35.
 O2 R2 moves the joint by more than 5 % on at least two arms. My odds: .65.
 O3 R1 and R3 LOWER the joint on at least two arms each (a residual tied to its token and to the stream costs more
    than an untied one of the same statistics). My odds: .60.
 Dead for v4's sufficiency: R1 moves the joint by more than 10 % on two arms of three. Then the Gram kernel and the
    covariance shape do not carry the orientation that matters, and a term for it is missing.
("My odds" there are the main session's.)

## Pinned choices
- Device: CPU, 6 threads, float32. Full design kept: 8 validation windows of 1,024 (the first 8 of the duel's grid), KL(original || coded) at positions 1::4, 2 draws. Test split never read.
- Arms: r3 grouped rounding (gq2.rtng, 128, min-max, zero point, multiplier 1); g3i0 grouped GPTQ 3 bits independent, the weights of shuffle/w/q_g3i0; one1 theory7a/w/Q06, MLP neurons and attention product, 1.0 b/w.
- Block 0: its attention stays original (the bench's rule). Its MLP is coded and transformed like the others, with no inherited error and so no response term.
- Attention and MLP groups are treated alike: 55 groups.
- Split at group k. H clean stream, d inherited error of the run in progress, x = H + d, E = coded(x) - original(x), g = F(H), G = F(x) - g. Explained part = -Q g + b |H| - Q' G (v4 has this response term; it is kept too). eps = E - explained part. The part kept is recomputed with the d of the modified stream; the maps Q, b, Q' do not move.
- Maps: ridge as in duel/laws.py (vectors divided by |H|; Q, b on the clean stream with a constant, Q' on the extra error against G), Q' read at the TRUE assembled displacement of the plain coded model, not at the law's own. Fitted on 24 train windows (20 fit, 4 choose the ridge).
- Covariance of eps (second moment, not centred, of eps/|H|, on the damaged stream of the plain assembly): 64 OTHER train windows, 65,472 tokens for 1,024 directions. None of the 88 is a window the shuffle bench read.
- R1: U = V diag(+-1) V', V its eigenvectors, one draw of signs a group. R2: Haar orthogonal (QR of a Gaussian), one a group. Both fixed over tokens and windows, independent between groups. R3: at each token the direction of eps/|H| of another token of the same window (a new permutation for each group and window, position 0 out), rescaled to this token's own |eps|, as in the earlier blind draw "by position". So the three transforms keep |eps| token by token. A permutation also brings in residuals of LATER tokens.
- Position 0: error reset to zero after every group (the bench's rule).
- Change: per window, mean of the 2 draws minus R0; in percent of R0's mean; standard error over the 8 windows (paired). The line is read on the point. "Not decided" is added when the line's threshold lies within 2 standard errors of a value that decides the verdict.
- Extra, if time allows, not a line: the same with only attention groups or only MLP groups transformed (all groups stay coded).
- R1 keeps the covariance exactly only on the windows it was estimated on. Seen before this freeze, on group 21 of r3 with 16 windows: the covariance read on validation moves by .76 (relative, Frobenius) under R1, 1.13 under R2, .15 under R3. Cause measured: the covariance of 8 windows is itself noisy (two halves of the 16 differ by .82 to .90; effective rank about 440). Hence 64 windows in place of 16.
- R4, EXTRA, not a line, declared before any transformed joint: as R1, but in the eigenbasis of eps/|H| on the 8 windows READ, in the run in progress, so that their own covariance is kept exactly. 2 draws. If R1 and R4 disagree, the gap is due to the sample covariance and not to the orientation alone. My forecast for R4: that of R1.

## My forecast (joint change in percent; range 80 %)
| arm | R1 | R2 | R3 |
|---|---|---|---|
| r3 | -8 (-20 to +5) | +8 (-15 to +40) | -10 (-22 to +3) |
| g3i0 | -8 (-20 to +5) | +10 (-15 to +40) | -10 (-22 to +3) |
| one1 | -10 (-28 to +8) | +20 (-20 to +70) | -14 (-30 to 0) |
Odds: O1 .20, O2 .80, O3 .65, dead clause .35. Ground: an earlier run (synth2, PA) found the fresh part alone, taken from a mismatched displacement, 9.5 % too cheap; the whole residual is transformed here, so I expect the same sign and a larger spread.
Known when writing: the arms' plain joints (g3i0 .7022 on these 8 windows from the duel, one1 1.169 from theory7b); the fits' shares; no transformed joint.
Files frozen with this one: base.py, fit.py, rot.py, check.py, ids.py, gq2.py.
