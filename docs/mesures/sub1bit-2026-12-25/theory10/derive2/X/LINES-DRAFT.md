# LINES of experiment X (draft, to be edited and sealed by the main session)

Written 2026-12-31, before any loss of these networks is known. Definitions: SPEC.md.

Question: against the true value of a coded group in place, how good are the isolated price, AutoQuant's gradient, and the two networks of today's theory?

Statistics over the 84 groups on window means. Bracket: 95 %, the 84 groups resampled 4,000 times, paired. The bracket over the 16 windows is printed beside it and decides nothing.

- **X0, validity.** All arrays finite, every identity under 1e-5 nat on every window, W's REAL, CUT and FS reproduced with block 0's attention put back. Else nothing is read.
- **X1, the bar, no verdict.** Spearman(GRAD, TRUE), Spearman(SOLO, TRUE), and their R1.
- **X2.** Spearman(CUTW, TRUE) - Spearman(SOLO, TRUE). HOLDS if the bracket is above 0, KILLED if under 0, else UNDECIDED.
- **X3.** Spearman(CUTW, TRUE) - Spearman(GRAD, TRUE). Same rule.
- **X4.** Spearman(CUTW, TRUE) - Spearman(FSW, TRUE). Same rule.
- **Reported, no verdict.** The three differences in R1; TRUE / SOLO by group and kind and its rank correlation with CUTW / SOLO, FSW / SOLO, GRAD / SOLO; GRAD - SOLO as a price; the 10 groups where GRAD is furthest; every line by kind; AutoQuant's stored S1, R, L against TRUE.

## What these lines do not say

1. Putting a whole group back to the original is not moving it by one level, which is what the selector does.
2. CUTW and FSW each cost one pass a group, as much as TRUE itself. A held X2 or X3 is about understanding, not a cheaper selector.
3. One container, untrained, one seed, one model, one rate.
4. W found CUT 25 % over REAL on this container. CUTW may rank well and be wrong in size: read R1 beside the rank.
5. The 84 groups are not independent draws: the bracket over groups is a measure of how much the result leans on a few of them.
6. Across kinds, a price can rank well by telling the kinds apart. The lines by kind, 28 groups each, show it; their brackets are wide.
7. The rank correlation of two ratios with the same denominator, TRUE / SOLO and P / SOLO, is raised by the denominator alone.
8. CUTW and TRUE share the clean-stream answers of the container, FSW too. X4 is the comparison free of that advantage; X2 and X3 are not.
9. The two halves of an attention share their cross term, so the 84 values do not sum to the loss.
10. The first position is held clean here, unlike in the container's own forward. The line OWN says how much it matters.
11. AutoQuant's stored prices come from other windows, longer, with another first position.
