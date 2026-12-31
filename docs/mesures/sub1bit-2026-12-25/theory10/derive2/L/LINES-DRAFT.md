# Lines to seal (draft, 2026-12-31). The main session edits, renames to LINES.md and seals

**Object.** 55 gates, .5 b/w container, 16 train windows of `N/lot.json`, diagonal path g = t 1, output gate, first position restored. Every amount is in nat and signed. A mean over windows decides. Brackets resample the windows, 4,000 draws; "separated" means that the bracket excludes the threshold. **No fitted scale.** The thresholds are conventions, set before any of these amounts was read on Qwen.

**State of knowledge when this was written.** Known: the direct term is negative in 26 of 32 bare pairs on a coded context (point 370); on agent 2's masked toys I_D is negative, the gap is positive and the head's share is about half. Read while preparing, on ONE FIT train window outside the lot: L(1) = 1.928 nat, |gap| = .205 nat (its sign was not printed), and the total L''(t). Not read on Qwen, on any window: I_G, I_D, any K, signed or not.

| line | statement | holds | killed | the number that decides |
|---|---|---|---|---|
| **C0** closure (validity) | The decomposition is exact at the scale of the gap | \|mean(I_G + I_D + I_K - L(1))\| <= .05 \|gap\|, rms a window <= .10 \|gap\|; partial closures at T = .25, .5, .75 <= .05 \|gap\| in the mean; every panel halved (4 windows) moves no term by more than .05 \|gap\| in the mean | any of them fails: **nothing below is read** | \|mean closure\| / \|gap\| |
| **D1** sign | I_D(1) < 0 | bracket under 0 | bracket above 0 | I_D(1) in nat |
| **D2** size against the GAP | The direct term matters to non-additivity | \|I_D\| / \|gap\| >= .25 | <= .10 | I_D / gap |
| **D3** role, a window | Taking I_D off reduces the gap ("explains") or enlarges it ("counterbalances") | 12 windows of 16 or more on one side: that word is the verdict | none: under 12 on both sides is "mixed" | count of windows with \|gap - I_D\| < \|gap\| |
| **H1** last norm | The curvature of the last RMSNorm is a main part of the gap | gap_K_head / gap >= .25 | <= .05, or the opposite sign of the gap | gap_K_head / gap |
| **H2** head against inside | \|gap_K_head\| > \|gap_K_norm + gap_K_other\| (agent 2's toys: about 4 times) | bracket of the difference above 0 | bracket under 0 | the difference in nat |
| **H3** stream norms | The 55 norms by which the blocks read the stream add to the gap in the same direction | gap_K_norm / gap >= .10 | <= .02, or the opposite sign | gap_K_norm / gap |

Between "holds" and "killed": unresolved. H1 to H3 need `axes` (or `axlite` for H1 and H2). Without them they are "not read".

**Two sizes, read apart.**
- *Against the level*: |I_D| / L(1) is reported, with "at least .05" or "under .05" as a statement of practical size. **It kills nothing.** Agent 2's exact example has 3.5 % of the level and 87 % of the gap.
- *Against the gap*: D2 and D3.

**Guards.**
- If the bracket of the gap contains 0, D2, H1 and H3 are not read. D1, D3 and the amounts are still given.
- D2 can hold with D3 = "counterbalances": I_D is then large and of the opposite sign to the gap. That is not "D explains the gap".
- Shares can pass 1 or be negative. They are given with their sign, next to the amounts.
- The shares belong to the diagonal path (SPEC.md section 3). The text says "along the diagonal" each time.
- The solo paths must close on the true L(e_i) within .05 |gap| in sum, and `axstep` must move no term by more than .05 |gap|. Otherwise H1 to H3 are not read.

**Reported either way.** The table a window; the integral of (1 - t)|D(t)| beside |I_D|; the depth profile of I_D (blocks 0 to 3, 4 to 13, 14 to 27; attention against MLP); the sum over groups of |I_D,k|; K_qk, K_att, K_act; gap_K_norm by site; the largest single-window closure.

**What no verdict allows.** A causal sentence about a term; a comparison of size with points 368 to 372 (other path, other weights); a sentence about another rate, coder or model; a claim on validation or test text.
