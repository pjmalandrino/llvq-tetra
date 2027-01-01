# A-weights: LEVEL 2 (clean error .15 a MLP): the joint KL law V1 predicts for the five tunable writer-only arms

Sealed at the time printed in `PREDICTIONS-KL-2.sha256` (written 23:43 on 2026-12-28). State of the class run at
that time, from the NAMES of the files in `theory10/class/` only (nothing opened): the addenda 1 and 2 of its lines
exist (23:08, 23:29); `windows/` is empty and `log/` holds one pid file of 22:38; no result or table file exists.
So its level-2 measurements had NOT started, as far as names can tell.
How obtained: `code/passv.py` with TGT = .15, the ORIGINAL Qwen3-0.6B-Base only, CPU, 8 validation windows of 512,
KL on positions 1, 5, 9, ..., one draw of the fresh term. MLPs of blocks 1 to 26; every arm reached .150 within .002
at every MLP. V1 as RECIPE.md 3.1 (ridge .01). K0 = the clean errors carried by the original. "K0 signs" = the same
clean errors, each MLP's multiplied by one random sign (two draws): the coherence between blocks removed, my
PROXY of the plain sum of single-group KLs (not the sum itself: I ran no single group).

| arm | V1: KL nat (se over 8 windows) | V1: top-1 agreement | K0: KL nat | K0 over V1 | K0 signs: KL, two draws | V1 over their mean |
|---|---|---|---|---|---|---|
| noise | .360 (.021) | .709 | .382 | 1.06 | .42, .41 | .86 |
| rankA | .434 (.029) | .695 | 1.289 | 2.97 | .37, .48 | 1.01 |
| prune | .598 (.045) | .664 | 1.448 | 2.42 | .35, .59 | 1.27 |
| del | .845 (.059) | .646 | 1.824 | 2.16 | .51, .60 | 1.51 |
| rank | 1.645 (.122) | .445 | 7.599 | 4.62 | .47, .76 | 2.68 |
Along V1's own gap the share of Q on G (the lost response the law carries) reads .000, .403, .146, .181, .140.

Lines (joint of the assembled arm on the experiment's own windows; my levels carry about 6 to 8 % of window noise):
L1. Order of the joints: noise < rankA < prune < del < rank. KILL: noise or rankA not among the two lowest, or rank
    not the highest. My odds .55 (full order: .30).
L2. Level: this V1 within 15 % of the joint on at least 3 arms of 5, within 25 % on at least 4. KILL: fewer than 3
    within 25 %. Odds .50. This level is inside the range where V1 was scored (containers: 1.2 to 3.2 nat).
L3. K0 over the joint: under 1.25 for noise; at least 1.7 for rankA, prune, del; at least 3 for rank.
    KILL: two of the five false. Odds .60.
L4. Top-1 agreement: noise and rankA within .03 of each other and the two highest; rank the lowest, under .55.
    KILL: rank not the lowest. Odds .65.
L5. THE PLAIN SUM. Joint over (sum of single-group KLs) is NOT one constant over the five classes: under 1.0 for
    noise (V1 over my proxy: .86), near 1.0 for rankA, 1.2 to 1.6 for prune and del, above 1.8 for rank.
    KILL: the five ratios within 20 % of one another (largest over smallest under 1.2), or noise above 1.1.
    Odds .55 on the spread, .65 on noise under 1.0.

What the single-group KLs should do at this level, and which rival is fair.
- For ONE coded group the damage is its clean error carried by the original. Summed over groups this is K0
  WITHOUT the cross terms between blocks. My sign-randomised K0 puts that at .35 to .76 nat for ALL five classes:
  at equal clean energy the classes differ little one group at a time (noise .42, rankA .43, prune .47, del .56,
  rank .61, means of two draws). What separates them is the COHERENCE between blocks: K0 with the true signs is
  .9, 3.0, 3.1, 3.3 and 12 times the sign-randomised one. So the plain sum should be nearly flat over the classes
  (within a factor 1.5) while the joints span a factor 4.6.
- Hence C1 = 1.135 x sum is NOT expected to hold with one constant here: 1.135 was read on containers (deletion
  with coded attention), and by this proxy the constant is .86 for noise and about 1.0, 1.3, 1.5, 2.7 for rankA,
  prune, del, rank. A constant nearer 1 is expected for noise and for rankA only. The fair rival remains the sum
  of the arm's own single-group KLs times ONE frozen constant (1.135): it is fair because it is frozen and cheap;
  my prediction is that it fails by class, low on rank and high on noise, where V1 does not.
- Two cautions. The proxy is noisy (two draws differ by up to 1.7 times on prune); and it removes coherence
  between blocks only, not the nonlinearity of the KL in one group's error, which the true single-group KLs keep.
