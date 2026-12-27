# PREDICT-M: the token shuffle on the second family, frozen before any number of that family is computed
Verdict expected: M1 survives (shuffling takes back about all of the gap), M2 dies. Written Sun Dec 27 08:12:27 CET 2026.

## (a) Definitions, taken from unify/TOY (real.py, realread.py, PREDICT-REAL.md line R2), completed where the toy is silent
- eps, eps': error of ONE coded group (attention or MLP of a block), output of the coded weights minus output of the original weights at the same input, every token divided by |h|, h the clean stream. eps on h, eps' on h + s x. Position 0 left out everywhere; its displacement is zero.
- Residual (frozen line): the explained part is removed as in duel/laws.py fit4. On h: eps minus a linear map of the group's clean answer g and a constant. On h + s x: eps + (e' - e) minus a linear map of G = g(h + s x) - g(h), refitted for each displacement. Difference with laws.py: maps are fitted on 24 OTHER train windows (20 to fit, 4 to choose the ridge), never on the 8 windows read.
- c = sum <eps, eps'> / sum |eps|^2, r2 = sum |eps'|^2 / sum |eps|^2, I2 = 1 + r2 - 2c, sums over the 8 x 1,023 tokens.
- t = MEDIAN over tokens of |d|^2/|h|^2, times s^2 (toy's choice; the mean is also saved).
- p = -ln(max(c, .001)) / ln(1 + t).
- Displacements: d, the true assembled inherited error (every group before coded by the same coder, block 0's attention original); -d; "other", d/|h| of another token (random permutation over all tokens of the windows, position 0 out), rescaled to this token's |d|; -other; isotropic Gaussian rescaled to |d|. Two draws of "other" and of isotropic, c and r2 averaged. Scales .25 and 1.
- Gap = ln med p(d) - ln med p(iso), med = median over groups. Share taken back = [ln med p(d) - ln med p(other)] / gap. This is how the toy's 82 to 84 % was formed: recomputed, .84 and .82.
- Completed here, AFTER seeing the 0.6B: if med p(other) <= 0 the logarithm has no value; the memory is then at least perfect, so everything is taken back and the share is written inf (over 1). If the gap is not positive the share is not defined and M1 cannot hold.
- Interval: 10,000 bootstrap draws over groups, medians recomputed, 2.5 to 97.5 %.

## (b) Pinned choices
- Second family: h2oai/h2o-danube3-500m-base (0ac6d9d2999a), the first choice of the brief: it passes the wiring check of the bench (night of 26 December). Its untied head is not used, no KL is read. 16 blocks: 15 MLPs, 15 attention groups (block 0 has no inherited error).
- Not virgin: synth/ read the memory of 1-bit containers under the law's own displacement on it (medians .40 and .27) and joint KLs. No shuffle, no isotropic, no -d, no 3 or 4 bit coder was ever read on it, to my knowledge.
- Windows: WikiText-2 train, 1,024 tokens, permutation rng(11) of the duel bench: first 8 read, next 24 for the maps.
- Coders: r3, r4 grouped rounding (gq2.rtng, groups of 128, min-max grid with a zero point, multiplier 1); g3i0 grouped GPTQ 3 bits, INDEPENDENT Hessians on the clean stream (each group is read alone), 64 calibration windows of 2,048, seed 0, disjoint from the 32 windows above; one1 the 1-bit container on disk: MLP "neurons", attention "product", 1.0 b/w (synth/w/DAN, built last night from train windows).
- "MLPs at 3 bits" = r3 and g3i0, scales .25 and 1: four cells.
- Rule M1: DEAD if one of the two coders has its share under .5 at both scales, or no positive gap at scale 1. HOLDS if the four shares are at least .5 and the four lower ends of the intervals too. NOT DECIDED otherwise. Residual only; raw error beside it.
- Rule M2: spread = max over min, between the four coders, of the median over MLPs of I2/t at scale .25 under d, residual. DEAD if over 1.25 with an interval (paired bootstrap over groups) above 1.25; HOLDS if the interval is under 1.25; NOT DECIDED otherwise. Other directions and attention beside it.
- Second reading, not a line: "balanced share", the same with c(other) replaced by the mean of c(other) and c(-other). Added because on the 0.6B the shuffled error keeps an odd part of its own, of opposite sign.

## (c) Forecast for Danube, MLPs at 3 bits
| cell | share taken back | range (80 %) | 0.6B read |
|---|---|---|---|
| g3i0, scale 1 | .95 | .70 to 1.30 | .94 |
| g3i0, scale .25 | .95 | .60 to 1.60 | .90 |
| r3, scale 1 | 1.15 | .85 to 1.60 | 1.26 |
| r3, scale .25 | 1.4 | .80 to inf | inf |
Balanced share, all four: 1.00, range .85 to 1.15. P(M1 not dead) .92, P(M1 holds by the rule above) .75.
M2: spread 1.6, range 1.25 to 2.2; P(dead) .85. The 0.6B reads 1.66: kappa is already dead there.

## (d) The lines, verbatim from wgptq/LINES.md
 M1 dead if, on the second family's MLPs at 3 bits, shuffling takes back under half of the gap in ln p between d
    and isotropic.
 M2 kappa dead if I2/t differs by over 25 % between coders at scale .25.
Files frozen with this one: probe.py, gq2.py, ids.py, analyze.py, m2.py.
