# Recount of ".23 against .47": sealed predictions (origin/recount, 2026-12-29)

Sealed before any pass of `rc.py` on a real model and before `rc0.py` (the synthetic replay) is run. What I have read:
COMMON.md, `unify3/H-curve/NOTE.md` lines 1 to 215, `hc.py` (head), `alloc.py`, `theory5/lib.py`, the head of
`theory10/direction/dread.py` and `kder.py`, the head of `theory10/mask/mask.py`, key names and shapes of five
weight files. No array of this study has been opened. His numbers I know: trained 0.6B, .516 of the neurons removed by
the builder's clean-energy rule, in sample, first-order thinned gap: .234 lost (best mask .209); Gaussian weights AND
Gaussian inputs, isotropic gap, best mask in sample: .469; Gini .48 against .065.

## Definitions (frozen with `rc.py`, hashed with this file)
- Models: Qwen3-0.6B-Base (28 MLPs, 1,024 x 3,072) and SmolLM2-360M (32 MLPs, 960 x 2,560). Windows: the first 16
  WikiText-2 validation windows, 512 tokens each. SELECT = windows 0 to 7, MEASURE = windows 8 to 15.
- Response of an MLP to a gap v at its clean input hm: G = F(hm + v) - F(hm), finite, G = sum_i G_i over hidden neurons.
  REAL gap: d = (stream of the lab's assembled 1.0 b/w container, `theory/untrained/b1.0` and `smol1.0`, every group
  coded, position 0 restored) minus (clean stream), at that MLP's input. ISO gap: same norm as d at every token,
  uniform random direction.
- Lost share of a mask removing the set r: kappa = <G_r, G>/|G|^2 = sum over r of phi_i, <x, y> = sum over tokens but
  position 0 of x.y/|hm|^2, read on the MEASURE windows.
- Rules, each removes the p n neurons of LOWEST score, the score read on the SELECT windows only: random (8 seeds, mean);
  weight norm |gate_i| |up_i| |down_i|; clean output energy |down_i|^2 sum_t a_i^2/|hm|^2 (the builder's rule up to its
  weight 1/|y|^2); response phi_i to the SAME kind of gap (the Lorenz-optimal mask of the select windows).
- Variants of the one MLP under test (stream, gap and norm layer always the trained model's): trained; gauss (each
  matrix i.i.d. Gaussian with the trained matrix's entry standard deviation); shuffle (entries permuted inside each
  matrix); repair (down's columns permuted: input and output halves of the neurons re-paired).
- PRIMARY STATISTIC: for each MLP the MEDIAN over the 8 measure windows of kappa; then the median over the MLPs of
  blocks 1 to L-1 (27 and 31; block 0 given beside, as his 27 exclude it). Mean (pooled over windows) beside.
  PRIMARY GAP: real. Iso beside. p = .5 for the lines; p in {.1, .25, .5, .75} reported.
- Redundancy: effective rank of the contribution Gram M_ij = <G_i, G_j> on the measure windows (participation ratio
  (tr M)^2/|M|_F^2 and exp of the spectral entropy), the same for its correlation form C (n^2/|C|_F^2), and the
  coherence c = |G|^2/sum_i |G_i|^2 (1 when contributions are uncorrelated, below 1 when they cancel, above when they
  add). Gini of the shares phi (clipped at 0), pooled measure windows.

## Why I do not expect his gap to survive as stated (reasoning before the numbers)
His Gaussian twin has Gaussian INPUTS. Mine keeps the trained stream. A neuron with Gaussian rows fed a stream that is
far from isotropic (a few dominant directions) has a pre-activation that is nearly fixed across tokens, so the spread
of E[da_i^2] across neurons is no longer 2/D: it is that of a chi-square with few degrees of freedom. So I expect the
Gaussian and shuffled baselines to be well BELOW .47 on real inputs, and more so along the real gap (one shared
direction) than along the isotropic one. And the re-paired network keeps the trained input halves, which carry most
of the selectivity: I expect it close to the trained one.

## Point predictions at p = .5, primary statistic, REAL gap (Qwen3-0.6B / SmolLM2), with kill intervals
| variant | random | weight norm | clean energy | response |
|---|---|---|---|---|
| trained | .50 / .50 [.48, .52] | .38 / .40 [.28, .47] | .24 / .26 [.17, .32] | .22 / .24 [.15, .30] |
| gauss | .50 / .50 [.48, .52] | .49 / .49 [.45, .52] | .40 / .40 [.30, .47] | .37 / .37 [.28, .45] |
| shuffle | .50 / .50 [.48, .52] | .49 / .49 [.45, .52] | .40 / .40 [.30, .47] | .37 / .37 [.28, .45] |
| repair | .50 / .50 [.48, .52] | .45 / .45 [.35, .50] | .30 / .32 [.20, .40] | .27 / .29 [.18, .36] |
A cell is KILLED when the measured primary statistic falls outside its bracket (same bracket for both models).
ISO gap, response rule: trained .22 / .24 [.15, .30]; gauss and shuffle .41 [.33, .48]; repair .28 [.18, .37].

## Kill lines
- K1 (HIS CLAIM, the line the brief requires): "the trained network's lost share at p = .5 under the response rule is
  below .30 and each baseline's above .40". Judged per model, on the real gap (primary) and on the iso gap.
  MY ODDS that it holds: .12 on the real gap, .15 on the iso gap, each model (the two models are not independent
  bets). Its first half alone (trained below .30): .85. Gaussian alone above .40: .40 real, .55 iso. Repair above .40: .10.
- K1b (his own setting replayed, `rc0.py`: Gaussian weights AND Gaussian inputs, isotropic gap, 1,024 x 3,072):
  response rule in sample at .516 removed gives .46 to .48 (odds .9); out of sample .48 to .50.
- K2 (Gini): the trained Gini of phi exceeds the Gaussian one on at least 90 % of the MLPs of each model (odds .85);
  the median ratio trained/gauss is at least 2 (odds .5; his 7). KILLED if the trained median Gini is not above the
  Gaussian median Gini.
- K3 (order): medians under the response rule ordered trained < repair < min(gauss, shuffle), each model, real gap
  (odds .6). Gauss and shuffle within .04 of each other (odds .8).
- K4 (out of sample): on the trained network the response rule read on disjoint windows loses at most .03 more than
  the in-sample Lorenz optimum of the measure windows (odds .8).
- K5 (the builder's rule is near the optimum): trained, clean-energy rule minus response rule at most .04 (odds .7),
  and the clean-energy rule is not better than the response rule out of sample (odds .75).
- K6 (redundancy): coherence c of the trained MLPs in [.7, 1.3] in median (odds .6); the trained Gram's participation
  ratio is below the Gaussian one's on at least 90 % of MLPs (odds .9); the correlation form's effective rank is
  below the Gaussian one's in median (odds .7), that is, part of the difference is correlation and not only
  concentration. KILLED for "training creates redundancy" if the correlation-form rank of trained is not below gauss.
- K7 (depth, his .31 to .73): the trained Gini rises with depth, Spearman with the block index above .5 on each
  model (odds .65).
