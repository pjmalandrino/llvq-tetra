His ".23 against .47" is NOT reproduced as a statement about training: each number comes back (trained .228 on the 0.6B at his point, Gaussian .47), but only because his Gaussian twin was also fed Gaussian INPUTS; on the same trained stream, the line "trained below .30 and each baseline above .40" holds on 0 of 27 MLPs of Qwen3-0.6B-Base and 0 of 31 of SmolLM2-360M, under every rule and both gaps.

# Recount of "half the neurons removed cost .23 of the response against .47" (origin/recount, 2026-12-29)

All numbers below are *measured* by me (CPU, 4 threads, nice 10; 961 s and 887 s), not blind: the two models are the
known ones. Predictions sealed at 07:15:48 before any pass (`PREDICTIONS.md`, sha256 a720a3d5); a post hoc addendum
sealed at 07:34:39 after the 0.6B was read and before its own run (`PREDICTIONS-2.md`, 19f444ad).

## 1. What was measured
- Models: Qwen3-0.6B-Base (28 MLPs, 1,024 x 3,072), SmolLM2-360M (32 MLPs, 960 x 2,560). Tables use blocks 1 to L-1
  (27 and 31 MLPs, as his 27). 16 WikiText-2 validation windows of 512 tokens: windows 0 to 7 SELECT the mask,
  windows 8 to 15 MEASURE it.
- Response: G = F(hm + v) - F(hm), finite, at the clean input hm of the MLP; lost share kappa = <G_removed, G>/|G|^2,
  inner product summed over tokens but position 0 with weight 1/|hm|^2.
- REAL gap: stream of the lab's assembled 1.0 b/w container (`theory/untrained/b1.0`, `smol1.0`, every group coded,
  position 0 restored) minus the clean stream. Relative energy .18 to .34 (0.6B), .06 to .28 (SmolLM2).
  ISO gap: same norm at every token, uniform random direction.
- Rules (remove the p n neurons of lowest score, score read on the select windows): random (8 draws); weight norm
  |gate_i| |up_i| |down_i|; clean output energy (the builder's rule, with weight 1/|hm|^2 instead of 1/|y|^2);
  response share to the same kind of gap.
- Variants of the one MLP under test, the stream, the gap and the norm layer staying the trained model's: trained;
  gauss (each matrix i.i.d. Gaussian, the trained matrix's entry standard deviation); shuffle (entries permuted inside
  each matrix); repair (down's columns permuted, so each neuron's input half meets another neuron's output half).
- Statistic: per MLP the median over the 8 measure windows; then the median over MLPs. One seed a baseline.

## 2. Table at p = .5, trained stream (median over MLPs)
| model, gap | variant | random | weight norm | clean energy | response | response, in sample |
|---|---|---|---|---|---|---|
| 0.6B, real | trained | .501 | .598 | .218 | .194 | .159 |
| | gauss | .499 | .468 | .160 | .157 | .151 |
| | shuffle | .500 | .457 | .159 | .156 | .146 |
| | repair | .502 | .628 | .148 | .143 | .121 |
| 0.6B, iso | trained | .501 | .557 | .301 | .270 | .245 |
| | gauss | .500 | .469 | .212 | .207 | .198 |
| | shuffle | .500 | .459 | .211 | .207 | .197 |
| | repair | .501 | .578 | .217 | .191 | .183 |
| SmolLM2, real | trained | .500 | .484 | .284 | .271 | .233 |
| | gauss | .500 | .467 | .293 | .287 | .275 |
| | shuffle | .500 | .461 | .290 | .285 | .274 |
| | repair | .500 | .489 | .259 | .254 | .230 |
| SmolLM2, iso | trained | .500 | .481 | .362 | .348 | .321 |
| | gauss | .500 | .467 | .339 | .335 | .323 |
| | shuffle | .500 | .462 | .339 | .331 | .322 |
| | repair | .500 | .485 | .339 | .327 | .305 |
Response rule, range over the 8 measure windows of the median over MLPs: 0.6B real: trained [.151, .249], gauss
[.151, .181], repair [.132, .178]; SmolLM2 real: trained [.236, .320], gauss [.277, .299], repair [.227, .317].
The trained network is not separated from its baselines over windows on SmolLM2, and is ABOVE them on the 0.6B.
The other fractions (response rule, real gap; trained / gauss / shuffle / repair):
| p | 0.6B | SmolLM2 |
|---|---|---|
| .10 | .013 / .012 / .011 / .012 | .037 / .040 / .039 / .034 |
| .25 | .060 / .046 / .046 / .046 | .111 / .116 / .115 / .102 |
| .50 | .194 / .157 / .156 / .143 | .271 / .287 / .285 / .254 |
| .75 | .401 / .379 / .374 / .329 | .500 / .539 / .530 / .478 |
Full curves for the four rules and the iso gap: `an_q.out`, `an_s.out`.

## 3. His two numbers, and where each comes from
- His .23: the 0.6B, builder's rule, .516 of the neurons removed. Mine, same point, real gap, out of sample: .228
  (his .234). REPRODUCED on one model. SmolLM2 at the same point: .296.
- His .47: `rc0.py` replays his script (Gaussian weights AND Gaussian inputs, isotropic gap): best mask in sample at
  .516 removed loses .467 (his .469), Gini .066 (his .065). REPRODUCED. Out of sample it is .494: at his sizes a
  Gaussian block on Gaussian inputs is not concentrated at all, the in-sample .467 is partly selection.
- The comparison between them is not at equal inputs. Post hoc addendum (`rc2.py`: the same four sets of matrices
  fed isotropic Gaussian inputs, isotropic gap of the block's real size), response rule, p = .5:
| inputs | model | trained | gauss | shuffle | repair |
|---|---|---|---|---|---|
| trained stream, real gap | 0.6B | .194 | .157 | .156 | .143 |
| trained stream, iso gap | 0.6B | .270 | .207 | .207 | .191 |
| Gaussian inputs, iso gap | 0.6B | .193 | .472 | .462 | .221 |
| trained stream, real gap | SmolLM2 | .271 | .287 | .285 | .254 |
| trained stream, iso gap | SmolLM2 | .348 | .335 | .331 | .327 |
| Gaussian inputs, iso gap | SmolLM2 | .281 | .470 | .465 | .314 |
  Gaussian weights lose .47 on Gaussian inputs and .16 to .34 on the trained stream. The .47 is the inputs.

## 4. What holds
- On Gaussian inputs the trained weights ARE more concentrated than Gaussian or shuffled ones: .19 against .47
  (0.6B, trained below gauss on 27 of 27 MLPs) and .28 against .47 (SmolLM2, 31 of 31). Gini .47 and .34 against
  .06. This part of his sentence survives, in his input setting only.
- It is carried by the per-neuron NORMS, not by the pairing and not by the entry distribution: the re-paired network
  keeps it (.22 and .31), the shuffled one loses it (.46), and on Gaussian inputs the weight-norm rule equals the
  response rule (.198 for .193, .285 for .281).
- The builder's clean-energy rule is near the response rule on the trained network: +.016 (0.6B) and +.012 (SmolLM2)
  in median, real gap (sealed K5 holds).
- Concentration rises with depth in the trained network: Spearman of the Gini with the block index .68 and .68
  (real gap), .65 and .88 (iso) (K7 holds).
- In the second half of depth the trained MLPs are a little more concentrated than Gaussian ones on the same
  stream: 0.6B .142 against .167 (10 of 14 MLPs), SmolLM2 .241 against .273 (15 of 16). In the first half they are
  LESS concentrated: 0.6B .248 against .155 (trained below gauss on 0 of 13), SmolLM2 .330 against .330 (5 of 15).
- A learned-pairing signature exists, and it is small: the coherence |G|^2/sum_i |G_i|^2 is above 1.02 on 23 of 27
  and 31 of 31 trained MLPs (medians 1.05 and 1.10, real gap) and on 0 MLPs of every baseline, re-paired included
  (1.00). The neurons' responses add up slightly in the trained network.

## 5. What does not hold
- K1, his claim (my odds .12 real, .15 iso): FAILS on both models and both gaps. Trained below .30: 24 of 27 and 20
  of 31 MLPs (real gap), 20 of 27 and 3 of 31 (iso gap). A baseline above .40: gauss 0 and 0, shuffle 0 and 0,
  repair 0 and 3 (real gap). Both at once: 0 of 27, 0 of 31. Under the clean-energy rule: 0 and 0. Under the
  weight-norm rule the baselines are above .40 but so is the trained network (.60, .48).
- Even on Gaussian inputs the line as written fails, on the re-paired baseline alone (above .40 on 0 of 27 and 4 of
  31). Against gauss and shuffle only it holds there on 23 of 27 and 18 of 31 MLPs.
- "Gini .48 against .065": on the trained stream the Gaussian MLPs have Gini .52 (0.6B) and .33 (SmolLM2) for
  .55 and .44 trained, real gap; ratio 1.02 and 1.25, not 7. On the iso gap the 0.6B's trained Gini is BELOW the
  Gaussian one (.39 against .44). K2 fails on the 0.6B (trained above gauss on 15 of 27).
- The weight-norm rule is worse than a random mask on the trained 0.6B: .598 lost at p = .5, above .50 on 21 of 27
  MLPs (SmolLM2 .484, 12 of 31). The neurons of small norm answer a gap more than their count. On Gaussian inputs
  the same rule is the best one. So the norms that concentrate the response on isotropic inputs are not the ones
  that matter on the data.
- Redundancy: none visible in any variant. The correlation form of the contribution Gram has effective rank .984 n
  and .991 n (trained) against .990 n and .995 n (gauss), real gap. The sealed direction holds (trained lower, 22 of
  27 and 31 of 31) and the size is under 1 %. The Gram's participation ratio (.25 n and .34 n trained, .43 n and
  .69 n gauss) equals that of its diagonal alone to .004: it measures concentration again, not correlation.
- K3 (order trained < repair < gauss): fails on both. The re-paired network is the most concentrated of the four on
  the trained stream (.143, .254).
- K4: out of sample the response rule loses .031 and .035 more than the in-sample optimum (line .03): fails, by little.

## 6. Sealed cells, real gap (bracket in PREDICTIONS.md): 24 non-random cells judged, 11 killed (the 8 random cells hold)
Killed: trained weight norm on both models (.598 and .484 for [.28, .47]); gauss and shuffle clean energy on both
(.160, .159, .293, .290 for [.30, .47]); gauss, shuffle and repair response on the 0.6B (.157, .156, .143);
repair weight norm and clean energy on the 0.6B (.628, .148). I had the direction (Gaussian weights on a trained
stream are far below .47) and missed the size by a factor two on the 0.6B. Addendum: gauss and shuffle on Gaussian
inputs hold (.472, .462, .470, .465); trained and repair on Gaussian inputs are killed on the 0.6B (.193 and .221,
brackets from .27 and .28); A2 and A3 hold, A1 fails as expected.

## 7. Reading, and its limits
What training adds to the concentration of the response, at equal inputs, is small and changes sign with depth; most
of the concentration seen on a trained network is already there when any matrices of the same sizes read the
trained STREAM. The cause in the stream is NOT measured here (hypothesis: its few dominant directions fix each
random neuron's pre-activation across tokens). So "training makes the response concentrated" has to be restated as a
property of the representation the MLP receives, and the test for it is a network before training against the same
network after, which this recount does not contain.
Limits: one draw a baseline; 8 select and 8 measure windows; one compressed arm a model for the real gap; each
baseline replaces ONE MLP on the trained stream, it is not a stack of random blocks; the Gaussian draw matches each
matrix's variance, and the trained norm layer is kept. Block 2 of the 0.6B has one dominant neuron (Gini .99,
coherence 4.3) and block 27 too; medians absorb them.

Files: `rc.py`, `an.py`, `rc0.py`, `rc2.py`, `an2.py`; outputs `an_q.out`, `an_s.out`, `rc0.out`, `rc2_q.out`,
`rc2_s.out`, `an2.out`; arrays `rc_{q,s}.npz`, `rc2_{q,s}.npz`, `an_{q,s}.npz` (341 MB in all). Hashes in
`PREDICTIONS.sha256`, dates in `PREDICTIONS.date`. GPU not used (lock held by another job).
