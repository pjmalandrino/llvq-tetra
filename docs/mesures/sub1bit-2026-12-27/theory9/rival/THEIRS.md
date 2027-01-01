# THEIRS: the source-propagation recursion of arXiv 2608.08188 (Zhou et al., v1, 11 August 2026)
**Depth.** Whole paper read in its LaTeX source, main text and supplement (29 pages), with the PDF for the equation numbers. Figure 4 seen as an image, and its curves read from the vector paths (fig4_digitise.py, fig4_digitised.csv). Supplementary figures on HellaSwag and GSM8K: captions and text read, only the 0.6B gains and shares read in the vectors. The authors' analysis code is not public ("upon publication"). Their toolkit is: I read two GPTQ example configurations and the GPTQ class, not the rest.

## 1. The method
Unit: one whole transformer block l = 0..L-1, attention and MLP together. H_l is the state ENTERING block l, F_l the block function. H_(l+1) = F_l(H_l) is implied, so F contains the residual path. fp = original, q = quantized.

| object | definition | eq. |
|---|---|---|
| T_l | Fq(Hq) - F(H), error after the block | 10, S9 |
| P_l | F(Hq) - F(H): the ORIGINAL block on the damaged state | 11, S11 |
| C_l | Fq(H) - F(H): the QUANTIZED block on the clean state | 11, S11 |
| I_l | Fq(Hq) - F(Hq) - Fq(H) + F(H); T = P + C + I exactly | 11, S11 |
| R_l | squared Frobenius norm of Hq_l - H_l over that of H_l; R_(l+1) is the same after the block | 12, S12 |
| R_prop, Q_l, R_I | squared norms of P, C, I over that of F(H) | 13, S13 |
| G_l | R_prop / R_l, for l at least 1 | 14, S14 |
| D_l | (norm2 of I + 2<P,C> + 2<P,I> + 2<C,I>) over norm2 of F(H) | 17, S17 |

Exact: R_(l+1) = G_l R_l + Q_l + D_l (16, S16). **Reduced: Rhat_(l+1) = G_l Rhat_l + Q_l, Rhat_0 = 0** (18, S18; announced as eq. 2). Unrolled: Rhat_L = sum over l of Q_l times the product of the later gains (19, S19).
**What is dropped is D, not only I.** D holds the energy of I and the three overlaps, 2<P,C> included. The overlaps have a sign.

## 2. What is measured, on what
- One global number a block: energies summed over all valid tokens and all channels (figure 4a, b, c). Figure 4d, e use another summary, the median over channels. Nothing is per token. Attention and MLP are not split.
- P, hence G, needs the true damaged state Hq_l. C, hence Q, needs only the clean state.
- **Feeding their recursion therefore requires the quantized model END TO END. It describes; it does not predict.** G_l R_l is the measured energy of P_l at every step. The text says so: "using the measured" gains and sources. They never read G anywhere else and never claim a forecast.
- Output: a relative energy (noise over signal) at each depth. Not perplexity, not KL. The link with quality is a separate, ordinal result: the sign of a difference in SNR agrees with the sign of a difference in task retention (figure 2; 98.3 % for bit width, 47.7 % for the GLOBAL energy across model sizes). So the global scalar of the recursion is their weakest summary for ranking model sizes.

## 3. Setting
Recursion: GPTQ at 3 bits only, Qwen3 0.6B, 1.7B, 4B, 8B, 14B, weights only. Inputs: 128 blocks of 1,024 tokens of the WikiText-2 TEST split; HellaSwag (512 sequences) and GSM8K (128) in the supplement. Non-padding tokens only. RTN, AWQ, SPQR and 8, 4, 2 bits appear in the paper, but never in the recursion.

## 4. Reported accuracy
Figure 4c, all five models pooled: log-scale R2 1.00, Spearman 1.00 (WikiText-2); .98 and .99 (HellaSwag); .92 and .98 (GSM8K, with local deviations at 8B). No error in per cent, no error bar.
From the vector paths (computed by me, fig4_check.log):
| model | log-R2, that model alone | Rhat/R: min, max, last plotted |
|---|---|---|
| 0.6B | .977 | .75, 1.09, 1.09 |
| 1.7B | .998 | .85, 1.05, 1.05 |
| 4B | .999 | 1.00, 1.09, 1.08 |
| 8B | .994 | 1.00, 1.23, 1.18 |
| 14B | 1.000 | 1.00, 1.06, 1.01 |

Pooled I get .996, which rounds to their 1.00. The plot holds l = 1..L-1: the state ENTERING each block. The error after the last block, the one the output reads, is not in it.
Check of my reading: Q recovered as Rhat_(l+1) - G_l Rhat_l is positive at all layers, and its share matches panel a on the two models without a clipped gain (0.6B .071, .056, .121 against .074, .050, .117 by thirds; 1.7B .112, .089, .102 against .112, .090, .096).
**Size of I.** Shares of panel a, I over C in energy, early, middle, late thirds: 0.6B .25, .80, .66; 1.7B .24, .83, .63; 4B .10, .44, .22; 8B .07, .38, .34; 14B .06, .27, .35. I is small against the TOTAL (.8 to 7.2 %), not against the source.

## 5. Ambiguities, and my choices
1. State after the last block: before or after the final norm? Not said. A library that returns hidden states often gives the normalised one. I take it BEFORE. Every model shows a rise of G at the last block (1.77 on the 0.6B), so this block of the gate is fragile.
2. First token: "valid tokens" are the non-padding ones, so position 0 is included. I include it in the paper convention (restore=False). The local bench excludes it.
3. Block 0: G undefined, Rhat_1 = Q_0 (S18). Followed.
4. Order of channel median and ratio (panels d, e): I take the energy ratio of each channel, then the median, as eq. 4 does.
5. Panel a: shares by block, then mean over a third, then renormalised. Block 0 seems excluded, since the recovered shares match without it. I exclude it.
6. Base or instruct checkpoint of Qwen3: not said.
7. GPTQ settings (group, calibration set, damping, order): NOT IN THE PAPER. The toolkit's examples show groups of 128, asymmetric min-max grid, damping .01, true sequential, 128 samples of 2,048, calibration on WikiText-2 for the Qwen example (4 bits) and C4 for the Llama one (3 bits). An example is not proof of what they ran.

## 6. Neighbours
- 2607.14630, lemma 1 (section 3.2 and appendix B read in the text of the PDF): e' = [Fq(h+e) - Fq(h)] + q, exact. Transport by the QUANTIZED block absorbs the interaction. In the notation above, P + I is their transport. With the original block, their corollary keeps the recursion to first order only. Vector form, used as a training loss.
- 2609.11716, section 5.2 and appendix E.6 (these passages only): same split as lemma 1, on Qwen3-32B at 4 bits. The direct weight effect has a cosine within .02 of zero with the inherited error; the response carries the opposition. This bears on 2<P,C>: that overlap is small there, which helps the reduced recursion. It is a statement about the inherited error before the block, not exactly about P.
