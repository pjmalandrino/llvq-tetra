# PRIOR: what is already known about how quantization error travels (2026-12-26)

Reading depth labels. FULL: page images read by me, whole paper. PAGES: page images read by me, pages named. READER: the
arXiv HTML was put through a reader tool that answers questions on the text; I read its answers, not the pages, and it
often stops at 100,000 characters. ABSTRACT: abstract or search extract only. EARLIER: read by an earlier pass of this
work, not by me. Numbers from READER sources must be checked in the PDF before they are printed anywhere.
Statements marked (mine) are my own algebra or inference, not a finding of a paper and not a measurement.

## Verdict in ten lines
1. C1, the phenomenon, is KNOWN. Non-separability at low bits dates from 2019, pairwise excess losses from 2023, and one 2026 paper measures the sum of single-layer damages against the joint damage.
2. The same 2026 paper says weight-only 4-bit damage is close to additive. That is against our factor at 4 bits. It is the most urgent point.
3. C2, the object, is PARTLY KNOWN. The difference between a block's error on the damaged input and on the clean input is published as an "interaction error" (August 2026). Its authors call it small and leave it out.
4. I found nobody who normalises it into a retained fraction c, reads it on one block alone, or uses it to predict the assembled model.
5. C3 has only a distant neighbour: errors of different quantizers correlate across examples. Nothing found on the memory itself.
6. C4: the matrix identity is elementary and must not be claimed. The iid case is a known kernel. No use of it for this purpose was found.
7. C5: the word is taken, with another meaning (ICLR 2025). The ratio itself is a small step from existing additivity measures.
8. C6 is KNOWN as a phenomenon: better local reconstruction with worse end damage is reported at least three times in 2026, once at the level of one block.
9. C7: the recursion is known, exact and proved. The last two terms (forgetting and redraw) were not found. They are a model, not a theorem.
10. What can be defended as new is narrow: c as a measured quantity, its near-independence from the quantizer at equal displacement, and its use to predict an assembly.

## C1. Non-additivity of the damage: KNOWN; the size per format is partly new, and disputed at 4 bits
Closest work
- Hill, "Saturation Makes Quantization Error Additive" (v1, July 2026), renamed "SaturQ" (v2, November 2026), arXiv 2607.12266. READER, v1 and v2, both cut before the end.
  Loss as a function of the set of quantized layers. With weights AND activations at 4 bits, the sum of isolated damages OVERSTATES the joint one by 71 to 346 % on exact blocks of 8 layers: sub-additive, explained by saturation.
  Weight-only at 4 bits: sum over joint about 1.0 (v1); median relative error .07 to .21 (v2). The sign is not given. It states that its model cannot represent units that cost more together than apart.
- Nahshan et al., "Loss aware post-training quantization", arXiv 1911.07190, Machine Learning 2021. READER.
  Loss flat and separable at mild quantization, highly non-separable at low bits; two layers nearly independent at 4 bits, interacting at 2 and 3 (ResNets).
- Deng et al., CLADO, arXiv 2307.05657. READER. Excess loss of a pair over the two singles, of both signs (ResNets, ViT). Schaefer et al., arXiv 2306.04879, PAGES 1 to 6: excess of a pair over the worse single, on BERT too.
- "Joint KV-Cache and Recurrent-State Quantization", arXiv 2611.38968. READER. Sum of single-layer loss increases .55 to .60 of the all-layer one at 4 bits: SUPER-additive, but for the recurrent state, not the weights.
- The opposite side. Malinovskii et al., "linearity theorem", arXiv 2411.17525, READER: perplexity increase is a weighted sum of per-layer squared errors when these are small, off below about 3 bits.
  FAMPWQ, arXiv 2608.24945, READER: additive within .1 % on two layer PAIRS at 3 bits. Xu et al., arXiv 2308.10438, READER: additivity of output distortion in pruning, pairs, small distortions.
What would remain new. Weight-only SUPER-additivity of whole LLMs in KL (joint about 2 to 4 times the sum), and the strong dependence on the format at comparable single damage.
Confidence that this is new: medium for the format dependence, low for non-additivity as such.
Caution (mine). Our rounding uses one step per output row and no zero level. The papers above use blocks of 16 or groups of 128. Their joint damage at 4 bits is far smaller than ours. "Even at 4 bits" may be a statement about large damage, not about 4 bits. Our 2-bit arm is saturated and must not enter the claim.
Sentence. "That layer damages do not add at low precision is established [1911.07190, 2307.05657, 2607.12266]; we measure, for weight-only compression of whole language models, how far the joint KL exceeds the sum of single-block KLs and show that this factor depends on the format at comparable single-block damage."

## C2. Replacement, not accumulation: PARTLY KNOWN
Closest work
- Zhou et al., "Quantization Degradation in LLMs: A Signal-Noise Perspective", arXiv 2608.08188. PAGES 1 to 16 (supplement not read).
  Their eq. 11 splits a block's output error exactly into propagated P, source C (clean input) and interaction I = [Fq(Hq) - F(Hq)] - [Fq(H) - F(H)]. So C + I is the block's error on the damaged stream, and I is what changed. This is our object, before the lost response is removed.
  They plot only the energy of I, find it "comparatively small", and drop it: R' = G R + Q reproduces the accumulated error (GPTQ, 3 bits, Qwen3 0.6B to 14B). No correlation of C with C + I, no reading on one block, no split of attention and MLP, no KL.
  (mine) Their good fit does not contradict replacement. |C + I|^2 = e |C|^2. If e is near 1 and C + I is nearly orthogonal to P, their recursion is exact for any c. Energy alone cannot see replacement.
  (mine) But |I|^2 / |C|^2 = 1 + e - 2c. By eye in their figure 4a, I is comparable with C in the later layers of the 0.6B, and barely visible against C from 4B up. If that holds token by token, c is near 1 in larger models and replacement is weak there. See RISKS 2.
- Chen, Beyer, Zhu, Chen, "Why Does Post-Training Quantization Work?", arXiv 2609.11716. EARLIER in full; READER for the split and appendix E.6.
  New error opposes inherited error, through the block's response. They evaluate the direct weight error on both the clean and the damaged input: in both cases it adds almost nothing to the opposition. They do not compare the two errors with each other.
- Noda, arXiv 2607.14630. FULL (10 pages). Lemma 1: e' = [Fq(h+e) - Fq(h)] + q is exact. Appendix B names the mixed second-order term (A^ - A)(e). Used as a training loss, not measured.
- "When Does Compensating Inherited Quantization Error Help?", arXiv 2610.16020. READER. Exact mean-square recursions in linear networks with weight errors of zero conditional mean. (mine) There the error on x + d is E x + E d: the old error is kept whole and a new part is ADDED. It is the accumulation model that C2 denies, so it is the right null.
- Patrawala et al., "LLM Layers Immediately Correct Each Other", arXiv 2609.07876. READER. A layer partly reverses the previous layer's contribution; learned, absent at initialisation. About signal, not weight error.
What would remain new. The retained fraction c of the unexplained error; that it is well under 1 at high damage; that a redraw added on top costs too much while the true residual costs about nothing net; that a single-block reading predicts the assembly.
Confidence: medium to high for c and its predictive use; low for the decomposition.
Two limits to state. On our own 4-bit arm the probed c is about .77: most of the error is kept there. And c in the assembly was read post hoc on the 1-bit arms.
Sentence. "The change of a block's quantization error between clean and damaged inputs appears as an interaction term in [2608.08188], where its energy is found small and is neglected; we measure instead how much of the error itself survives, and show that this fraction, read on one block, accounts for the composition of errors in the full model."

## C3. The memory hardly depends on the quantizer: NOT FOUND, one distant neighbour
- Chang et al., "Why Do Some Inputs Break Low-Bit LLM Quantization?", arXiv 2506.12044, EMNLP 2025. READER. Per-example loss increases of different quantizers correlate strongly (average .82), and the original model's residual norms predict them. Same spirit (the network, not the quantizer, decides), other quantity.
- Chen et al. 2609.11716, EARLIER: the counteraction curve is nearly the same under GPTQ and AWQ. Also same spirit.
- Malinovskii et al. 2411.17525, READER: sensitivity coefficients depend on the layer, not on the quantizer. A theorem of the same form for another quantity.
- Khan et al., arXiv 1906.01930, READER: the covariance of outputs under Gaussian weights is J(x) S J(x')^T. (mine) For structureless weight error, c is then a ratio of kernel values fixed by the network and the two inputs. Independence from the quantizer is EXPECTED for noise-like errors. The surprise would be that it holds for GPTQ and the lattice containers.
What would remain new: the measurement. Confidence: medium to high.
Limits. Five coders at one displacement; for attention three of them share one coding, so there are three independent coders there. GPTQ is covered on MLPs only. The single curve in the displacement was refuted.
Sentence. "At a common incoming displacement, the retained fraction differs far more between layers than between quantizers, in line with the quantizer-independent sensitivities of [2411.17525] and the cross-method error correlations of [2506.12044]."

## C4. Normalisation turns accumulation into rotation: the identity is ELEMENTARY; the use was NOT FOUND
- Rushing and Nanda, "Explorations of Self-Repair", arXiv 2402.15390, ICML 2024. READER. Changes of the LayerNorm scale explain about 30 % of the self-repair of a head's direct effect. This is the final normalisation, not the pre-norm of each block.
- Patrawala et al. 2609.07876, READER: "LayerNorm blindness" proposed as a cause of correction and judged insufficient by the authors.
- arXiv 2603.20991, READER: contraction of relative error is attributed to the growth of the hidden state, "not primarily" to LayerNorm. An author against this mechanism.
- Chen et al. 2609.11716, READER: at the head input, the change is mainly a rotation. Ferreira da Silva and Heimersheim, arXiv 2606.24964, READER: perturbing by rotation at fixed norm is a standard probe.
- Joudaki et al., arXiv 2305.18399, ABSTRACT; Poole 2016, Schoenholz 2017, Yang and Schoenholz 2017, EARLIER: how the angle between two inputs moves in random networks.
What would remain new: a measured link between the pre-norm and c. Our own test says the overlap of normalised inputs RANKS the groups (.77 to .89) but the level is wrong: the group forgets faster than its inputs turn. So C4 is a partial cause at best.
Confidence that the link is new: medium. Confidence that the mechanism is right: low until the pre-norm is frozen in an experiment.
Sentence. "For one linear map the retained fraction is a ratio of quadratic forms, by definition; the question is empirical, namely how much of it the normalised inputs already determine."

## C5. Composability of a quantizer: the WORD IS TAKEN, the ratio is a small step
- Kolbeinsson et al., "Composable Interventions for Language Models", arXiv 2407.06483, ICLR 2025. READER. Composability = one intervention does not spoil another (editing, compression, unlearning), with two metrics. No layers.
- Hill 2607.12266, READER. The ratio of isolated to in-context effect, and a "certificate" (share of variance beyond per-layer terms). The nearest existing measure.
- CoopQ, arXiv 2509.15455, READER: Shapley values and pairwise terms for bit allocation. Its interaction ablation moves perplexity by 1 to 2 %.
- GuidedQuant, arXiv 2505.07004, READER: states that cross-layer interactions are still ignored.
What would remain new: using the ratio to compare quantizers at equal single-block damage. Confidence: medium. (mine) The ratio changes with the level of damage, so it is a property of a quantizer only at a fixed single-block damage.
Sentence. "We call assembly factor the ratio of the joint KL to the sum of single-block KLs at matched single-block damage; it is distinct from the composability of interventions of [2407.06483]." Prefer "assembly factor" to "composability".

## C6. GPTQ lowers the Hessian error and raises the KL of some attention groups: KNOWN PHENOMENON
- HosseinpourFardi et al., "From Attention Sensitivity to Layer Role", arXiv 2609.34866. READER, and ABSTRACT page checked. Block 0 refined jointly: its own objective improves 4.6 times, perplexity rises 32 times. The closest.
- "When Lower Reconstruction Loss Hurts", arXiv 2610.11226. READER. Single-layer changes that lower calibration loss raise held-out perplexity in 47 % of cases for GPTQ, 74 % for AWQ.
- "The Vulnerability Window", arXiv 2611.27155. READER. GPTQ has 3 to 5 times lower activation-weighted error than rounding in every layer tested, yet more decision changes on one model of six.
- "Component Type, Not Reconstruction Error, Predicts Attention Quantization Sensitivity", arXiv 2609.26173. READER. Attention projections quantized alone: weight reconstruction error explains little (median R2 .044). No paired GPTQ against rounding.
- MaCa, arXiv 2602.07465, ABSTRACT: the GPTQ Hessian depends on sequence length. Relevant because our result moved when position 0 entered the Hessian.
What would remain new: the paired statement on single attention groups in KL. It is a detail. Confidence: low to medium. The evidence is two groups of three, one model, one seed.
Sentence. "As reported for other local objectives [2609.34866, 2610.11226, 2611.27155], a lower Hessian-metric error does not guarantee lower damage; we see it on individual attention groups."

## C7. The law: the RECURSION IS KNOWN, the last two terms were NOT FOUND
- Noda 2607.14630, FULL: e' = A^(e) + q, exact. Zhou et al. 2608.08188, PAGES: T = P + C + I, exact, and the scalar recursion R' = G R + Q. These cover d + G(d) + f.
- QEP, arXiv 2504.09629, NeurIPS 2025. READER: first-order recursion and its unrolled sum. arXiv 2610.16020, READER: exact second-moment recursions in linear networks.
- Arora et al., arXiv 1802.05296, ICML 2018. READER: errors attenuated by later layers (cushions), with an additive budget per layer.
- Pretorius et al., arXiv 1811.00293, NeurIPS 2018, and Blumenfeld et al., arXiv 1906.00771, NeurIPS 2019, ABSTRACT: noise and quantization in mean field, at random weights.
What would remain new: (1 - Q'), where the coded group removes the same share of its answer as of its output; and (c - 1) eps + sqrt(1 + nu a - c^2)|eps| z, a first-order autoregressive step for the block's own error.
(mine) Splitting eps' into a part along eps and an orthogonal part is exact and says nothing by itself. The content is that z behaves as an independent draw and that c and nu can be read on one block.
Confidence that this form is new: medium to high. Confidence in the form itself: limited, since one curve for all coders was refuted and lam differs per group.
Sentence. "Starting from the exact error recursion [2607.14630, 2608.08188], we close it with two measured quantities per block, the retained fraction and the energy growth of its unexplained error."
