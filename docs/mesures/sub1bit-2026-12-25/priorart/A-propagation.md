1. PUBLISHED: the exact recursion. 2607.14630 (Lemma 1, any nonlinear layer) and 2608.08188 (eq. 11, the three-term split with the interaction I_k). It cannot be claimed.
2. PUBLISHED: the lost-response object itself, as an unnamed remainder. I_k is identically (response of the compressed block) minus (response of the original), and 2607.14630 Appendix B writes that difference down, calls it second order, and never measures or models it.
3. PUBLISHED: predicting an assembled model's damage from pieces measured one at a time. HIGGS (2411.17525: perplexity, additive, holds above about 3 bits), Puzzle (2411.19146: sum of one-block KL scores, used for ranking), and 2611.12634 (KL, preregistered, unseen model family, measured/predicted 1.03 to 1.12, at 4 to 8 bits).
4. PUBLISHED: a per-block retention factor multiplied through a residual network, for pruning (2502.15790, eqs. 11 and 52). It acts on the SIGNAL variance, not on the response to an inherited ERROR.
5. NOT FOUND in 22 web searches: a model I_k = -Q'_k G_k(d_k) with Q'_k read on each compressed block alone; a named or measured lost response to inherited error; the factor near 3 without it; a blind KL and top-1 prediction under 1 bit by a propagation recursion. This is absence in 22 searches, not proof of absence.
6. CLOSEST PAPER: 2608.08188. Same three terms, same block granularity, Qwen3 0.6B to 14B. Exact difference: its gains are read on the ASSEMBLED quantized run, it closes in scalar energy, it drops I_k (and the overlaps) on purpose, it stops at the hidden-state NSR (no KL, no top-1 predicted), and the propagation study is at 3 bits.
7. DIRECT TENSION to answer in the text: that paper reports that the recursion reconstructs the 3-bit error "without requiring the residual interaction term". The claim must therefore be stated as a regime claim (I_k small at 3 to 4 bits, essential under 1 bit), with the crossover shown on our side.
8. CLOSEST ON THE BLIND PREDICTION: 2611.12634, not a propagation paper. The word "blind" is not new for KL at 4 to 8 bits; what is not found is blind KL and top-1 under 1 bit, where that paper's quadratic expansion is not tested.
9. WEAK POINT a reviewer will find: by Corollary 1 of 2607.14630, the exact recursion is just the assembled forward pass. If Q'_k is probed with the true or the recursively computed d_k, the prediction is the assembled run in disguise. Novelty needs Q'_k obtained from a probe independent of the assembled trajectory.
10. VERDICT: no paper read covers the claim; 2608.08188, 2607.14630, 2411.17525 and 2611.12634 each cover part. Safe wording: "we model the interaction term that prior exact decompositions leave out or set aside, and predict from it".

# How this was read

- Date: 2026-12-28. All papers through the arXiv HTML pages. The text was extracted from the page in a browser with the LaTeX of each formula kept, then read directly, not through a summarizer. Figures were not seen, only their captions.
- "In full" means main text and appendices as served, without the bibliography. "Partly" lists what was read.
- Quotation: the brief asked for one short quote per decisive statement. My copyright rule allows one quotation from fetched sources in the whole deliverable. It is in line 7. Everywhere else the statement is paraphrased with its section or equation number, so it can be checked.
- Notation is ours: h clean stream, d gap, F and Fhat original and compressed block, G(d) = F(h+d) - F(h), E = Fhat - F, I = E(h+d) - E(h).
- Identity used throughout: I = [Fhat(h+d) - Fhat(h)] - G(d). So "interaction term" and "response of the compressed block minus response of the original" are the same vector. Saying I = -Q' G is saying Fhat answers with (1 - Q') of G.

## Corrections to the brief

- 2608.08188 eq. 11 is the EXACT split, interaction included. The recursion with the interaction set aside is eq. 2, formally eq. 18. What is dropped is D_l (eq. 17): the energy of the interaction plus all three pairwise overlaps, so more than I_k.
- 2609.11716 is titled "Why Does Post-Training Quantization Work?". Its cross term (Prop. 1, eq. 2) is the inner product of the inherited error with the total update error. It is NOT I_k. The two must not be conflated.

---

# The three named papers

## 2607.14630, Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching for Extreme Low-Bit Quantization of Large Language Models

- R. Noda, arXiv v1, 16 July 2026, cs.NE. No venue. The paper says a patent application is pending on its methods.
- Read: in full.
- Predicts or decomposes: neither as an experiment. It is a TRAINING objective: the relative final-layer error is minimized jointly over all codes and scales. No damage forecast for a model not yet built.
- Lemma 1 (sec. 3.2): with the propagation operator taken as the finite difference of the QUANTIZED layer, e_(l+1) = Ahat_l(e_l) + q_l is exact for arbitrary nonlinear layers. Proof in two lines by induction.
- Corollary 1: this is identical to comparing two forward passes. With the ORIGINAL layer's finite difference instead, the paper says the recursion holds to first order in the error.
- Interaction: Appendix B writes the remainder (Ahat_l - A_l)(e_l) explicitly. That is I_k. The paper classes it as second order (weight perturbation times error) and says the quantized-side operator absorbs it. It is not measured, sized, fitted or modelled.
- Regime: 1.125 bits (binary, groups of 128) and 4.125 bits, Qwen2.5-1.5B only, blocks quantized, embedding and head in FP16.
- Consequence for us: this is the citation for the exact recursion. "Second order, hence small" is exactly what our claim denies under 1 bit, which makes it a useful foil.
- Verdict: **covers part: the exact recursion and the identification of the remainder.** Does not cover the lost-response model, the prediction, or the factor 3.

## 2608.08188, Quantization Degradation in Large Language Models: A Signal-Noise Perspective

- C. Zhou, P. Cao, J. Ye, B. Yu, H. Yu, J. Li, J. Zhao, K. Liu. arXiv v1, 8 August 2026, cs.AI. No venue listed.
- Read: in full, appendices included.
- Predicts or decomposes: DECOMPOSES after assembly. The propagation gain (eq. 14) is the energy ratio obtained by feeding the hidden state of the assembled quantized model to the original block. The reconstruction (eqs. 18, 19) iterates gains and source errors that need the assembled run. The source errors alone are read on clean inputs, block by block, as ours are.
- Interaction: defined exactly (eq. 11), its energy share plotted per depth stage (Fig. 4a) and reported comparatively small, then omitted. No sign, no projection on the propagated error, no loss-of-response reading. Appendix D.2 concedes that the omitted term can matter locally, naming Qwen3-8B on GSM8K.
- Accuracy of the reduced recursion: log-scale R2 0.98 (HellaSwag) and 0.92 (GSM8K), in noise-to-signal ratio. Log R2 is lenient: a factor of 2 can sit inside it. No relative error in per cent is given.
- Link to outputs: SNR ORDERS pairs of settings (98.3 % agreement across bit widths). The paper says this does not require predicting absolute scores. No KL, no top-1.
- Regime: W8 to W2 for evaluation; the propagation analysis is GPTQ at 3 bits on Qwen3 0.6B, 1.7B, 4B, 8B, 14B. The 2-bit propagation is not shown. Nothing under 2 bits, no pruning.
- Difference from the claim, term by term: assembled gains against block-alone gains; scalar energies against vectors; interaction dropped against interaction modelled; hidden-state NSR against KL and top-1; 3 bits against 1 to 3 bits and under 1 bit.
- Verdict: **covers part: the three-term split at block level and the plain-transport recursion.** Closest paper.

## 2609.11716, Why Does Post-Training Quantization Work?

- Y. Chen, M. Beyer, J. Zhu, J. Chen. arXiv v1, 10 September 2026, cs.LG. 45 pages. No venue listed.
- Read: in full, appendices included.
- Predicts or decomposes: DECOMPOSES after assembly. Exact recurrences for the squared error (Prop. 1) and the squared relative error (Thm. 1), evaluated on the paired full-precision and quantized passes. One fitted curve reproduces the error of RANDOMLY INITIALIZED models, from terms measured on the same assembled run.
- Interaction-like quantities: two.
  - The signed inner product between inherited error and update error, negative in most blocks of pretrained models (they call it counteraction). It cancels 63.4 % of the added-error term on Qwen3-32B.
  - Appendix E.6, eq. 22: the update error is split into a direct weight effect and the RESPONSE of the quantized block to its input error. The response carries 99.9 % of the counteraction. They repeat the split with the ORIGINAL block's response and find the same picture.
- What that says about our term (my computation from their figures, not their statement): the cumulative interaction is -0.1118 with the original block's response, and about 99.9 % of -0.1105 with the quantized block's. The compressed block thus lost about 1 % of the response along the inherited error, at 4 bits, on one model. Consistent with I_k being negligible at 4 bits. It is a projection only and a difference of two rounded numbers.
- Important for our story: in a pretrained network the original block's response OPPOSES the inherited error. A block that loses its response therefore loses part of that correction. Whether losing response raises or lowers the final error depends on this sign, and this paper is the one to cite for it.
- Output side: exact KL identity (Thm. 3, eq. 8), first and second-order expansions, and the exact condition for the top-1 to survive (Thm. 4). These map a MEASURED logit change to KL and top-1; they do not forecast it.
- Regime: 4 bits only (NVFP4, asymmetric INT4), weights, activations or both; Qwen3 4B to 32B, OLMo3, Gemma3, OLMoE, Pythia.
- Verdict: **covers part: block response to inherited error, measured after assembly, and exact error recurrences.** Does not cover the prediction or the loss of response.

---

# Further papers, closest first

## 2611.12634, How Far Does Second-Order Linear Response Predict Quantization Mismatch? Pre-Registered Measurements on Five Language Models

- arXiv, November 2026 by its identifier. Authors, exact date and venue: not checked.
- Read: in full.
- PREDICTS, before building the quantized model: KL as half the quadratic form of the weight error in the Fisher metric of the unquantized model. One gradient pass, then a sum per tensor.
- Blind test: band, rules and scorer frozen, then Mistral-7B-v0.3, a family never used. Six cells out of six in the band, measured over predicted 1.03 to 1.12 (Table 2).
- Interaction: additive over tensors, so none in the adopted form. On Qwen3-32B the full form, cross-tensor terms included, adds nothing beyond the tensor-block form. No propagation recursion, no response term.
- Known failures: int4 on OLMo-2 under-predicted by 1.35 (quartic term), int4 on Qwen3-32B by 5.18 with the diagonal form, and a non-quadratic response on a mixture of experts.
- Regime: int8, fp8, int4. Dense 4B to 32B and one mixture of experts. No top-1 prediction, no pruning, nothing below 4 bits.
- Verdict: **covers part: blind, preregistered KL prediction from per-tensor pieces, within about 12 % on one unseen model, at 4 to 8 bits.** The strongest competitor on "predicted before assembly". It should be cited, and its quadratic screen is the natural baseline to run under 1 bit.

## 2411.17525, Pushing the Limits of Large Language Model Quantization via the Linearity Theorem (HIGGS)

- arXiv, November 2024 by its identifier. Venue not checked.
- Read: main text in full (secs. 1 to 8); appendices by keyword, Theorem 1 proof partly.
- PREDICTS the perplexity of the assembled model as clean perplexity plus a sum of alpha_l t_l^2 (Thm. 1, eq. 4), where t_l is the relative weight error of layer l and alpha_l is fitted with ONLY layer l perturbed by noise (Algorithm 3). A KL variant exists for data-free calibration.
- Interaction: excluded by assumption 3 (block-diagonal scaled Hessian).
- Limit: sec. 6.1 reports the prediction close above about 3 bits and diverging below. This is published evidence that an additive block-alone law breaks at low rate, which is our motivation.
- Regime: 2 to 8 bits, prediction shown on Llama 3.1 8B.
- Verdict: **covers part: assembled damage forecast from pieces measured one at a time, above 3 bits, without propagation or response.**

## 2411.19146, Puzzle: Distillation-Based NAS for Inference-Optimized LLMs

- Bercovich et al., NVIDIA; ICML 2025 (PMLR 267).
- Read: partly. Abstract and every passage on block scoring (sec. 4.2, 4.3, 8.1.4), by keyword.
- PREDICTS in order to rank: each replacement block is inserted alone in the parent, its KL or loss is measured (replace-1-block score), and an assembled candidate is estimated by the SUM of its blocks' scores. A mixed-integer program chooses. The assembled model is then retrained, so the forecast is not reported as a calibrated number in the passages read.
- Interaction: none, additivity assumed.
- Regime: architecture replacement (fewer heads, narrower or removed MLPs) on Llama 8B and 70B. Structured removal, not sub-1-bit accounting.
- Verdict: **covers part: assembled quality estimated from blocks taken alone, additively, for structured removal.** Our simple-sum baseline is this estimator.

## 2603.20991, Structural Sensitivity in Compressed Transformers: Relative Error Propagation and Layer Removal

- A. Basu, K. Basu, K. Deb. arXiv, March 2026 by its identifier; the page carries the header of the journal Neural Networks.
- Read: in full. Its supplementary package was not seen.
- Measures the ratio of relative error energy across each layer of the ORIGINAL model after a perturbation injected at the embedding. The product of later ratios predicts representation drift from a single compressed component, only as a rank correlation (r = -0.44).
- Interaction: none. Sec. 6.2 says the measured ratio absorbs injection, without separating the two. Composition (eq. 1) is a bound with norm-growth ratios.
- Regime: magnitude and Wanda pruning at 50 % and up, layer removal, 117M to 8B.
- Verdict: **covers part: transport by original-network gains as a predictor, ranks only.** This is the plain-transport law, before our term.

## 2502.15790, Addressing Signal Collapse in One-shot Pruned Vision Models (v1 title: Signal Collapse in One-Shot Pruning)

- D. Saikumar, B. Varghese. arXiv, February 2025; the text read is the later version.
- Read: partly. Secs. I to IV, Appendix A extracts, Appendix B-B (residual connections), Appendix E extracts.
- Closest published relative of the retention idea. A layer-local retention factor, the share of variance the pruned weights keep for the same input, equal to the surviving share of squared-weight energy under its assumptions. It is computable from the mask and is propagated by a recursion (eqs. 11, 12). For a residual block the effective factor is eq. 52.
- Difference: it tracks the variance of the SIGNAL, not of the gap between streams; the loss of response to an inherited error is never defined. It forecasts a variance ratio, not KL or accuracy.
- Appendix E contrasts pruning (variance decays) with quantization (preserved or slightly inflated). So a retention below 1 may not transfer from pruning to quantization, which must be shown separately for the two arms of the claim.
- Regime: 40 to 90 % unstructured sparsity, CNNs and ViTs. No language model.
- Verdict: **covers part: a mask-computable retention factor and its recursion.** Must be cited if Q'_k is computed from the mask.

## 2504.09629, Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization (QEP)

- Y. Arai, Y. Ichikawa. NeurIPS 2025.
- Read: partly. Secs. 2 to 6.1. Appendix B.2 (theory of the exponential growth) and B.3 not read.
- COMPENSATES rather than predicts: each layer is quantized against the original output while fed the quantized inputs, with a closed-form correction and a strength alpha.
- Interaction: implicit in the joint objective (eq. 5); neither isolated nor measured. The growth figure is measured on an assembled prefix of 10 blocks.
- Regime: 4, 3, 2 bits; Llama-2, Llama-3, Mistral.
- Verdict: **does not cover.** Background citation for error growth. GPTAQ is the same family; it was seen only through CoPE.

## 2612.14972, CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning

- Authors not checked (Central South University and others). arXiv, December 2026 by its identifier.
- Read: partly. Abstract through the first part of the results (secs. on related work and method in full); the rest of the experiments and the appendices not read.
- The pruning twin of QEP: the inherited residual is measured between the dense stream and the pruned-so-far stream and shifts the pruning target. No forecast, no response model.
- Regime: 50 to 70 % sparsity, 2:4 and 4:8, OPT and LLaMA.
- Verdict: **does not cover.** Its related work says propagated error had not been systematically used in post-training pruning, which supports our statement that the pruning side is thin.

## 1705.07565, Learning to Prune Deep Neural Networks via Layer-wise Optimal Brain Surgeon

- X. Dong, S. Chen, S. J. Pan. NeurIPS 2017.
- Read: partly. Secs. 2, 3.1 to 3.3, start of 3.4, and the proof of Theorem 3.2.
- Theorem 3.2: the final error is BOUNDED by the sum of layer-alone errors, each multiplied by the Frobenius norms of the PRUNED downstream layers. So the 2017 bound already transports the error by the compressed layers, not the original ones: any response lost by pruning shrinks the factor. It is a worst-case norm bound, not a forecast.
- Regime: fully connected and convolutional networks.
- Verdict: **covers part: block-alone errors composed into an assembled bound.** Old ancestor, worth one line.

## Sub-1-bit methods: NanoQuant (2602.06694, ICML 2026) and ShamAN-Q (2609.38521)

- Read: partly, every passage on propagation, accumulation and drift, by keyword.
- NanoQuant: step 1 of each block retunes the still-dense weights on the inputs produced by the compressed prefix (its error propagation mitigation). ShamAN-Q: re-estimates curvature on the partly quantized model because the model drifts.
- Both HANDLE the inherited error sequentially. No prediction, no decomposition, no response quantity in the passages read. Their blocks are not compressed independently of each other, so our law, stated for blocks taken alone, does not apply to them as is.
- Regime: about 1 bit and below, Qwen3 and Llama among others.
- Verdict: **does not cover.** They define the regime, not the claim.

## Seen in passing, by abstract or keyword only

- 2605.08894, Fitting Is Not Enough: Smoothness in Extremely Quantized LLMs. **Possible counter-evidence:** the gradient of the loss with respect to the input embedding GROWS as the bit width falls (LLaMA-2-7B). It is a different object (loss gradient of the assembled model, not one block's response to a real inherited error), but a reviewer may oppose it to a loss of response. Does not cover.
- 2604.20682, Variance Is Not Importance. Replaces blocks by linear maps on GPT-2 and Mistral 7B; reports that a block's fit degrades once upstream blocks are replaced. That is the interaction observed, without a law. Does not cover.
- 2604.19884, From Signal Degradation to Computation Collapse. Patching clean states into a 2-bit model no longer repairs it, so the pathway stops responding. Qualitative neighbour of the lost response, for the signal. Does not cover.
- 2602.07375, Efficient Post-Training Pruning of Large Language Models with Statistical Correction. Names an energy loss of pruned weights that attenuates the signal, and rescales it. Does not cover.
- 2610.29662, SPARE. Residual recursion for expert pruning with Lipschitz constants of the PRUNED blocks (eq. 12), a bound. Does not cover.
- 2509.15455, CoopQ (formerly IMPQ), and 2307.05657, CLADO (search excerpt only). Pairwise interactions between layers, estimated by perturbing layers jointly or in pairs. They show additivity fails at low bits; no propagation. Cover part at most: non-additivity.
- 2607.10137, RDQ. KL reported to grow super-linearly with depth, measured on the quantized model. Does not cover.
- 1906.00771, A Mean Field Theory of Quantized Deep Networks (NeurIPS 2019). Quantized ACTIVATIONS, random initialization, trainable depth. Not the error against a full-precision twin. Does not cover.

---

# What this leaves to claim, and what it asks of us

1. Do not claim the recursion, the three-term split, or the general idea of forecasting before assembly.
2. Claimable subject to line 5: the sign and form of I_k (a loss along G_k), its measurement on a block alone, its dominance under 1 bit, and a KL and top-1 forecast there.
3. State the regime. 2608.08188 finds the term dispensable at 3 bits, and 2609.11716 implies about 1 % at 4 bits.
4. Baselines a reviewer will ask for: the sum of one-block KLs (Puzzle), the linearity theorem (HIGGS), the Fisher quadratic form (2611.12634), and plain transport.
5. Say where the probe d comes from when Q'_k is measured. If it comes from the assembled run, the claim falls back to the level of 2608.08188.
6. Show the loss of response separately for quantization and for neuron removal: 2502.15790 and 2605.08894 both suggest that quantization and pruning may not behave alike.

# What I could not check

- Figures: only captions and text were read. The share of the interaction term in 2608.08188 Fig. 4a is therefore known only as comparatively small, with no number.
- Supplementary code or data of any paper.
- Papers marked "partly": a relevant remark could sit in the unread parts, above all QEP Appendix B.2, the CoPE appendices, the HIGGS appendices and the rest of Puzzle.
- Later versions, venues, and authors where the entry says not checked or gives the date by identifier.
- Citation graphs: no forward-citation search was run on 2607.14630, 2608.08188 or 2609.11716. This is the most useful next step.
- Coverage: 22 web searches, in English, through one engine, mostly returning arXiv. Theses, workshop papers, patents (one is announced in 2607.14630) and OpenReview submissions were not searched. Work posted in the last weeks may not be indexed.
- The numbers of our own claim (factor near 3, few per cent, blind) were taken as given and not verified.
