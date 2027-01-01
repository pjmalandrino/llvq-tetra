1. THE CITATION GRAPH IS THIN. 45 distinct works cite the six papers on 2026-12-28 (OpenAlex for all six, Semantic Scholar for five): 2607.14630 has 3, 2608.08188 has 1, 2609.11716 has 3, CoreQ 10, LoaQ 6, 2608.06564 has 24. Indexes lag by weeks, so work of November and December is under-counted.
2. POINT 1, the interaction or a lost response MODELLED: not found in the 45 citers, nor in 15 web searches. No citer writes the interaction as an operator on the original block's response, and none measures what a compressed block keeps of its response to an inherited error.
3. CLOSEST CITER on the interaction: T.-D. Nguyen, "Why the Damage of Weight Quantization is Nearly Additive Across Blocks" (SSRN 7737138, written 21 Nov 2026, cites 2607.14630 and 2609.11716). It gives a REASON for additivity at 4 bits: the interaction terms between blocks' errors are inner products of network responses that are nearly orthogonal. Sum of single-block damages = 0.97 to 1.08 times the joint damage, 12 model families, all 256 subsets of 8 blocks. Exact difference: 4-bit round-to-nearest only; the object is the cross term between two blocks' effects at the output, shown small; no loss of response, nothing under 3 bits. Known by its abstract only (SSRN serves a bot check).
4. That abstract also names where the linear picture breaks at 4 bits: blocks where the attention softmax saturates, or a position with very large activations. Its companion (SSRN 7506679, Sept 2026) sweeps the error AMPLITUDE and ties non-additivity to how far the response is from affine. A sweep in amplitude is our two-term reading in s; cite both before claiming it.
5. POINT 2, damage under 1 bit from blocks taken alone: not found. The citers bracket the regime from above: additive within 8 % at 4 bits (SSRN 7737138); at 2.5 to 3 bits the composition residual is 26 and 42 times the pricing error and pair terms are needed (2609.09867, cites 2607.14630); a first-order law from one full-precision quantity predicts the collapse bit width and has no interaction term (2609.32060, cites 2609.11716).
6. POINT 3, quantities obtained BEFORE running the compressed model. Correction: yes, with a surrogate. Activation Denoising (2610.07522, cites CoreQ) builds every layer's compensation in parallel from random noise injected and propagated in the FULL-PRECISION model; its three strengths are swept, not derived. Noise: Fazzino (Zenodo 23166740, cites 2608.06564) predicts lost facts with no fitted parameter from a linear propagation, in a 1.1M-parameter transformer, and overestimates on three pretrained models. Amplitude, compensable share, or a derived strength before the run: not found.
7. POINT 3, strength, closest theory (not a citer of the six, it extends QEP): Guo, 2610.16020. Exact one-layer identity: the best strength is 1 - c/d clipped to [0, 1], c the inner product of the projected inherited error with the new rounding error, d the energy of the projected inherited error. It needs the realized rounding error. On two 8B models no rule beat the layer-wise rule. Its linear-network proof carries two moments a layer (error, quantized activation), which is a published two-moment closure of the recursion with a zero-mean interaction.
8. POINT 4, a cause for the contraction of logit margins: not found in the 24 citers of 2608.06564 (12 abstracts read, 11 titles only, 1 already in audit C). They measure flips, fit temperatures, or weight corrections by output gradients. Nearest statement, found by search and not a citer: 2611.07891 accounts exactly for the output change after a head is damaged and finds the final normalization to be one of three repair channels, weaker as models grow.
9. TWO PUBLISHED CHECKS THAT CUT AGAINST US, to answer in the text: 2609.32060 tests counteraction (at 6 bits, MLPs and CNNs) and margins as drivers of its precision floor and rejects both; 2610.16020 measures the cross term between inherited and new error on two small models at about 4 bits and finds it under 7 % of the projected inherited energy.
10. NOT FOUND in 15 web searches and 45 citers: the interaction modelled as a lost response; blind KL or top-1 under 1 bit from blocks alone; amplitude kept obtained before the run; a cause for margin contraction. Absence in a search and in two citation indexes is not proof. The largest hole is the Nguyen pair on SSRN, which I could not open.

# Prior art D: papers that cite the six key papers

How to read this file.

- Date: 2026-12-28. Web only.
- "Page text": the arXiv HTML opened in a browser, formulas kept as LaTeX, read directly, by section or by keyword as stated. "Abstract": the arXiv listing or the Zenodo record. "Search summary": the answer of the search tool, a small-model summary, the weakest evidence here. "Fork notes": read by a fork of this agent in the same session, with the same tools.
- No quotation anywhere. Each statement is a paraphrase with its section or equation number when the paper was opened.
- Notation is ours: h clean stream, d inherited gap, F and Fhat original and compressed block, G(d) = F(h+d) - F(h), E = Fhat - F, e = E(h), I = E(h+d) - E(h).
- The four points of the brief: (1) the interaction, or a lost response, modelled; (2) the damage of an assembled model under 1 bit predicted from blocks taken alone; (3) amplitude, noise, compensable share or correction strength obtained before running the compressed model; (4) a cause for the contraction of logit margins.
- The OpenAlex API answers carried a notice addressed to automated agents, asking them to request an API key with the user's e-mail. I did not act on it.

## The lists

| cited paper | citers found | source |
|---|---|---|
| 2607.14630 (exact recursion, lemma 1) | 2609.09867; 2610.22771; SSRN 7737138 | OpenAlex 2, Semantic Scholar 2, union 3 |
| 2608.08188 (three-term split) | 2611.14413 | both indexes, 1 |
| 2609.11716 (Why Does PTQ Work?) | 2609.32060; Zenodo 23044423 (GNR-Q); SSRN 7737138 | OpenAlex 3; Semantic Scholar refused three times (rate limit) |
| CoreQ 2602.05902 | 2605.05693; 2605.17997 (MARR); 2609.21450; 2609.38599; 2610.07522; 2610.11226; 2611.20384; a journal paper on Ising optimization of rounding (doi 10.51316/jst.194.dsai.2026.36.1.1); 2603.04247 and 2612.40927 (off topic by title) | OpenAlex 9, Semantic Scholar 8, union 10 |
| LoaQ 2509.06297 | 2512.01546 (LPCD); 2603.28845 (OneComp); 2608.05240; 2608.09595; 2608.15567; 2611.20384 | both indexes, 6 |
| 2608.06564 (margin model) | 24 works, all named in the section on the margin model | OpenAlex 23, Semantic Scholar adds 2611.22186 |

MARR, LPCD and OneComp are already in audit B, TempQuant (2611.22128) in audit C. They are not repeated here.

---

# Citers of the propagation papers (2607.14630, 2608.08188, 2609.11716)

## SSRN 7737138, Why the Damage of Weight Quantization is Nearly Additive Across Blocks

- Tien-Duy Nguyen (indexed as Duy T. Nguyen, independent, Ho Chi Minh City). SSRN, written 21 November 2026, posted 2 December 2026, 54 pages according to the listing. Cites 2607.14630 and 2609.11716 (OpenAlex; 35 references).
- Read: NOT OPENED. SSRN answered with a bot check, which I did not go around. What follows is the abstract as returned by two search summaries.
- What the abstract says. Twelve model families, 124M to 1.7B parameters, 4-bit round-to-nearest. Damage is the change of the output logits. For eight blocks, all 256 subsets are run in float64. The sum of the eight single-block damages is 0.97 to 1.08 times the joint damage (per-family median). The reason offered is geometric: the interaction terms between blocks' errors are inner products of network responses, and those responses point in many directions, so they are nearly orthogonal. At 4 bits the linear picture fails in blocks where the attention softmax, or a position with very large activations, saturates; the damage stays additive there because each deeper block adds a response nearly orthogonal to those already present. Keywords: Walsh expansion, participation ratio, mixed-precision allocation.
- Point 1. It does treat the interaction, and gives it a cause for being small. But its interaction is the non-additive part of the OUTPUT damage over subsets of quantized blocks (a Walsh coefficient of order two and above). Ours is the increment of one block's error field along the gap it inherits. The two are related: in the telescoping sum over hybrid models, a pair term between blocks j < k is block k's error increment along the gap that block j created. So a paper that finds pair terms small at 4 bits is the measured counterpart of "I_k is small at 4 bits", by another route. It has no sign, no operator, no loss of response in the abstract.
- Point 2. Additivity is shown at 4 bits. Nothing at 3 bits or below in the abstract.
- Points 3 and 4. Nothing in the abstract.
- Why it matters. This is the only citer that explains the size of the interaction. A reviewer who knows it will ask why near-orthogonality of responses stops protecting under 1 bit. Our answer has to be that a lost response is not a random cross term: it is a systematic projection on G, which orthogonality between different blocks' responses does not remove. That sentence needs the full text of this paper before it is written.

## SSRN 7506679, One Amplitude Fixes the Answer: Sweeping Quantization Error Through a Transformer

- Duy T. Nguyen. SSRN, written 22 September 2026, posted 24 September 2026, 17 pages according to the listing. Not a citer of the six as far as the indexes show (21 references, not listed); found through its author.
- Read: NOT OPENED (same bot check). Abstract through two search summaries.
- What the abstract says. Mixed-precision allocators assume that quantization damage adds across layers. Earlier measurements of this, the author's included, used one error amplitude; this paper sweeps the amplitude. An affine response has no higher-order Walsh coefficient at any amplitude, width, depth or architecture; one of the two summaries puts the line at degree two (every coefficient above degree two must borrow a nonlinear coefficient of the response), which fits a squared damage, where an affine response still leaves pair terms. So additivity depends on how far the response is from affine. The two measures it compares differ by one term, which it measures. One model family (GPT-2 blocks), one quantizer, batch size one. Keywords: Walsh-Hadamard transform, KL divergence, softmax invariance.
- Point 1. An amplitude sweep of the true error, with non-additivity read as the nonlinear part of the response. This is the same experimental idea as our reading of the coefficients along a displacement of size s (dossier, points 203 to 206). It is on the response of the whole network, not on a block's error field, as far as the abstract goes.
- Points 2 to 4. Nothing in the abstract.

## arXiv 2609.32060, Depth Laws for the Precision Floor of Trained Neural Networks: Amplification, Residual Scaling, and a Quantization-Aware Training Paradox

- A. S. Tarawneh. 25 September 2026, 27 pages, no venue. Cites 2609.11716.
- Read: in part, fork notes (abstract, sections 3.1 to 3.3, 5.6 and 6, page text). Abstract also read by me.
- What it says. A relative Gaussian perturbation at every site a quantizer touches (eq. 2); first-order logit change as a sum over sites (eq. 3); the amplification G is the relative logit change per unit of noise, measured in the softmax Fisher metric (eqs. 4, 6); G squared is a sum of site sensitivities (Proposition 4, eq. 5) and grows linearly in depth at a rate set by the squared scale of the residual branch (Proposition 5, eq. 7). The noise level, then the bit width, at which accuracy falls halfway to chance is a task constant over G.
- Point 1. None: first order and additive by construction. Section 6 tests cross-layer cancellation between inherited and new error at 6 bits in MLPs and CNNs, finds none (fraction -0.01 plus or minus 0.11), and says counteraction does not explain its laws.
- Point 2. It predicts a collapse threshold before any quantized run, from one full-precision quantity, checked on GPT-2 from 12 to 48 layers (section 5.6). It is a threshold, not the KL or top-1 of a given model, and the floors are several bits.
- Point 3. Noise amplification before the run: yes, by noise injection in the full-precision model. No amplitude term (isotropic zero-mean noise).
- Point 4. Section 6 rejects decision margins as the driver of the floor: a margin-corrected predictor is worse than 1/G in 11 of 13 architectures.
- Its validity condition (section 5.6): G must not depend on the probe size. Pythia-70M and 160M fail it. That is a published statement of where linear response stops, on small language models.

## arXiv 2609.09867, Contextual Utility of Quantization Moves in Extreme Low-Bit LLMs

- W. Xiao, X. Cao. 9 September 2026, v2 16 October 2026. Cites 2607.14630 once, in related work, as cross-layer compensation.
- Read: in part. Abstract, section 1, and keyword passages of sections 5, 7 and appendices B and C (page text).
- Object. "Moves": replacing the complete encoding of one projection by another legal encoding at the same bitrate (2.5 bits a weight on Qwen3 banks, INT3 with groups of 128 on Llama banks). The value of a set of moves is modelled over the Boolean cube: additive, then with pair terms.
- Point 1. It isolates the error of COMPOSITION from the error of pricing each move alone. On Llama-3.2-1B, 61 moves priced at their midpoints have a net option-KL error of 0.005 and their composition adds a residual of 0.459, 26 times the summed pricing errors; 42 times on a 3B GPTQ base (section 1). Six of eight moves change sign with context on a Qwen3-0.6B lattice. A quadratic fitted on subsets of at most three moves recovers 92 % of the large-subset Pareto front against 52 % for the additive model. The interaction is fitted from measured pairs, on the assembled model; it is not derived from a block's response.
- Point 2. Published evidence that pieces priced alone do not predict the assembled state at 2.5 to 3 bits. No propagation recursion, nothing under 2.5 bits.
- Points 3 and 4. Nothing.

## arXiv 2610.22771, Cross-Precision Transfer, Non-Local Context, and Capacity-Readout Boundaries of Scale Calibration in Low-Bit LLMs

- X. Cao, W. Xiao. 16 October 2026, v2 15 November 2026. Cites 2607.14630 (Semantic Scholar).
- Read: abstract only.
- On our points. Nothing on 1 to 3. For the output model: at INT3 on Qwen3-1.7B, a static four-parameter option bias, cross-fitted, explains 71.4 to 75.4 % of the score shift in chat format (under 2.3 % at full precision); subtracting it raises agreement with the teacher from about 33 % to about 57 % and cuts the KL from 4.15 to 4.42 down to 1.18 to 1.24 nats. This is a measured OFFSET term on four option logits, fitted after the run. It says that on option prompts at 3 bits the offset can dominate, which matters for any amplitude read on such prompts.

## arXiv 2611.14413, Bits or permutations? Spending a fixed inference budget on weight precision or on option-order averaging in small local language models

- M. N. Khan, Logesh L, A. A. Misri. 10 November 2026. The only citer of 2608.08188 in both indexes.
- Read: abstract only.
- On our points. Nothing on 1 to 4. One control of interest: Gaussian noise at the same weight signal-to-noise ratio as 4-bit rounding gives an answer-slot skew of 0.15 to 0.37 against 0.53 for rounding on Qwen3-0.6B, and the authors call the control inconclusive.

## Zenodo 23044423, GNR-Q: Inference-Time State-Conditioned Reconstruction for Memory-Efficient Quantized Language Models

- S. Baeck, D. Pyo, H. Suk. Version 2, 3 October 2026. Cites 2609.11716 (OpenAlex).
- Read: Zenodo description only.
- On our points. Not a model of the interaction. A small network reads the hidden state of the 4-bit model and predicts the gap to the full-precision state; on Qwen3-4B-Base it recovers 27.5 % of the cross-entropy gap, against 16 % for a state-independent mean correction and 15 % for a shuffled control. So part of the hidden-state error is a function of the state, measured after the run. Nothing is predicted before it.

---

# Citers of the compensation papers (CoreQ, LoaQ)

## arXiv 2610.07522, Activation Denoising: A Robustness View on Parallel vs Sequential LLM Quantization

- Y. Scholten, R. Lawrence, J. Hensman, S. Günnemann, A. Curth, R. Grazzi. 5 October 2026. Cites CoreQ (both indexes).
- Read: in part. Sections 1, 4.1, 5, 5.1 and 7 (page text). Experiments and appendices not read.
- What it says. One objective (eq. 2): the quantized layer receives the clean input plus lambda times a perturbation eta and must match the original layer on the clean input plus rho times eta, with a ridge toward the original weights. With eta the true sequential error it contains GPTQ, GPTAQ and QEP as special cases, 1 - rho being their strength (section 4.1, appendix C). The new step (section 5): eta is NOT the sequential error. Independent Gaussian noise is injected at the input of every linear map in one extra forward pass of the full-precision model and propagated downstream; three moments a layer (input, cross, noise) then give a linear denoising filter absorbed in the weights before rounding, all layers in parallel (Algorithm 2). Theorem 2: the local noise acts as a column-wise ridge toward a DOWN-SCALED copy of the weights whenever rho < lambda.
- Point 1. The inherited error is modelled as noise carried by the ORIGINAL blocks: pure transport, no interaction, no loss of response. Section 7 says the remaining gap to sequential quantization may need noise models that carry signal-correlated structure, and that the measured error of an already quantized model is such a model.
- Point 2. No forecast of damage.
- Point 3. The compensation is obtained before any compressed prefix exists. This is the published case of "correction before running the compressed model". But the three strengths (lambda, rho, and the injection size gamma) are hyperparameters found by sweep and reported as similar across models (section 7, appendix A not read). No share and no strength is derived. Section 4.1 reports that partial denoising is best even with the exact sequential error, which agrees with the interior optimum of audit B.
- Point 4. Nothing on margins. Note for the amplitude: Theorem 2 shows that robustness to an inherited error is bought by shrinking weight columns. A compensated layer is, by design, a layer with a gain below 1 on noisy directions.

## arXiv 2608.09595, From Sweep to Seam: Interleaved Cross-Block Post-Training Quantization

- A. Jacquemond, Y. Ichikawa, A. Sakai. 10 August 2026, 34 pages. Cites LoaQ in its introduction, as a method.
- Read: in part. Abstract, keyword passages of sections 1, 3 and 4 (page text). Appendix B (assumptions and proofs) not read.
- On our points. Point 1: section 4 tracks the mismatch handed from one block pair to the next and gives each two-block step a "damp and inject" form, a contraction factor below 1 on the incoming mismatch plus a local term (Lemma B.9 as cited in section 4). It is a worst-case comparison of upper bounds under assumed local contraction, stated as such by the authors. The contraction is an assumption about the refinement step, not a measured response. Ternary and 2 to 3 bits. Points 2 to 4: nothing.

## Other citers of CoreQ and LoaQ, abstracts only

- 2609.21450, Understanding LLM Quantization through Activation-Guided Compensation and Orthogonal Residuals (Y. Narita, I. Sato, 18 September 2026; abstract and keyword passages of sections 1 to 3). An exact split of the LOCAL weight-activation error into a part that weight compensation can remove and an orthogonal residual, with bounds on the residual from activation statistics. Section 3 says upstream errors are excluded. So it is the CoreQ projection for the error born in the layer, not for the inherited one. Nothing on our four points.
- 2610.11226, When Lower Reconstruction Loss Hurts (Zhao et al., 8 October 2026), and 2605.05693, Saliency-Aware Regularized Quantization Calibration (same group, May 2026). Lower reconstruction loss can hurt, even on the calibration data; remedies are a worst-case loss over input distributions and a pull toward the original weights. Supports "full strength hurts" of audit B, adds no rule.
- 2608.15567, SchurQuant (Lee et al., 16 August 2026). A solver. Reports that at higher precision a tighter reconstruction does not consistently improve end metrics, and combines a quantized-prefix target, a residual-add target and a pull to the original weights.
- 2609.38599, JARQ; 2611.20384, JointQ. Solvers for scales and codes. Nothing on our points.
- 2608.05240 (quantum advantage for post-training quantization), 2603.04247, 2612.40927, and the Ising optimization paper: titles only, off topic.

---

# Citers of the margin model (2608.06564)

A note on the cited paper first. Two mirror pages list arXiv 2608.06564 under the title "Quantization Damage Is Multiplicative, Not Additive", with a median retention factor of 0.86 at 4 bits, 0.33 at 3 and 0.00 at 2, and a held-out error of 1.8 points. Audit C read version 5 under the title "Which Decisions Low-Bit Quantization Breaks, and How to Predict Them" (0.29 at 3 bits, 1.0 point). So the title and some numbers changed between versions. I did not identify which version carries which title.

## Zenodo 23166740, How Many Bits Does a Fact Need? Memory Load, Competing Alternatives and Weight Quantization in a Small Transformer

- S. Fazzino. Version 1, 5 October 2026. Cites 2608.06564 (OpenAlex).
- Read: Zenodo description only. The PDF was not opened.
- What the description says. A 1.1M-parameter transformer trained on synthetic biographies, weights rounded to b bits after training. The bits needed to keep 99 % of the facts grow from 4 to 8 with the memory load, logarithmically in the distance from capacity. Margins narrow with the load and the perturbation grows; a linear propagation of the error attributes the growth mainly to the gain with which later layers carry the rounding error to the output. The share of facts lost at each precision is predicted with no parameter fitted to the losses, by a survival law: the correct answer must stay above ALL its competitors under a perturbation partly shared among them. A runner-up-only description underestimates the losses, more so with more alternatives. On three pretrained language models the structure is confirmed but the losses are overestimated; heavy tails and direction dependence explain less than half of the discrepancy.
- Point 1. None: linear propagation.
- Point 2. A forecast of decisions from the weights and a linear propagation, at 4 to 8 bits, in a toy model.
- Point 3. Noise obtained before the run: yes, by linear propagation, in the toy model. No amplitude term in the description.
- Point 4. The margins narrow because of memory load at training, not because of compression. No cause for a contraction under compression.
- Use. Two items for the decision level: the noise on competing logits has a shared component that does not flip anything, and the right event is "above all competitors", not "above the runner-up".

## arXiv 2611.22186, Is 4-Bit Quantization More Than Noise to a Chat Model's Safety Behaviour? Attributing Behavioural Shifts with Matched Perturbations

- E. Kaya. 17 November 2026. Cites 2608.06564 (Semantic Scholar).
- Read: abstract only.
- On our points. Shuffled and Gaussian versions of the 4-bit error average close to zero effect on refusal, while scaling the REAL error from its mirror image to twice its size changes behaviour nearly linearly. So at 4 bits the behavioural shift is a first-order response to the specific error, odd in its sign, which random errors of the same size do not have. This is evidence for a systematic part of the error that is not noise, at 4 bits. No mechanism for margins.

## The other citers of 2608.06564

Abstracts read; none treats points 1 to 3, none gives a cause for point 4.

- 2612.20204, Fixing the Errors That Flip Answers (Ko, Jo, Kim, 12 December 2026). Low-rank correction of a 3-bit vision-language model weighted by the second moment of an output gradient; removes 57.5 % of disagreements with the teacher on POPE against 34.3 % for activation weighting. Starts from flips concentrating at small teacher margins.
- 2612.23549, Which Correct Answers Survive Quantisation? (Kholodniak, 15 December 2026). Standardising for the gap between the two best options at full precision removes most of a language difference in lost answers on two of three models and reverses it on the third.
- 2611.26339, Sirius-Tiamat (Khan, Tiwari, 19 November 2026). On a 421M decision encoder, deleting 6 layers raises the calibration error from 5.9 % to 39.2 % and ONE fitted temperature brings it to 3.6 %; total variation tracks flips for rounding but not for layer deletion. An amplitude change after structural removal, repaired by one scalar fitted after the run. The abstract does not give its direction.
- 2612.17862, Where Does 4-Bit Quantization Break the Safety of Vision-Language Models? Patching 16-bit activations at text positions repairs over 60 % of flips; a residual-stream rotation and a low-rank adapter fitted to the 16-bit model restore the unsafe rate.
- 2611.15671 (noise floor of a quantization comparison), 2611.29663 (serving shortcuts), 2611.11780 (dithered low-bit world models: a persistent deterministic error is exploited by a planner where a redrawn one is not), Zenodo 24839701 (4-bit plateau and sub-4-bit cliff in multilingual tool calling), Zenodo 22959851 (interference under 4-bit formats), Zenodo 22258101 (directional churn of guard classifiers). Measurement papers.
- Titles only, measurement or deployment papers by their titles: 2608.13756, 2610.38623, 2611.32848, Zenodo 23926881, 24166077, 22675751, 24433982, 24631854, 24762336, 24814844, 25380576.
- TempQuant, 2611.22128: in audit C.

---

# Not citers of the six, found by the searches, and on the four points

## arXiv 2610.16020, When Does Compensating Inherited Quantization Error Help? Mean-Square Guarantees for Layer-Wise Quantization and Their Limits

- T. Guo. 12 October 2026, 34 pages. Audit C listed it by abstract. Neither index lists it as citing any of the six, and its first 28 references do not contain them; it builds on QEP, GPTAQ and Qronos.
- Read: in part. Sections 1, 3.1, the statement and the start of the proof of Theorem 8 in section 4, sections 9.1 and 9.2, the start of 9.3, sections 11 and 12, and the first 28 references (page text). Sections 5 to 8, 10 and the appendices not read.
- Point 3, strength. Proposition 1 (eqs. 1, 2): with A the inherited mismatch W delta, B the new rounding error applied to the quantized input, P the projector on the row space of that input, the squared residual at strength alpha minus the uncorrected one equals -alpha (2 - alpha) d + 2 alpha c, with d the energy of A P and c the inner product of A P with B. Corollary 2: the best strength on a common input is 1 - c/d clipped to [0, 1]; the residual is monotone in the strength if and only if c is not positive. Remark 3: this holds the rounding error fixed, and in a real quantizer the rounding error depends on the strength. So the published closed form needs the realized rounding error; it is not a forecast.
- Point 1, two-moment closure. For LINEAR networks with zero-conditional-mean rounding errors whose second moment is a fixed linear map Psi of the input second moment (subtractive dither), the proof of Theorem 8 carries two matrices a layer: C, the second moment of the error, and G, that of the quantized activation. Without compensation the recursions are exact: C next = W C W^T + Psi(G), G next = W G W^T + Psi(G), and G = X X^T + C. In our terms the new error is excited by the QUANTIZED activation, so Psi(G) = Psi(X X^T) + Psi(C): a fresh energy plus an interaction energy proportional to the inherited one. The interaction has zero mean by assumption, hence no lost response. Proposition 9 separates the gain of compensation into error removed directly and reduced excitation of later noise.
- Where it fails (sections 5 to 7, from the introduction): with ReLU, noise changes activation states, and the correction moves error between samples; with fixed rounding errors the inherited and the new error can cancel, which refutes a guarantee published with QEP (its Proposition 5.4 and Theorem B.5 are the statements examined).
- Measurements (section 9.2). On SmolLM2-135M and Pythia-160M, rounding on a grid of step one seventh of the largest row entry, the ratio c/d stays within 0.07 in absolute value over 207 and 46 linear maps, median below 0.001. On held-out tokens the correction fitted on calibration tokens makes up to 12 of 48 maps of Pythia-160M worse. Abstract: on Qwen3-8B and Llama-3-8B at 4 bits, half strength beat no compensation in every case, no rule for choosing the strength beat a layer-wise rule consistently, and lowering the full-network loss on the selection data did not reliably lower it on new text.
- Section 12 points to the classical neighbours of the recursion: roundoff-noise analysis of digital filters through Gramians, with error feedback as a quadratic in the feedback gain, and linear systems with multiplicative noise. These go in file E.
- Use. Closest published theory for the strength. Its negative result (no rule beats the layer rule, gains do not transfer to new text) is the same as dossier point 228.

## arXiv 2611.07891, When Bigger Becomes Brittle: Why Compression Hurts More as Language Models Scale

- G. Gupta, D. Kukreja, U. Kumar, A. Mittal, D. Dabas, K. Sah and others. November 2026 by its identifier.
- Read: in part. Abstract, keyword passages of sections 1 and 2, section 3.2 (start), appendix D.2, limitations (page text).
- What it says. For indirect-object retrieval, the loss expected from damaging the retrieval heads is decomposed exactly into the part restored by the rest of the network and the part that reaches the output. Three repair channels: release of copy suppression, a net backup response of the other heads and MLPs, and the final normalization (section 2, Figure 1). At a shared deficit of 0.5 logit, Pythia-410M restores about 0.55 logit and Pythia-12B leaves about 0.38 of the 0.5 as harm (section 3.2). The same accounting is repeated with the heads quantized to 4 bits and with half of the heads pruned. Appendix D.2 notes that pruning masks can also remove components that take part in the repair.
- Point 1. This is the response of the ORIGINAL rest of the network to a damage, measured after the run, on one logit difference. The remark of appendix D.2 is the nearest sentence found to a lost response: a compression that removes the components which would have answered. It is not measured as such, and the paper's limitations say the suppression heads were kept intact, so repair may differ when they are damaged too.
- Point 4. The final normalization is an explicit term of the output accounting. No link to a contraction of margins under full-model compression.
- Points 2 and 3. Nothing.

## arXiv 2612.23595, Residual Geometry as a Diagnostic for Hidden Failure Modes in Fast Language Model Compression

- J.-S. Yoo. December 2026 by its identifier. Short paper.
- Read: abstract and keyword passages (page text).
- On our points. Each layer update of a 4-bit Llama-3.1-8B is split into a drift predictable from the teacher's current state by a fixed map and a residual; moving the quantized residual toward the teacher's lowers the output KL, shuffling it raises it. A diagnostic after the run, at 4 bits. Nothing on points 1 to 4.

---

# What this adds to audits A, B and C

1. Audit A, line 5 stays true after the citation search: no citer models I_k as a loss of response. But the sentence "the interaction is never explained" would now be wrong: SSRN 7737138 explains why it is small at 4 bits.
2. Audit A, line 7 (the tension with 2608.08188 at 3 bits) gains two allies and one opponent. Allies of a regime claim: SSRN 7737138 (additive at 4 bits) with 2609.09867 (not additive at 2.5 to 3 bits). Opponent: 2609.32060 finds no cross-layer cancellation in its networks and predicts its floor without any interaction.
3. Audit B, "what this leaves open", item 1: the correction built before the prefix is quantized now has a published instance, 2610.07522, with a noise surrogate. What stays open is a strength or a share DERIVED from clean statistics and the compression choice.
4. Audit B, item 4: a closed form for the best strength on a common input is published (2610.16020, Corollary 2), together with the reason it is not usable as a forecast.
5. Audit C, line 10 stays true: no citer of the margin model gives c, b and sigma before assembly, and none gives a cause for c below 1. Zenodo 23166740 is the one citer that predicts flips without a fit, in a toy model.

# Queries

Citation indexes: OpenAlex "cited by" for the six papers, one union query, one author listing, one title search; Semantic Scholar citation lists for five of the six.

15 web searches: the exact title of each of the three propagation papers with "cited" (3); the two Nguyen titles and their author (5); the identifier and notation of 2608.08188 (1); follow-ups of counteraction, twice, the second with pruning (2); a quantized block's weaker response to an inherited error (1); margin shrinkage and its mechanism (1); prediction of a sub-1-bit, binary or ternary model from per-block errors (1); one title lookup that turned out to be an older title of 2608.06564 (1).

# What I could not check

- SSRN 7737138 and SSRN 7506679: full texts not opened (bot check). Everything about them here comes from search summaries of their abstracts. These are the two most relevant items of this file, so this is the main gap. Whether 7506679 cites any of the six is unknown.
- Semantic Scholar refused the list for 2609.11716 three times (rate limit). Its citers come from OpenAlex only.
- Neither index is complete for preprints of the last six to eight weeks, and neither covers OpenReview submissions, workshop posters or theses. Google Scholar was not used.
- Twelve citers of 2608.06564 were judged by title only. One of them could hold a mechanism for margin contraction.
- Zenodo 23166740: only the record description. Its survival law and its linear propagation should be read in the PDF before any comparison with our decision level.
- 2609.32060: read by a fork, in part. Sections 3.4, 3.5, 5.1 to 5.5, 5.7 to 5.9, 7 and the appendices not read.
- 2610.07522: experiments and appendices not read, including the ablation where the noise is replaced by the measured error of an already quantized model (named in section 7).
- 2610.16020: sections 5 to 8 and the appendices not read; references after the 28th not seen.
- 2609.09867: sections 2 to 6 read only through the introduction's summary of them.
- Figures were not viewed in any paper. No result was reproduced.
- Second-order citations (papers citing the citers) were not followed.
