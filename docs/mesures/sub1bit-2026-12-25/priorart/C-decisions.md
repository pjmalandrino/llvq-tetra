1. KEY QUESTION, amplitude AND noise of the outputs predicted from blocks taken alone, before assembly: not found in 8 queries (26 in all). Nearest: Razan and Shivam predict the noise only; Zhou et al. (2608.08188) have the block recurrence but measure its gain on the assembled model and stop at hidden states; SaturQ (2607.12266) predicts KL only.
2. POINT 1, model "margin' = c * margin + b + noise" with a Gaussian flip probability: PUBLISHED by Wu et al. (2608.06564, 16 models, 1,082 held-out conditions). All three constants are FITTED on paired outputs of the compressed model, one fit per condition; at 3 bits, constants borrowed from another model miss by 26.8 points (median).
3. POINT 1, rivals: noise only, c = 1, sigma also read off the outputs (Shewale et al., 2611.27155). There, adding c and b wins only 17 of 30 held-out settings: the gain from the amplitude term is contested at 4 bits. Razan and Shivam get sigma from weight error times a sensitivity: spread right within a factor of 2, flip rates too low by 3.5 to 337 times.
4. POINT 2, amplitude loss: OBSERVED by Wu, Shewale, Bellam and Kim (2509.07222), Xu et al. (2611.30587), Athmaram et al. (2611.22128). Wu states the cause is unknown. Closest formula: Chen et al. (2609.11716, eq. 6), score factor rho*cos(alpha) from the rotation of the final hidden state, with alpha MEASURED on the quantized model and never tied to margins. Derivation from layer quantities: not found in 8 queries.
5. POINT 3, square root: PUBLISHED by Felicio (2610.00694, 802 configurations): flips go as KL to a power near 1/2, flips / total variation has median 1.05 with no fit, and the KL coefficient moves fourfold across models and corpora. "Lost accuracy is second order in the noise": not found as a stated law in 5 queries; only the balance of flips (Dutta) and an exact volume/direction identity (Nikolic, 2606.19558).
6. POINT 3, equal KL: PUBLISHED as one example by Felicio: Gemma-3-4B at 0.10 nats on GSM8K with nearly equal flips, magnitude pruning loses 33.3 accuracy points, Wanda gains 4.8. No systematic equal-KL study of benchmark accuracy found in 5 queries.
7. POINT 4, running text against benchmark prompts: they CAN disagree in scale (Felicio: one model's KL-to-flip factor moves 1.6 to 2.6 times across corpora) and in damage (Sathyanarayanan and Xu, 2609.23125: right order, wrong size). But Nikolic finds that on-task KL does not rescue ranking among near-lossless models.
8. POINT 4, recommendation to calibrate on the target: PUBLISHED by Yang et al. (2608.21019, 8 models, 9 benchmarks: best calibration mix depends on the target) and argued by Zhou (2608.08188). Felicio recommends counting flips on the task prompts themselves. (2 queries.)
9. POINT 5, margin objectives: Decision-Aware Rounding (Bhesra, two affinity-event posters, last two blocks, 0.5B and 360M models): harmful flips 26.72 to 19.31 %, accuracy flat on Qwen2.5-0.5B. Shewale's MarginTune helps RTN and does nothing on GPTQ. Wu finds margin-gradient rounding no better than its control. (2 queries.)
10. WHAT STAYS OPEN, as far as these searches reach: c, b and sigma computed from blocks or weights before assembly; a cause for c < 1; the 3-bit-and-below regime, where the fitted law matters most. Absence of a hit is not evidence of absence.

---

# How this was read

- **Tools.** "Page text" means the arXiv HTML rendered in a browser, with formulas as LaTeX and the bibliography removed, read directly. "WebFetch" means a summary by a small model: weaker evidence. "Snippet" means a search result only.
- **Quotes.** The brief asked for one short quote per decisive statement. I am limited to one short quote from web sources per deliverable, so the file carries exactly one (section 1) and gives a section, table or equation number for every other statement. Lift the wording from there.
- **Labels.** "Inference" marks my own reading, not a claim of the paper.
- **Queries.** 26 web searches: 8 on prediction from layers, 8 on amplitude and mechanism, 5 on KL, flips and accuracy, 2 on calibration target, 2 on margin objectives, 1 title lookup. All in English, one search engine.

# Main papers

## 1. Which Decisions Low-Bit Quantization Breaks, and How to Predict Them

arXiv 2608.06564 v5 (v1 6 Aug 2026, v5 5 Oct 2026). Wu, Dhiman, Koshiyama. Preprint, under review. **Read in full, appendices included** (page text).

The title and the "16 models, eight families" quoted to you are right. MMLU is one of several sources: 60 MMLU items out of 1,092.

1. **Model.** Eq. 2: m' = c m + b + eps, eps Gaussian with constant sigma. Eq. 3: P(flip | m) = Phi(-(c m + b) sign(m) / sigma). Constants are least-squares fits on the compressed model's margins, per model, quantizer, width and kind of decision.
   - Held out (fit on half the items): median error 1.0 point over 1,082 conditions, against 1.3 for simply reusing the flip rate of the first half. On conditions with 20 to 80 % flips: 4.3 against 6.0. The law is the closer of the two on 47 % of conditions, 20 % are level (A.20).
   - Constants do not travel: 2.6 points of median error at 4 bits, 26.8 at 3 bits (section 5, figure 9). The authors tell deployers to run one paired pass on the shipped model.
   - Median c in the main matrix: 0.86 at 4 bits, 0.29 at 3, 0.00 at 2 (section 3).
   - The law beats three additive-noise models on all 642 conditions with c < 0.70, but only 49 to 57 % of the time at 6 and 5 bits (A.5).
   - 25 % of conditions have no estimable slope, and those flip more (A.4).
2. **Mechanism.** None. Section 7: "We describe the damage (a call-token penalty) but do not explain it". A.8 says no experiment changes a computation to move the margin. b is a penalty on one token, not a vocabulary-wide drift (A.15). Undoing of instruction tuning is ruled out (A.18).
   - One a priori piece, on activations only: rotation shifts the collapse by log2 of the range compression. Mean error 0.18 bit on two models, 0.50 bit once a third is added (A.13).
3. **Accuracy.** Benchmark score hides the damage (A.9, table 3). No KL law. A global scale and offset on the logits cannot recover any flip, by algebra (4.3).
4. **Prompts.** Changing GPTQ's calibration text moves c by up to 0.62 on knowledge, procedure and refusal, and leaves whether-to-call nearly unchanged (A.6). Perplexity misses which layers matter: blocks 16 to 19 at 3 bits cost about 1 % of perplexity and halve the tool-call rate (table 4).
5. **Objectives.** Margin-gradient rounding, protecting last blocks, dithering, three importance definitions: none beats its control at equal bytes (A.10). One more bit removes a median 33 points of flips.

**Leaves open:** the mechanism; why large models keep more margin; accumulation over a rollout. The forecast is about the sign of a two-token margin, not about emitted text: on emitted calls it works only for Qwen3-4B at 4 bits (A.19).

**Caution (inference).** At 3 bits the model's top token is one of the two scored tokens only 49 % of the time (A.1), so c at 3 bits partly describes a pair the model no longer chooses between.

## 2. The Vulnerability Window: Decision Instability in Quantized Reward Models

arXiv 2611.27155 v1, 20 Nov 2026. Shewale, Kumar, Yadav. Preprint. **Read in full** (page text). The identifier quoted to you exists and is on topic.

1. **Model.** m' = m + eps, P(flip) = Phi(-|m| / sigma) (eq. 1). sigma is the measured standard deviation of the margin change, so it needs the compressed model's outputs.
   - It over-predicts the aggregate flip rate in all 30 scalar settings, by 20 to 45 % typically, and under-predicts in 2 of 6 generative-judge settings.
   - Contraction exists (c = 0.62 for the 0.6B with 4-bit RTN, table 14), but the three-parameter model wins 17 of 30 held-out settings and is worse for RTN in 5 of 8.
   - On the same data, reporting the calibration flip rate beats the sigma model: 0.99 against 2.35 points. The sigma model wins on transfer between datasets, 0.59 against 3.40.
2. **Mechanism.** None for contraction. What governs fragility is sigma / std(m): 0.34 at 0.6B, 0.10 at 8B under NF4.
3. **Accuracy.** 1.1 to 12.3 % of decisions change while accuracy can move 0.03 point. Llama-3.2-1B NF4: 60 worse, 59 better. Originally wrong decisions flip 1.5 to 3 times more often per comparison.
4. **Prompts.** Churn estimated on one dataset does not transfer to another; margin-based predictors do.
5. **Objectives.** MarginTune (group scales learned on margins): sigma down 11 to 19 % and 25 to 35 % of the lost robustness recovered from RTN; nothing from a GPTQ start. The authors could not separate it from plain score matching (appendix K).

**Leaves open:** the one-sided over-prediction; anything below 4 bits; other domains.

**Conflict with paper 1.** Both fit a slope. Paper 1 finds it decisive, paper 2 finds it does not help held-out prediction. Inference: the widths differ (4 bits here, mostly damaged 3 and 2 bits there), and paper 1 itself finds the models nearly tied where damage is small.

## 3. A First-Order Theory of Decision Flips Under Post-Training Quantization

Razan, Shivam. NeurIPS 2026 workshop AXIOM (event 156960). **Paper not read**: OpenReview served a browser check, which I did not go around. **Project page read in full** (page text, razancodes.github.io/ptq-decision-flips).

**The nearest hit on "predicted before running", for the noise.**

1. **Model.** First order: the margin shift is the sum over tensors of gradient times weight error, so SD(shift) = g * alpha.
   - g comes from Gaussian noise injected in the full-precision weights (five seeds, median R2 0.997). alpha is the RMS weight error of the quantized checkpoint over the weight spread, read from the file. No forward pass of the quantized model enters the prediction.
   - Observed over predicted spread: 0.50 to 1.01 on six Falcon3 cells, median 0.62.
   - Flip rate predicted at the zero crossing: too low by 3.5 to 337 times (project page; the NeurIPS abstract says 454). Moving the boundary to the model's own behavioural threshold brings the miss from about 40 to about 1.5 times.
   - The full-precision margin alone ranks which prompts flip at AUC 0.95.
2. **Mechanism.** The model is zero-mean by construction, so it has **no amplitude term**. The page does report a negative mean shift.
3. to 5. Not treated. One decision only (refusal), 4 bits only, models of 1B to 3B.

**Leaves open:** a perturbation theory that knows where the boundary is.

## 4. Quantization Degradation in Large Language Models: A Signal-Noise Perspective

arXiv 2608.08188. Zhou, Cao, Ye, Yu, Yu, Li, Zhao, Liu. Preprint; date not checked beyond the identifier (Aug 2026). **Read in full** (page text).

**The nearest hit on a block recurrence. Any claim of a new propagation law has to be placed against this paper.**

1. **Recurrence.** R(l+1) = G(l) R(l) + Q(l), in relative squared error of the hidden state (eq. 2, 18, 19).
   - Exact three-way split of a block's error: propagated, source, interaction (eq. 11). The interaction term is what the compressed block fails to do to the inherited error.
   - Q(l) is measured with clean inputs, so it is a block-alone quantity. **G(l) is measured with the quantized model's own hidden states (eq. 14), so the law is a reconstruction, not a prediction before assembly.**
   - Interaction is dropped. Log-scale R2 0.98 on HellaSwag and 0.92 on GSM8K, GPTQ 3 bits, Qwen3 0.6B to 14B.
   - It never reaches logits, margins, KL or flips.
2. **Amplitude.** Not treated: energy ratios merge shrinkage and noise. Source error splits into weight error, signal strength and alignment of error with activations (eq. 1).
3. **Accuracy.** Ordinal only: SNR orders retention correctly in 98.3 % of pairs across widths, 86.8 to 89.4 % across methods.
4. **Prompts.** The same weights give different error by task, GSM8K the worst. The discussion argues for task-aware calibration, without testing it.
5. **Objectives.** Suggested only: suppress errors that are exposed by the task and that propagate.

**Leaves open:** other kinds of compression; causal role of source and accumulated error.

## 5. How Divergence Becomes Decision Flips in Compressed Language Models

arXiv 2610.00694. Felicio. Preprint, Oct 2026 by its identifier. **Read in full** (page text). **The main reference on point 3.**

1. **Model.** No per-item amplitude model. First-order count: flips = (density of margins at zero) * E|margin shift| / 2 (eq. 6). Only 0.504 (median) of near-tie shifts point toward the boundary, so shifts are symmetric there.
   - An isotropic logit-noise model, using only the dense model's distributions plus the measured KL, predicts flips / TV with +3.2 % median error, -0.5 % on held-out code. It predicts the ratio, not the size of the damage.
2. **Mechanism of amplitude loss.** Absent.
3. **Laws.**
   - KL is second order in the logit shift, the margin shift is first order, hence the square root. Per-corpus mean exponents 0.478 to 0.529; valid from 0.001 to about 0.25 nat, then flips exceed it, and it breaks at 2-bit weights.
   - Nine compression families share one curve within 5.5 % on a given model and corpus. On held-out code this failed for all eight models (median deviation 7.5 %, up to 43 %) while the total-variation version stayed at 2.7 %.
   - Flips / total variation: median 1.05, 95 % of configurations in 0.89 to 1.29.
   - KL to flips: coefficient 0.130 to 0.565. 70 % of the variance comes from averaging KL over tokens before the root.
   - Accuracy is explicitly out of scope (section 8, with the Gemma example of line 6).
4. **Prompts.** Across corpora of one model, KL misorders 8.1 % of pairs, total variation 0.7 %. Within one corpus, 0.2 % and 0.0 %. Advice: report total variation per corpus, and count flips on the task prompts when both models can be run.
5. **Objectives.** None. Recalibrating on code lowers KL by a median 28 % on code.

**Leaves open:** third-token crossings; free generation; what a flip costs.

**Inference.** The claim "families share one curve" was tested to 72B with KL up to about 2 nats. Below 2 bits per weight the paper itself says the KL law stops and only total variation stays usable, within 25 %.

## 6. Why Does Post-Training Quantization Work?

arXiv 2609.11716. Chen, Beyer, Zhu, Chen. Preprint, Sept 2026 by its identifier. **Main text read in full; most of the appendix not read** (45k of 128k characters).

1. **Model.** Theorem 2, eq. 6: relative change of a token's score = (rho cos(alpha) - 1) + rho tan(theta) sin(alpha) q. rho is the norm ratio and alpha the rotation of the LM-head input; q is a zero-mean random projection. **This is an amplitude-plus-noise formula for logits.** alpha and rho are measured on the quantized model.
2. **Mechanism.**
   - Inference: the first term is a common factor rho cos(alpha) on every score, so it contracts margins too. The authors do not say so, set rho = 1 in their estimates, and use the formula to explain stability of top tokens.
   - Inference, numbers: their mean alpha of 12.47 degrees gives cos(alpha) = 0.976, a 2 % contraction at 4 bits on Qwen3-32B.
   - Error growth: the update error of a block opposes the inherited error. Removing this raises the final relative error 2.94 times. 99.9 % of the opposition comes from the block's response to its input error, under 0.1 % from the weight change (5.2).
3. **Accuracy.** Top-1 changes on 8.3 to 12.7 % of tokens for 0.43 point of accuracy.
4. and 5. Not treated.

**Leaves open:** where the opposition comes from; whether it can improve quantization; real rotations need not be uniform.

## 7. Displacement Is Not Direction

arXiv 2606.19558, 17 June 2026 (date from a listing). Nikolic, Hadi Zadeh, Torres Sanchez, Moshovos. **Read in full** except the last rows of the model list (page text).

1. and 2. Not treated.
3. **Laws.** Exact identity: score = reference score + volume (2f - 1) / N, f the share of disagreements that are improvements (eq. 1). KL tracks volume (rho +0.94 and +0.55 among near-lossless models), not direction. KL against score: -0.72 and -0.86 over whole cohorts, +0.00 and -0.24 (not significant) in the near-lossless zone. In the damaged zone, -0.80 and -0.94.
4. **Prompts.** 14 variants, including response-only KL on instruction data, collapse the same way. Per-prompt KL on LiveCodeBench picks the better of two models 42.3 to 49.4 % of the time.
5. None.

**Leaves open:** two model families only, 16 to 22 models per zone, wide intervals.

**Inference.** At high compression KL is a usable ranking signal here; the warning is for near-lossless files.

## 8. Accuracy Is Not All You Need

arXiv 2407.09141 v1. Dutta, Krishnan, Kwatra, Ramjee (Microsoft Research). NeurIPS 2024. **Main text read in full, appendix tables not.**

1. Qualitative: flips happen at low top margin (probability gap). No formula.
2. Quantized log-likelihoods look like the originals plus symmetric noise; the authors call this an analogy.
3. KL and flips correlate (Spearman 0.981 on MMLU); no functional form. Balance explained by wrong answers changing about twice as often and landing on the right option slightly more than one time in three. Their flips exclude wrong-to-wrong; counting those adds 20 to 40 %.
4. If the downstream task is close to the benchmark, accuracy may be enough (section 7).
5. None.

## 9. Target-Aware Calibration Data Selection

arXiv 2608.21019. Yang, Hou, Zheng, Liu, He, Chen, Cui. **Main text and half of the appendix read** (46k of 66k characters). **The main reference on point 4.**

1. Standard bound: top-1 is safe if every option moves by less than half the margin. No probability law.
2. Reports compressed separation between right and wrong cases; no cause.
3. Agreement and JSD are reported side by side, with no law.
4. **Recommends choosing calibration data for the target behaviour.** On SQuAD2 answerability, GPTQ calibrated on WikiText agrees with full precision on 74.5 % of items, the 75 % boundary mix on 85.0 %. On broad multiple choice the same mix is only 11th of the listed recipes, and random task text is 2nd. All at 4 bits.
5. Data selection by small margin, quantizer unchanged. Pure boundary data is worse than a mix.

**Leaves open:** long generation; other quantizers and widths.

## 10. Component Type, Not Reconstruction Error, Predicts Attention Quantization Sensitivity

arXiv 2609.26173 v1, 9 Aug 2026. Dewage, Pensky, De Silva. IEEE ICMLA 2026. **Read in full** (page text). What was quoted to you is right, with a scope: weight error, attention projections only, one at a time, judged by perplexity.

- Weight reconstruction error explains a median 4.4 % of the variance of the perplexity change within a component type (3 bits, RTN).
- Activation-weighted error does better on value projections only: 0.20 against 0.06.
- No decisions, margins, KL or benchmarks. **Leaves open:** downstream accuracy, richer second-order weights.

## 11. Decision-Aware Rounding (two posters)

Bhesra, sole author. NeurIPS 2026 **affinity events**, not the main track: 162701 "Decision-Aware Rounding for Low-Bit LLMs" (GlobalSouthAI), 163684 "Decision-Aware Rounding for LLM Quantization" (WiML). **Abstracts only** (WebFetch). No arXiv version found in 1 query; OpenReview blocked by a browser check. Both numbers quoted to you are right.

1. The margin change is predicted to first order for each rounding choice, before rounding, and held-out projections are said to track real changes well. Per-item and local, not a law with c and sigma.
5. Adaptive rounding penalised by predicted margin loss, one-sided or symmetric. 3 bits, last two blocks:
   - Qwen2.5-0.5B, ARC-Challenge: harmful flips 26.72 to 19.31 %, accuracy 42.92 against 43.14 % (flat; which arm is which is not certain from the summary).
   - SmolLM2-360M: harmful flips 64.65 to 39.39 %, accuracy 24.97 to 28.87 %.
   - The symmetric variant cuts harmful flips more than threefold against matched reconstruction rounding.
   - The author calls it local evidence, not full-model performance.

# Papers read in part

## 12. Explaining How Quantization Disparately Skews a Model

arXiv 2509.07222 v1 (2025). Bellam, Kim. **Main text read in full.** ResNet18 on face images, per-tensor quantization: **not a language model**. Logit variance falls with precision, likened to a high softmax temperature (4.2, figure 5d). The chain offered is weight change, then more zero weights, then lower logit variance: observed in sequence, not derived.

## 13. Quantizing Diffusion LLMs under Parallel Decoding

arXiv 2611.30587. Xu, Zhao, Chen, Chen. **Partly read** (passages on margins, slope, temperature). 4-bit weights and activations. The top-2 gap keeps 0.74 of its size, while the regression slope over 1,024 fixed tokens is 0.965 (0.942 without rotation) and the logit spread is unchanged (table B.2). **They attribute gap loss mainly to near-independent noise that thins the gaps at the peak, not to a global contraction.** Their method weights calibration by flip risk and adds a commit temperature.

**Inference, a trap for any c.** A slope measured on the dense model's top pair mixes true contraction with a selection effect at the peak. This paper shows the two numbers can be 0.74 and 0.97 on one model.

## 14. TempQuant: Learning Adaptive Temperatures for Quantized Language Models

arXiv 2611.22128. Athmaram, Ma, Rao (AMD). **Partly read** (introduction, method, 4.1, 4.2, noise control, limitations). 3-bit GPTQ Qwen3-4B at temperature 0.6 has the entropy of the original at 0.74. **Gaussian logit noise of the same size gives 0.58, so noise does not explain the heating** (E.2). MATH 34 to 51 % by retuning temperature and top-p; large gains only where the model falls into repetition. Tokens that flip want warming, tokens that hold want cooling.

**Conflict with 13.** One says matched noise does not reproduce the spreading, the other says noise is the cause of the gap loss. Different models, metrics and noise constructions; not settled by either.

## 15. SaturQ

arXiv 2607.12266. Hill (Baseten Labs). **Main text and appendices A, B read.** Predicts the KL of a mixed-precision configuration before it is built: median error 6.9 % and 11.4 %, from three measured configurations, **one of them the fully quantized model**. In the limitations: for weight-only quantization, the plain sum of units measured in isolation errs by 7 to 21 %; for activation-only, by 35 to 283 %. KL only: no amplitude, no flips. **This is the closest published "blocks alone to output KL".** Each unit is still measured inside the full-precision model.

## 16. Layer-Wise Error Model Search (LEMS)

arXiv 2610.32878. Thoma et al. (TUM, BMW). **Partly read** (introduction, method). Low-rank compression. Predicts global KL as a sum over layers of spectral error, scaled by one isolated KL probe a layer, times a depth bias tuned by search. States that sums of single-layer errors underestimate the damage. Used for ranking allocations.

**Conflict with 15.** SaturQ finds the sum too high (activations), LEMS finds it too low (low-rank). The sign of the interaction depends on the compression.

## 17. SoloQ, scale-only correction

arXiv 2610.07121. Lee et al. **First half read.** Writes q(z) = alpha z + orthogonal error and divides by alpha = <q(z), z> / |z|^2, stored in the row or token scale (4.4). This is the vector-level version of "restore the lost amplitude". No link made to logit margins in the part read; I did not reach an ablation of this term.

## 18. Perplexity Ranks Activation Quantisers but Understates What They Remove

arXiv 2609.23125. Sathyanarayanan, Xu. **Introduction only** (12k of 138k characters). WikiText perplexity orders 33 of 34 pairs correctly by closed-book QA loss, but a 6 to 16 % rise goes with a 10 to 23 % QA drop. The order fails when small values are rounded to zero: deleted signal hurts more than noise of the same size. **Correcting the error's gain was tried as a repair, with criteria fixed in advance, and did not work.** Worth a full reading if a gain correction is planned.

## 19. Others, briefly

- **Flat Score, Amplified Failures** (2607.27275, Jang et al.; passages read): zero-mean noise on thin margins; quantization multiplies existing failures up to 2.5 times and adds 0.18 % new ones. Additive account, no fitted sigma in the passages read.
- **Boundary-Aware Quantization** (2607.01478, Kiselev; start and end read): image classifiers. A boundary-gap rounding term at 4 bits moves pair-order flips from 0.3600 to 0.3558 and costs accuracy; it degrades at 3 bits.
- **The Illusion of Equivalency** (2607.08734, Rababah et al.; start and end read): agreement on correct answers falls before accuracy does. Links it to weight statistics by observation, no predictor.
- **HiFA4** (2607.04302, Dong et al.; margin passages read): 4-bit attention shifts the top-2 margin left even on items every version answers correctly.
- **How Does Pruning Change Decisions in Large Language Models?** (NeurIPS 2026 poster 151804, Li et al.; abstract through WebFetch): five pruning methods; pruning lowers margins and raises correct-to-wrong flips; better perplexity does not always carry to decisions. The abstract gives no mechanism. **The closest hit for pruning; no arXiv version found in 1 query.**
- **Statistically-Lossless Quantization** (2605.02404, Helcig, Kurtic, Alistarh; abstract through WebFetch): fidelity as an expected acceptance rate, that is one minus total variation.
- **When Does Compensating Inherited Quantization Error Help?** (2610.16020; abstract through WebFetch): conditions for error compensation; no logits or flips according to the abstract.

# What I could not check

- **Full texts not obtained:** both Decision-Aware Rounding posters, the Razan and Shivam paper itself, the NeurIPS pruning paper. OpenReview asks for a browser check.
- **Seen only in search snippets, not opened:** LFQ (2605.29756, cross-entropy objective on the last block), Kishino et al. 2026 (scale for KL), Qamar et al. 2026 (total variation), Lee et al. 2024 (QDPO, repair of token flips by preference optimisation), LLM calibration studies 2311.09755, 2405.20835 and 2611.11079, layer-pruning margins 2605.07271, GuidedQuant 2505.07004. Any of these could hold a partial answer to points 4 and 5.
- **Row or channel scale restoration and its effect on accuracy:** 2 queries, no paper that ties a per-row scale to logit amplitude or to MMLU. D2Quant (2602.02546, mean-shift correction in LayerNorm) came up in snippets and was not read.
- **Below 2 bits per weight:** no paper found that fits or predicts a margin law there. Paper 1 stops being informative at 2 bits, where c is zero.
- **Older literature** (analog hardware, fixed-point networks, signal propagation theory) was touched by 1 query only. An amplitude-and-noise prediction from layers could exist there under other words.
- **Dates** given "by identifier" were not confirmed on the listing page. No result was reproduced.
