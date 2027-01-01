# Token-weighted Hessian and compensation of inherited error: what is already published

Written Sun Dec 27 07:01:15 CET 2026. Reading only: no experiment, no model download.

Notation: X = inputs of the layer in the partly quantized model, Xfp = inputs in the full-precision model, W = original weight, Q = quantized weight, A = attention matrix (row = reader, column = token read).
"Full text" means I fetched the HTML of the paper and read its method and main results, not every appendix. "Parts" means abstract plus targeted passages. "Abstract" means abstract only.
Everything is paraphrased; there are no quotes.

## 0. Short answer

- **Idea A is published as such.** RSQ (March 2025) is H = X diag(w) X^T with w from the attention each token receives, solved by GPTQ, down to 2 bits, also with the E8P lattice codebook. Up-weighting only the sink token is also public: a merged GPTQModel option (2026-12-16) and a public study with a dose response (December 2026).
- **Idea B is published as such.** GPTAQ, QEP and Qronos all minimise |W Xfp - Q X|^2. Qronos goes to 1.58 bits.
- **A and B together are published too**: SalQ-VLM minimises |(dW X - r) G|^2 with r = W Xfp - W X and G a token weight (from gradients).
- What remains is narrow: how the weight or the correction strength is *chosen* (section 3).

## 1. Table

### 1a. The papers asked for

| paper | arXiv, first version | objective | where the weight or target comes from | calibration | modules | headline as stated | code | read |
|---|---|---|---|---|---|---|---|---|
| aespa | 2402.08958, 2024-02-14 | value: min E\|dWv X A^T\|^2, so Hv = 2 E[X A^T A X^T]. query: \|K dWq X\|^2. key: \|Q dWk X\|^2. Others: plain \|dW X\|^2 | the attention matrix itself, from rebuilding the attention output. For q and k the softmax Jacobian is dropped through an upper bound, so k keeps the plain token sum XX^T on the input side | not stated in the passages I read | q, k, v get the new objective | 2 bits, OPT-125M, WikiText-2 perplexity 160.7 (AdaRound) to 69.2. Hv alone in Z-Fold, 3 bits, LLaMA-7B: 6.756 to 6.529 | announced, github SamsungLabs/aespa | full text |
| BoA | 2406.13474, 2024-06-19 | GPTQ solver on Kronecker Hessians. v: X A^T A X^T (x) Wout^T Wout. k: XX^T (x) Q^T Q. q: XX^T (x) K^T K | same source as aespa, no backpropagation. The exact k Hessian (its eq. 8) does weight tokens through the softmax Jacobian, then is dropped for memory (over 400 GB on OPT-125M) | TurboBoA says BoA does not account for error from earlier layers | q, k, v | 2 bits, LLaMA2-7B after rotation: zero-shot accuracy 12 points above QuaRot-GPTQ | announced, github SamsungLabs/BoA | full text |
| **RSQ** | 2503.01820, 2025-03-03 | min sum_i \|r_i (W x_i - Q x_i)\|^2, H = 2 X R^2 X^T | **attention received**: r_j = sum over heads and readers of A[m,i,j], mapped linearly to [0.01, 1]. Also tried: first N tokens, first and last N, token frequency, activation norm, activation change, token similarity. Attention received won | true sequential in the released code (k,v,q, then later groups, re-run on quantized weights); target is W X, so no Idea B | all linear layers, same r within a block (they report that sharing works better) | 3 bits, LLaMA3-8B-Instruct, 10-task mean: QuaRot 63.8, RSQ 65.4. 2 bits: perplexity 22.7 to 16.3, accuracy 35.3 to 40.6. 2 bits with E8P: 24.7 to 20.1, 42.5 to 44.3 | yes, github ylsung/rsq | full text and GPTQ code |
| GuidedQuant | 2505.07004, 2025-05-11 | min sum_ij (dL/dZ_ij)^2 (Z_ij - Zhat_ij)^2, H_j = X^T Diag(dL/dz_j)^2 X, averaged over a few groups of outputs | gradient of the end loss, one backward pass | layers treated as independent, Hessians computed once and cached | all linear layers | Llama-2-7B, 2.00 bits, QTIP: perplexity 6.82 to 6.11 | yes, github snu-mllab/GuidedQuant | full text |
| **GPTAQ** | 2504.02692, 2025-04-03 | min \|(W + dW) X - W Xfp\|^2 | target = clean output, input = damaged | sequential | all linear layers, language and vision | 2-bit weights only: perplexity about 50 % below GPTQ. LLaMA3-70B 4/4: 9.44 to 6.93 | yes, github Intelligent-Computing-Lab-Yale/GPTAQ | full text |
| **Qronos** | 2505.11695, 2025-05-16 | min \|X_fp W - X Q\|^2 (their layout), alternating correction and diffusion | same target, better solver | sequential, two forward passes | linear layers | Llama3-8B WikiText-2: 2 bits OPTQ 10.4, GPTAQ 9.6, Qronos 9.3. **1.58 bits**: 43.3, 35.3, 18.0 | yes, in a Brevitas fork | full text |
| **QEP** (exists under that name) | 2504.09629, 2025-04-13 | min \|W Xfp - Q X\|^2, solved as W* = W + a_l W (Xfp - X) X^T H^-1, then any PTQ on W* | clean output. Strength a_l in [0,1] per layer, fixed at 1/2 (0 for the MLP of Llama-2-70B) | sequential | all linear layers | GPTQ 4 bits Llama-2-7B 6.083 to 5.933. 2 bits per channel is mixed: 70B 107 to 52, but 13B 1301 to 2782 | yes, github FujitsuResearch/qep | full text |

### 1b. The two ids to check

| id | what it is | quantizer proposed? |
|---|---|---|
| 2608.08188 (2026-08-08), signal-noise view of degradation | decomposition: R_(l+1) = G_l R_l + Q_l + D_l, then the reduced form without the cross term D_l | **No, decomposition only.** It *suggests* that objectives should favour errors that persist across layers and that precision should go to layers whose errors accumulate. It tests neither. Full text of method and discussion read |
| 2607.14630 (2026-07-16), cross-layer error compensation | e_(l+1) = A_l e_l + q_l, exact with a finite difference; trains all codes and scales jointly with AdamW on \|e_L\|^2 / \|h_L\|^2 | **Yes.** Joint optimisation with gradients, not a GPTQ solver. Qwen2.5-1.5B, 1.125 bits: perplexity ratio 9.56 against about 1400 for layer-local reconstruction. The text mentions a pending patent. It says it does not compare with QEP or tuned GPTQ. Full text read |

### 1c. Others found that matter here

| work | id, date | objective or finding | relevance | read |
|---|---|---|---|---|
| **Start token study** (repository "sink-in-the-hessian"; its README calls the paper "The First Token Matters") | not found on arXiv; repository created 2026-12-09 | H = H_body + a n s s^T, where s is the sink row, with a = 0, 1/4, 1/2, 1, 2, 4. 4 bits, Llama-3.2-1B, damage D: 17.25 at a = 0, 11.47, 11.24, 11.20 at a = 1, 10.74, 10.74 at a = 4. A random row of the same norm recovers nothing here, at most 15 % on two other models. Qwen3-1.7B: 18.99 at a = 0, 8.52 at a = 1 | **closest to the lab's position-0 result.** Most of the gain comes from having the row at all; weight above 1 adds about 0.5 point. Not true sequential inside a block, but later blocks see quantized inputs | README, index, result files; no paper text |
| **GPTQModel attention_sink weight** | PR 9972, merged 2026-12-16 | H = 2 X^T diag(r) X / n, r = w on sink tokens, 1 elsewhere; cites RSQ. A sister option deletes those rows; another caps their norm | up-weighting the sink is a released-tool feature. The documentation tables measure deletion, not weighting: deletion helps some Llama 3 models and hurts others. On Qwen3-0.6B, dropping the first text token moves perplexity 31.1 to 36.3 (issue 4459) | PR, docs, issues |
| llm-compressor token masking | PR 3365, merged 2026-11-20 | 0/1 token weights in the GPTQ Hessian. Masking the first 5 tokens (1 % of tokens), 3 bits, Llama-3-8B-Instruct: GSM8K 0.613 to 0.384; restoring position 0 recovers it | independent confirmation that position 0 matters | PR text |
| **SalQ-VLM** (v1 known as VLMQ) | 2508.03351, 2025-08 | \|(dW X - r) G\|^2, r = W Xfp - W X | **A + B in one objective.** G from block-level gradients. It tested attention-score weights: they did *worse* than uniform (68.29 and 67.07 against 69.03; gradient 69.70, 3 bits, Qwen2-VL-7B) | parts |
| SAQ-GPTQ ("Activation sensitivity") | 2601.11663, 2026-01 | H_D = X^T D X / n, D_tt = \|gradient at token t\|^2; bound on drift through depth | same H as Idea A, gradient weights. Simulations only. It argues sinks have near-zero gradient, so it would *down*-weight them, the opposite of the lab's result | parts |
| TurboBoA | 2602.04929, 2026-02 | \|G dW X + G W (X - Xfp)\|^2 inside BoA | Idea B at the attention output, with attention-aware v Hessian | parts |
| ResComp | 2604.07955, 2026-04 | min \|w X - w0 Xfp\|^2 at every step of the solver | fixes the GPTAQ target inside a layer | parts |
| **MARR** | 2605.17997, 2026-05 | \|dW X - a_m r\|^2, one a_m per module found by a feedback loop | per-module strength of Idea B, by search | parts |
| CMPQ | 2611.39190, 2026-11 | H + lambda (X - Xfp)(X - Xfp)^T | uses the inherited error to reshape H rather than to correct the target | parts |
| G2PTQ | 2609.31009, 2026-09 | block output error, KL at the last block, gradient and Hessian refreshed at each block, target = clean model | block-level form of Idea B with gradients; has a true sequential variant. 2-bit KL 0.90 against 1.83 for GPTAQ | parts |
| OAC | 2405.15025, 2024-05 | cross-entropy Hessian per layer in the OBS solver | loss-weighted H at 2 bits and binary | parts |
| YAQA | 2505.22988, 2025-05 | Kronecker Hessian of the KL at the output | strongest end-to-end baseline; about 30 % less KL than GPTQ/LDLQ | parts |
| REAL-Q | 2609.00049, 2026-09 | Fisher-weighted block loss, gradient descent between column blocks | up to about 49 % less KL than globally guided methods (4-bit weights) | parts |
| ShamAN-Q | 2609.38521, 2026-09 | Fisher-weighted reconstruction, refreshed layer by layer on the partly quantized model | loss-weighted objective at about 0.8 to 1 bit, on Qwen3-0.6B, 1.7B, 4B | abstract |
| Error feedback revisited | 2610.18139, 2026-10 | GPTQ-like feedback under a Jacobian metric mixed with the local covariance (factor alpha) | uses downstream propagation, but by gradients, with alpha searched. It warns that the optimum of the trace need not help | parts |
| MaCa | 2602.07465, 2026-02 | each sequence normalised by its length, several lengths mixed | implicit position weighting: +8.7 points at 2 bits g128, Qwen3-8B | parts |
| **"Why Does PTQ Work?"** | 2609.11716, 2026-09 | \|e_l\|^2 - \|e_(l-1)\|^2 = \|du\|^2 + 2<e_(l-1), du>, and a relative form | new error opposes inherited error; the cross term cancels 50.2 % of the added error on Qwen3-32B. **Overlaps the lab's propagation law, not only this question.** No quantizer; it lists using this to improve PTQ as open | parts |
| IntactKV | 2403.01241, 2024-03 | keep the KV of the first tokens lossless | sink handled at inference, not in H | parts |
| SinkRound | 2612.21533, 2026-12 | learned rounding of the sink activations after GPTQ | sink handled in activations; weights untouched | parts |
| BiSup | 2405.15346, 2024-05 | tuning against vertical error, high precision KV for the prompt | same concern, different tool | abstract |

## 2. Verdicts

### Idea A: **published as such**
- Nearest: RSQ. Same objective, same solver, and weights equal to attention received.
- Differences from the lab's version, all small:
  1. RSQ shares one weight per token across all layers of a block. Its paper says this worked better than separate weights. Its released code has an option that applies the weights to named modules only, so "k and v only" is one flag away.
  2. RSQ squeezes attention into [0.01, 1]. The paper then squares the weight; the released code multiplies inputs by its square root (unless an option squares it). A reproduction must say which one it uses.
  3. RSQ sums attention, sum_i A_ij. The attention-output derivation (aespa, BoA) gives X A^T A X^T for v, whose diagonal part is sum_i A_ij^2 and which also has cross-token terms. For v this is the principled form, and it is published.
- "Up-weight position 0" alone is also public (GPTQModel option, start token study).
- The lab's factor of about 3 is one model, one seed, independent calibration. The public dose response suggests a check first: is the gain from *weighting* the row or from *having* a stable first row at all?
- Contrary evidence to face: SalQ-VLM found attention weights worse than uniform; SAQ argues for down-weighting sinks; deleting the sink helps some Llama 3 models.

### Idea B: **published as such**
- Matching Q x' (damaged input) to W x (clean output): GPTAQ, QEP and Qronos, all spring 2025. ResComp, MARR and TurboBoA refine it.
- The general form |T_k(d_k) + E_k(h_k + d_k)|^2: **published in a close form.** 2607.14630 has the same recursion and minimises the final error, by joint gradient training. G2PTQ matches the clean block output from damaged inputs, by gradients. TurboBoA does it at the attention output without backpropagation. I found no backpropagation-free solver for a whole block.

## 3. What is left open

1. **Choosing the correction strength from a law.** QEP uses 1/2 and leaves adaptive tuning as future work; MARR searches with a feedback loop; TurboBoA tries three values. Predicting a_l from measured gain and memory of the error, without assembling the model, was *not found in my search* (that QEP, MARR and TurboBoA do not do it: *verified by reading*).
2. **Choosing token or layer weights from a propagation law.** The two papers that own the recursion stop at diagnosis (*verified by reading*). Methods that use downstream sensitivity get it from gradients. A gradient-free weight from measured per-token gain and memory: *not found in my search*.
3. **The key projection.** aespa and BoA derive a token-dependent k Hessian, then drop it for memory; k falls back to XX^T on the input side (*verified by reading*). A cheap per-token version of that term, compared with RSQ's plain attention sum, was *not found in my search*. For v the equivalent is taken.
4. **Attention-received weights below 2 bits.** RSQ stops at 2 bits (*verified by reading*). Below that I found gradient weights (OAC, ShamAN-Q) and Idea B (Qronos at 1.58), not attention weights: *not found in my search*. This is a new regime, not a new method.
5. **Does token weighting survive Idea B?** SalQ-VLM combines them with gradient weights on vision-language models. RSQ weights over GPTAQ, QEP or Qronos on text models, with a 2 x 2 factorial, was *not found in my search*. GPTQModel's sink weight explicitly refuses GPTAQ (*verified by reading*).
6. **Why position 0.** Conflicting public results (keep, delete, cap, up-weight) have no predictive rule: the start token study records failed geometric predictors (*verified by reading its repository index*). A law that predicts the sign per model would be new.

**Not open, contrary to the examples in the request:** weighting by attention received; testing token weights with sequential calibration (RSQ does); Idea B below 2 bits (Qronos does).

## 4. Baselines a reviewer would demand

1. GPTQ, true sequential, same rotation, codebook, damping and tokens. Independent calibration alone will not convince.
2. **RSQ, attention received, all layers**: the mandatory control arm. State r or r^2. Add its first-N heuristic, which is nearly free.
3. **Sink row only**: weights 0, 1, 2, 4 on position 0, plus a random row of equal norm.
4. **v with X A^T A X^T** (aespa / BoA).
5. One gradient weighting: GuidedQuant, or the scalar form X^T D X.
6. For Idea B: GPTAQ or QEP, and Qronos below 2 bits. Report the correction strength, with 0, 1/2 and 1 as fixed arms and MARR if strength is the claim.
7. Both together: weighted H plus clean target.
8. YAQA or G2PTQ as the end-to-end reference, if the claim is quality rather than mechanism.
9. At least three calibration seeds and several models, some with a start token and some without (Qwen adds none by default). Score both KL and perplexity, with and without the start token in the evaluation windows: the start token study reports that standard WikiText-2 windows can rank the arms wrongly.

## 5. Sources

### Read (arXiv HTML, https://arxiv.org/html/ID)
- Full text of method and main results: 2402.08958, 2406.13474, 2503.01820, 2505.07004, 2504.02692, 2505.11695, 2504.09629, 2607.14630, 2608.08188
- Parts: 2508.03351, 2601.11663, 2602.04929, 2604.07955, 2605.17997, 2611.39190, 2609.31009, 2405.15025, 2505.22988, 2609.00049, 2610.18139, 2602.07465, 2609.11716, 2403.01241, 2612.21533, 2610.40345 (Fisher-guided framework, gradient weights)
- Abstract only, or abstract plus a keyword search: 2609.38521, 2405.15346, 2602.02538 (future-layer activations choose scales), 2507.11017 (first-order term in GPTQ), 2609.23585 (sink heads after 4 bits), 2606.02288 (spike-free activations), 2612.37417 (codebook refit on top of QEP), 2608.09595 (cross-block schedule), 2609.00224 (ternary, column-order decay), 2609.09240, 2607.21076, 2612.29854, 2512.21651, 2607.23390, 2611.10649

### Read (other)
- https://github.com/mahathirmoon/sink-in-the-hessian : README.md, PAPER_TO_CODE.md, experiments_and_analysis/README.md, x6_analysis.json, analysis_sink_benefit_vs_saturation_cost.txt, gpu_code/README.md and parts of make_x6.py
- https://github.com/ModelCloud/GPTQModel : pull 9972, pull 4610, issues 4393, 4459, 6498, docs/calibration-attention-sinks.md, docs/quantization-guide.md
- https://github.com/vllm-project/llm-compressor/pull/3365
- https://github.com/ylsung/rsq : fake_quant/gptq_utils.py and input_weighting_module.py (parts)
- arXiv API searches and web searches

### Fetched but not used
- 2312.07950 (CBQ), 2410.01866, 2508.04853, 2505.11739, 2612.23758 (diffusion), 2612.26652, 2609.30820

### Not reached
- The paper behind the start token repository: no arXiv entry under that title. Its numbers above come from result files, not from a paper.
- 2605.00140 (ARHQ) and 2508.04257 (KVSink): seen in search results only, not read.

### Limits of the search
arXiv keyword search on abstracts plus web search, in one short session. Every "not found" is absence of evidence. Repeat the search on items 1, 2 and 3 of section 3 before writing a novelty claim.
