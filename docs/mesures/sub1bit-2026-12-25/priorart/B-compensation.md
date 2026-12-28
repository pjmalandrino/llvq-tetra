**Q1 target, published.** Clean OUTPUT of the layer on clean inputs (local): GPTAQ, QEP, Qronos, CoreQ (2602.05902), OJBKQ, ResComp, MARR. TurboBoA uses the same mismatch weighted by attention. Clean residual STREAM through the skip path: LoaQ (2509.06297, output projections only, optionally after RMSNorm); restated by LPCD (2512.01546) and OneComp (2603.28845). BoA and aespa: no inherited error in the passages read.
**Q2 strength, published.** Fixed: GPTAQ (0.25 in the code, absent from the paper), QEP (1/2), OJBKQ. Grid: LoaQ, LPCD, TurboBoA (3 values). Feedback loop by module: MARR. **Closed form by layer: CoreQ v2/v3 (May and Nov 2026, NeurIPS 2026)**, and SAES-SVD (ICLR 2026) for low-rank compression.
**Q2 share, published. This is the main collision.** CoreQ's coefficient IS the fraction of the inherited mismatch energy that the layer's weights can reproduce (a regression R2). It is computed per layer before that layer is rounded, and plotted by layer type and depth: near 1 in the first blocks, then lower plateaus.
**Q2 limit.** CoreQ needs the ACTUAL perturbed activations of the quantized prefix. Predicting the strength or the share from the clean model and the compression choice alone, before running the prefix: not found in 5 queries. A closed-form strength or share for the STREAM target: not found in 2 queries.
**Q3 list, published for scalar grids.** K-CoreQ: K-best beam, scored on the inherited-error target. OJBKQ (2602.08376): K randomized candidates plus the greedy one, selected on an interpolated clean/runtime target.
**Q3 vector or lattice quantizer.** AQLM has a beam over codewords, but its written objective has no clean-versus-perturbed mismatch. A list of vector or lattice points re-ranked with the inherited error: not found in 3 queries.
**Q4 why full strength hurts, published.** (a) Overfitting of the finite calibration set: QEP (argued), CoreQ (theorem on an idealized case, plus held-out curves). (b) Bias of the local MSE as a proxy of the task loss, growing with the residual: MARR (upper bound). (c) A layer has limited reach, so an excessive correction cannot be absorbed: LoaQ (argued, for the stream term). (d) Loss of low-rank structure: SAES-SVD.
**Q4 rule, published.** CoreQ: shrink when the unreachable part is large; its theorem gives signal/(signal + estimation noise), but the formula it runs replaces the noise by the unreachable energy, a heuristic. No paper read tests its rule against a per-layer oracle strength in end-to-end quality.
**Q4 gap.** A rule for when the LOCAL target is too strong because the skip path carries the error past the layer: not found in 4 queries. LoaQ criticizes the local target for the opposite reason: it leaves the skip-path error uncorrected.
**Basis.** 14 web searches, 20 relevant papers opened in arXiv HTML (12 of them read through their main text or method, the others in part: see each section), 28 December 2026. "Not found" means not found in that many queries, not absent.

# Prior art B: compensation of the inherited error in post-training quantization

How to read this file.

- Notation: `X` clean input, `Xq` input produced by the quantized prefix, `W` clean weight, `Q` quantized weight, `D = W(X - Xq)` the inherited mismatch at the layer output, `h` / `hq` clean and perturbed residual stream.
- Reading tool: the arXiv HTML text, extracted verbatim in a browser. No model summary stands between the paper and this file, except where stated (GitHub, search results).
- "Full" means the whole main text and the appendix parts that touch the four questions. Long result tables were cut by the extraction, and figures were not viewed.
- **Deviation from the brief.** You asked for a short quote per decisive statement. My copyright rule allows one short quote from fetched papers, so there is one, under CoreQ. Every other statement is paraphrased with its section, equation or table, so that a quote can be taken from the source.

## Corrections to what the brief said

| said | found |
|---|---|
| QEP: 1/2 by default, learning left to future work, NeurIPS 2025 | Confirmed on all three. Exception: strength 0 for the MLP layers of Llama-2-70B |
| LoaQ: corrects the stream, strengths by grid | Confirmed. Two strengths: 0.4 on the layer mismatch, 0.15 on the stream term |
| MARR searches the strength | A feedback loop, not a grid: a PID controller with at most 3 steps per module. A 41-point grid is only its ablation |
| 2602.05902: beam on a shifted target, closed form, scalar grids | True, but it changed a lot between versions (see below). It is now "CoreQ", NeurIPS 2026 |
| its table 7: accuracy against strength, Llama-3-8B, 3 bits | True of **v1 only**. In v3, table 7 is a run-time profile; the sweep is table 6 (Llama-2-7B) and figure 6 |

## CoreQ, arXiv 2602.05902 (closest paper; read this one yourself)

"CoreQ: Mismatch-Corrected Successive Rounding for LLM Quantization". v1 5 Feb 2026 under the title "Regularized Calibration with Successive Rounding for Post-Training Quantization", v2 8 May 2026, v3 18 Nov 2026. NeurIPS 2026 (journal reference on arXiv). **v3 read in full; v1 and v2 read in part (strength section, table 7 of v1).**

1. **Target.** Local. The target is `W Xq + alpha D`, between the GPTQ target (alpha 0) and the GPTAQ target (alpha 1). No skip path.
2. **Strength.** Closed form per layer. `D` is projected on what a change of `W` can produce on `Xq`: `D = s + eta`, with `s = D Xq^T (Xq Xq^T)^-1 Xq` and `eta` orthogonal. Then `alpha = |s|^2 / (|s|^2 + |eta|^2)` (Eq. 7). Appendix A.2 reads it as the fraction of the observed mismatch energy that lies in the reachable space.
   - By depth (App. C.1, Fig. 2): near 1 in the early blocks, then a steady level per layer type. The attention output projection is highest, about 0.4 to 0.6. The value projection is said to be less well represented by one linear correction. The order holds across four LLaMA models, 7B to 70B, at 3 bits. Their explanation: with depth, the error goes through attention, MLP, normalization and residual connections, and becomes less linearly explainable.
   - By setting (Table 9, rotated Llama-2-7B, 4-bit weights): mean alpha 0.218 with 16-bit activations, 0.191 with 4-bit activations, 0.185 with 4-bit activations and KV.
   - **When it is known.** It needs `Xq`, hence the prefix already quantized. It is known before the layer is rounded, not before the pipeline runs. It is measured, not predicted from masks, bit widths or clean activations.
   - **v1 differs.** Its main rule draws alpha at random per calibration sequence, at most 1/2. Its closed form is another formula: it depends on the rounded weight and is used for the NEXT module. The reachable-share formula appears in v2, so date it 8 May 2026.
3. **List.** Yes. K-CoreQ keeps the K best partial roundings of each row, expands each over all grid levels, and scores on the shifted target (Eq. 11, Alg. 3), K = 4 or 8. Scalar grids only. It cites AQLM, QuIP# and GPTVQ as a separate vector family with beam search over codewords, and does not combine the two.
4. **Why full strength hurts.** Theorem 3.1: with an unbiased estimate of the correction, the expected excess risk is `(1-a)^2 mu^2 + a^2 sigma^2`, so the best strength is `mu^2/(mu^2+sigma^2)`, below 1 as soon as calibration is finite. Appendix C.1: on the calibration set, a larger alpha lowers the activation error; on held-out data 0.5 is as good or better, and the gap widens with depth. The authors' one-line version: "aggressive correction overfits to calibration-specific mismatch patterns".

| strength, 3 bits | v3 Table 6: Llama-2-7B per channel, WikiText-2 ppl (K=1) | v1 Table 7: Llama-3-8B, ppl | v1 Table 7: Llama-3-8B, zero-shot accuracy |
|---|---|---|---|
| 0 | 9.36 | 12.85 | 65.78 |
| 0.25 | 8.91 | 9.49 | 69.53 |
| 0.5 | 8.94 | 8.48 | 70.53 |
| 0.75 | 9.80 | 8.94 | 68.26 |
| 1 | 10.40 | 11.98 | 55.52 |
| closed form per layer | 8.41 (7.97 with K=8) | - | - |

**Weak points, my reading.**

- The theorem's `sigma^2` is an estimation noise. The implemented `|eta|^2` is the unreachable energy. They are different quantities, and the paper says the penalty stands in for the noise it cannot observe.
- `eta` is orthogonal to everything the layer can do, so for a given strength it does not change the best weight. On calibration data alone the paper's own criterion prefers strength 1 (App. A.2). The shrinkage therefore comes from the added penalty.
- By construction, the theorem's best strength tends to 1 with unlimited calibration data. The implemented one does not, if part of the mismatch stays unreachable.
- I found no comparison of the closed form with the best strength found layer by layer. The comparison is against uniform strengths. MARR, a competitor, reports CoreQ as best in several settings and beaten in others.

## GPTAQ, arXiv 2504.02692

"GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration". ICML 2025, v3 13 May 2025. **Read in full** (the last derivations of the appendix skimmed).

1. Local: `|Q Xq - W X|` (Eq. 4).
2. Full strength in the paper. No coefficient appears in the text. **In the code the correction is multiplied by `alpha`, default 0.25** (`fake_quant/gptaq_utils.py`, `fasterquant`; read through WebFetch, whose small model extracted the lines). The code comment presents it as a scaling. LoaQ (Section 3.3) says that the published formula without it is worse than GPTQ, and that this is why the parameter exists.
3. No list; greedy, column by column. Scalar grid.
4. Not discussed. Table 5 (4 bits, Llama-3-8B) shows that the inherited-error term alone gives perplexity 7.97, against 7.80 for GPTQ and 7.36 for both.

## QEP, arXiv 2504.09629

"Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization". NeurIPS 2025, v3 13 Jan 2026. **v3 read in full, except the appendix D tables.**

1. Local (Eq. 5), turned into a corrected weight `W + alpha W (X - Xq) Xq^T H^-1` handed to any base quantizer (Eq. 10).
2. Fixed at 1/2 (Section 6). Zero for the Llama-2-70B MLP layers, for cost and as a regularizer. Tuning, adaptive and automatic strategies are left to future work (Section 5.3 and Limitations). I found no sweep of the strength in the paper.
3. No list. Base quantizers RTN, GPTQ, AWQ, QuIP.
4. Overfitting: a small or unrepresentative calibration set, or layers with many parameters such as the MLP (Section 5.3). Proposition 5.3 links the strength to a ridge penalty that keeps the weight near the original one: strength 1 is no penalty, strength 0 an infinite one. No rule gives the right value.
   - Tension inside the paper: Proposition 5.4 states that the output error decreases as each strength goes to 1. That statement is about calibration data and first-order bounds, so it cannot justify the 1/2.

## Qronos, arXiv 2505.11695

"Qronos: Correcting the Past by Shaping the Future... in Post-Training Quantization". v3 17 Feb 2026. No venue on arXiv. **Main text read in full; appendices searched by keyword.**

1. Local: `|X W - Xq Q|` (Eq. 2), reached by a first corrected step then ordinary GPTQ-like steps (Theorem 3.1).
2. Full strength, no coefficient. **But the perturbed input is reset to the clean one at the start of each block** (Section 4, Baselines). It is applied to GPFQ, GPTAQ and Qronos alike. So the runs correct only the error born inside the current block, not the error inherited from previous blocks.
3. No list, scalar grid. The conclusion names vector quantization as a possible extension.
4. Not explained by Qronos. LoaQ (App. A.1) says that without the reset Qronos is worse than GPTQ. Read as evidence, the block reset is a truncation of the correction adopted because the full one hurts.

## LoaQ, arXiv 2509.06297

"LoaQ: Layer-wise Output Approximation Quantization". v1 8 Sep 2025, v2 27 Jan 2026, marked under review. **v2 read in full; v1 searched for the grid.**

1. **Stream, with the skip path.** Input projections (q, k, v, gate, up): local target. Output projections (o, down): match `h + output` of the sub-block (Eq. 11), then the same after RMSNorm with the scale frozen (Eq. 13 and 14).
2. Two global strengths by grid: alpha for the layer mismatch, 0 to 1 by 0.1; beta for the stream term, 0 to 0.5 by 0.05 in v2 (0 to 1 in v1). Chosen: alpha 0.4, beta 0.15 (App. B.2). v1 says the grid ran on Llama-3.2-1B and Qwen3-1.7B, then was transferred. Nothing by depth.
3. No list. Scalar grid, LDLQ solver.
4. Yes, in words (Section 4.4): one linear layer can only correct within a limited range, the hidden-state gap is often large, and then no weight brings the output close. This is a reach argument, not an overfitting argument. No formula follows. Figure 3 shows an interior optimum in alpha.

Note for our use: the stream term gets the smaller strength, 0.15 against 0.4. That is a published hint that the share a layer can repair of the STREAM error is small. The paper does not measure that share.

## MARR, arXiv 2605.17997

"MARR: Module-Adaptive Residual Reconstruction for Low-Bit Post-Training Quantization". v1 18 May 2026, v2 7 Nov 2026, no venue. **v2 read in full; v1 in part.**

1. Local, scaled: `|dW Xq - alpha r|` with `r = W(X - Xq)` (Eq. 9).
2. One strength per module, by a PID feedback on the module output discrepancy, 3 steps at most, each requiring a reconstruction (Section IV-C). Start value 0.25 in v2, 1.0 in v1. The feedback is a cosine distance in v2, an MSE in v1. The authors call an analytic solution difficult because rounding is discrete. So the strength is found by running the correction, not predicted.
3. No list, scalar grids.
4. Yes, a second explanation (Section III-C, Eq. 7 and 8): the local MSE replaces the task-loss Hessian by a constant diagonal. The gap between the two contains terms linear and quadratic in the inherited residual, so a stronger correction can increase the proxy error. It is an upper bound by triangle inequality. It proves neither that the error grows nor where the best strength is.
   - Table V, 2-bit weights and 4-bit activations, WikiText-2: Llama-3-8B gives 19.33 at 0.25, 20.12 at 0.5, 26.36 at 1, 173 at 1.5. Llama-2-7B is best at 0.5. The best fixed strength depends on the model.
   - Negative result to keep: on Llama-3-70B the module-wise strength is worse than GPTAQ (275.64 against 30.88 at 2 bits, Table IV). Minimizing the module's own output error does not always pick the right strength.

## TurboBoA, arXiv 2602.04929

"TurboBoA: Faster and Exact Attention-aware Quantization without Backpropagation". ICLR 2026. **Main text read in full; appendix searched by keyword.**

1. Local, weighted by the attention context: `G Q Xq - G W X` (Eq. 6 and 7). For q, k, v projections.
2. A coefficient tried at 0.05, 0.125 and 0.25, best kept for each model (Section 4.1).
3. No list. Scalar grid with scale refinement.
4. One sentence: the coefficient avoids over-adjustment to accumulated distortions and numerical instability. No rule. All three values tried are at or below 0.25.

## BoA (2406.13474, ICML 2025) and aespa (2402.08958, NeurIPS 2024)

**Searched by keyword only, not read in full.** BoA optimizes the attention reconstruction error of the current layer. TurboBoA states that BoA does not account for the error of previously quantized layers. In aespa I found no passage about inherited error, strength, or a candidate list. Nothing for the four questions.

## Added papers

### OJBKQ, arXiv 2602.08376 (question 3)

"OJBKQ: Objective-Joint Babai-Klein Quantization". 9 Feb 2026, no venue. **Read in full, except the last algorithms.**

1. Local, interpolated between the clean output and the runtime output by `mu`, plus a pull toward the original weight `lambda` (Eq. 6 and 7).
2. Global constants: (0.6, 0.6) at 3 bits, (0.1, 0.2) at 4 bits. Here `mu` = 1 means NO correction, so the strength is `1 - mu`: 0.4 at 3 bits, 0.9 at 4 bits. Layer-wise values are future work. Figure 3 reports a U shape in `mu`.
3. **Yes.** K independent randomized roundings (Klein) plus the greedy one, K = 5, and the lowest score on the target above is kept. Lattice vocabulary, but the quantizer is a scalar grid: the lattice is the one spanned by the calibration data.
4. No mechanism.

### SAES-SVD, arXiv 2602.03051 (questions 2 and 4, low rank, not quantization)

"SAES-SVD: Self-Adaptive Suppression of Accumulated and Local Errors for SVD-based LLM Compression". ICLR 2026, 3 Feb 2026. **Method read in full; the rest by keyword.**

- Same interpolated local target, with the strength `beta` chosen per layer in closed form (a quadratic equation, Eq. 14 to 19). The criterion is the share of energy kept in the top singular values, that is, compressibility of the corrected target, not reachability.
- The closest thing found to a strength derived from the COMPRESSOR. It answers how strongly the target can move before it stops being compressible. The analogue for a sub-bit mask or a lattice code was not found.
- **Warning.** In Table 4 the free range [0, 1] is the worst line (perplexity 8.96, accuracy 58.47), and [0.25, 0.75] is best (7.37, 63.03). The closed form needs clamping. The authors suspect overfitting.

### LPCD, arXiv 2512.01546, and OneComp, arXiv 2603.28845 (question 1)

LPCD: "Unified Framework from Layer-Wise to Submodule Quantization", 1 Dec 2025. OneComp: "One-Line Revolution for Generative AI Model Compression", 30 Mar 2026. Both submitted by a QEP author. **Read in part.**

- LPCD writes the stream target of LoaQ with two strengths, meant for stability and against over-correction (Eq. 5 to 7). QEP and LoaQ are one step of its coordinate descent. Strengths by grid on small models, then transferred.
- OneComp compares local and local+stream on Llama-3-8B (Table 2). The stream term helps at 4 bits and at 3 bits by group (8.95 to 8.54). **It hurts at 3 bits per channel, the hardest setting (17.93 to 22.40).** The result is not explained in the passage I read.

### Cross-layer error compensation, arXiv 2607.14630

"Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching for Extreme Low-Bit Quantization of Large Language Models". 16 Jul 2026, single author, no venue. **Read in full.**

- Not a closed-form correction: gradient training of all layers together. Its state equation `e(l+1) = A(l) e(l) + q(l)` (Eq. 4) is inherited error propagated plus fresh error. Lemma 1 makes it exact when `A` is the finite difference of the QUANTIZED layer.
- It matters for any propagation law of that form: the decomposition is published, at 1.125 bits, and declared under a pending patent application. The paper does not predict `A` or a lost share; it trains through the recursion.

### ResComp, arXiv 2604.07955

"Rethinking Residual Errors in Compensation-based LLM Quantization". ICLR 2026. **Main text read in full.** Local target, no coefficient in the text. It adds a second residual, between the original weight and the weight already moved by compensation inside the layer. No answer to questions 2 to 4.

### Opened, little or no use

- RDQ, 2607.10137 (v3, 10 Sep 2026; v2 was withdrawn). Main text read. It calibrates AWQ scales on perturbed inputs; its target is `W Xq`, so it is not a compensation. It claims perplexity follows accumulated drift at r = 0.999. Its text contradicts its own tables (10.31 called worse than 14.09). Do not lean on it.
- AA-SVD, 2604.02119. By keyword. Local clean-output target at full strength for low rank, then block refinement by gradient.
- "When Can Depth Replace Precision?", 2607.23390. Opening and keywords only. It has a notion of reachable set, but for schedules of low-bit operations, not for repairing an inherited error.
- AQLM, 2401.06118. By keyword. Beam search over codewords, minimizing `|W X - Q X|` with the same `X` on both sides.
- ResCom, 2610.35955. By keyword. Activation-rounding residual, extra low-rank branch at inference. Another subject.

## What this leaves open, as far as the queries go

1. A strength or a repairable share predicted BEFORE the prefix is quantized, from clean statistics and the compression choice. CoreQ measures it on the fly.
2. The repairable share of the STREAM error, with the skip path. LoaQ tunes it by grid; CoreQ derives only the local one. Carrying the CoreQ projection to `h - hq` is a short step, so any claim should rest on what it predicts, not on the formula.
3. A list of vector or lattice points ranked with the inherited error. K-CoreQ and OJBKQ already do it for scalars, so the claim would be the quantizer, not the idea.
4. A test of any closed-form strength against a per-layer oracle.

A claim of the type "we derive the share of the inherited error a layer can compensate" is **not** new for the local target: CoreQ v2, May 2026.

## Queries

14 web searches: finding TurboBoA; closed-form strength and over-correction; SAES-SVD; beam or K-best with vector quantizers and upstream error; residual stream and share by depth; GPTAQ, overfitting and the 0.25; pruning with clean-target least squares; the GPTAQ alpha in GPTQModel; beam in AQLM/QuIP# with input mismatch; shrinkage, ridge and reachable subspace; stream target with closed form; K-best with lattice quantizers; correctable fraction as a projection; LPCD. Some queries served two questions.

## What I could not check

- **Figures.** None viewed. The depth profile of CoreQ (Fig. 2) comes from its text, so the exact curves and the MLP values are missing. Look at that figure before any comparison with ours.
- **Tables.** Long ones were cut by the extraction. The numbers above were all visible in the text.
- **BoA, aespa, AQLM, AA-SVD, LPCD, OneComp.** Partial reading. "Nothing found" there means no keyword hit.
- **Code.** Only one GPTAQ file, through a summarizing tool. CoreQ, LoaQ, QEP, Qronos and AQLM code not opened. The code may use a strength that the paper does not mention, as GPTAQ does. For AQLM, which inputs the code feeds each layer was not checked.
- **LoaQ's statements about GPTAQ and Qronos** (worse than GPTQ without the coefficient or the reset) are the word of a competitor, not reproduced here.
- **Peer reviews** (OpenReview) not read. Coverage of the second half of 2026 is only what these queries returned. Papers citing CoreQ were not listed one by one, and that is the next check to make.
