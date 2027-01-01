# READ: papers read for the literature pass (design2/C, 2026-12-26)

How I read: the arXiv HTML of each paper was fetched once, converted to plain text, and read by section with targeted
extraction of the method, the main tables and the ablation tables. "Full" = method section, main result table(s) and
every ablation table read. "Sections" = only the sections named; these do not count toward the 25. "Abstract" does not
count. Every number below is *reported* by its source and was read by me in the text unless it says "not verified".
Point numbers [n] refer to ../../FINDINGS.md.

Count: 24 entries "full" (LittleBit-2 is borderline: its method section was read only in part), 12 "sections",
1 repository README. Of the 24 full, 22 are in scopes 1 to 3. I fell short of 25 full by one (two if LittleBit-2 is
not counted); the "sections" entries are listed so the caller can see exactly what was and was not read.

---

## Scope 1: sub-1-bit and near-1-bit compression

### 1. NanoQuant, arXiv 2602.06694 (full)
Read: 3 (method, all steps), 4.1 to 4.5 (tables 2 to 8), appendices A to D (implementation, data budgets, calibration
data, latent dynamics, ADMM ablation), F (bit accounting).
Mechanism: each linear layer is diag(s1) U± V±ᵀ diag(s2); per block: (1) "TuneFP" trains the still-float weights of the
block to absorb upstream error, (2) ADMM factorisation under a diagonal K-FAC preconditioner, (3) STE tuning of the
latent factors and scales on block-output MSE; then KL distillation of scales only.
Numbers: Qwen3-0.6B 27.56 / 33.79 / 52.94 at 1.0 / 0.8 / 0.55 b/w, FP 12.66 (table 2). Component ablation on
Qwen3-8B (table 6): init only 206.03; + error mitigation 15.07; + latent refinement 15.00; both 13.58; + scale KD 12.47.
Data (table 9, Llama-2-7B 1 bit): block-stage samples 128 -> 512 at 128 model-stage samples: 10.35 -> 9.13 (-0.125 nat);
Qwen3-4B 0.26 M -> 1.05 M tokens: 14.29 -> 12.62 (table 7). Mixing C4 into calibration worsens WikiText-2 ppl and
improves C4 (table 10). Sign flips during STE: 0.47 % (k) to 6.82 % (gate) (D.3).
Cost: 3 stages x 8 epochs x 128 windows of 2,048 a block; 1 h 12 at 0.6B on one A100 (as reported by ShamAN-Q).
Transfers: partly. The scale-only KL stage and block MSE are already in the chantier. The data-budget table transfers
directly (the chantier's block stage overfits its 128 windows, [60, 63]).

### 2. ShamAN-Q, arXiv 2609.38521 (full)
Read: all sections 1 to 6, appendices A to E.
Mechanism: NanoQuant with a dense two-sided Kronecker metric (KL-Shampoo fit, token weights bounded), shrinkage, spectral
tempering of the metric to the power 1/2, fresh input statistic per layer, periodic refresh, and a NON-UNIFORM rank
allocation at bit parity (measured sensitivity probes x a depth prior that gives the last block 1.8 times the first).
Numbers: Qwen3-0.6B 22.96 / 27.51 / 38.80 at 0.973 / 0.773 / 0.527 b/w; NanoQuant rerun 29.21 (table 1). Attribution at
1.7B, uniform ranks (table 4): NKP untempered 19.21; + tempering 17.46; + fresh statistic 17.28; KL-Shampoo untempered
17.04; + tempering 16.72. Allocator at 0.6B: 2.5 ppl below uniform ranks (section 5.2). Appendix E, within noise:
feature (hidden-state) distillation, trainable norm weights, logit objective for the last blocks, distilling latents
in the KD stage. Per-rank middle scale: 3.5 to 5 ppl worse. One TuneFP round per shared-input group instead of seven:
+0.28 on a 4-block screen.
Cost: 1 h 59 at 0.6B on one A100; probe 707 s.
Transfers: yes for tempering and the allocator (both decoder-free); no for the binary format itself.

### 3. LittleBit, arXiv 2506.13771 (full)
Read: 3 (architecture, Dual-SVID, residual compensation), 4 (settings, table 1, 2), appendices B (ablations), E.
Mechanism: two low-rank binary paths (primary + residual), three scale vectors (row, column, latent), QAT with
KL on logits + 10 x intermediate MSE, SmoothSign backward.
Numbers: OPT-1.3B (FP 14.62): 20.33 / 21.32 / 23.35 / 28.30 / 53.76 at 1.0 / 0.8 / 0.55 / 0.3 / 0.1 b/w (table 1).
Residual path: -1.33 to -1.36 ppl at 0.55 to 1.0 b/w, +11.5 at 0.1 (table 5). SmoothSign vs STE: within 0.1 ppl above
0.3 b/w (table 6). Appendix E: in FP16 on Llama-7B, unstructured pruning (Wanda) against SVD at 25 % of parameters
kept: 1842.7 against 52.6.
Cost: QAT on WikiText-2 + C4, 5 epochs; 196 M tokens and 123.6 GPU-h for Llama-2-7B (NanoQuant table 4).
Transfers: partly. The two-term loss is the import; the residual path is a product, which F1 says loses to neurons.

### 4. LittleBit-2, arXiv 2603.00042 (full: 3, 4, 5.3, appendices D, F, G)
Mechanism: rotate the latent factors (joint orthogonal Procrustes, "Joint-ITQ") before binarisation so they sit near
hypercube vertices; same QAT protocol as LittleBit.
Numbers: Llama-3-8B ablation (table 3): tiny-rank FP16 59.44 at 0.1 bpp against 26.11 for LittleBit base; at 0.1 bpp
LittleBit 17.72 -> LittleBit-2 16.38 on one row of table 1 (model row not re-checked, not verified). A "spectral
break-even" condition for binary rank against FP rank.
Transfers: no as such (sign codes); the chantier's equal-pivot gauge [22] is the lattice analogue.

### 5. BTC-LLM, arXiv 2506.12040 (full: 4, 5, appendices C, D, I)
Mechanism: learned invertible transform (Kronecker affine + sign flips) on activations, ARB binarisation, then binary
vector codebook of v-bit sign patterns indexed with log2(c) bits (sub-1-bit by vector quantisation of signs).
Numbers: Llama-2-7B 6.07 / 6.60 / 11.02 at 0.9 / 0.8 / 0.7 b/w (FP 5.47, table 1); Qwen3-8B 13.12 at 0.8 (FP 9.72,
table 5). Transform ablation (table 3b): none 9.23, P 6.95, P + sign flips 6.60. Codebook length v=20 matches 1.11-bit.
Cost: PTQ, 128 windows, about 1 h.
Transfers: no for the codebook (table lookup decoder); partly for the learned transform (an online activation transform,
a decoder change). Worth noting: a 7B tolerates sign-pattern VQ; no small-model number.

### 6. OneBit, arXiv 2402.11295 (full: method, tables 1 to 4, A.5/A.6 ablation)
Mechanism: sign matrix with two FP16 vectors (value-sign decomposition), QAT by distillation.
Numbers: loss ablation on Llama-7B (1 bit): KD on logits alone 13.48; KD + hidden-state MSE (alpha 1) 10.19; alpha 10
10.38; adding attention-score alignment diverges (NaN).
Cost: 132 k self-generated sequences of 2,048, 50 epochs on 8 GPUs.
Transfers: partly. The hidden-state term is worth -0.28 nat in full-weight QAT; ShamAN-Q found feature distillation
within noise when only scales train. So it pays only with a long, full-latent stage.

### 7. BinaryMoS, arXiv 2406.12311 (sections: method 3, 4.2 to 4.3, main table)
Mechanism: four "scaling experts" mixed per token by a router; sign weights fixed.
Numbers: OPT-1.3B 18.09 at about 1 b/w (via LittleBit table 1). Does not count.

### 8. MDBF, arXiv 2512.24545 (full: 3, 4, 5, tables 2 and 3, appendix A)
Mechanism: double binary factorisation with l magnitude envelopes instead of one; closed-form envelope fit and ADMM.
Numbers: TinyLlama-1.1B ARC-E+PIQA mean at 1.25 b/w: 0.4945 (l=1) against 0.5049 (l=2) (table 2); at 1.00 b/w l=8
0.4557 against 0.4398. Small, monotone-ish gains from extra magnitude freedom at fixed bits.
Transfers: partly: more magnitude freedom per kept unit is cheap; the chantier already has row and column scales, and a
per-rank middle scale was measured worse by ShamAN-Q.

### 9. QTEA, arXiv 2609.00224 (full: 3, 4, appendix C)
Mechanism: ternary GPTQ base + FP8 sparse residual on 5 % salient columns (1:4) + column rescale inside GPTQ + "error
decay" damping of GPTQ feedback late in a block.
Numbers: Qwen3-0.6B 63.58 at 1.7 b/w (fig. 1/6 text). Ablations on Qwen3-14B / Llama-3-8B average zero-shot: pure
ternary 34.73 / 27.80 against 52.65 / 40.29 with the residual (table 4); without error decay -0.46 / -2.74 (table 7);
no rescale -2.02 / -2.80 (table 5).
Transfers: error decay yes, as is (a coder change only); sparse residual no (decoder).

### 10. GLVQ, arXiv 2510.20984 (full: 3, 4.3, 4.5, appendices D to I)
Mechanism: per-group learned lattice basis (Babai rounding), per-group mu-law companding, salience bit allocation
(N-1 / N / N+1 bits by group).
Numbers: Llama-2-7B 7.83 at 1.0 b/w, 7.01 at 1.5 (table 3). 2-bit ablations, Llama-1-13B: fixed lattice 5.89 against
learned 5.64; no companding 5.87; no bit allocation 5.79; greedy coordinate descent 5.92 against Babai 5.64.
Calibration 4 M tokens best, 100 k tokens 5.94 (table 11).
Transfers: partly. Learned basis and companding need a decoder change; salience allocation is the same family as D1.

### 11. PV-Tuning, arXiv 2405.14852 (sections: abstract, 3, table 2 rows at 1 bit)
Mechanism: alternate continuous (codebooks, scales) and discrete (codes) updates instead of STE.
Numbers: Llama-2-7B about 8.28 at 1.02 b/w with AQLM (as cited in GLVQ table 3). Does not count.

### 12. ParetoQ, arXiv 2502.02631 (sections: 2.1, 3.2, 5, A.6)
Mechanism: QAT recipe study. Best split of a training budget is about 90 % full-precision pretraining, 10 % QAT; ternary,
2 and 3 bits comparable on size-accuracy, binary worst.
Numbers: MobileLLM-600M ternary at 1.58 b/w reported 11.4 for FP 9.0 (from the earlier note, not verified in the
appendix table this pass). Does not count.

### 13. 1-Bit Wonder, arXiv 2602.15563 (sections: 2.2, 3.1, appendix C)
Mechanism: k-means QAT in pretraining; memory-matched scaling law.
Numbers: optimum precision under a memory budget depends on regime (appendix C.1, figure only). Does not count.

## Scope 2: pruning with recovery

### 14. Remove, Compensate, Fold or Factorize? FFN neuron pruning benchmark, arXiv 2612.05711 (full)
Mechanism: 28 methods, 6 models; a shared ridge least-squares refit of W_down after any selection.
Numbers: at 30 % of FFN neurons per layer, the refit lifts Magnitude by 6.5 to 24.6 zero-shot points and halves the
best-to-worst selector gap (15.1 -> 7.8 points); it changes the best compensating methods by at most 0.9 points.
Random + LS trails the best refitted selector by 2.7 to 8.3 points on 7-8B. Width alignment to 128 matters for speed.
Cost: 1,733 GPU-h for the benchmark.
Transfers: yes, and already in the chantier [F3, 146].

### 15. CORP, arXiv 2602.05243 (full: method, appendix B derivations, tables 6 to 13)
Mechanism: closed-form affine prediction of pruned MLP channels and QK dimensions from kept ones, folded into weights;
recoverability rho² per unit.
Numbers: OPT-1.3B at 30 %: 14.60 -> 19.36 (MLP), 18.53 (attention), 25.41 (both) (table 7). Ridge 1e-3 fixed.
Transfers: partly; the chantier tested folding [90 B] and found what deleted neurons carry is not linear in survivors.

### 16. SlimGPT, arXiv 2412.18110 (full: method, tables 1, 5, 6)
Mechanism: OBS-based structured pruning with grouped Cholesky; non-uniform "incremental pruning ratio" (prune less early,
more late, log-shaped).
Numbers: LLaMA-7B at about 50 %: log increase 38.83 ppl; linear increase 46.57; uniform 123.05; log decrease 380.69
(table 6). Grouped Cholesky off: +16.1 ppl.
Transfers: partly. The direction (more cut late) is the OPPOSITE of ShamAN-Q's depth prior and of the chantier's
finding that the last blocks create most of the loss [50]. The size of the effect says allocation along depth is a
first-order lever at high sparsity.

### 17. ZipLM, arXiv 2302.04089 (sections: method 3, table 1). Does not count.
Structured OBS with least-squares update of remaining weights; inference-aware search.

### 18. OSSCAR, arXiv 2403.12983 (sections: abstract, 3). Does not count.
Combinatorial local search for structured pruning with LS refit of the consumer layer.

### 19. Minitron, "Compact Language Models via Pruning and Knowledge Distillation", arXiv 2407.14679 (full: 2, 3,
best practices 1 to 10, tables 1, 10 to 18 text)
Mechanism: activation-based importance, width (neurons, heads, embedding) and depth pruning, distillation on logits.
Numbers: width beats depth after retraining with 1.8 B tokens (table 1, 10). Logit KL alone is best; intermediate-state
losses help only when depth is pruned a lot (best practice 6/7, table 18). Iterative importance gives no benefit after
retraining (table 14). Two-step prune-and-distill beats one-shot at 73 % reduction (best practice 8). Pruning + distil
beats training a 4B from scratch by 13.5 MMLU points at equal compute (table 11).
Transfers: partly; its distillation-target result is the most direct answer to scope 5.

### 20. Sheared LLaMA, arXiv 2310.06694 (sections: abstract, method, tables 1-2). Does not count.
Targeted structured pruning to a fixed shape plus 50 B tokens of continued pretraining with dynamic batch loading.

### 21. Shortened LLaMA, arXiv 2402.02834 (full: 3, tables 2 to 4)
Mechanism: depth pruning; compares retraining-free, LoRA and continued pretraining (CPT).
Numbers: below about 3.7 B of 7 B parameters kept, CPT is essential and LoRA "unsatisfactory" (table 3).
Transfers: as a warning: severe structural cuts need long training, not adapters.

### 22. The Fragility and Dynamics of LLM Pruning-Recovery Steps, arXiv 2610.15574 (full)
Numbers: instruction following falls first; matching the recovery loss to the pruning criterion gives no benefit
(table 2); stage order matters little.
Transfers: no direct mechanism; confirms F4 (recovery absorbs scale-type differences).

### 23. What Breaks and What Comes Back (depth-pruned small LMs), arXiv 2611.00877 (full)
Numbers: removing 2 of 16 blocks of Llama-3.2-1B-Instruct leaves function calling at 0 % and structured output at 6 %
(table 3); a planned healing budget does not beat uniform healing of the same total tokens once pilot tokens count.
Transfers: "heal longer" is the strong baseline: consistent with the budget curve of the chantier [62].

### 24. Compression Technique Interactions in Small LMs, arXiv 2611.00464 (full)
Numbers: 200 LoRA steps cut 50 %-pruned Qwen3-4B ppl from 148.2 to 43.2 (table 3); self-distillation and plain LoRA
equal within noise (table 4); NF4 + pruning collapsed in all 16 configurations.
Transfers: weak; magnitude pruning without refit, 4-bit.

### 25. DarwinLM, arXiv 2502.07780 (sections: method, table 1). Does not count.
Evolutionary search of non-uniform structured sparsity with short training of offspring; 10 B tokens beats Sheared's 50 B.

## Scope 3: joint pruning and quantisation, "fewer numbers at more bits"

### 26. DBW, Differentiable Bit-Widths, arXiv 2610.06026 (full: 1 to 3, appendices C, D.3, E)
Mechanism: SVD of each matrix; a learned integer width 0..5 per singular component under a block budget; 0 bits = pruned.
Numbers: Llama-2-7B, WikiText-2: 8.78 at 1.61 b/w (47 % pruned, 3.05 bits kept); 12.62 at 1.00 (65 % pruned, 2.86);
22.89 at 0.50 (82 % pruned, 2.82) (table 16). Uniform precision pattern at 1.61 b/w: 650.8 (table 7a). Per matrix
(table 18): q, k 1.78 to 1.89 bits kept with 87 to 92 % pruned; down 4.23 bits with 38.5 % pruned.
Cost: 4,096 windows of 2,048 (8.4 M tokens), block-wise training.
Transfers: yes, it is the published form of F1/F2 for SVD components. Its kept precision is about 3 bits, the chantier's
1.5 to 2 for neurons; the precision held almost constant from 1.61 to 0.50 b/w while the kept share fell from 53 to 18 %.

### 27. Joint Structural Pruning and Mixed-Precision Quantization (TOGA), arXiv 2606.07819 (full: method, table 1)
Numbers: at equal budget, free trade between sparsity and W/A precision beats fixed sparsity; operating points such
as 45 % sparsity + W3A3.
Transfers: partly; weight-activation, 3 bits and up.

### 28. Pruning vs Quantization: Which is Better?, arXiv 2307.02973 (full: 3, 6, 8)
Numbers: on Gaussian-like weights quantisation wins; pruning wins only at compression equivalent to 2 or 3 bits and
high kurtosis; combinations not studied.
Transfers: supports the regime of F1; nothing to import.

### 29. Half the Experts, All the Code, arXiv 2607.16721 (full: method, table 5)
Numbers: Qwen3.6-35B-A3B, about 13 GB: 50 % of experts at Q5 0.915 HumanEval+ against full model at Q2_K 0.848; advice:
quantise down to 3 bits before pruning anything.
Transfers: same crossover, at 3 bits on experts. The chantier's boundary near 1.5-2 bits on neurons is lower.

### 30. Compression Scaling Laws, arXiv 2502.16440 (full)
Mechanism: weight quantisation and sparsity both act as an "effective parameter multiplier" eff(C) in L(N eff, D).
Numbers: effective multipliers per bit width (table 2; values in a figure-linked table, not re-read).
Transfers: framework only; pretraining regime.

### 31. QPruner, arXiv 2412.11629 (sections: method, table 1). Does not count.
Structured pruning then per-layer mixed precision by Bayesian optimisation; 4 bits and up.

## Scope 4 and 5: depth, width, distillation

### 32. ShortGPT, arXiv 2403.03853 (sections: 2, tables 1, 2). Does not count.
Block Influence; deleting the last layer's attention costs nothing (7.60 -> 7.65 ppl) while its FFN costs 12.35.

### 33. FLAT-LLM, arXiv 2505.23966 (full: method, tables 1 to 7)
Mechanism: head-wise PCA of values absorbed into v and o; MLP by selection; IPRS rank allocation.
Numbers: Llama-2-7B, 30 % cut + GPTQ 3 bit, 1.8 GB: 13.43 against GPTQ 2 bit at 1.8 GB: NaN (table 2). Allocation:
IPRS 11.67 against MoDeGPT's allocation 15.51 at 40 % (table 7).
Transfers: value channels = chantier's D2 [89, 95].

### 34. MoDeGPT, arXiv 2408.09632 (sections: method, table 1). Does not count. Same partition of units as the chantier.

## Scope 7: why compressed networks tolerate error

### 35. The Hydra Effect, arXiv 2307.15771 (full: sections 3 to 5)
Mechanism: ablating one attention layer makes later layers compensate; late MLPs act as "erasure", downregulating the
maximum-likelihood token.
Transfers: background for F8 (the compressed group's own answer) and the confidence term; no number to import.

### 36. From Signal Degradation to Computation Collapse, arXiv 2604.19884 (sections: 1, 3, 5)
Two failure modes of PTQ: degradation (patterns intact, repairable training-free) and collapse at 2 bits (needs
structural reconstruction). Does not count.

### 37. RDQ, arXiv 2607.10137 (sections: 1, 3). Residual-stream drift tracks log-perplexity at 4 bits. Does not count.

## Not a paper
### 38. Community reimplementation of LittleBit (GitHub mgiachetti/little-bit, README read)
Qwen3-0.6B at 0.55 b/w (transformer blocks; embeddings and head frozen and not stated as counted), WikiText-2 test,
FP reference 20.95 under its own protocol: 36.43 after about 107 M tokens (66.5 h on a GTX 1080), 30.64 after about 1 B
tokens (72 h on one L40S); ratio 1.74 and 1.46. Loss: KL + hidden-state MSE that skips the first position(s)
("sink-aware"); at 300 steps the sink-aware loss reads 820 against 2,238 without it.
Transfers: this is the single most useful data point for the grail question (see NOTES.md).

## Searches made (generic terms only)
sub-1-bit LLM WikiText-2 Qwen3-0.6B low-rank binary; structured pruning small LM closed-form recovery then 2-bit;
self-repair / error contraction in compressed LLMs; plus direct fetches of arXiv ids cited by the papers above.
