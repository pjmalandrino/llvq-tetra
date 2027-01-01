# Prior art: fixed-source errors against reacting errors in a compressed transformer

2026-12-31. Web search only. Papers were read through a page-to-text tool, truncated on long ones. "Excerpt" marks sources seen only in search results.

## (a) Table

| # | Claim | Closest prior work | What it shows | Closeness |
|---|---|---|---|---|
| 2, 7 | Upstream damage makes blocks counteract inherited error | Chen, Beyer, Zhu, Chen, "Why Does Post-Training Quantization Work?", 2026, [arXiv:2609.11716](https://arxiv.org/html/2609.11716v1) | At 4 bits, splits each block's update error into a clean-input weight effect and a response to the damaged input. The response carries 99.9 % of the negative interaction. Removing the counteraction, norm kept, multiplies final relative hidden error by 2.94. Appendix E.6 gives the **original** block's response -0.1118 and the weight effect at the damaged input +0.0013. | **Partial, very close** |
| 7 | Clean-input error separated from its input-dependent part | Xu, 2026, [arXiv:2601.11663](https://arxiv.org/html/2601.11663) | Writes the linear residual expansion with the clean term and the weight-error times drift term. Its drift bound uses the quantized block's Lipschitz constant. Neither is measured on a network. | Partial (algebra) |
| 3, 7 | Inherited and fresh error can cancel | Guo, 2026, [arXiv:2610.16020](https://arxiv.org/html/2610.16020) | Gives exact conditions under which correcting inherited error helps or hurts. Its "fixed" errors are rounding matrices, not outputs frozen at clean input. | Partial |
| 3 | Calibrate on damaged activations | QEP, Arai and Ichikawa, NeurIPS 2025, [arXiv:2504.09629](https://arxiv.org/html/2504.09629v3); GPTAQ, Li et al., ICML 2025, [arXiv:2504.02692](https://arxiv.org/html/2504.02692v3) | Both fit the damaged-input output to the clean full-precision output. No frozen-error arm found. | Different (method) |
| 3 | Cross-layer dependency at low bits | BRECQ, Li et al., 2021, [arXiv:2102.05426](https://ar5iv.labs.arxiv.org/html/2102.05426) | Says cross-layer terms cannot be ignored at 2 bits; keeps those inside a block. | Different |
| 1 | Per-layer errors add | Zhou et al., AAAI 2018, [arXiv:1712.01048](https://ar5iv.labs.arxiv.org/html/1712.01048); Xu et al., 2023, [arXiv:2308.10438](https://ar5iv.labs.arxiv.org/html/2308.10438); HAWQ-V2, Dong et al., [arXiv:1911.03852](https://ar5iv.labs.arxiv.org/html/1911.03852) | The first two test additivity of output error on CNNs; it holds for small errors and fails for large ones. HAWQ-V2 sums per-layer Hessian terms. | Partial: tests the sum, not why it holds |
| 5 | Joint loss against sum, in LLMs | Su et al., 2026, [arXiv:2610.30552](https://arxiv.org/html/2610.30552); TWLA, Zhao et al., 2026, [arXiv:2606.13054](https://arxiv.org/html/2606.13054) | Layer removal: interactions reach 21 to 50 % of the loss (Qwen3-1.7B), positive between ordinary neighbours, negative for critical layers. TWLA calls additivity often invalid. | Partial: net interaction only, no opposing parts |
| 1, 2 | Injected noise fades downstream | Arora et al., ICML 2018, [arXiv:1802.05296](https://ar5iv.labs.arxiv.org/html/1802.05296) | Noise injected in a trained VGG-19 fades in higher layers. The proof evaluates each compressed layer's error on the already perturbed input. | Partial |
| 2 | Compression lowers gain | [arXiv:2207.04227](https://ar5iv.labs.arxiv.org/html/2207.04227); [arXiv:2503.20454](https://arxiv.org/html/2503.20454v1) (excerpt) | The first finds higher Lipschitz estimates for most pruned ResNet18s. The second says pruning can lower the bound yet hurt robustness. | **Contradicts a general claim** |
| 6 | Contraction in compressed transformers | "Structural Sensitivity in Compressed Transformers", 2026, [arXiv:2603.20991](https://arxiv.org/html/2603.20991) | Tracks embedding perturbations layer by layer. Relative error contracts in GPT-2 Small, not everywhere. Fresh and inherited error are not separated. | Partial |
| 6 | Later layers compensate | Hydra effect, McGrath et al., 2023, [arXiv:2307.15771](https://ar5iv.labs.arxiv.org/html/2307.15771); Patrawala et al., [arXiv:2609.07876](https://arxiv.org/html/2609.07876); Veit et al., NIPS 2016, [arXiv:1605.06431](https://arxiv.org/abs/1605.06431v2) (excerpt) | Intact networks restore about 70 % of an ablated middle layer's effect; adjacent layers oppose each other; residual networks degrade smoothly under layer deletion. | Different: the original network repairs |
| 6 | Natural and isotropic directions differ | Giglemiani et al., 2024, [arXiv:2409.15019](https://arxiv.org/html/2409.15019v2) | GPT-2 reacts earlier to perturbations toward real activations than toward random ones. | Partial (original network only) |
| 4 | Gain plus uncorrelated distortion | PTQD, He et al., 2023, [arXiv:2305.10657](https://ar5iv.labs.arxiv.org/html/2305.10657); [arXiv:2605.02404](https://arxiv.org/html/2605.02404) | PTQD regresses a diffusion network's quantization noise on its clean output. The second mentions Bussgang for LLM weights, then prefers another model. | Partial: gain on outputs or weights, not on the response to a perturbation |
| 2 | Damaged inputs drive the loss | Chang et al., EMNLP 2025, [arXiv:2506.12044](https://arxiv.org/html/2506.12044) | Patching clean activations into quantized LLMs recovers most of the loss; restoring gate weights does not. | Partial (reverse intervention) |

GPFQ was searched and not opened. Dynamical isometry was not checked.

## (b) Verdict

1. **Known:** additivity fails for large errors; upstream error matters; block errors can counteract inherited error; the clean/response split itself (2609.11716).
2. **Apparently new:** the FIXED SOURCE network scored in final KL, and near-additivity shown as the balance of two large opposite effects. No paper found runs either.
3. **Also apparently new:** a compressed block answering a perturbation with about half the original's response, and tying the loss to removed neurons. "Compression lowers gain" cannot be claimed in general.
4. **Tension to address:** at 4 bits, 2609.11716 credits the original block's response, and the weight effect adds almost nothing. Here the compressed blocks' changed response does the saving. Regimes differ (4 bits against half a bit); a rate sweep including 4 bits is the natural test.
5. **Cite whatever happens:** 2609.11716, 2601.11663, 2610.16020, QEP, 1712.01048, 2610.30552, 1802.05296. This search does not prove novelty.

## (c) First three references from a hostile reviewer

1. **arXiv:2609.11716**: "error counteraction, the same split and causal interventions are already published."
2. **arXiv:1712.01048** (with 2308.10438): "additivity and its failure at large noise are known since 2018; your frozen errors are simply outside the small-noise regime."
3. **arXiv:2601.11663** (with 2610.16020): "the input-dependent term is one line of algebra, and cancellation with inherited error is already analysed."
