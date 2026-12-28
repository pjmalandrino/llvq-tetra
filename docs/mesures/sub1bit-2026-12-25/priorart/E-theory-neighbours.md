1. NO PAPER FOUND CONTAINS THE OPERATOR. In 18 web queries and about 50 papers opened (some 20 read in their decisive sections, the rest in part or by abstract), nothing models the increment of a block's error field along an inherited gap as an operator applied to the original block's response. Absence in 18 queries is not proof.
2. THE ALGEBRA HAS A NAME: the Bussgang decomposition (Demir and Björnson, 2005.01597, eqs. 2, 3, 21). A distorted signal = gain times the input + a part uncorrelated with the input, matrix gain B = C_zx C_x^-1. Our least-squares maps Q and Q' are I - B, a gain deficit. Exact difference: the theorem is for a memoryless distortion of a Gaussian input, where ONE gain serves every companion signal, which would force Q' = Q; ours is a block on a trained stream, and the journal finds the two are a matched pair that cannot be swapped.
3. A CAUSE OF AN AMPLITUDE BELOW 1 IS KNOWN FOR ONE QUANTIZER, NOT FOR A NETWORK. A centroid quantizer has gain exactly 1 - D/sigma^2 (2005.01597, eqs. 14 to 16); Ordentlich and Polyanskiy (2601.17187, section I-B, eq. 40) set this shrinkage aside at high rate and name it a low-rate effect at 0.5 to 2 bits; for sign weights the constant is 2/pi with a correlation of about -0.60 between signal and error (Lei, 2605.18933, Theorem 4, section 8.3). Nobody found carries the gain through layers to logits or margins (6 queries).
4. THE EXACT RECURSION IS THE GLOBAL-ERROR RECURSION OF A ONE-STEP INTEGRATOR (Hairer, Nørsett, Wanner): transported previous error plus local error, in two exact forms; I_k is the local error at the perturbed point minus the local error at the clean point. Classical analysis bounds it by a Lipschitz constant and never models it. The same recursion in norm sits under Lemma 2 of Neyshabur et al. 2017 (1707.09564; statement read, proof from memory), and the inherited-error target dates from Lybrand and Saab 2020 (2010.15979, eq. 3), five years before GPTAQ and QEP.
5. CLOSEST MEAN-FIELD FORMALISM: Li and Saad (1708.01422; 1910.05769). A reference network and a weight-perturbed copy on the SAME input, closed in three numbers a layer (two energies, one overlap); sparsification and binarization are rotations of the weight vectors. Exact difference: random untrained weights, no skip connection, a perturbation independent of weights and data, hence an error field with zero mean along the response: no Q', no split into G, e and I.
6. TRANSPORT ALONE IS CLASSICAL, under at least six names: chi_1 (Poole, Schoenholz), perpendicular susceptibility (Roberts, Yaida, Hanin), normalized sensitivity (Labatie), noise stability and interlayer cushion (Arora et al. 2018), harmonic sum of SQNRs (Lin et al. 2016), amplification G (Tarawneh, 2609.32060). The word "susceptibility" is taken twice: response of kernels to an input pair at initialization, and response to a DATA perturbation in the 2025 to 2026 Bayesian line.
7. TWO-MOMENT CLOSURES EXIST, ALL WITH A ZERO-MEAN ERROR. Guo (2610.16020, Theorem 8): for linear layers under dither, error moment next = W C W^T + Psi(X X^T + C), so a fresh energy plus an energy excited by the inherited error; its stated ancestors are roundoff-noise Gramians of digital filters and linear systems with multiplicative noise. The error field of a random weight perturbation is a Gaussian process with kernel J(x) Sigma J(x')^T (Immer et al. 2021, section 3.5); inference: memory and fresh energy are its normalized values at h and h+d. The lost response is a MEAN, and it is in none of them.
8. WHERE LINEAR RESPONSE STOPS IS PUBLISHED: saturated attention and near-cancellation (AtP*, 2403.00745, section 3.1); gate changes (Arora et al., Definition 7; Lin et al. say their sum fails at small bit widths); flat then abrupt response in the size of the gap (2409.17113); a response that depends on the probe size on Pythia-70M and 160M (2609.32060, section 5.6).
9. OUTPUT LEVEL: a bound on decision mismatch from margin gradients of the original network, before any quantized run, dates from 2017 (Sakr, Kim, Shanbhag, read through 1812.11732, appendix C). A common factor on all logits from the final normalization is written for ablations (Rushing and Nanda, 2402.15390, section 3.1), the normalization's derivative is a transverse projector over the norm (2605.18933, Theorem 2), and 2609.11716 eq. 6 has the factor rho cos(alpha). None is derived from block quantities before the run.
10. ONE OBJECT, IF THE THEORISTS WANT IT (inference of this session, found in no paper): an error field with a non-zero MEAN along the response (a matrix Bussgang gain deficit of the compressed block) and a COVARIANCE (a tangent-kernel two-point function). Lost response, memory and fresh energy would be its first two moments. The first-order kernel is expected to fail under 1 bit. Naming: "gain deficit on the response", "noise stability" for transport; do not write "susceptibility" without saying of what to what.

# Prior art E: theoretical neighbours

How this file was made.

- Date: 2026-12-28. Web only. Two forks of this agent read the papers in parallel (part 1: mean field, residual networks, pruning, self-repair; part 2: response, bounds, noise models, moment closures, low rank). Their sections are pasted below with light cuts. The head, the map, and the section "Added by the parent" are mine.
- "Page text": the arXiv or ar5iv HTML opened in a browser, formulas kept as LaTeX, read directly, by section or by keyword as stated. "Abstract": the listing page only. "Search summary": a small-model summary, weak evidence. "From memory": not re-read today, to be checked before it is cited.
- No quotation anywhere. Every statement is a paraphrase with its section or equation number.
- "Inference" marks our own reading, not a statement of the paper. The inferences were checked against no array.
- Notation is ours: h clean stream, d inherited gap, F and Fhat original and compressed block, G(d) = F(h+d) - F(h), E = Fhat - F, e = E(h), I = E(h+d) - E(h). Law v4: I = -Q' G(d) + (c - 1) eps + sqrt(r2 - c^2) |eps| z. Output model: logits~ = alpha logits + b + noise.

## Map: which known formalism covers which term

| our term | nearest known formalism | what it lacks |
|---|---|---|
| exact recursion d next = d + G(d) + e + I | global error of a one-step method; Neyshabur 2017 Lemma 2; 2607.14630 Lemma 1 | I is bounded, never modelled |
| transport G(d) | chi_1, perpendicular susceptibility, normalized sensitivity, noise stability, attribution patching | nothing: this is classical |
| fresh error e, its share along the signal (Q) | Bussgang gain; centroid shrinkage 1 - D/sigma^2; 2/pi for sign weights; Suzuki's ridge residual for removed neurons | one layer, clean input, no recursion |
| lost response (Q') | not found | the Bussgang gain read on the RESPONSE to a gap; a non-zero mean of the error field |
| memory c, fresh energy r2 | kernel of a weight-perturbation Gaussian process; Guo's two-moment recursion; Li and Saad's overlap closure | zero-mean error, first order, random or linear models |
| thresholds in the size of the gap | stable regions; AtP* failures; Nguyen's amplitude sweep (file D) | measured on the original network or the whole model, not on an error field |
| amplitude alpha of the logits | final-normalization factor (Rushing and Nanda); rho cos(alpha) (2609.11716) | read after the run |
| offset b | bias correction (Nagel et al. 2019); variance-based pruning | one layer |
| decision level | Sakr et al. 2017 mismatch bound; Zhou et al. 2018 margin rule | zero-mean noise, alpha = 1, b = 0 |

---

# Part 1. Mean field, residual networks, pruning, self-repair

## Li and Saad, Exploring the Function Space of Deep-Learning Machines

- arXiv 1708.01422. Bo Li, David Saad. 2017 (Physical Review Letters 2018, venue from memory).
- Read: main text in full; supplement sections A, B (1 to 4), C, D, start of E, F, start of G. Section H (convolutional) not read. Page text (ar5iv).
- Object. Two coupled feed-forward networks, a reference and a copy whose weights are perturbed, fed the same input (eq. 3). The order parameter is the overlap q of the activations of the two networks at each layer. For ReLU there are three order parameters a layer: the energy of the reference, the energy of the copy, and the overlap (eq. S64), with the 2 by 2 covariance of the two pre-activation fields in eq. S68. Method: generating functional analysis, average over the weights, saddle point at infinite width.
- Perturbation models. Gaussian weights, copy = sqrt(1 - eta^2) times the reference plus eta times an independent draw (text before eq. 7; eq. S6). Binary weights flipped with probability p (eq. 10). Sparse binary networks of k-input majority gates (eqs. 13, 14).
- Recursions. Sign activation: q next = (2/pi) asin( sqrt(1 - eta^2) q ) (eq. 8; S27). Binary weights: q next = (2/pi) asin( (1 - 2p) q ) (eq. 11). ReLU: energies by eq. S73, overlap by eq. S74, stable energies only at weight standard deviation sqrt(2). A mean-removed correlation coefficient is defined in eq. S77.
- Predicts. The final overlap and the function error (1 - q)/2 from the per-layer perturbation strengths alone, before running anything, for random weights. Checked against Monte Carlo at width 4000 (Figs. S2, S6).
- Findings. With sign activations the error compounds with depth. With ReLU a residual correlation survives at large depth even under very large perturbations (section F). Sparse binary networks have a phase transition in the flip probability, at 1/6 for 3-input gates.
- Difference from our object.
  - Weights are random and untrained, and the perturbation is independent of them and of the data. The cross covariance of the two fields is the clean one times sqrt(1 - eta^2) (eq. 7): the perturbation acts only as a decorrelation. A systematic loss of the block's response has no counterpart.
  - No skip connection. The inherited gap enters only through the previous overlap; there is no split of the increment into G(d), e and I.
  - The closure is scalar and the layers are statistically identical. Our Q' is a matrix read on one trained block.
  - The two-point function written is between the two NETWORKS at one input. The two-point function of the ERROR field at two inputs (our c and r2) is not written. Inference: it would follow from the same Gaussian fields, as the kernel of the hidden features at h and at h+d.
  - Output is the agreement of sign outputs, not the KL or top-1 of a trained model.
- What is shared: same input, two networks, a closure in (energy, energy, overlap) per layer. Anyone unifying laws in "energy, alignment, amplitude" should cite this as the mean-field precedent.

## Li and Saad, Large Deviation Analysis of Function Sensitivity in Random Deep Neural Networks

- arXiv 1910.05769. October 2019. Venue not checked.
- Read: in part. Sections 1 to 3, 4 up to 4.2, 6.1, 6.2. Page text (ar5iv).
- Object. The same two coupled networks, with the probability of the output overlap at finite width (eqs. 11, 12). Order parameters per layer: two energies and the overlap (eq. 18).
- Three weight perturbations in one frame (section 4.2). The Gaussian mix is a rotation of each weight vector by asin(eta). Sparsification with removal probability p gives the same covariance with p in place of eta^2 (eqs. 26, 27). Binarization gives a fixed cross factor sqrt(2/pi) (eqs. 28, 29), a rotation of about 37 degrees, equivalent to removing weights with probability 1 - 2/pi (section 6.2).
- Predicts. Mean-field output overlap and its finite-size distribution. Example, depth 4, half of the weights removed: overlap 0.047 for sign networks, 0.266 for ReLU networks (section 6.1).
- The paper says itself (section 6.1) that pruning a trained network with a heuristic rule is a different scenario from its random removal.
- Difference: as above. Removal is independent weight by weight; whole-neuron removal is not treated.
- Inference: binarization as a rotation with cosine sqrt(2/pi) is the Bussgang constant again. In this ensemble a 1-bit quantizer and a 36 % random pruning are the same object. That holds because the weights are Gaussian and the scale is the mean absolute value; it need not hold for a trained matrix or a lattice code.

## Tarawneh, Depth Laws for the Precision Floor of Trained Neural Networks

- arXiv 2609.32060 v1, 25 September 2026. 27 pages. Cites 2609.11716 (see file D).
- Read: in part. Abstract, sections 3.1 to 3.3, 5.6, 6. Page text.
- Object. A relative Gaussian perturbation of size eta at every site a quantizer would touch (eq. 2). First-order logit change as a sum over sites of Jacobian times noise (eq. 3). The amplification G is the relative logit change per unit eta (eq. 4), measured in the softmax Fisher metric, the square root of twice the KL per unit eta (eq. 6).
- Results. G squared is a sum of site sensitivities (Proposition 4, eq. 5; cross terms vanish because the injected noises are independent). Under a norm-preserving assumption it grows linearly in depth at a rate proportional to the squared scale of the residual branch (Proposition 5, eq. 7).
- Predicts, before running a quantized model: the noise level, then the bit width, at which accuracy falls halfway to chance. On GPT-2 from 12 to 48 layers the floor doubles while G halves (section 5.6).
- Validity condition stated by the paper (section 5.6): G must not depend on the probe noise level. Pythia-70M and 160M fail it (ratios 1.56 and 1.87).
- What it rejects (section 6). Decision margins as the driver of the floor (a margin-corrected predictor is worse in 11 of 13 architectures). Cross-layer cancellation at 6 bits in MLPs and CNNs (fraction -0.01 plus or minus 0.11).
- Difference from our object. First order and additive by construction, so I is absent, not small. Isotropic noise independent of the weights: no loss of response, no amplitude term. The target is a threshold, not the KL of a given model.
- Use. This is the linear-response baseline in its cleanest form. Inference: with isotropic noise, eq. 5 in the Fisher metric is the quadratic form of 2611.12634 (audit A).

## Mean-field transport of a gap between two inputs: Poole et al., Schoenholz et al.

- arXiv 1606.05340 (Poole, Lahiri, Raghu, Sohl-Dickstein, Ganguli, NeurIPS 2016). arXiv 1611.01232 (Schoenholz, Gilmer, Ganguli, Sohl-Dickstein, ICLR 2017).
- Read: in part. 1606.05340 section 3 up to the phase boundary. 1611.01232 section 2, section 3 up to eq. 7, section 3.1. Page text (ar5iv).
- Object. Two INPUTS through ONE random network. Length map for the energy of each (Poole eq. 3; Schoenholz eq. 3), correlation map for their overlap (Poole eqs. 5, 6; Schoenholz eq. 4). The slope of the correlation map at 1 is chi_1 (Poole eq. 7; Schoenholz eq. 5), the mean squared gain of a small random perturbation across one layer.
- Predicts. Ordered or chaotic phase, the fixed point of the overlap, the depth scales (Schoenholz eqs. 7, 9), from the initialization variances alone.
- Dropout (Schoenholz section 3.1). Each copy gets its own mask (eq. 10). The overlap recursion keeps its form (eq. 12), but overlap 1 is no longer a fixed point: one layer started at overlap 1 lands below 1 by an amount proportional to (1 - rate)/rate (eq. 13). The critical point disappears.
- Difference. The two streams differ by their input or by an independent multiplicative noise in BOTH copies; a clean network against a fixed deterministic compression is not treated. chi_1 is the mean-field form of our transport G, in energy only. Inference: in the dropout case, eq. 13 is the fresh error at zero gap, and eq. 12 at overlap below 1 contains transport and interaction together, unseparated.

## Yang and Schoenholz, Mean Field Residual Networks: On the Edge of Chaos

- arXiv 1712.08969. NeurIPS 2017.
- Read: in part. Abstract, sections 1 to 4, definitions 3.3 to 3.5. Theorems of appendix B only through section 4. Page text (ar5iv).
- Object. Random residual networks. Per layer: energies of activations and pre-activations (Def. 3.3), two-input correlations, the cosine and squared distance between two inputs' streams (Def. 3.4), the gradient energy (Def. 3.5).
- Predicts. The cosine between two streams relaxes polynomially in depth, not exponentially (Theorems B.5, B.11, B.17, B.18 as cited in section 4).
- Difference. Two inputs, one random network, no weight perturbation. It is the reference for why transport in a residual stack is near identity with slow drift.

## Roberts, Yaida and Hanin, The Principles of Deep Learning Theory

- arXiv 2106.10165. 2021; Cambridge University Press 2022.
- Read: in part. Section 5.1 around eqs. 5.6 to 5.11 and 5.25 to 5.27; appendix B.2 (eqs. B.7 to B.21). Page text (ar5iv).
- Object. The kernel of a random network and its recursion in depth. The parallel susceptibility is the derivative of the single-input kernel recursion (eq. 5.10). For two nearby inputs, the first-order part of the kernel difference evolves with the parallel susceptibility (eq. 5.26) and the second-order part with the perpendicular susceptibility plus a source (eq. 5.27). Residual networks: both susceptibilities are shifted by the squared skip weight (eqs. B.15, B.16).
- Difference. A susceptibility there is the response of second moments to a change of the INPUT pair, in a Gaussian ensemble. It is not a response to a change of weights and not the response of an error field. The perpendicular susceptibility is our G in energy.

## Labatie, Characterizing Well-Behaved vs. Pathological Deep Neural Networks

- arXiv 1811.03087. ICML 2019.
- Read: in part. Abstract, start of section 2, section 3.2, statement of Theorem 4. Page text (ar5iv).
- Object. A signal and a small input noise propagated together through a random network, the noise to first order. The normalized sensitivity is the growth of the noise-to-signal ratio relative to the input (section 3; eq. 4).
- Predicts. Exponential growth for feed-forward nets (Theorems 2, 3), power-law growth for batch-normalized residual nets (Theorem 4, eqs. 14, 15).
- Difference. Initialization; the noise enters once at the input; no source at each layer, no compression, no interaction. The random-network ancestor of the gain used by 2608.08188.

## Lei, A Geometric Analysis of Sign-Magnitude Asymmetry in a ReLU + RMSNorm Block under Ternary Quantization

- arXiv 2605.18933, May 2026. Dong Lei (author from a search summary). No venue seen.
- Read: in part, by both forks. Abstract, sections 1, 4.1, 4.2, 7.1, 8.1 to 8.3, 10.1, 10.2. Page text.
- Object. A weight perturbation of one block (linear, ReLU, RMSNorm) with independent Gaussian weights, split into the part of the output change along the output (radial) and across it (transverse).
- Results.
  - Theorem 2 (eq. 7): the derivative of RMSNorm at y is the projector orthogonal to y divided by the norm of y, times a constant. Corollary 2 (eq. 8): a radial perturbation is removed at first order, a transverse one passes whole. Corollary 3 (eq. 9): the second-order remainder is bounded by a multiple of the squared relative perturbation.
  - Theorem 4 (eqs. 18, 19): for a sign-quantized copy of a Gaussian weight matrix with a per-row scale, the squared cosine between the two outputs tends to 2/pi; after RMSNorm the relative squared error tends to 2 (1 - sqrt(2/pi)), about 0.404. Row-level correlation sqrt(2/pi) (eq. 20).
  - Section 8.3: the ternary error is anti-correlated with the pre-activation it perturbs, correlation tending to -sqrt(1 - 2/pi), about -0.60.
  - Section 7.1: the conjecture that the per-layer factor compounds across layers is refuted by their own experiments.
- Difference. One block, random weights, CLEAN input. It concerns e = E(h) and its share along the signal, not the increment I along an inherited gap. No recursion.
- Inference. With the mean-absolute-value scale, the sign-quantized output is 2/pi times the clean output plus an uncorrelated part: amplitude kept about 0.637 before any calibration. This is the nearest published cause for an amplitude below 1 at 1 bit, for Gaussian weights.
- Inference for the output level. In a pre-norm model every block reads a normalized stream, so the radial part of an inherited gap is invisible to the blocks at first order, and the final norm erases a global rescaling of the last state. An amplitude loss of the logits must then come from a change of DIRECTION of the final state, which is what eq. 6 of 2609.11716 writes.

## Rushing and Nanda, Explorations of Self-Repair in Language Models

- arXiv 2402.15390. February 2024.
- Read: in part. Abstract, sections 1, 2.1, 3.1, start of 3.2, start of 5.3. Appendix B (derivation) not read. Page text.
- Object. The direct effect of a head on the correct-token logit, and self-repair, the part of the logit change after ablating the head that its direct effect does not explain (eq. 2).
- Results. Section 3.1: for a last-layer ablation, the logit change is (S/S' - 1) times the existing logit plus (S/S') times the change of the head's direct effect, S and S' the final normalization scales before and after. Ablation lowers the stream norm, so S/S' is above 1 on most tokens (section 3.2). The normalization accounts for possibly 30 % of the self-repair of direct effects.
- Predicts nothing before the run.
- Difference. One head, one logit, an ablation. No block-level operator, no compressed block.
- Inference. An added error roughly orthogonal to the stream RAISES the norm, so the same formula gives a common factor below 1 on every logit, hence on every margin. The final-normalization route to margin contraction is in print for ablations; the factor obtained from block quantities before the run is not.

## McGrath et al., The Hydra Effect; Jastrzebski et al., Residual Connections Encourage Iterative Inference; Veit et al., Residual Networks Behave Like Ensembles

- arXiv 2307.15771 (July 2023); 1710.04773 (ICLR 2018); 1605.06431 (NeurIPS 2016).
- Read: in part, each. Hydra: abstract, keyword passages of sections 2.5, 3.3, 4, list of 4.2. Jastrzebski: abstract, section 3 (eqs. 1 to 4). Veit: abstract and introduction. Page text (ar5iv).
- Hydra. After a layer is ablated, later layers change their direct effects in the compensating direction; at layer 23 of 32 compensation explains 92 % of the variance of downstream changes; the regression slope of compensation on direct effect is below 1 past layer 13, so repair is partial (section 4.2).
- Jastrzebski. A first-order expansion of the loss along residual updates (eqs. 2 to 4): training pushes each block's output into the half space opposite to the gradient of the loss with respect to the stream.
- Veit. Deleting or reordering blocks at test time changes performance modestly; the paths do not depend strongly on each other.
- Difference. All three concern the ORIGINAL blocks' answer to a perturbation, on the signal or the loss, after the run. With 2609.11716 (counteraction) they are the citations for "the response opposes the inherited error". None says what a COMPRESSED block keeps of that answer. Veit's reading is the additive limit I = 0.

## Suzuki et al., Spectral Pruning: Compressing Deep Neural Networks via Spectral Analysis and its Generalization Error

- arXiv 1808.08558. Author list and venue (IJCAI 2020) from memory.
- Read: in part. Abstract, section 2 with 2.1, section 3.1 (Theorem 1). Page text (ar5iv).
- Object. Removal of whole nodes of a TRAINED network. The removed nodes are re-expressed from the kept ones by ridge regression on clean activations (eq. 1). Per-layer losses: the trace of the residual covariance, and the same seen through the next layer's weights.
- Predicts, before running the pruned network: an upper bound on the function gap, a sum over layers of the square root of the ridge level times a product of downstream norm factors (Theorem 1, eq. 4).
- Difference. The per-layer quantity is the share of SIGNAL energy the kept neurons cannot reproduce on clean inputs, after a refit: the size of e. Composition is a worst-case product of norms. No response to an inherited gap, a bound and not a forecast, no language model.
- Use. Cite if the lost response is computed from the mask and clean covariances (dossier, point 212).

## Initialization-time theories, grouped

- Pruning and noise: 2002.08797 (Hayou et al., 2020), 1906.06307 (Lee et al., 2019), 1811.00293 (Pretorius et al., 2018). Read: abstract and keyword passages. Pruning moves a network off the edge of chaos and a rescaling of kept weights restores it (Hayou, Proposition 1); pruning breaks layer-wise isometry (Lee, section 3.3); with multiplicative noise the critical initialization depends on the noise's second moment and correlations are lost at shallower depth (Pretorius, section 3). All are about TRAINABILITY from a random start and track the signal of the pruned network alone.
- Jacobian spectra and transformers: 1711.04735 (Pennington et al., sections 2 to 2.2 read), 2403.02579 (Cowsik et al., abstract and introduction), and by abstract only 2206.03126 (Noci et al.), 2304.02034 (Dinan et al.), 2403.09635 (Kedia et al.), 2010.12859 (Stable ResNet), 2002.10444 (De and Smith). They track the singular values of the input-output Jacobian, token-geometry exponents, rank collapse, or moments of forward and backward signals. All at initialization, none on a perturbation of the WEIGHTS of a trained model. An anisotropic Q' is the kind of object this literature would describe by a spectrum; none does so for an error field.
- 1906.00771 (Blumenfeld, Gilboa, Soudry, NeurIPS 2019): confirmed as quantized ACTIVATIONS at initialization; a keyword search of the page found no clean-versus-quantized overlap.

---

# Part 2. Response, bounds, noise models, moment closures, low rank

## 2005.01597, The Bussgang Decomposition of Non-Linear Systems: Basic Theory and MIMO Extensions

- O. T. Demir, E. Björnson. May 2020, a lecture note.
- Read: sections I to IV and the start of V. Page text.
- Object. A deterministic memoryless distortion U applied to a zero-mean Gaussian x.
- What it states.
  - Theorem 1, eq. 2: for jointly Gaussian x and y, the cross-correlation of U(x) with y equals B times that of x with y, B = E[U(x) x] / E[x^2]. The same B serves every y jointly Gaussian with x.
  - Eq. 3: U(x) = B x + eta, eta uncorrelated with x but not independent of it. Section IV-B: the split is unique.
  - Eq. 11: for differentiable U, B = E[U'(x)]. The gain is the mean slope of the distortion.
  - Example 1: one-bit quantization, B = sqrt(2 / (pi C_x)).
  - Eqs. 14 to 16: for a quantizer whose output is the mean of its cell, Q(x) = (1 - beta) x + eta, beta the distortion over the input power, and the output power is the input power minus the distortion. The communications literature calls this special case the additive quantization noise model.
  - Theorem 3, eqs. 17 to 21: vector form, B = C_zx C_x^-1.
- Predicts: the signal-to-distortion ratio of a distorted Gaussian signal from the distortion function and the input power alone (eq. 8).
- Difference from our object.
  - Same algebra as our least-squares splits. E(h) = -Q g + ... is a Bussgang split of the compressed block's output on the original output, Q = 1 - B. I = -Q' G(d) + residual is the matrix form with a ridge, applied to the RESPONSE to a gap. So Q' is a Bussgang gain deficit. The name is not new; its application to a block's response to an inherited error was not found.
  - The theorem's content beyond least squares is the transfer: one gain for every jointly Gaussian companion. In our terms, Q' = Q. That holds only for a memoryless distortion of a Gaussian input. Inference: the gap between Q and Q' measures the departure from the Bussgang conditions.
  - Eq. 11 matches the wording already used on our side, the mean of the error field along G.
- Inference, derivation of the fork, from no source: the centroid result does not need Gaussian inputs when the scale of a code is fitted by least squares. If What = s Q with s = <W, Q> / <Q, Q>, the residual is orthogonal to What, so the regression gain of What on W is 1 - D/|W|^2 exactly, also in an activation-weighted metric if the scale is fitted in that metric. Whole-neuron removal is the extreme case, gain = share of energy kept. Nearest-point rounding on a fixed fine grid is the opposite case, gain 1. So whether one matrix loses amplitude depends on whether its scales are least-squares fitted, and the loss grows with the distortion.

## 2601.17187, High-Rate Quantized Matrix Multiplication: Theory and Practice

- O. Ordentlich, Y. Polyanskiy. January 2026.
- Read: abstract and every passage on shrinkage by keyword (section I-B, section V-B around eq. 40, the closing list). Page text.
- What it states. Under an additive-noise model of rounding, the best estimate of x from its rounded value is the rounded value times a factor below 1 (section I-B); the gain is of fourth order in the step, so the paper ignores it. Eq. 40: the same factor for a quantized weight used in a product. Closing section: at 0.5 to 2 bits an entry, shrinkage and other low-rate effects become important and are outside the paper.
- Difference: one product W x. It gives the direction of the effect and a 2026 citation for "low rate makes it matter". No layer recursion, no logits.

## Widrow and Kollar; Gersho and Gray; Jayant and Noll

- NOT READ today: the PDFs found were scans. From memory, to be checked before citing: under the quantizing theorems the noise is uniform, of variance step squared over 12, and uncorrelated with the input; for a Gaussian input this holds while the step is not larger than about one standard deviation, and fails for coarser steps, where the noise becomes correlated with the signal. The centroid property (error uncorrelated with the OUTPUT, output power = input power minus distortion) is confirmed today only through 2005.01597.
- Use: the textbook statement of a regime boundary. Fine steps: gain 1 and independent noise, so a compressed block answers a gap as the original does and I is pure noise. Coarse steps: error correlated with the signal, a gain below 1, and a non-zero mean of I along G. Inference, consistent with the regime claim of audit A.
- Seen in search only: 2504.19874 (TurboQuant, abstract read) states that quantizers optimal for mean squared error give BIASED inner-product estimates and adds a one-bit sketch of the residual to remove the bias.

## Sakr, Kim, Shanbhag, Analytical Guarantees on Numerical Precision of Deep Neural Networks (ICML 2017)

- Read: the paper itself NOT READ. Its result as restated in arXiv 1812.11732 (Sakr and Shanbhag, ICLR 2019): sections 2.1, 3, 5.1, appendices C and E, page text by keyword.
- Object. The mismatch probability, the probability that the fixed-point network predicts a different label from the floating-point one.
- What it states. Each quantized tensor adds its step squared over 12 times a noise gain (section 2.1). Appendix C, eq. 6: the noise gain of a layer's weights is the expectation over inputs of the sum, over the other classes, of the squared gradient of the logit difference with respect to those weights, over twice the squared logit difference. All gains come from one forward-backward pass on the floating-point network (section 3). The 2017 bound itself (mismatch at most the sum of these terms) is from memory.
- Predicts: an upper bound on decision mismatch, BEFORE any quantized run, from margins and margin gradients of the original network.
- Difference from our levels 3 and 4. First order, error modelled as independent zero-mean noise: alpha = 1 and b = 0 by construction, transport by the ORIGINAL network's gradient, no interaction. A bound of Chebyshev type, not a calibrated probability. It is the 2017 ancestor of the 2026 first-order flip theory of audit C.

## 1511.06393, Fixed Point Quantization of Deep Convolutional Networks; 1712.01048, Adaptive Quantization for Deep Neural Network; 1906.04721, Data-Free Quantization Through Weight Equalization and Bias Correction

- Lin, Talathi, Annapureddy (ICML 2016); Zhou, Moosavi-Dezfooli, Cheung, Frossard (AAAI 2018); Nagel, van Baalen, Blankevoort, Welling (ICCV 2019).
- Read: in part, by keyword. Lin: sections 4.1 and 4.2. Zhou: the sections on measuring the effect of quantization noise. Nagel: abstract and start of section 4.2. Page text.
- Lin. Eq. 9: the inverse of the output SQNR is the sum of the inverses of the SQNRs of all quantization steps; every step counts equally wherever it sits. The text says the formula assumes independence and becomes inaccurate at small bit widths, where the perturbation changes the ReLU pattern. This is the oldest form of the plain-sum baseline, and its own text places its failure where our interaction starts to matter.
- Zhou. The noise at the last feature map from layer i ALONE has energy proportional to that layer's weight noise; the noise with all layers quantized is the sum; the smallest noise that changes the decision has squared norm half the squared gap between the two largest outputs (Lemma 1, eq. 5; eq. 7). The 2018 form of "blocks alone, summed, then a margin rule", earlier than HIGGS and Puzzle of audit A.
- Nagel. If the expectation of the weight error times the input is not zero, the mean of each output unit shifts, and subtracting it from the bias restores the mean (eqs. 16, 17). Our offset term at one layer, with its correction.

## 1802.05296, Stronger generalization bounds for deep nets via a compression approach

- Arora, Ge, Neyshabur, Zhang. ICML 2018.
- Read: sections 3, 3.1, the statements of section 4, section 6.1. Proofs of appendix B not read. Page text.
- Object. How the part of a trained network above layer i responds to a noise injected at layer i, compared with how it carries the signal.
- What it states. Definition 3 and Proposition 3.1: the noise sensitivity of a matrix at x under Gaussian noise is |M|_F^2 |x|^2 / |M x|^2; a signal aligned with the large singular directions is carried, a noise spread over all directions is attenuated. Definitions 4 and 5: layer cushion and interlayer cushion, the same ratio for the Jacobian from layer i to layer j. Definition 7, interlayer smoothness: for the noise produced by compressing earlier layers, the gap between the true map at the noisy point and its Jacobian applied there is bounded relative to the noise; the text attributes the gap to ReLU gates that change state. Lemma 3: a compression whose size is set by these quantities changes the output by at most a relative epsilon on the training set.
- Predicts: an upper bound on the output change of the compressed network.
- Difference. The response studied is that of the ORIGINAL upper network to an injected noise: G composed over layers, and its departure from linearity. The loss of response of the COMPRESSED block is not an object. All quantities are worst cases over the data. It gives the classical reason why transport gains sit below the Lipschitz constant: alignment of signal against isotropy of noise. "Noise stability" is the name to use for our transport term.

## 1707.09564, A PAC-Bayesian Approach to Spectrally-Normalized Margin Bounds; 2002.03432, On the distance between two neural networks

- Neyshabur, Bhojanapalli, Srebro (ICLR 2018); Bernstein, Vahdat, Yue, Liu (NeurIPS 2020).
- Read: Lemma 2 and Theorem 1 statements of the first (page text); abstract only of the second.
- Lemma 2: if each weight perturbation has spectral norm at most 1/depth of its layer's, the output changes by at most e times the input bound times the product of spectral norms times the sum of relative perturbations. From memory: the proof is the recursion in norm with the PERTURBED layer as carrier, the interaction appearing as the perturbation's norm times the inherited gap, a product of two small terms.
- Use. The recursion with the perturbed layer as carrier is 2017 material, and the interaction was always there, bounded and never modelled.

## The Saab line: 2010.15979, 2201.11113, 2309.10975, 2508.04853

- Lybrand and Saab (JMLR 2021); Zhang, Zhou, Saab (2022); Zhang and Saab (SPFQ, 2023); Zhang, Zhang, Colbert, Saab (2025, analysis of GPTQ and Qronos).
- Read: abstracts of all four by the fork. The passage around eqs. 2 and 3 of 2010.15979 by the parent (page text, ar5iv).
- Confirmed today. In 2010.15979, eq. 3, hidden layers are quantized by comparing the analog weight applied to the activations of the ANALOG network with the quantized weight applied to the activations of the QUANTIZED prefix. The paper analyses only the first-layer form (eq. 2) and leaves eq. 3 to future work. So the inherited-error target that audit B dates from GPTAQ and QEP (2025) is in print since October 2020.
- The abstracts: error bounds for one layer with Gaussian data, then for the whole network with a stochastic quantizer on an infinite alphabet, then for GPTQ and Qronos.
- Difference: guarantees for a specific quantizer, not a forecast of a given model's damage; the whole-network bound needs an alphabet without clipping, far from 1 bit.

## 2008.08400 and 1906.01930: the Gaussian process of a weight perturbation

- Immer, Korzepa, Bauer (AISTATS 2021); Khan, Immer, Abedi, Korzepa (NeurIPS 2019).
- Read: 2008.08400 abstract, introduction and section 3.5 by keyword (page text); 1906.01930 abstract only.
- What it states. Section 3.5: a network linearized in its weights, with a Gaussian over weights of covariance S, is a Gaussian process over inputs with covariance J(x) S J(x')^T, J the Jacobian with respect to the weights.
- Inference. Treat the weight error of a block as a draw with covariance Sigma. To first order E(x) is a Gaussian process with kernel K(x, x') = J(x) Sigma J(x')^T. Then, with no probe: c = K(h, h+d) / K(h, h) and r2 = K(h+d, h+d) / K(h, h). For one linear map with an isotropic error, c = <h, h+d>/|h|^2 and r2 = |h+d|^2/|h|^2; for an MLP the same with the hidden activations. This agrees with two journal facts of the dossier (memory computed without a probe on MLPs; sign of the slope L = sign of the change of hidden activation energy).
- Exact difference: the process has ZERO MEAN. It can hold the memory and the fresh energy, never the lost response. It is first order in the weight error, which the journal already found insufficient under 1 bit.

## Linear response to a small trained update, "susceptibilities", field theory

- 2210.05643 (Malladi et al., ICML 2023) and 2305.12827 (Ortiz-Jimenez et al., NeurIPS 2023): abstracts only. First-order response of the OUTPUT to a small weight update; no layer recursion, no error twin.
- 2504.18274 (susceptibilities for small language models, 2025; search summary only) and 2605.07980 (Elliott and Murfet, May 2026; abstract): a susceptibility is the derivative of a posterior expectation with respect to a perturbation of the DATA distribution, equal to a posterior covariance. Not a response to a weight perturbation.
- Helias and Dahmen, "Statistical Field Theory for Neural Networks" (2020): NOT OPENED. Segadlo et al., 2112.05589: abstract only. From memory: the formalism carries response functions next to correlation functions; our "mean along G" and "two-point function" are that pair, for averages over random weights at initialization.
- 2601.16880 (Evans and Tanner, 2026; abstract): the smallest single-layer weight change that produces a given output change. The inverse problem, a guarantee.

## Response of the downstream network to an activation gap, trained transformers

- 2403.00745, AtP* (Kramar, Lieberum, Shah, Nanda, March 2024). Read: abstract, sections 1, 2.2, 3.1 by keyword. The first-order estimate of the effect of an activation gap is the gap times the gradient at the clean point (eq. 4). Section 3.1 names two failures: a saturated nonlinearity, typically an attention weight, on one of the two prompts, fixed by recomputing the softmax exactly; and near-cancellation of direct and indirect effects. It is the reference for WHERE a first-order response fails, which matches the journal fact that derivatives at the clean point did not give the response under 1 bit.
- 2409.17113, stable regions (Janiak et al., September 2024). Read: abstract, sections 1 to 3. The distance between final states as the stream after layer 1 is interpolated between two real activations: flat for small steps, then a sharp boundary; sharper with training and size; absent at random initialization. It is G for the whole downstream network as a function of the SIZE of the gap. It supports coefficients that depend on the displacement size, and warns that a threshold in s exists for the original network too.
- 2410.12555, sensitive directions (Lee, Heimersheim, October 2024). Read: abstract, sections 1, 2, start of 3. Earlier reports that a dictionary reconstruction error changes the output far more than random noise of the same norm are attributed to flawed baselines: isotropic noise ignores the covariance of activations. Lesson: the response depends on the covariance shape of the gap and on its component along the activation, so a law closed in energy alone is known to be inadequate.
- 2405.12250 and 2505.24293 (abstracts only): consecutive layers are related almost linearly; any transformer step can be written A(x) x. Inference: G(d) = A(h) d + [A(h+d) - A(h)] (h+d), a frozen-gate part and a gate-change part, the same split as Arora's interlayer smoothness.

## Moment closures through a network with weight noise

- 1810.03958 (Wu et al., ICLR 2019; abstract only): a deterministic approximation of the moments of activations of a network with random weights. From memory: mean and covariance per layer with a Gaussian closure. The nearest "predict without running, layer by layer, from two moments" machinery; the object is ONE noisy network, not the gap to a clean twin, and the noise has no systematic part.
- 2103.07413 (Semenova, Larger, Brunner, 2022; abstract and search summary): analytical propagation of additive and multiplicative, correlated and uncorrelated noise through TRAINED fully connected layers. Exogenous zero-mean noise, a variance recurrence, no gain loss.
- Probabilistic backpropagation and lightweight probabilistic networks: NOT OPENED.

## Low rank; operator bounds; the one-step-method recursion

- 2405.15006 (Gonon et al.; abstract only): the difference of two ReLU networks' functions bounded by the l1 distance of their path-lifted weights, invariant to rescaling, with a pruning criterion. One global bound, no layer recursion. 2310.17513 (Zeng and Lee; abstract): rank needed for exact representation. LACE-SVD (2607.03057), ERC-SVD, SAES-SVD, LEMS: methods that compensate; a layer recursion with a theory for low-rank error was not found in 1 query.
- Global error of a one-step method. Reference: Hairer, Nørsett, Wanner, "Solving Ordinary Differential Equations I", 2nd edition, 1993; the Alekseev-Groebner formula is cited from this book by a search hit (Theorem I.14.5 according to one arXiv paper). The name "Lady Windermere's fan" for the picture of transported local errors is from memory and was not confirmed by a search.
  - With phi the exact step and Phi the numerical step, the global error obeys two exact identities. (a) e next = [phi(y_n) - phi(y(t_n))] + [Phi(y_n) - phi(y_n)]: transport by the EXACT step, local error at the NUMERICAL point. (b) e next = [Phi(y_n) - Phi(y(t_n))] + [Phi(y(t_n)) - phi(y(t_n))]: transport by the NUMERICAL step, local error at the EXACT point. Read phi as the original block, Phi as the compressed one. Then (b) is Lemma 1 of 2607.14630, and (a) is d next = d + G(d) + E(h + d), with E(h + d) = E(h) + I.
  - The discrete analogue of the Alekseev-Groebner formula is a telescoping sum over hybrid models (compressed up to block k, original after): the final gap is the sum over k of the change made by swapping block k alone, seen through the ORIGINAL tail, with block k's error evaluated on the stream of the COMPRESSED prefix. It is exact. Inference: a block's error measured on the clean stream differs from the one that enters the exact sum by I_k and nothing else.
  - Difference: numerical analysis treats the local error as small and smooth and only bounds its variation. Modelling that variation as an operator on the response, with a sign, is not part of the classical theory.
- Backward error analysis of floating-point inference (Beuzeville and co-authors; El Arar and co-authors): NOT SEARCHED. From memory, the same recursion with condition numbers, for rounding at 16 to 64 bits.

---

# Added by the parent, from the reading for file D

## 2610.16020, section 12 and Theorem 8: two classical ancestors of the moment recursion

- T. Guo, 12 October 2026. Read in part (see file D).
- The recursion of the uncompensated scheme for linear layers under dither, C next = W C W^T + Psi(G) with G = X X^T + C, is called by the author that of a linear system with multiplicative noise, and the propagation of orderings by positive maps is called standard there; the reference given is Bamieh and Filo, 1806.07473 (structured stochastic uncertainty). The per-layer identity for the strength is likened to roundoff-noise analysis of fixed-point digital filters, where the output noise is computed through Gramians and error feedback gives a quadratic with a gain term and a cross term (Mullis and Roberts 1976; Hinamoto et al. 2003). None of the three cited works was opened.
- Why it matters here. A recursion in which the new noise is excited by the perturbed state is exactly "fresh energy proportional to the inherited energy". The multiplicative-noise literature has mean-square stability thresholds for such recursions. If the theorists write a threshold in the size of the gap (the crossover a_c), that literature is where a reviewer would look for it.
- Difference. Linear maps, zero-mean noise independent of the state given its second moment. No mean of the error along the response.

## Walsh expansions over the set of compressed blocks

- SSRN 7737138 and 7506679 (Nguyen, 2026; abstracts through search summaries only, see file D) and SaturQ 2607.12266 (audit C).
- Object. The damage as a function on the Boolean cube "which blocks are compressed", expanded in Walsh coefficients: degree one is the additive part, degree two the pair interactions, higher degrees need a nonlinear response.
- Predicts. The joint damage from single-block and pair measurements.
- Difference. It is an expansion over SUBSETS, read at the output, and it needs runs of subsets. Ours is a recursion over DEPTH with a block-level operator. Link, inference: in the telescoping sum above, the pair coefficient of blocks j < k is block k's error increment along the gap that block j created, seen through the original tail. A model of I_k predicts the degree-two Walsh coefficients; the reverse is not true.

## 2610.07522, Theorem 2: compensation shrinks

- Scholten et al., October 2026 (see file D). Making a layer robust to a noisy input, with a target that keeps less noise than the input, is equivalent to a column-wise ridge toward a DOWN-SCALED copy of the weights (Theorem 2, section 5.1). It is the Wiener-filter form of the same shrinkage as line 3 of the head: a layer that denoises has a gain below 1 on the directions that carry noise. Inference: compensation of an inherited error and loss of amplitude are two sides of one linear estimate, which is one more reason not to treat the amplitude and the compensable share as independent coefficients.

---

# Web queries (18 by the forks)

Part 1 (5): signal propagation theory for a trained transformer under weight perturbation or quantization; edge of chaos or dynamical isometry with quantization error in pretrained language models; depth laws for quantization noise in residual networks; error propagation with a layer recursion for structured (neuron) pruning; mean-field recursion for the overlap between an original and a weight-perturbed pretrained network.

Part 2 (13): Bussgang decomposition in neural network quantization (3 phrasings); the Lloyd-Max gain-plus-noise model; norm shrinkage of MSE-optimal quantizers (2 phrasings); Sakr, Kim and Shanbhag; linear response or susceptibility of a language model to a weight perturbation (2 phrasings); error propagation theory for SVD compression; moment propagation for a quantized network without running it; Hairer, Norsett and Wanner on the global error; logit shrinkage and margin contraction with the final normalization.

# Not found (absence in a search is not proof)

- A mean-field or signal-propagation theory of a TRAINED transformer against its compressed twin (3 queries).
- A layer recursion in which the compressed block's loss of response to the inherited gap is its own operator (3 queries, and the 45 citers of file D).
- The Bussgang gain or the centroid shrinkage carried through layers to explain the amplitude of hidden states, logits or margins of a compressed language model; a Bussgang gain defined on a block's RESPONSE to an inherited error (6 queries).
- A linear-response or susceptibility treatment of a transformer under a weight perturbation, quantization or pruning (2 queries).
- A layer recursion with a theory for low-rank compression error (1 query); a moment-propagation forecast of a quantized transformer without running it (1 query); a recursion for whole-neuron removal in transformer MLPs that predicts the assembled error from the mask (1 query).
- A paper that states the mean of an error field as a gain deficit and its covariance as a tangent kernel, together: not searched as such, met in none of the 18 queries.

# What I could not check

- Books and scanned papers, none opened: Gersho and Gray; Jayant and Noll; Widrow and Kollar; Hairer, Norsett and Wanner; Helias and Dahmen; the ICML 2017 paper of Sakr, Kim and Shanbhag (read through a 2019 restatement). Their content here is from memory or from a later paper.
- Read by abstract only: Noci et al., Dinan et al., Kedia et al., Stable ResNet, De and Smith, Bernstein et al., three of the four Saab papers, Khan et al., Malladi et al., Ortiz-Jimenez et al., Segadlo et al., Elliott and Murfet, Evans and Tanner, Wu et al. (deterministic variational inference), Semenova et al., Gonon et al., Zeng and Lee, LACE-SVD, TurboQuant, Razzhigaev et al., Golden.
- Li and Saad: supplement sections G (weakly correlated reference weights) and H of 1708.01422, and sections 4.3 to 5, 6.3, 7 of 1910.05769. Section G could hold a case where the error has a non-zero mean along the response.
- Proofs not read: Lemma 2 of Neyshabur et al., Lemma 3 of Arora et al., the theorems of Yang and Schoenholz, appendix B of Rushing and Nanda.
- Not reached: backward error analysis of floating-point inference; the works cited by 2610.16020 on digital filters and multiplicative noise; Hayou et al. 2019, Doshi et al. 2021, Bordelon et al. 2024, Brock, De and Smith 2021 (all initialization or training theories as far as memory goes).
- Seen in search results only: 2610.40649 (abstract read by the parent: a first-order analysis in which small weight perturbations act through their logit shifts), 2602.05243 (CORP, removed components as affine functions of kept ones with a ridge compensation), 2507.12988 (variance-based pruning that moves the mean of removed neurons into a bias), NeurIPS 2026 poster 150194.
- Coverage: 18 searches, one engine, English. The signal-processing and hardware literature on gain-plus-noise models of quantized networks before 2019 was reached by 2 queries only. Statistical-physics journals were reached only through arXiv.
- Figures were not viewed. No result was reproduced. Every line marked "Inference" is ours and was checked against no array.
