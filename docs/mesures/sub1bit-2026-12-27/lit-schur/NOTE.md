# Is "choose the codes of gate and up by what the refit of down can recover" new?

Reading note. Started 2026-12-27 15:55 CET, written 2026-12-27 16:02 CET (from `date`). Web search and page fetches only, no experiment, 0 dollar.

## 1. Short answer

**Verdict: (b), published in a close form.** The exact instance (discrete codes of gate/up, scored by the residual after a closed-form refit of the *other* matrix, down) was **not found in my search**. But each half of it is published, and the formula itself is textbook.

- **The rule "among k candidate hidden neurons, keep the one whose addition leaves the smallest error after the output layer is re-solved by least squares" is published as such.** EEM-ELM (ESANN 2010) does exactly this, for a one-hidden-layer network, and its update contains the same Schur denominator, dh^T (I - H H^+) dh. Its candidates are random real-valued neurons, not codes.
- **The rule "choose discrete codes by the loss left after the still-free weights make their best response" is published for LLMs.** SchurQuant (arXiv 2608.15567, 16 Aug 2026) does this with a Schur complement, but the free weights are the not-yet-quantized columns of the *same* matrix.
- **The rule "score a down-projection neuron by the loss after the optimal refit of down" is published for LLMs.** ZipLM, OSSCAR and NeuroCRISPR do this, but the decision is keep or delete, not which code.
- **The rule "eliminate the continuous variable, then pick integers by |<y,z>|^2 / |z|^2" is published for quantization.** Beacon (arXiv 2508.20293) does this inside one matrix, the eliminated variable being one scale. It is G(z) with M = I and a single output.

**Single nearest paper: SchurQuant.** Exact difference: it eliminates W_r, the unquantized suffix columns of the matrix being quantized. The loss is then quadratic in the codes (S = G_cc - G_cr G_rr^-1 G_rc, all from input statistics). The proposal eliminates W_down, a different matrix, on the far side of a nonlinearity. The loss is then a ratio in the hidden activation z, not quadratic in the codes, so SchurQuant's coordinate descent does not carry over and one must enumerate candidates.

**Most dangerous paper for a claim on the formula: EEM-ELM.** A reviewer who knows it, or the 1991 RBF paper, will say: "this is orthogonal least squares on a dictionary of quantized neurons". That is a fair description.

**Consequence.** Do not present this as a new criterion or a new theory. At most it is a new application: the first use (as far as I found) of a known criterion to pick codes across the gate/up to down boundary of an LLM. Its worth is then entirely empirical.

## 2. The three names

All three exist.

| name given | what it is | was the description right? |
|---|---|---|
| LPCD | "Layer-Projected Coordinate Descent", arXiv 2512.01546, 1 Dec 2025 | Yes. It alternates up and down. But each step holds the other matrix **fixed at its current value**. It never scores an up candidate by what down could do next. |
| SPAP | arXiv 2505.03373, 6 May 2025 | Yes. Down is re-solved in closed form after pruning. But neurons are chosen by a norm / Wanda-type score, **not** by the refitted loss. |
| SchurQuant | arXiv 2608.15567, 16 Aug 2026 | Yes. But "weights still free" means the later columns of the same matrix only. |

## 3. Works read

"Anticipates another matrix" = the selection score already contains the optimal response of a *different* matrix. Notation: H = Gram matrix of the inputs of the layer concerned, P = H^-1, W_:p = outgoing column of neuron p. "Parts" = method passages located by keyword and read; anything not listed was not read.

### 3a. The close relatives

| work | id, date | compressed | refit, and how | selection criterion | anticipates another matrix? | headline regime | code | read |
|---|---|---|---|---|---|---|---|---|
| **SchurQuant / SchurOpt** | 2608.15567, Aug 2026 | scalar codes, one linear layer at a time | unquantized suffix of the same matrix, eliminated in closed form; scale and zero-point refit in closed form | min over codes of 1/2 tr(Q S Q^T) - tr(T Q^T), S = G_cc - G_cr G_rr^-1 G_rc | **No.** Same matrix only | 2 to 4 bits, g=128, eight Llama/Qwen models incl. Qwen3-0.6B; +9.65 points mean zero-shot at 2 bits over the strongest backprop-free baseline | no link found in the page | full method section |
| **EEM-ELM** | ESANN 2010 | nothing; builds a network neuron by neuron | output weights, exact least squares, recursive | draw k random neurons, keep argmin_i of the error after refit; D = dh^T(I - H H^+) / (dh^T(I - H H^+)dh) | **Yes** (input weights chosen by the refit of output weights) | 6 small UCI tasks, k = 10 | not stated | full method section |
| **OLS for RBF networks, multi-output** (Chen, Grant, Cowan) | ICANN 1991 | nothing; picks centres among the data points | output weights, least squares by orthogonalisation | largest error reduction ratio, g^T g (w^T w) / trace(D^T D), w = candidate orthogonalised against those chosen | **Yes** | toy signals | no | most of the paper (poor OCR) |
| **OSSCAR** | 2403.12983, Mar 2024 | deletes neurons and heads | down / out projection, closed form | f(S) = -1/2 Tr(G^T H_kept^-1 G), i.e. the loss after the optimal refit; local search with **swaps**, score B_j = change of f when j is added or removed | **Yes**, for keep/delete | OPT up to 30B; OPT-2.7B at 2x speedup | public code exists (the 2612.05711 benchmark ran it) | full method section |
| **ZipLM** | 2302.04089, Feb 2023 | deletes neurons and heads | same, OBS update, one at a time | argmin_p sum_rows W_:p^T (P_pp)^-1 W_:p, then update W and P | **Yes**, for keep/delete | BERT, GPT-2 | not checked | method, most |
| **NeuroCRISPR (G-Schur)** | 2612.29914, Dec 2026 | frees neurons, for deletion or for writing new rules | down, closed form; in gated blocks, alternates LS on down with conjugate gradient on up | delta_p = w_p^T M w_p / P_pp; group: tr(W_R (G_RR - G_RS G_SS^-1 G_SR) W_R^T) | **Yes**, for keep/delete. New incoming weights are designed, not selected by this score; I saw no quantization of codes | many models, not a bit-rate paper | no link found | parts (3.2) |
| **LPCD** (also in **OneComp**, 2603.28845) | 2512.01546, Dec 2025 | scalar codes, q-k, v-o, up-down blocks (OneComp lists gate-up-down) | relax one matrix with the others fixed: down and o in closed form, up and v by gradient; then project with RTN/GPTQ | the projection's own metric, \|X(What - Wbar)\|^2 | **No.** Down is re-solved *after* the up codes are fixed; up's target sees the *current* down, not its future optimum | 4/3/2 bits per channel, Llama 2/3, Qwen3-8B/14B; at 2 bits mixed (Llama2-7B GPTQ: QEP 101, LPCD 341 ppl) | OneComp is public | full method section + appendix A.1 |
| **Beacon** | 2508.20293, Aug 2025 | scalar codes, per channel | scale eliminated in closed form | max over integer q of \|<Xw,Xq>\|^2 / \|Xq\|^2 = cos^2 | No (scale of the same column) | low-bit per channel | not checked | sections 1 to 3 |
| **JointQ** | 2611.20384, Nov 2026 | scalar codes, group-wise | group scale recomputed in closed form for each integer move | layer loss after the scale refit; also picks **per row among scale-refitted candidate solutions** | No | 3 and 4 bits, four models | OneCompression | introduction + parts |

### 3b. Refit of down (or of the next layer), blind selection

| work | id, date | compressed | refit | selection criterion | anticipates? | regime | code | read |
|---|---|---|---|---|---|---|---|---|
| **SPAP** | 2505.03373, May 2025 | MLP neurons | W_down = Y Z^T (Z Z^T)^-1; up and gate by Adam | t\|W_:j\|_2^2 + (1-t)\|W_:j\|_1 \|x_j\|_2 inside a penalty loop where W is re-solved | Partly: the score is read off a W refitted under the penalty, not the loss drop | 10 to 30% sparsity, OPT, Llama 3, Qwen2.5 | no link found | full method section |
| **FASP** | 2501.09412, Jan 2025 | neurons (down/up) and o/v | closed form ridge | column sum of \|W_ij\| \|x_j\|_2 | No | OPT, Llama | no link found | 3.2, 3.3 |
| **Putri / "Prune, Update and Trim"** | 2605.18331, May 2026 | MLP neurons, heads | closed form LS on down | \|z_i\|_2^2 | No | high sparsity | not checked | MLP section |
| **ThiNet** | 1707.06342, 2017 | CNN channels | one scale per channel by LS, *after* selection | greedy on (sum of **removed** contributions)^2, weights frozen | **No**, contrary to common memory | VGG-16, ResNet-50 | public | 3.2 |
| **He et al., channel pruning** | 1707.06168, 2017 | CNN channels | full LS of the next filters | LASSO on beta with W fixed, alternated with LS | Only through alternation | VGG-16 5x | not checked | parts |
| **Collaborative channel pruning** | ICML 2019 | CNN channels | none (fine-tuning) | 0-1 quadratic program from a second-order Taylor of the loss | No | CNNs | not checked | parts |
| **DF-MPC** | 2307.00498, 2023 | **ternary/2-bit layer l, 6-bit layer l+1** | one coefficient per input channel of layer l+1, closed form, no data | ternary threshold Delta = 0.7 E\|W\| | **No.** Codes fixed first, compensation second. Closest *recipe* in quantization | ResNet, VGG, MobileNet | not checked | problem formulation |
| **UDFC** | 2308.07209, 2023 | pruned or quantized layer l | layer l+1 channels, closed form, no data | l1/l2 norm | No | CNNs | not checked | parts |
| **FFN pruning benchmark** | 2612.05711, 3 Dec 2026 | 28 methods | shared ridge LS on down as a control | each method's own | - | six models; refit cuts the selector spread from 15.1 to 7.8 points; OSSCAR within 1.2 points of the leader in all 24 pairs | public | whole paper |
| **LACE-SVD** | 2607.03057, Jul 2026 | low rank | closed form; o_proj and down_proj re-targeted with an accept/reject gate | loss-aware ranks | No (a posteriori gate) | Llama-7B at ratio 0.6 | not checked | parts |

### 3c. Cross-matrix weighting without refit, and within-matrix methods

| work | id | what matters here | anticipates another matrix? | read |
|---|---|---|---|---|
| GPTQ | 2210.17323 | argmin \|WX - What X\|^2 layer by layer; rounding is nearest-level, curvature only enters the correction | No | parts |
| OBS / OBC (OBQ) | 2208.11580 | exact one-weight-at-a-time removal or quantization with optimal response of the other weights of the **same row**. It notes that AdaRound, AdaQuant and BRECQ let later layers absorb earlier errors: this is after the fact, not anticipated | No | parts |
| SparseGPT | 2301.00774 | same, for masks; per layer | No | parts |
| AdaRound | 2004.10568 | learned rounding, per-layer local loss | No | abstract + parts |
| BRECQ | 2102.05426 | block loss, gradient. Its loss does see several matrices jointly, so in principle it finds cooperative codes, but not through a closed-form elimination | Joint, by gradient | abstract + parts |
| QuantEase, CDQuant, COMQ | 2309.01885, 2406.17542, 2403.07134 | coordinate descent on one layer's loss | No | abstract + parts |
| QEP | 2504.09629 | target of the current layer corrected for *upstream* error | No (backward-looking) | abstract, and as described in LPCD |
| BoA, aespa | 2406.13474, 2402.08958 | attention-aware Hessians: q, k, v weighted by the other matrices, **held fixed** | No refit. For v and o this is the nearest found | parts |
| GuidedQuant | 2505.07004 | end-loss gradient weighting | No refit | abstract + parts |
| D2Quant | 2602.02546 | extra absorbable scale on down | No | abstract + parts |
| LQER, QERA, LoftQ, CALDERA | 2402.02446, 2410.06040, 2310.08659, 2405.18886 | low-rank term fitted to the error of the **same** matrix; LoftQ and CALDERA alternate | No | abstract + parts |
| NanoQuant | 2602.06694 | W = binary low rank, ADMM, then block and model tuning by gradient; 1 bit and below | Factors of one matrix; joint only by gradient | abstract + parts |
| ShamAN-Q | 2609.38521 | NanoQuant with a Kronecker Fisher metric; ~0.8 to 1 bit, Qwen3-0.6B/1.7B/4B (numbers seen in a search summary only) | No sign of it | search summary + keyword scan |
| LittleBit | 2506.13771 | latent binary factors, QAT, down to 0.1 bit | By gradient | abstract |
| BTC-LLM | 2506.12040 | binary codebook, 0.7 to 1.11 bits; nearest codeword | No | abstract + parts |
| AF1 | 2609.06161 | 1.0 bit; pushes the projection error of one binary factor into the null space of the **fixed** other factor. Same intuition ("put the error where the partner ignores it"), but the partner is fixed and both factors belong to one weight matrix | No | method section, partly |
| DuetQ | 2612.41241 | joint codebook and assignment, one layer | No | parts |
| SliceGPT, FLAP | 2401.15024, 2312.11983 | PCA rotation; fluctuation score plus bias fix | No refit of down | abstract + parts |
| OATS | 2409.13652 | sparse + low rank of one matrix. Not a neuron-reconstruction method | No | search summary only |
| Binary/Ternary ELM | Neurocomputing 149, 2015 | hidden weights in {0,1} or {-1,0,1}, output by LS. Codes are drawn at random, not selected; the authors state the scheme can be combined with ELM variants that select neurons, and cite EM-ELM | No selection, but it puts discrete hidden weights and LS readout one step from EEM-ELM | sections 1 to 3 |

**What OBS, GPTQ and SparseGPT do and do not anticipate.** Within one row of one matrix, the error of a weight is corrected by later weights of that row (OBS and OBC also *select* by the post-correction loss). Nothing in the gate or up step knows that down exists, and nothing knows that down will be re-solved. When down's turn comes, the target may be corrected for the damage (QEP, LPCD), but the gate and up codes are already frozen.

## 4. How the pruning criteria compare with G(z)

Same functional, different move.

- J*(Z) = |(I - Z Z^+)Y|^2 is, up to a constant, OSSCAR's f(S).
- Removing neuron p costs |d_p|^2 / P_pp, with d_p the refitted outgoing column and 1/P_pp = z^T M z. That is ZipLM's and NeuroCRISPR's score. Since d_p = Y^T M z / (z^T M z) at the refit optimum, **|d_p|^2 (z^T M z) = |z^T M Y|^2 / (z^T M z) = G(z)**. So the OBS removal cost of a neuron *is* G of that neuron. (My algebra.)
- OSSCAR already does swaps: neuron out, another in, both scored on the refitted loss. The proposal is an OSSCAR swap where the incoming neuron is a differently coded version of the outgoing one.
- ThiNet does not use this criterion: it freezes the weights during selection.

So the gap between the proposal and OSSCAR is only the **dictionary**: original neurons there, k coded versions of each neuron here, with "exactly one per neuron, or none".

## 5. Textbook, and what is left

### Textbook, cannot be claimed (verified by reading unless marked)

1. **The formula G(z).** It is the selection rule of **orthogonal least squares** (OLS, forward stepwise regression, multi-output here). Call it OLS, not OMP: OMP ranks by |<r, z>| with no division by the projected norm z^T M z. The technical report of Soussen et al. (1111.0522) and Wen et al. (1611.07628) state the difference.
2. **Its Schur / rank-one recursion.** OLS by Gram-Schmidt, EM-ELM's update, OBS.
3. **Eliminating the last linear layer and optimising the reduced loss.** Variable projection, Golub and Pereyra; applied to deep networks in "Train Like a (Var)Pro" (2007.13171; abstract and parts).
4. **Picking hidden neurons from a candidate pool by this loss.** RBF networks 1991, EEM-ELM 2010.
5. **Picking discrete codes by the loss after a closed-form continuous response.** Beacon, SchurQuant, JointQ.
6. **Refitting down, or the next layer, after damage.** Common; the downscaling paper 2608.02829 itself calls the re-fit shared prior art, and cites GRAIL (Tang et al., 2026, not read here) for a selector-agnostic ridge refit at exactly down and o (parts read).
7. Partial least squares is a different object: it builds components by maximal covariance with Y and does not divide by the residual norm. It is not the ancestor. (General knowledge, not read here.)

### What might honestly be claimed

| item | status |
|---|---|
| Codes of gate/up in an LLM chosen by the loss after a closed-form refit of down | not found in my search |
| The same for v scored after a refit of o | not found in my search; BoA and aespa hold o or its neighbours fixed |
| The same with lattice or binary codes, at or below 1 bit | not found in my search |
| One criterion that decides both deletion and code (G below a price: delete; otherwise best code) | not found in my search; an easy extension of OSSCAR, so claim it modestly |
| The version that also accounts for down being stored at a low rate | not found in my search. LPCD and SchurQuant project afterwards without anticipating it. **This is the least crowded part** |
| A measured finding on *when* the anticipated refit changes the choice of code, and when it does not | free to claim if measured, positive or negative |

Absence of evidence only: about 25 searches in one short session, English, arXiv-heavy. I did not search patents or follow the citation lists of LPCD, OSSCAR or SchurQuant.

### A warning about the size of the effect (my algebra, nothing measured)

Let z0 be the original activation of the neuron and d0 its original outgoing column. If all the other neurons are still original, M Y = M z0 d0^T, so

    G(z) = |d0|^2 (z0^T M z)^2 / (z^T M z) = |d0|^2 |M z0|^2 cos^2(M z0, M z).

- d0 is the same for all candidates of one neuron, so **the outgoing weights drop out of the choice**. The rule is Beacon's cosine, taken after the activation, with the other neurons projected out.
- The selector therefore differs from a local metric for three reasons: it is scale-free, it is taken *after* the nonlinearity, and it ignores what other neurons already span. Only the third is "Schur". The first two are cheap and should be tested alone.
- d0 and the damage of the other neurons only matter once those are quantized or deleted. The benefit specific to anticipation, if any, should grow with damage. That is a testable prediction.

Other traps:
- G is exact for changing **one** neuron. Changing all neurons at once from the same M is not exact. A sequential sweep that updates M lowers J* at each step; a parallel choice has no such guarantee.
- G is a maximum over noisy candidates on calibration tokens. With as many tokens as neurons or fewer, J* is 0 for everything. Use ridge: with M_l = I - A(A^T A + l I)^-1 A^T the drop is |z^T M_l Y|^2 / (l + z^T M_l z). Score on tokens not used for the refit.
- SchurQuant (at 3 and 4 bits) and JointQ both report that a lower layer loss does not reliably give a better model. The QEP theory paper (2610.16020, abstract and introduction read) shows that compensating inherited error can even raise the output error, for example through rectified activations.

## 6. Baselines a reviewer would demand

**Published methods**
1. **LPCD on gate-up-down**, with the same coder as projector and the same bits. The real competitor: same block, same closed-form down, no anticipation.
2. **SchurOpt / SchurQuant inside each matrix**, then the same refit of down. Shows that anticipation *across* matrices adds to anticipation *within*.
3. **OSSCAR** for the deleted neurons, then the usual coder and refit, at equal total bits. ZipLM's greedy rule is the cheaper version.
4. Near 1 bit: **NanoQuant**, and AF1 or ShamAN-Q if runnable, at equal whole-model b/param.
5. A block loss trained by gradient (BRECQ style) as the expensive reference.

**Simple controls, same candidates, same bits, same final refit of down**
1. Pick by the coder's own metric (today's recipe).
2. Same damping everywhere, tuned on the validation set. If one global damping matches, the selector is a damping search.
3. Random pick among the k candidates, several seeds.
4. **Post-activation error |z - z0|^2, and post-activation cosine, without M.** The decisive control: it separates "after the nonlinearity" from "Schur".
5. G with M frozen from the original model, against G updated along a sweep.
6. A second sweep of the current recipe at equal compute, and a larger k for the local metric.
7. The oracle on a small block: refit down for each candidate and measure J* directly, to check the implementation.
8. Greedy OLS over the pooled dictionary (all candidates of all neurons, no one-per-neuron rule), and true OMP beside it.
9. Scores of J* on held-out tokens, then perplexity and a task score, with several calibration draws.
10. For version 2: the selector without the low-rate term, then with it.

## 7. Sources

**Read (fetched).** arXiv pages `https://arxiv.org/html/<id>` for:
2608.15567, 2505.03373, 2512.01546, 2403.12983, 2302.04089, 2612.05711, 2501.09412, 2609.06161, 2612.29914, 2504.09629, 2505.07004, 2301.00774, 2210.17323, 2208.11580, 2102.05426, 2406.17542, 2405.18886, 2410.06040, 2506.13771, 1707.06342, 1707.06168, 2401.15024, 2312.11983, 2608.02829, 2309.01885, 2403.07134, 2307.00498, 2308.07209, 2602.06694, 2406.13474, 2402.08958, 2506.12040, 2607.03057, 2602.02546, 2605.18331, 2603.28845, 2310.08659, 2402.02446, 2004.10568, 2612.41241.
`https://arxiv.org/pdf/<id>` for: 2611.20384, 2508.20293, 2609.38521, 2606.07819 (abstract), 1111.0522v1, 1611.07628, 2007.13171.
Others:
- https://www.esann.org/sites/default/files/proceedings/legacy/es2010-88.pdf (EEM-ELM)
- https://research.cs.aalto.fi//aml/Publications/Publication215.pdf (Binary/Ternary ELM)
- https://www.southampton.ac.uk/~sqc/listP/c-icann1991.pdf (multi-output OLS for RBF)
- https://proceedings.mlr.press/v97/peng19c/peng19c.pdf (collaborative channel pruning)

**Fetched, only scanned for the words down projection, refit, eliminate, Schur; no use made of them beyond that:** 2512.21651, 2610.16020 (QEP theory), 2607.07964, 2609.31009, 2608.14149, 2506.08436 (Olica), 2602.04929, 2609.16338, 2604.07955, 2612.37417, 1907.05686, 2611.40797, 2609.31631 (OMP-MoE: OMP on experts, not neurons), 2505.18413 (LatentLLM: joint low-rank decomposition of v and o; read it before any claim on v and o).

**Seen only in search results, not read:** OATS 2409.13652; GRAIL (through 2608.02829); OMP-ELM (doi 10.1515/jisys-2014-0095); OP-ELM; the 1991 IEEE Trans. Neural Networks version of the RBF paper; PiSO (2606.10890).

**Could not reach or did not find:** the Blumensath and Davies note on OMP versus OLS (known here only through 1111.0522); code repositories of SchurQuant, SPAP and FASP (no link in their pages, repositories not searched separately).
