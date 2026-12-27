# STATEMENT: what the unified statement could be
Sun Dec 27 02:12:32 CET 2026. Labels as in GAPS.md.

## First, the sober reading
The record is an accounting identity (d' = d + G + E(h) + I, published), one measured regularity (a coded block's error is partly replaced along a damaged stream, and the replaced share can be read on the block alone), and one intervention (weight the calibration by attention received). The regularity is worth this: it explains why adding single damages fails and why redrawing on top overcounts. It does not save an assembly and does not yet beat one.
v4 is best described as a decomposition with a closure. It is not a law in the sense of a formula with few numbers: it reads 54 pairs and carries the whole network.

## The one object
Let W be all weights, dW the coder's error, F the Fisher metric at the output, J_k(x) the derivative of the final state with respect to the weights of group k at stream x.
- **Order 2 (DERIVED, known: a Gauss-Newton form).** KL = 1/2 sum_(k,l) dW_k' G_kl dW_l, G_kl = E[J_k(h)' F J_l(h)].
  - diagonal blocks: the sum of the singles;
  - off-diagonal blocks: coherence between groups. Mean zero over independent unbiased draws, so joint / sum = 1 + a random offset that does NOT shrink with the step;
  - inside a diagonal block: the metric a coder should minimise. For the keys, token j has weight sum_t A_tj (1 - A_tj) times the squared spread of the values. GPTQ puts 1. **That is the prescription pillar: a wrong G_kk.**
- **Order 4.** G_kk must be evaluated on the damaged stream: J_k(h + d) in place of J_k(h). The kernel K_k(x, x') = tr[J_k(x) S_k J_k(x')'], S_k the coder's covariance, gives c (off-diagonal) and r2 (diagonal). **That is the prediction pillar: the same form, at a displaced state.**
So yes, one object is behind both: the coder's covariance against the network's reading metric, K_k(x, x') weighted by F. The coder minimises its diagonal at x = x' = h, with the wrong weight. The propagation law needs its values at x' = h + d.
**Theorem or accounting?** At order 2 a theorem, and an old one. At order 4 it would be a theorem if (i) errors are independent between groups and symmetric, (ii) first order in each dW_k suffices, (iii) the cross term (d) of GAPS.md is kept. v4 drops (d) and reads c in the block's own output metric, not in F. As v4 stands, "one object" is a useful accounting. It does yield one testable prediction, below (U4).

## Candidates
| | statement | status | P(survives a second family and three seeds) | novelty |
|---|---|---|---|---|
| **U1** | **Two causes of forgetting.** Along a damaged stream a coded MLP loses 1 - c = kappa t + loss. kappa hardly depends on the coder or on the direction of the inherited error. The loss is the internal activity the inherited error removes; it is odd in d, vanishes when each token receives another token's error, and vanishes with the step for an unbiased coder | split DERIVED, both parts seen on one model (TOY, exploratory; POST HOC on saved arrays) | .60 whole; .75 for the token-shuffle fact alone; .50 for kappa within 25 % between coders | medium. Closest: the interaction term of 2608.08188 (energy only), opposition to inherited error of 2609.11716. The split and the shuffle test are not in the notes on disk; no search was made for them |
| U2 | **Regime statement.** Displacement t decides whether damages add. Interaction over source is 2 kappa t + O(t^2), so for t under .02 the assembled KL is the quadratic form G, up to a coherence offset; above it, state dependence takes over | order DERIVED; kappa about 1.5 on raw errors, 2 to 3 on residuals | .70 | low to medium. The linearity theorem (2411.17525) and the saturation papers hold the two ends; the scale t and its constant are the addition |
| U3 | **v4 predicts the joint within 15 % on any unsaturated arm** | MEASURED near this level for v3 | .35 | medium, and little use: the assembly on 32 windows is as good |
| U4 | **Prescription from the same object.** Coding k and v in the metric G_kk cuts the assembled damage wherever few tokens hold the attention, and the gain grows with that mass | MEASURED once, factor 3.3 with a crude weight (point 166) | .45 for 20 % under sequential calibration on two models; .65 for some gain | low to medium; aespa and BoA unread |

## The statement I would bet on (U1 + U2), P = .50 as a whole
> The damage of a quantization is set by two things: the size of each block's error in the metric in which the rest of the network reads it, and the displacement t of the stream that these errors make together. While t is small the damage is a quadratic form and single blocks nearly suffice. Beyond that each block's error is replaced as the stream moves, at a rate kappa t that belongs to the block, plus a second loss that appears when the inherited error removes the signal the block responds to. The first is there in a random network. The second needs an error correlated with the token, and it is what separates coders that delete from coders that add noise.

Why this one and not v4: it says something false if wrong, it has a derivation for its form, and it names what differs between two quantizations of equal single damage.

## What a predictor is made of
| quantity | where it can be read |
|---|---|
| single damage, the metric G_kk | one group, clean stream |
| kappa | one group, any displacement of known norm, token-shuffled. Derived for random weights |
| signal loss | one group, but at the REAL inherited error. A synthetic displacement gives zero: **provably not readable on clean streams alone** |
| t | needs all groups together: a rollout of the law, or the assembly |
| coherence offset | needs pairs. Not readable on blocks alone (same singles, different joints: point 143, T6) |
| cross term (d) | needs the downstream network |

## Identity against content
Identity: the recursion; 1 + r2 - 2c; 1 - c = I2/2 + (1 - r2)/2; the coefficients as second moments; the odd slope of c as half that of r2.
Content: kappa common to coders and directions; the loss gone under shuffling; the loss gone at small steps; the probe landing where the assembly goes; the factor 3.3.
