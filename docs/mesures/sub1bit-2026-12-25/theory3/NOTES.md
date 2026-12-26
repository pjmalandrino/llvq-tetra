# The first block: theorem, tests, prior (third theory agent, 2026-12-25)
Labels: measured / computed / fitted / derived. CPU, float cuts, untrained, exploratory unless a prediction file is named. Models: Q06, Q17 (Qwen3 0.6B, 1.7B), SM (SmolLM2-360M).
Ranks of the recipe at 1.0 b/w. KL: first 5 windows of 2,048 of each corpus, position 0 kept (protocol of ideas2/usable/xmodel.py; the CPU reproduces its text-only row to 4 digits).

## 0. Verdict
There is a theorem, and it is elementary. It says exactly which tokens a cut fitted on a text protects, and gives the error of the first block on any text from token counts.
It does NOT explain by itself why the first block is the fragile one: the mismatch between calibration and target is as large in every block (section 4). What singles
out block 0 is that its attention output IS the stream (99 % of its energy on Qwen, 66 % on SM, under 10 % in every other block): nothing is left of the original to protect it.
Counts predict the ERROR to a few percent. They do not predict the LOSS once the error is large: there the loss rises far faster than the error.

## 1. Propositions
Setting. x_t = Norm(E_t) for token t, one vector a token (pre-norm, no learned absolute position; rotary positions act after q and k). W is q, k or v, y_t = W x_t.
Text law q on tokens; M_q = sum_t q(t) y_t y_t'. A cut keeps Pi W, Pi an orthogonal projection of rank r. Pi_p: the best one for the calibration law p (top r eigenvectors of M_p).
D_q(Pi) = mean squared output error on q.

P1 (exact form; any replacement W^ of W, coded or not). D_q(W^) = sum_t q(t) e_t with e_t = |(W - W^) x_t|^2. It is LINEAR in q, e_t is a table of V numbers computed once, and no other property of
the text enters. For the cut, e_t = |(I - Pi_p) y_t|^2, D_q = tr((I - Pi_p) M_q). A token absent from calibration has this same e_t: it enters through Pi_p only.
Proof: the input at a position is a function of its token alone; sum over positions; tr. []
  Relative error on q: sum q e / sum q n, n_t = |y_t|^2. Worst text: a single repeated token, max_t e_t / n_t (a ratio of linear forms is largest at a vertex).
  At distance TV from p: D_q <= D_p + TV(p,q) (max e - min e).
P2 (coverage; any block, any matrix). Let r_i = (I - Pi_p) y_i at position i and G any event of positive calibration probability ("the input is token t", "the text is French", a feature is on). Then
        |E_p[r | G]|^2 <= lambda_{r+1}(M_p) / p(G).
Proof: residual second moment (I - Pi) M_p (I - Pi) has top eigenvalue lambda_{r+1}. For the unit u along E[r|G]: p(G) (E[u.r|G])^2 <= p(G) E[(u.r)^2|G] <= E[(u.r)^2] <= lambda_{r+1}. []
  At block 0 with G = token t: e_t <= lambda_{r+1} / p(t). So a frequency p*(t) = lambda_{r+1} / (eps n_t) guarantees relative error eps; below it nothing is guaranteed but e_t <= n_t. And, on any text,
  D_q <= sum_t q(t) min(n_t, lambda_{r+1}/p(t)): a certificate from counts and one eigenvalue.
P3 (price of a prior). Pi_a = best cut for (1-a) M_p + a M_g. Then D_p(Pi_a) rises and D_g(Pi_a) falls with a, and
        D_p(Pi_a) - D_p(Pi_0) <= a/(1-a) [D_g(Pi_0) - D_g(Pi_a)].
Proof: optimality of Pi_a: (1-a) D_p(Pi_a) + a D_g(Pi_a) <= (1-a) D_p(Pi_0) + a D_g(Pi_0). Monotone: write it for two weights and add. []
  With an eigengap at r, Pi_0 is a stationary point of D_p, so the cost on the calibration text is O(a^2) and the gain on g is O(a): insurance whose premium is second order.
P4 (weight with no setting). For any text law in the segment [p, g], the relative regret D_q(Pi) / min D_q is largest at an end. Proof: numerator linear, denominator concave (a minimum of linear forms),
  so {q : D_q - c min D_q <= 0} is convex. [] So the minimax weight over the segment solves D_p(Pi_a)/D_p(Pi_0) = D_g(Pi_a)/D_g(Pi_1): one equation, unique by P3 (attained up to the
  jumps of a projection). This is Fair PCA (1811.00103; 1902.11281) with the two "groups" being the calibration text and the vocabulary; the mathematics is theirs, the use is ours.
P5 (regret of the cut). D_q(Pi_p) - D_q(Pi_q) <= <Pi_q - Pi_p, M_q - M_p> <= |M_q - M_p|_* . Proof: subtract the optimality of Pi_p for M_p. []

v: P1 exact. q, k: P1 exact at their own output; the pattern reads q_i.R k_j, bilinear, then the softmax: a function of the two tokens and their distance, no longer linear in q.
o: its input is z_i = sum_j A_ij v_j, a function of the PREFIX, so counts do not determine its second moment. If tokens are exchangeable they do, but not linearly; if moreover the pattern does not depend on the values,
E z_h z_h'^T = S_hh' Cov_q(v_h, v_h') + m_h m_h'^T, S_hh' = E sum_j A^h_ij A^h'_ij (derived, not tested separately). In practice: shuffle the tokens and run block 0 alone.
Learned absolute positions: x depends on (token, position), P1 holds on the pairs. Everything after block 0: P2 to P5 hold, P1 does not (the input is no longer a finite table).

## 2. Tests of the exact part
- The table's second moment equals the hooked one to 1e-6 (measured, three models). P1 checked; P2: largest p e / lambda over the vocabulary 0.10 to 0.38, never above 1. The certificate is valid and LOOSE: v on validation 0.157 for a bound of 0.62.
- Counts only, whole attention of block 0 (q, k, v and o cut), against the real text, over ten token streams: off by 4 % on average on Q06 (2 to 7), 6 % on Q17 (3 to 9), 9 % on SM (1 to 28).
- Median relative error of v by calibration count 0 / 1-9 / 10-99 / 100+: Q06 .37 .31 .23 .02; Q17 .34 .28 .17 .01; SM .11 .13 .11 .02.
- Ranking of the nine corpora by KL, Spearman: Q06 0.97, Q17 0.97 for the group error from counts. But the plain share of tokens never seen in calibration does as well (0.97 and 0.97), and on SM the group error FAILS (0.48) where
  v's own error and the unseen share give 0.87. The theorem adds nothing to the ranking; it adds the level, the weight of the prior (section 3) and the choice among priors.
- Across models, D on WikiText from counts: .140, .090, .00006 for Q06, Q17, SM; map KL .212, .087, .00006. KL/D = 1.5, 1.0, 1.1 over a range of 3,300. Llama (map's E only): .022 for .009.
  Where the gap comes from (computed): the embedding table weighted by frequency. A RANDOM matrix of v's shape on the true input loses 14.9 % on Q06, 12.3 % on Q17, 1.4 % on SM; the weights alone on a white input lose .41, .39, .32.
  X4: restricting Q06 to ids under 49,152 moves v's loss from .151 to .142, and those ids carry 96 % of Q06's KL on Python: vocabulary size is out.

### Frozen predictions (PREDICT.md)
| | predicted | measured | |
|---|---|---|---|
| Q06 dclm, arc, docs, rust | .654 .943 1.743 2.428 | .518 .596 1.202 1.647 | 3 of 4 within 1.5, order right |
| Q17 the same | .315 .550 .822 1.408 | .215 .343 .692 .884 | 2 of 4 within 1.5, order right |
| A: 6 of 8 | | 5 of 8, all too high | NOT reached, not refuted |
| B: SM, nine corpora within 3 | | 5 of 9 | NOT reached |
| B: ARC the worst on SM | 2.6e-3 | 4.6e-5, second lowest | REFUTED |
| B: all under 0.02 nat on SM | | largest 5.0e-4 (Rust) | holds |
| D: identity useless | at least .80 of text only on Python | 2.044 / 2.168 = .94; C4 1.04 | holds |
| D: merge beats identity by 1.8 | | 2.8 on Python, 1.7 on French | holds (the line was on Python) |
| E: noise under half the cut on Python | | .118 for 2.25 | holds |
| E: noise within a factor 2 on validation | | .083 for .240 | FAILS (2.9) |
| E: blocks 3 and 9 at least 2 times less than 0 | | 25 and 21 times | holds |
| F: X4 | | 96 % and -6 % (v), -9 % (q) | holds |
| G: three models within 3 at D = .10 | | Q06 .113, Q17 .104; SM .0033, at D .05 (the rank jumps) | Qwen pair holds, SM REFUTES |
| H: KL(Python)/KL(val) at a quarter of the error between 2 and 6 | | 1.61 | outside, BELOW |

### What H says, the main reading on the loss
Error times t, Q06: KL/t^2 = .113, .149, .240 on validation and .182, .288, 2.25 on Python at t = 1/4, 1/2, 1. At a quarter of the error the two corpora differ by 1.61 where counts say 1.87: the quadratic law with ONE sensitivity
holds. At full size Python is 12 times above it. White noise of the same energy at every token stays at .118. So the off-domain collapse is a cliff met by a coherent error (the same token
always gets the same wrong vector), not a larger energy. The exponent 3.3 of KL on D is a FIT that hides this cliff. We have no theory of where the cliff is.

## 3. The prior
Same rank, trace-equal mixtures, weight 0.2, Q06, KL (measured; merge and uniform re-read): 
| | val | C4 | French | Python |
|---|---|---|---|---|
| text only | .243 | .583 | 1.390 | 2.168 |
| identity | .252 | .608 | 1.285 | 2.044 |
| uniform tokens | .235 | .447 | 1.046 | 1.020 |
| merge order | .249 | .398 | .771 | .729 |
| self-generated | .244 | .383 | .759 | .814 |
All are the same estimator M_a = (1-a) M_text + a M_g. The theory prefers the g whose table is nearest the expected texts: smaller D_q. Counts alone gave the order self <= merge < uniform < identity < text on Python and French; measured the same up to a tie between self and merge.
Identity: spends rank on directions no token uses. Uniform: every id gets the same mass, so rare ids take rank that texts do not repay (a reading); mixed at 0.2 it still helps block 0; alone it is 10 times worse than the text on validation (cut0.log). In
2410.17170 uniform tokens calibrate the WHOLE model alone: a = 1, and later blocks read a joint law that i.i.d. tokens do not have. Both failures are what P3 and P1 say; the second was not tested here.
Weights:
- In-domain: leave-one-out likelihood of the calibration counts, a = .077 (computed). This is the Good-Turing kind of answer: right for unseen text of the SAME source (KL optimum on validation: .1 on both models), blind to a change of source. No estimator from one corpus can see it.
- Known target counts: argmin over a of D from counts. Against the tables read before: grid optimum by counts / by KL. Q06 val 0/.1, C4 .2/.3, GSM .3/.2, French .5/.5, Python .5/.5; Q17 0/.1, .2/.2, .3/.5, .5/.5, .5/.5. KL lost by trusting the counts: 7 % once (Q17 validation), 1.7 % or less in the nine others. No refit.
- Unknown target: P4 gives a* = .48 (Q06), .46 (Q17), .61 (SM), regret at most 8 to 9 % in error at both ends, against 50 to 66 % (Qwen) and 875 % (SM) on the vocabulary side with no prior. Read at .5: validation KL +16 % and +11 %, Python 5.3 and 8.7 times lower.
  One weight for the four matrices, group error from counts. The choice between .08 and .48 is a choice of what one insures, not a constant.
  Not derived: the merge-order law 1/(id+10) itself (Zipf, taken from the earlier agent).

## 4. Beyond the first block
Definition. S_l(p->q) = D_q(fit under p) / D_q(fit under q), the calibration sensitivity of matrix l; computed from two second moments per matrix, no loss, one pass a corpus.
- Low-rank cut of v, Q06, held-out windows (computed): Python 2.55 at block 0, median 2.53 over blocks 4 to 24, highest 3.44 at block 1; French 3.23 and 2.08; C4 1.25 and 1.20. REFUTES my frozen line (block 0 at least 1.5 times the median). The blind spot is general.
- Refit of a kept set K after deleting R: for each q, D_q(B_p) = D_q(B_q) + tr((B_p - B_q) C_KK^q (B_p - B_q)^T) (derived, Pythagoras). The set enters the first term, the coefficients the second; B_p - B_q = D_R times the difference of the
  regressions of deleted on kept activations. Blocks 3, 14, 20 (computed): on Python the refit alone closes .63, .59, .60 of the gap, on French .75, .74, .67; the neurons alone close -1.40 to .15. So choosing neurons on the target and refitting on WikiText is usually WORSE than both on WikiText.
  This is the L2 form of the earlier agent's .477 -> .176. (Frozen: refit at least .60: two of three; neurons under .30: holds.)
- Why block 0. Pre-norm blocks read the stream divided by its norm, so the natural unit is D_l = E_l x share_l, share_l = energy of the group's output over the stream's after the addition. Attention share: .99, .99, .66 at block 0 (Q06, Q17, SM), .01 to .10 elsewhere.
  Equal relative noise on Q06 at blocks 0, 1, 3, 9: KL .083 .0076 .0033 .0039, shares .989 .088 .079 .073 (frozen, PREDICT-3: within a factor 2: holds, at the edge: 1.98).
- After the fact: over all blocks, both groups, three models, 176 float splices of the maps: KL = 1.0 x D_l nats, no constant fitted. Last 4 blocks out (152): median ratio .99, slope .97, spread a factor 1.75 (log-sd .56; .90 with E alone), Spearman .79. It is
  a unit, not a map: inside one model and one group the rank correlation is only .14 to .61. Frozen for Llama in PREDICT-4. That the constant is 1 is measured, not derived.
General statement: loss of a cut = share in the stream x energy the calibration did not cover x a sensitivity near 1, as long as D is small (about .05); above, a cliff.

## 5. Level of the trained loss
Proposition (derived). Trained coordinates theta (scales), final error e, Phi = span of its derivatives, P the Fisher projection. After training K' = 1/2 |(1-P)e|^2 = (1-s) K, s = |Pe|^2/|e|^2. If the law of the DIRECTION of e depends on the level K only, K'/K is a function of K
common to all models; if the direction is fixed the exponent is exactly 1. In general exponent = 1 - K s'(K)/(1-s). The closed forms matter because they remove the part of e that is linear in kept activations, whose size does depend on the model; what is left is closer to a common direction law. That last step is a hypothesis.
Check on what exists: final over zero-step .730, .693, .693, .694 at 1.105, 1.432, 2.043, 2.506 nat, families alternating Q06, SM, Q06, SM: one function of the level fits. The power .882 would give .730, .708, .679, .663: up to 5 % off, the last points flatten.
Refutes it: one model, one level, two kinds of residual error (products or neurons in the MLP; or cut only against code only at ranks giving the same zero-step loss), 512 global steps each. If the two ratios differ by more than 5 %, level alone is not the variable. Not run (gradient steps, GPU).

## 6. What a paper can state
Theorem: P1 to P5, short linear algebra. P1 is arithmetic, P4 is Fair PCA, P2 we did not find in this setting (two searches, not exhaustive). Model: exchangeable tokens for o; quadratic loss at small error; loss in units of the stream. Fit: exponent 3.34, the merge-order law, the constants of section 5.
Each with its confirming and refuting experiment:
- P1/P2 with counts: confirmed on 3 models x 9 corpora to 4 to 9 % in error. As prediction of loss it would be refuted by a corpus with a high error and a low loss: SmolLM2 on ARC is one.
- P3/P4: confirmed on 2 models x 5 corpora in the choice of weight. Refuted if, on a third model whose block 0 is really cut, the counts' weight loses more than 10 % of KL on two corpora.
- D_l as the unit: PREDICT-4 on Llama.
Application under one bit: (i) block 0's attention output replaces the stream, so give it bits by D_l (rank 1.36 times larger brings Q06 to Q17's loss); (ii) calibrate every closed form under M_a, a from P4. At block 0 the prior needs no text. In later blocks S_l is as large but i.i.d. tokens are not a valid
prior (cut_mid.log: at blocks 10, 14, 18 merge-order tokens gain 13 % on Python where self-generated text gains 36 %): there the prior must be text. (iii) the MLP: keep the neurons chosen on WikiText, refit `down` on a mixture.
Answer to 2612.30995's open question, modestly: the first attention is fragile because it is the only one whose output is the whole stream; off-domain because its cut follows calibration token frequencies.
Known already: early layers follow the token law (TASA 2607.00908); the first layer as an extension of the embedding (2406.19384); small stream at layer 0 (2612.38796); mixtures of Hessians (2502.18424).

## 7. Limits
Untrained float cuts; one draw per prior; 5 windows a corpus (4 for the noise); block-0 results do not say what training does afterwards. SM and Q06/Q17 read different tokens of the same text. X1 to X5 run; X6 not. Files: s1 to s8.py and logs, k_*.log, PREDICT*.md, PREDICT.sha256.
