# NOTE: the variable the law's scalars miss is the OFFSET of the clean error and its alignment across blocks (origin/pair, 2026-12-29)
**Verdict: found, and it passes a blind test built from it; the law it gives is rough (12 % on blind arms, where the full map is at 1 to 2 %).**
1. **The variable.** m_k = L_k abar_k, the token mean of the clean error of MLP k (abar_k = the ORIGINAL's mean hidden activation): a constant shift written at every position. It is 8 to 12 % of each block's clean error in four classes of five (none in the activation-aware cut), so no per-block scalar sees it, but the shifts of the 26 blocks ALIGN for structured cuts and not for noise. A second, smaller number goes with it: the same-token coherence across blocks of the remaining, fluctuating part.
2. **Formulas** (*computed* from the weights and one token sample of the original, hbar_k = rms |h_k|): Omega = |sum_k m_k/hbar_k|^2 / sum_k |m_k|^2/hbar_k^2;  c_f = sum_{k != l} E<e~_k, e~_l>/(hbar_k hbar_l) / sum_k E|e_k|^2/hbar_k^2;  first-order weight Ko = 1/2 E_y[(sum_k <gamma_k, m_k>)^2], gamma_k = the output score's gradient summed over positions.
3. **Numbers** (level .05 / .15; J/PS = joint over plain sum, 32 windows, window median): noise Omega 1.0, c_f .00, J/PS 1.07 / 1.15; pruning 1.7 / 2.1, .05 / .10, 1.31 / 1.64; SVD cut 3.2 / 3.2, .44 / .52, 3.10 / 4.27; activation-aware cut no offset (share .0002), .01 / .00, 1.11 / 1.18; deletion 3.4 / 4.0, .07 / .11, 1.46 / 1.41.
4. **The pair.** Pruning and the SVD cut: joints .162 and .573 nat at .05 (.653 and 1.919 at .15). With the offset subtracted (writer unchanged, a bias correction from L abar alone) *measured* on 32 windows: .112 and .249 (.453 and 1.093). J/PS after correction: noise .95 / 1.00, pruning .93 / 1.12, deletion .96 / .98, act.-aware cut unchanged 1.11 / 1.18, SVD cut 1.33 / 2.37. Swap (4 windows, K0): pruning's own error with the SVD cut's offsets .463 for .176; noise with them .377 for .110.
5. **Sealed prediction on the ten known arms: NOT blind, and it is a fit** (four hand-fitted constants): law J_bc = 1.12 Kfl exp(-kappa)(1 + 33 eps c_f^2), J = J_bc + 1.6 Ko. In sample: mean absolute error 7.8 % on J/PS, rank correlation .855: the order's kill line (.9) FAILS on the rank, holds on the error (25 %). The pass-free coherence alone (offsets plus fluctuation, identity transport) has rank correlation .92 and gives no level.
6. **Blind classes** (sealed 08:20:35, 6de3dc22, before any coded or single-block pass of them): a projector cut of the writer in a random basis of the stream, the SAME basis for the 26 blocks (Qs: Omega 6.0, c_f .37 / .41) or an INDEPENDENT basis a block (Qi: Omega 1.3 / 1.7, c_f .02 / .06), same clean error, same kappa. *Measured*, 32 windows, window median: plain sums .118 and .120 (.368 and .380); joints .323 and .127 nat (1.186 and .479): 2.55 and 2.48 apart at equal plain sum, by construction of the variable. J/PS: Qs 2.76 / 3.19, Qi 1.06 / 1.27. With the correction: .176 and .110 (.643 and .383), J/PS 1.54 / 1.78 and .93 / 1.01.
7. **Blind verdict.** K1 (8 sealed nat numbers, with and without correction, within 25 % on average): HOLDS, 12.7 % on the sealed 4 windows (signed -20, -24, +21, +8, -17, +3, -1, -9), 12.1 % on 32 windows (worst +26). K2 (Qs above Qi in J/PS): HOLDS, 2.6 and 2.5 for a predicted 1.7 and 2.1. K3 (correction lowers Qs by 10 % at least): HOLDS, 45.5 % and 45.8 %; Qi 13 % and 20 %. My odds were .40, .90, .85.
8. **What it adds to the law.** "kappa plus offset plus coherence" reaches 8 % in sample and 12 % blind; the map is at 0 to 8 % (mean 1.6 %), the best constant times the plain sum at 21 to 25 %. So no: it does not reach the map's accuracy; it names what the map carries that kappa does not, and it turns one part of it into an action (subtract L abar).
9. **What does not hold.** The first-order quadratic form does not carry the factor: it gives 1.2 to 1.6 x the plain sum for the SVD cut (3.1 to 4.3 measured); the carry goes as amplitude^2.9 there. The coherence term rests on one known class. The law needs one or two quarter-amplitude passes of the original a candidate (the class-free Fisher version did not run). The activation-aware cut's 1.11 to 1.18 has no offset and no coherence. One model, writers of MLPs only.
10. **Prior art.** The correction is known ("bias correction", Nagel et al., ICCV 2019). New here if it survives a literature check (not made): the super-additivity over the plain sum read as aligned offsets, and the class defined by Omega and c_f.
11. **For the lab's coders (writers only).** Sign code with row scales: Omega 3.8, c_f .30; joint 5.77 -> 2.30 nat with the correction (4 windows). Rounding at 3 bits: Omega 1.5, .482 -> .439. At 4 bits: Omega 1.03, nothing to gain. The offset is given by the weights and abar alone (97 to 100 % of the gain of the oracle mean; 84 % for the SVD cut at .15).

## 1. What was run
Qwen3-0.6B-Base, down_proj of the MLPs of blocks 1 to 26, the class test's bench and code (theory10/class, copied; read-only there). The five classes at clean error .05 and .15 were rebuilt from regenerated Grams: 260 matrices of 260 bit-identical to the class test's manifests (sha256). My K0 and joints on the first 4 windows reproduce the class test's to 4 digits (K0 of the rank cut at .05: .6026 for .6026; joint .5077 for .5078).
Labels: *measured* = a pass of a model; *computed* = from weights and the original's statistics. "4w" = first 4 validation windows, CPU; "32w" = the 32 validation windows.
The GPU was held by other jobs most of the morning (trainings of 18 minutes in a chain); the dissection was done on CPU on 4 windows, the blind classes and the bias-corrected known arms on 32 windows.

## 2. The candidates of the order, each as a number (*computed*, 4,096 train tokens of the original, median over the 26 MLPs unless said)
| level | class | J/PS (32w, class test) | share of the error along the token's own state | signed <e,h>/h^2 | share in the top 64 directions of the stream | participation ratio of the error | token kurtosis | cross-block coherence C_I | offset share | offset coherence Omega | c_f |
|---|---|---|---|---|---|---|---|---|---|---|---|
| .05 | N noise | 1.09 | .0010 | -.0000 | .063 | 109 | 1.20 | 1.00 | .078 | 1.02 | -.002 |
| .05 | P pruning | 1.32 | .0012 | -.0003 | .071 | 90 | 1.19 | 1.16 | .098 | 1.66 | .045 |
| .05 | R SVD cut | 3.06 | .0105 | -.0058 | .136 | 36 | 1.23 | 1.50 | .124 | 3.19 | .444 |
| .05 | RA act.-aware cut | 1.11 | .0016 | +.0006 | .065 | 287 | 1.25 | 1.01 | .000 | (no offset) | .015 |
| .05 | M deletion | 1.46 | .0072 | -.0011 | .051 | 87 | 1.23 | 1.16 | .080 | 3.43 | .068 |
| .15 | N | 1.15 | .0010 | -.0000 | .063 | 109 | 1.20 | 1.00 | .078 | 1.02 | -.002 |
| .15 | P | 1.66 | .0018 | -.0010 | .066 | 100 | 1.20 | 1.21 | .085 | 2.05 | .097 |
| .15 | R | 4.12 | .0128 | -.0090 | .106 | 62 | 1.25 | 1.43 | .091 | 3.23 | .523 |
| .15 | RA | 1.14 | .0027 | +.0023 | .051 | 385 | 1.24 | 1.01 | .000 | (no offset) | -.003 |
| .15 | M | 1.43 | .0137 | -.0023 | .057 | 101 | 1.19 | 1.20 | .078 | 3.97 | .111 |

Definitions. e_k = L_k a_k the clean error of MLP k at a token, h_k the stream it reads, hbar_k its rms norm, m_k = L_k abar_k the OFFSET (token mean of e_k), e~_k = e_k - m_k.
C_I = E|sum_k e_k/|h_N||^2 / sum_k E|e_k/|h_N||^2 (identity transport). Offset share = sum_k |m_k|^2/hbar_k^2 over sum_k E|e_k|^2/hbar_k^2. Omega = |sum_k m_k/hbar_k|^2 / sum_k |m_k|^2/hbar_k^2. c_f = sum_{k != l} E<e~_k, e~_l>/(hbar_k hbar_l) over sum_k E|e_k|^2/hbar_k^2.
Rank correlation with J/PS over the ten arms: C_I +.92, c_f +.90, participation ratio -.88, offset share x Omega +.82, share along the own state +.71, top 64 +.45, kappa +.21, token kurtosis -.04. The class test's scalars (kappa, D, Y, Frobenius) were between -.6 and +.6.
What each candidate of the order gives:
- Orientation against the token's own state: ten times larger for the rank cut than for pruning (.0105 against .0012) but 1 % of the error; removing that component changes K0 from .603 to .391 (4w, *measured*): a part, not the cause. The offsets of R and M lean against the stream's mean (cosine -.16 and -.21 to -.29), P's do not (-.01).
- Dominant directions of the stream: the rank cut's error sits twice more in the top 64 (.136 against .071), below the write's own share (.125 at 64; .052 in the first direction against .005 for the error).
- Spectrum: participation ratio 36 to 62 for the rank cut, 90 to 109 for pruning and noise, 287 to 385 for the activation-aware cut, whose J/PS is the lowest: the spectrum does not order the classes by itself (RA is the most spread and N is not).
- Coherence across positions and tokens: a permutation of the tokens (the same for all blocks) leaves K0 at .526 for .603, a different permutation a block at .396 (4w): what counts is not which token gets which error but the part of the error that is the SAME at every token. Removing the token mean: .305. The token mean alone: .234, more than the whole plain sum (.166).
- Coherence across blocks: C_I, 1.5 for the rank cut against 1.16 for pruning; split below into offsets and fluctuation.
- Correlation with the inherited gap: in the assembled model the gap of the rank cut grows in AMPLITUDE linearly with depth (t = |d|^2/|h|^2 = .010, .021, .031, .043, .055, .073 at blocks 2 to 7, to .18 at block 16; noise .010, .017, .022, .024, .027 to .035): the class test's own probes, read again.
- Sensitivity of the output to a unit write (the pull-back of the Fisher metric): it is already inside the plain sum (single-block KL per unit of clean error: rank cut 1.7 x noise at .05); it does not separate the pair's factor.

## 3. The dissection (4w, level .05, *measured*, K0 = the original carrying the clean errors of the 26 MLPs; plain sums .0985 noise, .107 pruning, .166 rank cut)
| field injected | noise | pruning | SVD cut |
|---|---|---|---|
| whole clean error | .110 | .176 | .603 |
| token mean removed | .092 | .129 | .305 |
| token mean alone | .013 | .037 | .234 |
| own fluctuation + the rank cut's offsets | .377 | .463 | - |
| rank cut's fluctuation + this class's offsets | .331 | .346 | - |
The offsets are 8 to 12 % of the clean error energy of a block in every class but the activation-aware cut (noise .078, pruning .098, rank cut .124, deletion .080; that is why the class test's "mean share" supposition failed): they differ by their alignment across blocks, and a uniform shift is not averaged by attention across positions.
Scaling (rank cut, .05): K0 at amplitude 1, 1/2, 1/4: .603, .080, .0168, so 16 x K0(1/4) = .269 = 1.62 x plain sum, and the exponent between 1/2 and 1 is 2.9, not 2. The offsets alone: .234, .0416, .0094 (exponent 2.5 then 2.1).
First-order pieces (16 x K0 at quarter amplitude, 4w): offsets Ko / fluctuation Kfl / whole / plain sum: noise .013 / .083 / .096 / .099; pruning .036 / .098 / .128 / .107; rank cut .150 / .158 / .269 / .166; act.-aware cut .001 / .186 / .188 / .165; deletion .046 / .194 / .227 / .178. At .15: .040 / .251 / .295 / .301; .101 / .358 / .431 / .350; .255 / .486 / .630 / .410; .004 / .791 / .798 / .508; .143 / .771 / .846 / .592.
A noisy cross-check by Fisher sketches (8 windows x 4 draws on CPU, 25 % of noise; the 32-window GPU version was queued behind other jobs all morning and cancelled; the quarter-amplitude passes above are the exact first-order numbers of this note): first-order share of the offset in the single-block KL .13 (noise), .18 (pruning), .42 (rank cut), .08 (deletion) for energy shares .078, .098, .124, .080; offset coherence in the Fisher metric 1.2 to 1.7 (pruning), 2.4 (rank cut), 3.5 to 4.0 (deletion).

## 4. Theory
First order. For a draw y_t ~ p_t at every scored position, let G_{k,t} = d(sum_t log p_t(y_t)) / d(write of MLP k at position t), on the ORIGINAL network (it contains the original's Jacobian J_k from block k to the end and the output score). To second order in the final displacement, KL = 1/2 E_y[(sum_k s_k)^2] with s_k = sum_t <G_{k,t}, e_{k,t}>:
  K0_1 = 1/2 sum_{k,l} B_kl,  B_kl = E_y[s_k s_l] = sum over tokens of <J_k e_k, F J_l e_l>,   PS_1 = 1/2 sum_k B_kk,   K0_1 / PS_1 = 1 + (sum_{k != l} B_kl) / (sum_k B_kk).
Split e_{k,t} = m_k + e~_{k,t}. Then s_k = <gamma_k, m_k> + sum_t <G_{k,t}, e~_{k,t}> with gamma_k = sum_t G_{k,t}, and the offset part of the form is
  B^off_kl = m_k' Gamma_kl m_l,   Gamma_kl = E_y[gamma_k gamma_l'],
a class-free matrix of the original: the sensitivity of the output to a UNIFORM shift written at block k and at block l. Two coherences multiply in it:
 (a) across positions: gamma_k is a sum over the 1,023 positions; a field that is the same at every token is not averaged by attention, a token-random field is. Measured: the offset weighs 2 (noise) to 5 (rank cut) times its energy share in the first-order single-block KL.
 (b) across blocks: m_k = L_k abar_k. The original has non-zero mean activations and its mean writes gbar_k = W_k abar_k persist with depth (the token mean is 24 to 63 % of |h|^2 of the stream; cosine of adjacent mean writes .50, .14 over all pairs). If L_k is independent of W_k (noise), the m_k are independent directions and Omega = 1. If L_k is correlated with W_k (any structured cut: kappa > 0), m_k has a component along -gbar_k (cosine -.23 to -.46 for pruning, rank cut, deletion) and the offsets of different blocks inherit the alignment of the mean writes: Omega = 1.7 to 4.0. The activation-aware cut keeps the top eigen-directions of W C W' with C the UNCENTRED Gram, so it keeps the mean write: m_k = 0 (share .0002).
Which property makes the off-diagonal terms large: the perturbation removes, at every block, a FIXED linear part of the write, and the writes of the blocks share directions that do not depend on the token (first the mean write, then the low-rank part of the fluctuation). The test by construction: the same projector cut in a random basis of the stream, SHARED by the 26 blocks (Qs: Omega 6.0, c_f .37 to .41) or INDEPENDENT a block (Qi: Omega 1.3 to 1.7, c_f .02 to .06). The SVD basis sits between (Omega 3.2, c_f .44 to .52; its removed subspaces overlap by .47 between blocks against .39 by chance).
Scalars: x = Ko / PS (first-order KL of the accumulated offsets over the plain sum; from the weights, abar_k and the class-free Gamma, or one quarter-amplitude pass of the original), Omega, c_f.
Hypotheses of the first-order form: small clean errors; the original's Jacobian; the cross term offset x fluctuation neglected (measured -4 to -13 % of the whole at quarter amplitude).
What is second order and beyond, and it is large here: (i) the carry is not linear at these levels: K0 of the rank cut goes as amplitude^2.9, and the offset costs the assembled model 1.1 to 2.7 times its first-order KL (J - J_bc over Ko, 4w: noise 1.1, 1.1; pruning 1.2, 1.9; deletion 1.8, 1.7; rank cut 1.9, 2.7 at .05, .15); (ii) what the coded blocks do on the displaced stream (kappa: the law's subject), third order in L; (iii) the coherent fluctuation of the rank cut costs more as the level rises (J_bc/PS 1.31 at .05, 2.35 at .15) while its first-order form does not single it out (Kfl/PS .95 and 1.19, below the activation-aware cut's 1.13 and 1.56). I have no first-order account of (iii): c_f orders it, a fitted term eps c_f^2 describes it, one class fixes that term.

## 5. Prior art, and what is new if anything
The correction itself is known. Subtracting the mean of a layer's output error is "bias correction" in quantisation: Nagel, van Baalen, Blankevoort, Welling, "Data-Free Quantization Through Weight Equalization and Bias Correction", ICCV 2019 (title and authors from memory, sure; the details of their data-free estimate of the mean, to verify). Other 2019 papers use a per-channel bias correction after quantisation (Banner et al., "Post training 4-bit quantization of convolutional networks for rapid-deployment"; Finkelstein et al., "Fighting quantization bias with bias": both to verify). No web query was made.
What this note adds, if it holds elsewhere: (1) the super-additivity of the joint over the plain sum of single-block KLs at equal clean error is read as the coherent accumulation across blocks of offsets that are each 8 to 12 % of the block's error; (2) a class is defined by whether its offsets align (Omega) and whether its fluctuation is coherent across blocks (c_f), two numbers computable from the weights and the original's activations; (3) pairs at equal clean error, equal lost response and equal plain sum can be built at will (Qs against Qi: plain sums within 2 %, joints 2.4 to 2.6 apart). I did not check the literature for (1) and (2): to verify before any claim.

## 6. The lab's products (requests of the coordinator)
(a) Offset coherence on the WRITERS, *computed*: sign code with one least-squares scale a row (clean error .43 to .53): offset share .113, Omega 3.75, c_f .30, C_I-like total 1.61: as coherent as the rank cut. Rounding to nearest, one scale a row, 3 bits (clean error .18 to .22): Omega 1.51, c_f .025. 4 bits (clean error .03 to .04): Omega 1.03, c_f .000: noise.
*Measured* (4w, CPU): sign code on the 26 writers, joint 5.77 nat, 2.30 with the bias correction (-60 %); 3-bit rounding .482, .439 (-9 %).
So a scalar rounding at 4 bits has nothing to gain; a sign code with scales has a factor 2.5 in KL to gain on the writers. Not checked: the lab's coders with error feedback (GPTQ) and trained scales, which may already absorb the offset; the other containers (gate, up, attention), where the offset is not L abar.
(b) The offset is given by the weights and the original's mean activation alone. Along the assembled models (4w) the token mean of the actual coded error L a(h + d) has cosine .75 to .92 (median over blocks; .75 and a minimum of .40 for the rank cut at .15) with L abar and a norm 1.09 to 1.21 times larger. Subtracting the displaced mean block by block instead of L abar: joints .1009 for .1024 (pruning, .05), .2033 for .2194 (rank cut, .05), .1848 for .1861 (deletion, .05); .388 for .389, .967 for 1.101, .596 for .614 at .15. The weights-only offset recovers 97 to 100 % of the gain, 84 % for the rank cut at .15.

## 7. What does not hold, what is weak
- The fitted law is a description of ten arms by four hand-fitted constants; its coherence term rests on ONE class (the SVD cut). Its in-sample rank correlation on the ten ratios is .855, under the .9 of the order's kill line; its mean absolute error 7.8 %.
- The law needs Ko and Kfl: one or two quarter-amplitude passes of the original a candidate (or the class-free Fisher sketches, whose precise version did not run). It is not pass-free; the pass-free numbers (C_I, Omega, c_f) ORDER the classes (rank correlation .92, .90) and do not give the level.
- The activation-aware cut has no offset and no coherence and still reads 1.11 to 1.14 x its plain sum on 32 windows (1.23 to 1.30 on the first 4): the law takes it through kappa only.
- Deletion: its offsets are the most aligned (Omega 3.4 to 4.0) and cost less than the rank cut's per unit (its J/PS returns to .98 with the correction): alignment is not the whole of the offset's cost, its direction counts (the Fisher weight of the offset in the single-block KL is .08 for deletion against .42 for the rank cut).
- The first-order quadratic form does not carry the factor at these levels: it gives 1.2 to 1.6 x the plain sum for the rank cut where the assembled model reads 3.1 to 4.1. The variable is first order, its price is not.
- The bias-corrected plain sums were not measured (26 passes a candidate): J_bc/PS divides by the plain sum of the uncorrected singles.
- One model, one corpus, writers of MLPs only, one seed of each random class. abar_k from 4,096 train tokens.
- Disk: my footprint reached 6.8 GB for a few minutes (Grams and candidates together) and stayed at 5.1 to 5.3 GB during the GPU queue, above the 5 GB of the rule.

## 8. Blind classes, full table (*measured*, 32 validation windows, class test's code; GPU 50 + 45 + 199 + 206 s)
Seal: PREDICT-PAIR.md, hashed 2026-12-29 08:20:35 (sha256 of PREDICT-PAIR.sha256: 6de3dc22d794db7e...), verified again after the runs (6 files OK). Before the seal I had of Qs and Qi: the weights-side numbers and three quarter-amplitude passes of the ORIGINAL on 4 windows. No coded model and no single-block pass.
| level | class | plain sum: median, mean | joint: median, mean | J/PS: median [se], mean | joint with correction: median, mean | J_bc/PS: median, mean | top-1 agreement %: plain, corrected | sealed J, J_bc (first 4 windows) | measured there | predicted ratio x PS (32w median): J, J_bc |
|---|---|---|---|---|---|---|---|---|---|---|
| .05 | Qs shared basis | .1178, .1199 | .3231, .3223 | 2.76 [.07], 2.69 | .1762, .1852 | 1.54, 1.54 | 73.4, 80.2 | .2339, .1342 | .2916, .1756 | .2685, .1540 |
| .05 | Qi independent | .1197, .1205 | .1268, .1285 | 1.06 [.02], 1.07 | .1103, .1123 | .93, .93 | 82.2, 83.3 | .1373, .1048 | .1136, .0969 | .1599, .1221 |
| .15 | Qs | .3677, .3700 | 1.1864, 1.1614 | 3.19 [.06], 3.14 | .6432, .6443 | 1.78, 1.74 | 53.6, 64.0 | .8681, .6203 | 1.0395, .6048 | .9752, .6968 |
| .15 | Qi | .3802, .3774 | .4787, .4757 | 1.27 [.02], 1.26 | .3825, .3811 | 1.01, 1.01 | 67.8, 70.8 | .4310, .3286 | .4355, .3606 | .4886, .3725 |
The law is too low on Qs's offset term (-17 to -24 % on three of its four numbers) and too high on Qi at .05 (+21 %). The pass-free coherence ranks Qs above the SVD cut (1.96 to 1.98 against 1.72) where the measured J/PS is the other way (2.76 / 3.19 against 3.10 / 4.27): over the 14 arms its rank correlation with J/PS is .88.
The 4-window joints of the CPU runs equal the first 4 windows of the GPU runs (asserted in judge.py to 2e-3).

## 9. Known arms with the correction, 32 windows (*measured*, CPU, same bench; window median, mean)
| level | class | plain sum | joint | joint corrected | J/PS | J_bc/PS |
|---|---|---|---|---|---|---|
| .05 | N | .1117, .1135 | .1209, .1232 | .1079, .1089 | 1.07, 1.09 | .95, .96 |
| .05 | P | .1223, .1237 | .1615, .1634 | .1124, .1160 | 1.31, 1.32 | .93, .94 |
| .05 | R | .1820, .1922 | .5727, .5876 | .2488, .2520 | 3.10, 3.06 | 1.33, 1.31 |
| .05 | RA | .1756, .1823 | .2069, .2027 | .2070, .2028 | 1.11, 1.11 | 1.11, 1.11 |
| .05 | M | .1852, .1848 | .2688, .2695 | .1826, .1815 | 1.46, 1.46 | .96, .98 |
| .15 | N | .3393, .3426 | .3911, .3943 | .3433, .3423 | 1.15, 1.15 | 1.00, 1.00 |
| .15 | P | .4038, .3999 | .6534, .6623 | .4527, .4435 | 1.64, 1.66 | 1.12, 1.11 |
| .15 | R | .4462, .4588 | 1.9190, 1.8925 | 1.0926, 1.0779 | 4.27, 4.12 | 2.37, 2.35 |
| .15 | RA | .5531, .5489 | .6359, .6276 | .6368, .6282 | 1.18, 1.14 | 1.18, 1.14 |
| .15 | M | .6031, .5904 | .8314, .8456 | .5918, .5803 | 1.41, 1.43 | .98, .98 |
After the correction the pair's factor falls from 3.5 to 2.2 at .05 (joints .249 and .112) and from 2.9 to 2.4 at .15: the offset is the larger part of it at the low level, the coherent fluctuation of the SVD cut the larger part at .15.

## 10. Files
PREDICT-PAIR.md, PREDICT-PAIR.sha256, clock.txt, predict_blind.json; judge.py, judge.json; windows/*.npz (blind arms, per window); jointcpu*.json, k0cpu_*.json, singlescpu_*.json, offdisp_*.json (CPU runs, per window); scal_*.json, offs_*.json (pass-free numbers); par_*.json (parameters and sha256 of the blind matrices); log/. Code: mk.py, mk2.py (classes), orient_a.py (token sample), scal.py, offs.py, cosm.py, k0cpu.py, jointcpu.py, offdisp.py, singlescpu.py, measure3.py, fisher.py and fana.py (Fisher sketches; only an 8-window CPU run exists), mkseal.py.
Deleted for disk, regenerable: the Grams (stats.py, 47 s of GPU), the candidate matrices (mk.py, mk2.py; the ten known were bit-identical to the class test's manifests), the token sample of activations (orient_a.py, 2 minutes of CPU; sample.sha256 kept).
GPU used: 47 s (Grams) + 500 s (blind arms). Everything else on CPU at 3 to 6 threads, nice 10.
