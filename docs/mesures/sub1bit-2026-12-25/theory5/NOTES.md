# One variable or two (fifth theory agent, 2026-12-25/26)
Labels: measured / computed / fitted / derived. CPU, 1.0 b/w, one coder seed, WikiText-2 validation. Q06, Q17 = Qwen3 0.6B, 1.7B; SM = SmolLM2-360M.
p = original's next-token law, q = compressed, u = unigram of the training text. Predictions hashed in PREDICT*.md / PREDICT.sha256; misses are listed in section 8.


## 0. Verdict
PARTLY for two variables, NO for one. The loss of a compressed model splits exactly into forgetting L(lambda) and a rest N. Forgetting is real and specific (not "the logits shrink"), but it is half of the loss only before repair, and 13 to 17 % of it on a repaired and trained model.
What is new and clean: each closed-form or gradient stage acts on one variable: repair takes back forgetting (and adds to the rest), the global stage took back the rest (one model). What falls: the global stage as a confidence correction, the product law for the whole model in the frame of the loss, forgetting as a predictor of the level (blind miss on the 1.7B).
## 1. The state variable, exactly
D1. p_l proportional to p^(1-l) u^l (logits moved a fraction l towards the unigram).
T1 (theorem, no assumption). L(l) := E KL(p||p_l) = l [ KL(p||u) - D_(1-l)(p||u) ] averaged over tokens, D_a the Renyi divergence of order a. Proof: log p_l = log p - l log(p/u) - log Z_l, log Z_l = log sum p^(1-l) u^l
= -l D_(1-l)(p||u). [] L is convex, L''(0) = V = E Var_p(log p/u), L(1) = C = E KL(p||u). It uses the original model and token counts only.
Computed (orig.py, 5,120 positions of the 20 windows):
| | C | V | L(.1) | L(.2) | L(.3) | L(.5) | L(.7) |
|---|---|---|---|---|---|---|---|
| Q06 | 4.85 | 4.79 | .025 | .105 | .253 | .828 | 1.95 |
| SM | 4.87 | 4.52 | .024 | .101 | .243 | .811 | 1.95 |
| Q17 | 5.08 | 4.47 | .024 | .100 | .244 | .821 | 2.00 |
L is the same function on the three models within 5 %. So L cannot be what makes one model harder to compress than another.
T2 (theorem). For any q and any l: KL(p||q) = L(l) + KL(p_l||q) + cross(l), cross(l) = E sum (p - p_l)(log p_l - log q). Define lambda as the non-zero root of cross. Then
        KL(p||q) = L(lambda) + N,   N = E KL(p_lambda||q) >= 0,   exactly, in true KL, with ONE lambda for the whole text.
For small errors lambda is the regression coefficient of the error on (log u - log p) in Fisher's metric (theory4b's logit-frame number). Proof: expand; at small l, cross/l -> Cov_p(log p/u, error) + l V. []
So "does the loss equal L(lambda) plus a small remainder" becomes a measurement of N.

## 2. Does the loss equal L(lambda)? No: there are two variables, and each stage of the recipe acts on one
Measured (recon.py, 5,120 positions; KL in nats, L + N = KL exactly by T2):
| model | KL | lambda | L(lambda): forgetting | N: the rest | L's share |
|---|---|---|---|---|---|
| Q06 untrained, all groups | 1.971 | .557 | 1.102 | .869 | 56 % |
| Q06 + closed-form `down` | 1.241 | .331 | .324 | .917 | 26 % |
| Q06 CN_s0 (older recipe, block stage trained) | 1.016 | .221 | .136 | .879 | 13 % |
| the same after its global stage (2,048 steps) | .701 | .208 | .118 | .583 | 17 % |
| SM untrained, all groups | 1.985 | .549 | 1.050 | .936 | 53 % |
| SM + closed-form `down` | 1.694 | .421 | .541 | 1.152 | 32 % |
- The "two thirds" belongs to the UNREPAIRED model and to a quadratic proxy with one coefficient a token. In true KL with one number for the text it is 53 to 56 %, then 26 to 32 % after repair, 13 to 17 % on trained models.
- The closed forms take back forgetting only: L falls by .79 +- .03 (Q06) and .52 +- .03 (SM) while N RISES by .06 +- .02 and .23 +- .02. The global stage does the reverse on CN_s0: of its .315 nat, .293 +- .056 come from N and .022 +- .017 from L
  (boot.py: the same quantities on a finer grid, standard errors by bootstrap over the 20 windows, paired).
- Repair does not cut lambda by one common factor: .59 on Q06, .77 on SM in this frame. The common .56 of theory4b was read in the final-state frame.
- The family gap of law 5 is visible here: SM forgets as much before repair and keeps more of it after, and its N grows more.

## 3. Is the direction specific? Yes (this corrects my own prediction and the referee's fear)
Share of the error energy, Fisher metric at the original, ONE coefficient for the text (per-token coefficient in brackets, which any direction inflates):
| direction | Q06 untrained | Q06 repaired | CN_s0 | CN_s0 after global | SM untrained | SM repaired |
|---|---|---|---|---|---|---|
| towards the unigram | .56 (.70) | .29 (.47) | .16 (.38) | .18 (.37) | .56 (.69) | .36 (.55) |
| towards the model's own mean prediction | .56 (.70) | .26 (.46) | .13 (.38) | .15 (.36) | .56 (.68) | .35 (.54) |
| towards another token's prediction | .37 (.53) | .17 (.38) | .09 (.32) | .10 (.30) | .36 (.51) | .22 (.42) |
| temperature alone (logits shrink) | .12 (.30) | .05 (.25) | .01 (.21) | .06 (.24) | .17 (.34) | .06 (.26) |
| a unigram with its words permuted | .07 (.23) | .02 (.20) | .00 (.18) | .03 (.19) | .11 (.26) | .04 (.22) |
| random direction of the final state | .00 (.20) | .00 (.18) | .00 (.19) | .00 (.16) | .00 (.20) | .00 (.22) |
In true KL (T2 with u replaced by the uniform law) the pure temperature path takes 18, 5, 1, 6, 22, 6 % where the unigram path takes 56, 26, 13, 17, 53, 32 %.
So "the logits shrink" takes, in true KL, a third to two fifths of what "the logits move to a context-free prediction" takes before repair, and a fifth or less after repair (a third after the global stage). The floor of the per-token share is .16 to .22 (random direction): theory4b's per-token numbers must be read above that floor.
Is another token's prediction a rival? No. Split it into the model's mean prediction plus its own deviation: the mean takes .563 (Q06 untrained) and .263 (repaired), the deviation .0003 and .0000 (split2.py). That control was the same direction in disguise.
The object is "towards the context-free mean prediction"; the unigram and the model's own mean cannot be told apart.
Prior loading of 2609.02959 (theirs is also called lambda; here pi = <d, y>/|d|^2, d their least-squares prior direction, y the final state): pi goes from 1.41 to 1.52 (Q06), .85 to 1.20 (SM), 2.23 to 2.62 (Q17) when everything is compressed.
The compressed model does lean more on the prior in their sense, by 8 % and 17 % on Qwen and 41 % on SM, while it loses about half of its context part: what happens is mostly the context part shrinking, not the prior growing.

## 4. Composition, one frame at a time (comp.py; 4 windows of 1,024, 1,024 positions; product of the singles -> joint)
| | Q06 | SM | Q17 |
|---|---|---|---|
| logit frame, all groups | .371 -> .511 | .457 -> .523 | .307 -> .477 |
| logit frame, MLP groups | .154 -> .152 | .290 -> .307 | .140 -> .146 |
| logit frame, attention groups | .256 -> .386 | .236 -> .305 | .194 -> .302 |
| logit frame, the two joints of kinds multiplied -> all | .479 -> .511 | .518 -> .523 | .404 -> .477 |
| logit frame, NOISE in place of the attention errors | .123 -> .131 | .104 -> .119 | .072 -> .074 |
| final-state frame, all | .528 -> .513 | .340 -> .361 | .531 -> .546 |
| final-state frame, MLP / attention | .308 -> .266 / .318 -> .400 | .259 -> .265 / .109 -> .183 | .362 -> .340 / .265 -> .360 |
The referee is right: in the frame where the loss is, the product rule FAILS for the whole model (joint above the product by 38, 14, 55 %). It is true for MLP groups (within 6 % on three models) and close between kinds (1 to 15 %); all the failure is attention with attention.
In the final-state frame the total agrees by compensation on Q06 and Q17 (MLP below, attention above).
T3 (theorem under its assumptions). If group k maps the centred displacement a (= log p/u) to (1 - l_k) a + n_k with n_k uncorrelated with a and with the earlier n_j, then 1 - l_joint = prod (1 - l_k). Proof: iterate, take the covariance with a. []
Exact when each group removes a fraction of what is LEFT, independently of what was removed. What breaks it: groups that write the same context. The noise control shows it: the same attention errors moved to another position and given a random sign
obey the product (6, 14, 3 %). So the excess of attention cuts is not a property of attention layers, it comes from the cuts being functions of the same text.
Hence law 4 is not a consequence of a product of single-group numbers. E0/S here: 1.24, 1.20, 1.41 (real), 1.82, 2.59, 1.90 (noise). Noise compounds MORE than cuts do; the 1.25 to 1.50 is what is left of a stronger effect after the cuts overlap.
Can one group's number come from the map? In the logit frame no: rank correlation of lambda_k with the group's KL .41, .62, .56. The group's error energy at the end does it (.91, .98, .89): laws 2 and 3 live in the energy, not in lambda.

## 5. How a random error becomes a systematic one
T4 (derived). Final state = mean + w; compressed context part w^ = w + e. lambda_S = -<e,w>/<w,w>, eps = |e|^2/|w|^2. lambda_S = eps if and only if <e, w^> = 0, i.e. w^ is the least-squares estimate of w given itself (nothing gained by rescaling it).
An added independent error gives ratio 0; the same with its norm restored gives 1/2; an optimal estimator gives 1. Proof: <e, w + e> = 0. []
Measured lambda_S / eps:
| | Q06 | SM | Q17 |
|---|---|---|---|
| real errors, singles summed / joint | .94 / 1.07 | .65 / .73 | .99 / 1.04 |
| noise of the same covariance, singles / joint | .78 / .84 | .75 / .77 | .73 / .86 |
So a random error injected in the body of the network comes out with a systematic loss of context worth 3/4 or more of its own energy, on three models, and real cuts on Qwen sit at the estimator's value. This is a law for the missing piece named by theory4a, in this limited sense:
the ratio is known (.65 to 1.07), the energy eps is not derived (it is Gamma_l of theory4b). Predicted band .8 to 1.2 for real errors: MISSED on SM (.65, .73). WHY a network does it (it was trained to be calibrated, so a noisier state should give a prediction nearer the prior) is a reading, not a proof;
the entropy side of it (models default to the prior under uncertainty) is published: 2406.16254, 2609.02959.
Second fact: at equal energy at the site, a real cut costs 1.70, 1.78, 1.86 times (median) the same error moved to another position. That is law 3's constant c (1.53, 1.76, 1.63 by theory4b against isotropic noise). So c is the price of the error being tied to its own token; it comes
almost wholly from less absorption (end energy 1.56, 1.57, 1.59 times larger); per unit of energy at the end, cuts and noise cost the same within 20 % for single groups (1.78/1.69, 2.48/2.29, 1.59/1.32), and more for cuts in the joint (3.7/2.3, 4.0/3.7, 3.3/2.0).

## 6. The global stage as a correction of confidence: refuted
T5 (derived, quadratic loss). Rescaling the displacement by g costs 1/2[(1 - g(1-l))^2 V + g^2 R], R the energy off the direction; g* = (1-l)V / ((1-l)^2 V + R), and g* < 1 as soon as R > l(1-l)V. A model that forgets AND is noisy is not helped by sharpening: the noise is sharpened too.
| | g* from T5 | best scale measured (two halves) | gain from T5 | (a) temperature | (b) + unigram offset | (c) exact reverse |
|---|---|---|---|---|---|---|
| Q06 untrained | .90 | .96, .98 | 0.7 % | 0.1 % | 0.8 % | 0.4 % |
| Q06 repaired | .89 | .92, .94 | 2.0 % | 1.3 % | 1.3 % | 0.4 % |
| CN_s0 | .85 | .86, .91 | 5.4 % | 4.4 % | 4.5 % | 2.7 % |
| CN_s0 after global | .96 | 1.00, 1.02 | 0.5 % | -0.1 % | 0.3 % | 0.2 % |
| SM untrained | .95 | 1.03, 1.04 | 0.2 % | 0.2 % | 0.4 % | 0.3 % |
| SM repaired | .80 | .89, .90 | 4.6 % | 2.7 % | 2.6 % | 0.8 % |
(gains in % of the excess, read on the unseen half). On CN_s0 the real global stage takes .315 nat of .983 (32 %); the three corrections take .043, .045, .027: 14, 14 and 8 % of that gain. My line was 50 %: "the global stage is mostly a confidence correction" is REFUTED.
The sign is the opposite of the lead's: repaired models are OVER-confident and want softening; in (c) the fitted s is negative. Forgetting is not cured by turning confidence up, because lambda and N come together.
Upper bound for any temperature policy: one scale a token chosen by looking at the original (pert.py) brings the KL of CN_s0 from 1.016 to .843, 55 % of what the global stage does (.701) with no knowledge of the answer. A policy usable at inference (scale by the model's own entropy, 6 bins) does no better than one scale.
So at least 45 % of the global stage's gain is information restored, not confidence.
Consistency with FINDINGS 18 (one temperature = 38 % of the global gain, on B4): same sign (scale .8). B4's excess was 1.99 and its best scale lower; T5 says the gain grows as (1-g*)^2. 14 % here, 38 % there: the share depends on the recipe, and is under one half in both.
2611.22128 (TempQuant) finds the opposite sign at 3 bits (GPTQ: quantized models too warm, cooling recovers most of the KL when sampling at temperatures .3 to 1). In our split that is a model with forgetting and little noise; below one bit after repair N dominates. Not tested at 3 bits here.
T6 (exact identity). excess = (C - C^) + (G - G0), C^ = E KL(q||u), G = slope of the text loss along (c). If a model is calibrated along (c) (G = G0) its excess IS the fall of KL(prediction||unigram). Measured on CN_s0: .649 + .334 before the global stage, .719 - .050 after.
So I predicted G small everywhere and that is MISSED on CN_s0 (G .51). Read that way, the global stage removes over-confidence token by token, in a way no single scale reproduces.

## 7. The six laws in this language
| law | with the two variables (lambda, N) | status |
|---|---|---|
| 1, 1.5 to 2 bits a kept number | At equal error energy AT THE SITE, code noise forgets less (product of lambda .23 for .37, .29 for .46, .19 for .31) and costs 1.7 to 1.9 times less than a cut. At equal energy AT THE END they cost the same. So the law is about absorption, not about lambda. The optimum itself stays theory's formula | the asymmetry is measured here; its value is not derived |
| 2, delete whole units | nothing new: a cut is judged by its energy | lambda does not carry it |
| 3, c k E s | lives in the energy; c = 1.7 is the price of an error tied to its own token (section 5) | c located, not derived; lambda_k does not rank groups |
| 4, joint over sum | joint loss = L(lambda) + N, L convex, so the shared part costs more than its pieces; lambda does not compose for attention | partly explained, not predicted |
| 5, repair | the closed form takes back L only, and pays for it in N | new, measured on 2 models; the first block: its lambda_k (.091 of a sum of .46 on Q06, .049 of .37 on Q17) is the largest single one, .000 on SM |
| 6, final over Z0 | the global stage takes back N only, and leaves lambda where the closed forms left it | see section 9 for the second model |
Why the first block's attention is singular: on both Qwen it is the group with the largest forgetting, and forgetting is what the closed forms can take back. On SM it has none. That is consistent with 81 % repaired; the 81 % is not derived.
Why the closed form returns lambda and not N (reading, not proof): least squares removes the part of the error that is a function of the kept activations; the common shrinking of the context part is such a function, the token-by-token scatter is not (P6 of theory4b). Refitting adds its own estimation error, which goes to N.
Why the global stage returns N and not lambda (reading): scales and norms are trained on KL itself, which after repair is 3/4 N; the context the cut channels carried is no longer in the model and scales cannot bring it back.

## 8. The Qwen3-1.7B, blind (PREDICT-B, hashed 23:50, before its reconstruction existed), and the state of every prediction
Zero-step: 23.72, excess .976. After the global stage alone: 18.55, excess .730; ratio .748.
| | predicted | measured | |
|---|---|---|---|
| zero-step excess, FORGETTING route | 1.19 (1.07 to 1.31), refuted under 1.03 | .976 | REFUTED |
| zero-step excess, MAP route 0.94 (S - A0), not mine | .96 (.90 to 1.03) | .976 | holds, 1.3 % |
| final, forgetting / map route | .90 / .73 | .730 | map route |
| best scale under 1 | | .89, .91 | holds |
| unigram path's share of the true KL | .10 to .35 | .161 (lambda .245, L .165, N .860) | holds |
| temperature path, permuted unigram | under .05 | .018, .009 | holds |
| (a), (b), (c) as shares of the global gain (.246) | 0-15, 0-20, 0-10 % | 13, 13, 6 % | holds |
Others. PREDICT: sign, bands of (a) and (b) hold on both models with a real global stage; tau never above 1.05 (1.04 on SM untrained, against the sign, by a hair); G small everywhere MISSED (up to half the excess).
A2: (a) near 10 to 15 % holds; "temperature takes 80 % of what the unigram takes" REFUTED (32, 17 and 7 % of it on the three 0.6B models before a global stage). C: ratio near 1 holds on Qwen, MISSED on SM; "noise compounds less than cuts" REFUTED (it compounds more).
D: 1, share in L holds, "N moves by less than 15 %" MISSED on SM (+22 to 23 %, upwards); 2 and 3 NOT TESTED: the runs do not save the model after the global stage. 4 holds on Q06 and SM (3.1 and 2.4 times).
So "the global stage takes back N only" rests on ONE model (CN_s0). The test costs one command: the global stage of the 1.7B again with --save-recon (12 min of Mac GPU), then recon.py. It has gradient steps, so it was outside my brief.

Rates (recon_cr.log, 0.6B after the global stage, measured):
| b/w | KL | lambda | L | N |
|---|---|---|---|---|
| 0.5 | 1.481 | .410 | .520 | .962 |
| 0.75 | 1.104 | .314 | .285 | .819 |
| 1.0 | .856 | .240 | .164 | .691 |
| 1.5 | .537 | .140 | .057 | .480 |
| 2.0 | .282 | .074 | .015 | .266 |
Forgetting is a low-rate phenomenon: 35 % of the loss at 0.5 b/w, 5 % at 2.

## 9. Quantizability in one number: no
L is the same on three models, so the original's distributions do not rank models. lambda and N of a compressed model need the compressed model. The number that worked blind on the 1.7B is the map's sum without block 0's attention, times .94 (a fit of theory4a), and final = .75 of it.
Llama-3.2-1B (RETRODICTION): map route 1.42 for 1.391, final 1.06 for 1.057 to 1.060; the forgetting route gives nothing (no joint loss). Its weights did not arrive: llama_download.log ends on "File not found" (the pattern *.json was taken as a file name). L(lambda) is not computed for it.
A blind test: a family not seen, map at 1.0 b/w, file hashed with Z0 = .94 (S - A0) within 8 % and final = .745 Z0 within 6 %; and for this note, after the closed forms N between .8 and 1.2 nat and L under .55, after the global stage L unchanged within .05 and N down by a quarter to a third.

## 10. Prior art
2609.02959 (html v2, first two thirds read by a summarising reader): one direction encodes the unigram, a per-token loading, tempered-prior form softmax(Wy) = prior^lambda x context; random-direction control; no compression. T1's path is their form with the context exponent 1 - l. Not ours: the direction, the tempering, the default to the prior.
2406.16254: token-frequency and entropy neurons, output nearer the unigram as entropy rises. 2611.22128: quantization warms the model at 3 bits, learned temperature. 2309.02784: norms retuned after quantization, to 2 bits (abstract). 2603.20991: product of per-layer ratios (abstract; weak rank correlation, -0.44).
Loss of a coarser predictor = miscalibration + information lost + irreducible: Kull and Flach 2015, 2603.15232 (abstract). T6 is an instance of it. T1 and T2 are elementary information geometry; no claim of novelty.
Not found in eight searches (not exhaustive): the split of a compressed model's loss into forgetting and the rest in true KL; that closed-form repair returns the first and the scales stage the second; the noise control on the composition of attention cuts; lambda_S over eps near 1.

## 11. Limits
One coder seed, 1.0 b/w for the splices, WikiText only, 20 windows (every 8th position), comp.py on 1,024 positions with no error bar; the noise control keeps the energy on average, not position by position. The unigram is that of WikiText's training text. CN_s0 is the older recipe with a trained block stage.
Files: lib.py, an.py (definitions), orig.py, recon.py, comp.py, laws.py, pert.py, boot.py, split2.py and their logs; PREDICT*.md, PREDICT.sha256.
