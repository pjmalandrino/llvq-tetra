
## 6. Checks on what is on disk and on the model

All *computed* by me tonight on Qwen3-0.6B-Base, 8 validation windows of 512, CPU, 2 threads, token weights
1/|h|^2, position 0 out. Truth on disk: `theory10/direction/by_block_k.csv` (32 validation windows of 1,024, real
gap, first order). Scripts in `code/`, raw rows in `out/*.jsonl`, summaries in `out/read*.txt`, `out/score_w.txt`.

### 6.1 The mask part of the 1.0 b/w container with no real gap (`passw.py`)
| metric | median over 27 MLPs | median error against kp (.266) | rank over MLPs | below the truth on |
|---|---|---|---|---|
| F (share of the removed columns' weight energy) | .545 | .272 | -.46 | 0 of 27 |
| C (clean Gram) | .211 | .075 | .93 | 27 of 27 |
| iso (Jacobian product, isotropic tangent) | .272 | .018 | .97 | 14 of 27 |
| the container's real gap, first order, my 8 windows | .289 | .017 | .99 | 0 of 27 |
| the container's real gap, s = 1 | .249 | .029 | .99 | 25 of 27 |
The isotropic reference is as near the disk's value as my own recount of the real gap on other windows is. The
finite gap lowers the mask's kappa to .83 of its first-order value (M1's odd slope); for the six candidates of the
class test the same ratio is .95 to 1.05.

### 6.2 The container's three terms, .266 + .046 - .002 = .321 (M1's identity)
PENDING_A3

### 6.3 Class 4 on the model
PENDING_C4

### 6.4 Proposition T on the model
PENDING_T

### 6.5 The six candidates of the class test (`out/readw.txt`, `out/score_w.txt`): section 4.1 and RECIPE.md.
Beside kappa, at the container's real gap (medians, MLPs 1 to 26): the lean <I, d>/|d|^2 is +.027 (sign), +.042
(rank), +.039 (prune), +.030 (del), +.060 (rankA), .000 (noise), against -kappa a = +.029, +.034, +.036, +.039, +.055:
for writer errors that are not the container's the lean IS the lost response times the original's counteraction,
within .01. The memory <I, e>/|e|^2 is -.33 to -.42 for five of them and -.50 for rankA; for the noise it is
tr K/tr C = <a(h), Da>/|a(h)|^2 = -.35, a number of the original at that gap. The error's energy on the displaced
stream is .83 of its clean energy for the noise, .81 to .85 for sign, rank and prune, .80 for rankA, .78 for del.
One step against the transport: .97 (noise), .86 (sign), .84 (rank), .82 (prune), .82 (del), .78 (rankA).

## 7. The recipe for the class test
`RECIPE.md` (97 lines, sha256 fc8f6f43..., 22:36:45), read by the experiment agent: six writer-only candidates at
the sign code's clean error per MLP, blocks 1 to 26; the statistics of one pass; the formulas in order; sealed
numbers with kill lines. What it predicts and what it does not: section 5.3.
PENDING_V

## 8. Predictions and their scores

`PREDICTIONS.md`, sha256 140504ff..., Mon Dec 28 22:05:34 CET 2026, before any model was loaded by me. Seen before:
medians quoted in the notes, and seven rows of `by_block_k.csv` (declared in the file).
| line | statement | verdict | numbers |
|---|---|---|---|
| A1, 1.0 b/w | mask part in the iso metric against kp: median error at most .05, rank at least .80 | **holds** | .018; .97 |
| A1, .5 b/w | the same, .06 and .80 | PENDING_A1b |
| A1b | clean metric below the truth on 20 MLPs of 27 | **holds** at 1.0 b/w | 27 of 27; .5 b/w PENDING |
| A2 | lambda_kept from the weights, first order | PENDING_A2 |
| A3 | the three terms assembled against kap | PENDING_A3s |
| B1 | noise: abs(kappa) at most .01 at every MLP and metric | **fails by the point** | .0107 on blocks 1 to 26, .035 at block 27 (a second draw: .021 there); medians .000 to .001 |
| B2 | sign code: kappa_F in [.36, .48]; iso within .08 of it on 20 MLPs; chi in [.75, 1.15] | **holds** | .388; 26 of 26; .82 |
| B3 | pruning: chi at least .90 on 20 MLPs, median in [.95, 1.40] | **holds** | 26 of 26; 1.00 |
| B4 | plain SVD: kappa at least 1.2 times the clean error on 18 MLPs; kill under 1.0 | **KILLED** | 1 of 26; median .98 |
| B5 | plain SVD above pruning and above the sign code | **fails** (above sign, under pruning; kill line not reached) | .418, .439, .339 |
| B6 | one reference Gram: spread over (iso, container gap, GPTQ gap) at most .08 | PENDING_B6 | iso against the container's gap: .013 sign, .021 prune, .028 rank; .111 rankA |
B4 is the instructive failure. My a-priori argument (the response is spread, so a cut at a given clean error
removes more of it) is right for a cut FITTED on the clean Gram (1.89 times the clean error, 26 MLPs of 26) and
wrong for the plain SVD, which does not look at the activations: the argument was about selection, and I put it
on the wrong candidate.
Deviation: A1 at .5 b/w, A2, A3 and B6 are scored on the 14 MLPs of odd blocks (the reader pass was cut to fit the
short CPU slot), where the lines speak of 27; the counts "20 of 27" are read as the same share.
Sealed for tonight's class test, in RECIPE.md section 4: kappa per candidate with a bracket, the order of the six,
V1's map within .04 to .08 of the probed kappa, and three conjectures on the joint (J1 to J3). Needs: the six coded
models assembled (the experiment agent's run).

## 9. What does not hold
- "kappa from the weights" in the plain sense. The Frobenius number is right to .05 for coders that ignore the
  activations and wrong by .3 for anything selected or fitted on them (.83 for .52, .88 for .70, .55 for .27).
- "The clean Gram suffices." The scalar clean loss is the clean error itself for every least-squares or projection
  candidate (.36 to .43 for five lost responses from .35 to .70). Only the MATRIX Q carries the response loss,
  and it needs the response's own Gram to be read.
- "One reference Gram is enough" for coders fitted on the clean Gram: iso overshoots by .04 (deletion) and .12
  (activation-aware rank).
- An isotropic reference for anything beyond second moments of Da: it gives a = -.14 where the real gap gives -.08,
  and it has no first-order memory.
- "Unbiased, hence no lost response" beyond linear slots: a large unbiased error on the GATE loses response by
  blur (.035 in the median of 14 MLPs at a relative error of .37 a matrix; .12 at block 1).
- "A right kappa gives the KL" (journal 255): one coordinate of four; the memory carries MA's miss (section 5).
- My candidate for that miss, the lean on the gap: .3 % of the step.
- My lines B4 and B5, and B1 by the point.
- The first order in the weight error for readers at a sign code's level: the sum of the three first-order terms
  is 1.10 for an exact .753 (14 MLPs); the product rule gives .751 and the mean-field form .760.
- Held-out D x D maps on 8 windows of 512 (4,088 tokens for 1,024 squared numbers): the half-split scores of a map
  are noise (explained share .02 to .46). Every matrix statement here is either exact algebra or a scalar trace.
- A joint KL in nat from the weights without a walk: not produced. The scalar closures I tried on the way (a gain
  1 + 2 (1 - kappa) a + Y b a block) gave the noise arm four times the transport, because they drop the memory; the
  one-step table says .97. They are not in the recipe.

## 10. What I could not check
- Anything assembled: the six candidates' real gaps, their probed kappa, their joint KL. Tonight's class test.
- V1's map against the lab's own V1 code (ridge, intercept, weighting, windows): I wrote the algebra of RESULTS.md's
  one-line form; I did not read `duel/laws.py` beyond M1's description.
- The transfer ratio with the lab's true GPTQ Hessian (not on disk; mine has 8 windows).
- The gain of runtime calibration on a full MLP, held out: 4,088 tokens cannot hold out a 3,072 x 3,072 Hessian.
- Attention: the o_proj writer obeys THEOREM W with the Gram of the heads' outputs; v is a linear slot; q and k are
  first order. Nothing computed.
- SmolLM2, the 1.7B, any second model: one model only. No number here is a constant.
- Input-side rank cuts and products (3.3): formulas only.
- The classical names: Bussgang gain, Wiener filter, Weierstrass transform (Gaussian blur), Babai's nearest plane
  for GPTQ: quoted from memory; no web search was made tonight.
- Whether the "exponent near 10" that turns a one-step excess into a KL excess is more than a fit on K0 at one
  rate of one model: it is one number read after the fact.
