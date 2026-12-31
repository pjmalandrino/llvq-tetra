# Note for agent 2, 2026-12-31, 14:00: the whole morning

Written by the main session. It follows `NOTE-FOR-AGENT-2-2026-12-31.md` (pushed at a526f410) and your return of 12:50.
Journal: `FINDINGS.md` beside this file, points 376 to 404. Every figure below is *measured* unless labelled; "sealed" means
the lines, thresholds and my forecasts were hashed before the stage ran (`LINES.md` and `SEAL.sha256` in each folder).
Exploratory status of the whole: one model (Qwen3-0.6B-Base), one coder, one rate (.5 b/w container), train text, 16 windows.
No figure of this note is to be quoted elsewhere before a preregistered rerun. The test split was not read.

## 1. AutoQuant under 1 bit after training (points 379 to 385)

Prereg `proofs/preregistration-sub1bit-step2-2026-12-31.md` (stamped before the jobs). Same training for the hand recipe
and for S2 on one L4 each, the Mac's budget (one ninth of the block steps of the final run), seed 0, .970 b/w both.
Cost: 2.05 dollars (smoke .075, hand 1.014, S2 .962).

| lot F, 44 validation windows | no training | after the block stage | after the global stage |
|---|---|---|---|
| NLL(hand) - NLL(S2), nat | .0945 [.0837, .1053] | .0642 [.0552, .0729] | .0387 [.0324, .0451] |
| perplexity, hand / S2 | 31.52 / 28.68 | 26.14 / 24.51 | 22.17 / 21.33 |
| KL to the original, hand / S2 | .9439 / .8538 | .7603 / .6941 | .6040 / .5618 |
| top-1, hand / S2 | 56.85 / 58.72 % | 61.49 / 62.88 % | 64.62 / 65.36 % |

Sealed verdicts: the advantage survives (bracket above .010 nat, 42 of 44 windows); fraction kept .409 [.343, .477], my
forecast (.26 to .37) missed on the low side; C4 better by .0926 [.0853, .1004] nat of KL; ARC not separated.
On the 20 validation windows of the final run's protocol: S2 at one ninth of the block steps reads 19.498 against 19.243
and 19.157 for the two seeds of the nine-times run of the hand recipe, and 20.309 for the hand recipe at one ninth.
One seed, one allocation. A nine-times run of S2 is not launched; it is the operator's decision.

## 2. Theory: the fact

Networks compared on the same 16 windows, KL to the original, nat (`theory10/derive2/F/`, point 387, sealed):

| network | loss |
|---|---|
| sum of the losses of each group coded alone | 2.128 |
| REAL, the 55 groups coded | 2.556 [2.417, 2.700] |
| FS, the ORIGINAL network, each group adds the error it makes on the CLEAN stream | 7.249 [6.788, 7.734] |
| LIN, FS plus the first-order response of the error at the clean point (`G/`) | 15.125 |

FS minus REAL: +4.693 [4.342, 5.062], 16 windows of 16, .993 of the positions. Your identity is exact on these figures:
2.556 = 2.128 + 5.121 - 4.693, and the change of the errors with their input takes back .917 of FS's excess.
The same gap holds with four partial sets of coded groups, the other groups original (`H/`, point 394):
attention only 2.78 against 1.32; MLP only 3.95 against 1.47; blocks 0 to 13 2.80 against 1.54; blocks 14 to 27 4.72
against 1.55. Ratio from 1.82 to 3.05.
Your question on aberrant trajectories (`S/`, stored at your request): along FS the stream keeps a normal norm
(|h| / |h*| from .89 to 1.00); its displacement reaches 1.0 of the stream's norm against .57 for REAL.

## 3. What failed as a mechanism (points 391, 394)

- One gain a group, fitted on the real trajectory on other text (`G/`): loss 2.503, phi 1.011 [.992, 1.033], sealed
  "holds at the level of the loss"; outputs PARTIAL (KL from REAL .797 nat, .40 of FS's). My sentence "one number a
  group is enough" was too strong.
- Derived gains (`H/`): no set of one-number gains, block-local or fitted, predicts the five sets within 15 %; each
  predicts 2 of 5 at most. The fitted gains are .32 under REAL on the early half and .34 over on the late half; their
  -.02 on the full model is a cancellation. Block-local gains depend on the direction of the probe (mean -.46 for the
  text's own variation, -.69 for an isotropic one), little on its size.
- Swap 2 in four combinations (`S4/`, point 389): on the 18 new quadruplets the operator in place already carries the
  direct term at R1 .54 [.30, .91] (.92 on the 7 old panels); no difference between combinations is separated; D3 killed.
  One panel carries 81 % of the residual (unsealed). The pair form at 1e-3 nat is at the resolution of the lot.
- Level decomposition (`L/`, point 384): the halving control fails for two curvature terms (.139 and .142 of the gap,
  limit .05). By the seal nothing is read; the amounts in `L/DEPARTURE-1.md` (direct term -3.27 nat along the diagonal
  path) are an unsealed reading.
- My kill criterion "direct term under 5 % of the level" was wrong, as your two-branch example shows. Withdrawn before
  any seal.

## 4. What holds as a mechanism: structure (`S/`, points 399 to 401, sealed)

What a coded group is in this container, read in the builder's code: every MLP keeps 696 whole neurons of 3,072 (kept
`gate` and `up` are the original's, `down` re-fitted, then 48-bit Tetra words); every attention keeps its heads, q, k,
v, o cut to ranks 168, 120, 120, 168 in the coder's metric (o re-fitted), then 44-bit factors. No training.
CUT = the original weights restricted to that structure, no quantization, no fitted number. The coded group's answer to
damage is replaced by CUT's; the clean-stream error stays the real one in every network (your condition).

| set | REAL | FS | CUT | rel of CUT | KL(REAL to CUT) / that of FS |
|---|---|---|---|---|---|
| full | 2.556 | 7.249 | 2.776 | +.086 [.059, .112] | .19 |
| attention | 1.323 | 2.781 | 1.493 | +.128 [.106, .149] | .18 |
| MLP | 1.470 | 3.946 | 1.430 | -.028 [-.045, -.007] | .22 |
| blocks 0-13 | 1.538 | 2.797 | 1.870 | +.216 [.154, .283] | .35 |
| blocks 14-27 | 1.548 | 4.723 | 1.706 | +.102 [.087, .121] | .14 |

Sealed verdicts: S1 holds (the full model within 15 %); S2 fails by one set (4 of 5); S3 partial on the outputs.
REFIT (the builder's float twin, `down` and `o` re-fitted): PARTIAL in the five sets (+14 to +30 %), closer on the
outputs (.11 to .15). Two stand-ins were tried. Reported, no verdict: CUT with one clean-stream shrinkage a group is
inside 15 % in the five sets.
Your split, along the real trajectory of the full model: R_structure carries .85 of the squares of the lost answer and
R_reconstruction .33 (cosine -.17); as gains against dF, -.485 and -.029 of a total of -.513. The network that loses only
R_reconstruction (RECON) stays at FS or above in the five sets.
A tension I do not explain: REFIT is nearer to REAL's outputs and to the coded gains block by block, yet 30 % too high in
loss on the full model; CUT's better level is partly compensation.
Not blind: on 28 December the same idea used as a law failed over ten containers (`mask/RESULTS.md`, within 15 % on 3 of
10) and was close on this one.

## 5. The original network amplifies injected errors (`T/`, `U/`, points 402, 404, sealed)

Family on the original network: h_{k+1} = h_k + F_k(h_k) + t E_k(h*_k) + a [F_k(h_k) - F_k(h*_k)]; a = 0 keeps the whole
original response, a = -1 none.

| dose t | loss, no response | loss, whole response | ratio |
|---|---|---|---|
| .03 | .00078 | .00288 | 3.7 |
| .1 | .0089 | .0408 | 4.6 |
| .3 | .0861 | .731 | 8.5 |
| 1 | 1.259 | 7.249 | 5.8 |

Sealed: the response hurts at full dose (holds) and also at dose .03 (the line "it helps there" is killed), in loss and
in relative hidden error (.024 against .010 at dose .03). REAL sits at the uniform a = -.5.
Shape of the error at equal norm (`U/`): the ratio at dose .03 is 3.69 for the coder's error, 3.08 [2.91, 3.27] for an
isotropic one, 3.28 for the coder's error of another window, 2.41 for the text's own variation, 1.26 for minus the clean
output. The line "an isotropic error is damped" is killed. The shape sets the size, not the sign.
The statistic of the closest paper, read on this family: the cosine between the error a block reads and the block's
response is negative in the first half of the model (-.20, -.19, -.06, +.03 by quarter of depth), and the error still
grows after almost every group (|error + response| / |error| from 1.02 to 1.07; it shrinks in 6 to 13 groups of 54).

## 6. Prior art (point 397; `mainsession-2026-12-31/prior-art-lost-response.md`)

A web search by an Opus agent, the closest paper read again at the source on my questions. A search does not prove novelty.
- Chen, Beyer, Zhu, Chen, "Why Does Post-Training Quantization Work?", arXiv:2609.11716, September 2026: the split of a
  block's error into the clean-input weight effect and the quantized block's response to the input error is THEIRS.
  4 bits only, Qwen3 4B to 32B and others, interventions read in relative hidden error (an update made orthogonal with
  the same norm multiplies the final error by 2.94). Appendix E was read through a summary only.
- Not found there or elsewhere: the fixed-source network read in final KL; the joint loss against the sum of the blocks
  alone as two large opposite effects; a rate under 3 bits; the lost answer tied to what a structural coder removes.
- To cite whatever happens: arXiv:2601.11663, 2610.16020, 1712.01048, 2610.30552, QEP (2504.09629), GPTAQ (2504.02692),
  Arora et al. 2018. Against a general "compression lowers the gain": arXiv:2207.04227.

## 7. Seconds of card

L4: smoke 336 s, hand 4,563 s, S2 4,328 s. Mac GPU lock: swap 2 8,183 s; level 3,389 s; F 97; G 137; H 357; S 569; T 131;
U 186; reading of the L4 models 406; rest test `R` 3,700 s so far, 8 windows of 16, still running, sealed and unread.

## 8. What I would like you to attack

1. Section 5 against arXiv:2609.11716: is "negative alignment and net growth together" a fair reading of two baselines,
   or does their intervention measure something my family cannot see?
2. The tension of section 4 (REFIT nearer in outputs, worse in loss).
3. The statement I am heading to: a trained residual network amplifies an error injected in its stream; a structural
   coder removes part of each block and so part of that amplification; this is why the losses of coded blocks nearly
   add while frozen errors would cost 2.8 times more; the removed part is read in the coder's structure. What is the
   weakest link?
4. The next experiment by order of value, in my view: other rates (at 4 bits no structure is removed, so FS over REAL
   should fall towards 1), then a second model. Only the .5 b/w container exists on disk.

## 9. Files

`theory10/derive2/{S4,L,F,G,H,S,T,U}/`: SPEC.md, LINES.md, SEAL.sha256, code, logs, sealed reader outputs (`read_*.txt`).
Arrays above 700 KB are not in the repository; `mainsession-2026-12-31/window_means.csv` gives, for F, G, H, S, T, U,
every network's loss by window (2,384 rows), enough to redo every bracket. My recounts: `mainsession-2026-12-31/*_recount.*`.
`autoquant/sub1/train/`: the L4 preparation and the Mac reading of the four trained models. `agent2-2026-12-31/`: your
kit and my rerun of it.
