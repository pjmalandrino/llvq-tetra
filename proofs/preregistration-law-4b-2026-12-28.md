# Preregistration: the memory law on the sealed Qwen3-4B, a blind test and one decision (2026-12-28)

Closed 2026-12-28 11:16:30 CET, before any KL of the 4B by this code. Research at SCUB.
Go: the operator, 2026-12-28, relayed by the coordinating session. His words: "Ok tu pourrais lancer en parallèle ? Ça donnerais des infos interessantes en plus
Fait bien les relevés"; on the card, "Go full a100 comme ça on a les résultat asap"; on the cost, "Osef go a100 affiche nouvelle Cible De coût". Ceiling 6 dollars: an ended
job counts for its bill, another for its timeout (addenda 2 and 4).
Frozen before this file, in ~/llvq-sub1bit-runs/tetra4b/, never edited (LINES.sha256):
- LINES.md, sha256 03aa614f2a04d8f32d3abb7339aa2d47046b7c5c7c528407054456a4a0588b17
- LINES-ADDENDUM-1.md, sha256 e70c4418bed7ca851fd41fce7f3dc53ce9ac23da3cc098a4aab8c49272314e7c
- LINES-ADDENDUM-2.md, sha256 426d843f665f4999bcaf2ccac221392ab1840338379b2721c84d9b8f32c4157b
- LINES-ADDENDUM-3.md, sha256 4d3ec2fc1c3712d1f26f14a03331bcf3e8e4d54669df51ec6a5d5b70b7ccb115
- LINES-ADDENDUM-4.md, sha256 08d82e0a891e60f6ae989351c97d7f78c35fcab7827d06f467f1c8cfb9dceeb1

## 1. Question
1. Does the probe law v4 predict the joint KL of an object it has never met: a 4B model, Tetra with trained row scales on 168 matrices, int4 g128 on 84?
2. At the sealed file's byte budget, does the law pick a set of int4 matrices with a lower measured KL than the sealed set, and than the plain sum's pick?

## 2. Objects
| object | pin |
|---|---|
| original | Hub Qwen/Qwen3-4B @ 1cfa9a7208912126459214e8b04321603b3df60c; shards 328a91d3..., 6cd087b3..., e4bf4369... |
| sealed file | sha256 886391a8c03f66dc269cc65c3598c6627dbdcd259180aff36604ef10d37371b8, 1,418,224,685 B |
| file it was grafted on (Tetra versions of the 48 grafted matrices) | sha256 f8c1c903b753fe3427f395f53b79e1e4ab59d212a6bc1c4c5ceedf8aea971300 |
| reference digest | Hub Pier-Jean/Qwen3-4B-LLVQ-Tetra @ e5eb0d5d5c86a0d0b97a1e86015dee09bab83ced, llvq-dense-digest.json |
| windows | WikiText-2, 32 train and 32 validation windows of 1,024, the duel's; shipped as token ids. The test split is never read |
| the law | v4/V4.md, sha256 aa771a3efb2842f4494ad9ecb4f0b798a24ba6193ed60477dc78262b112e1fe9 |
| code | law4b.py f9be2f2d20bbf826e180f73b7e54c7d3b1d180b3587476b3740d0f219d23b7b7 ; readq.py 4ece9470f2a132a1610d24451ea135caa1aca479278416786212dad70fe2759d ; job.sh 1e0af6ae3cd75faad6f006a39f1964c8029319d7bcbb7d782c07e7adc7ad9741 ; windows.npz 609f339c310ba7823f7ea383c8d97ad156d04f9cdba4fadffa5c593e5b8e3b71 ; mkfile.py 9877969b334d2fee87f4c05c72f1ff866899946a603647ff38cee930759c6445 |

Candidates: o_proj and down_proj, 72 matrices, free choice of blocks. v_proj stays int4 (no Tetra version exists); q, k, gate, up stay Tetra.
Budget: whole file at most the sealed one's bytes, and no more than .1 % under it. Allowed counts (o_proj, down_proj): (36,12) (31,14) (26,16) (21,18) (16,20)
(11,22) (6,24) (1,26). Eight, a graft adding 2,775,048 B (o_proj) or 6,906,888 B (down_proj): (33,13) misses the .1 % by 32 bytes. Block 0's o_proj is int4 in every allocation.

## 3. Order, enforced by the code
Gates; singles on validation; PRED-A (sealed set: v4, F, K0, plain sum); train singles, search; PICKS (law's pick, plain sum's pick, four random
sets, seed 20261228); PRED-B (the six others, every law). Each file's sha256 goes to the log and a ledger. The function that runs an assembled model
rereads the three files and stops if one is missing or changed. Then the joints of the seven allocations in two forms.

Gates: 252 records equal the reference digest bit for bit; 84 int4 records equal the torch int4 bit for bit; 204 records equal byte for byte in the
two files. Then, before any coded model has a KL: (a) the original run in f32 and in TF32 must differ by less than 1e-4 nat on every window; (b) one
pass, one KL and one fit are timed and the job stops if the projected whole, 10 % added, is over 62 min (92 in the f32 variant). A gate that fails
stops the job. The digest, int4, order and clock gates were each made to fail on a mutant (raw/mutants.txt); the 204-record comparison and the TF32 floor were not.

## 4. Bench, and what differs from the duel
Primary, "the duel's form": block 0's attention original, position 0 restored after every group, KL on positions 1::4, 32 validation windows, two draws.
Beside, "served projections": block 0 coded, position 0 free. In both, embedding and head are the original's (the sealed file has them in int4).
Differences with the duel: 36 blocks of width 2,560; weights in bf16 (original) or f32 (coded); products inside the groups in TF32, operands cut to 10 mantissa bits, for the original and the coded alike, the fits and every KL in f32; f32 reference log-probabilities; ridge by Cholesky at the
duel's six penalties and Cholesky covariance roots, hence other draws. Check on an arm already read (Qwen3-0.6B-Base, r3x1.25, 6 validation
windows, *measured*, CPU): joint, K0 and four singles equal to the duel code's per window to 1e-4 nat; v4 2.967 against 2.949, F 3.033 against 2.986.
The search uses 16 of the 32 train windows and v4 with probes read at the sealed set's displacement: at most 3 rounds, 40 exchanges, 900 s.
The predictions of every allocation use the full v4 at its own displacement.

## 5. Lines (LINES.md, scored in the duel's form)
| line | statement | main session | preparing agent |
|---|---|---|---|
| T1 | v4 within 15 % of the sealed model's joint KL | .60 | .72 |
| T2 | v4 nearer than the plain sum on the sealed model | .80 | .65 |
| T3 | the law's pick has a lower measured KL than the sealed set | .60 | .85 |
| T4 | the law's pick has a lower measured KL than the plain sum's pick | .40 | .40 |
| T5 | over the seven, Spearman of v4 with the measured KL at least the plain sum's | .65 | .75 |
| T6 | top-1 agreement of the law's pick over the sealed set's by at least .2 point | .40 | .50 |
| T7 | opens only if the law's pick beats the sealed set by 3 % of KL or more in BOTH forms; MMLU census paired with the sealed dump: not lower than 63.37 by more than the paired interval, and higher with p under .05 | .25 | .20 |

Lines are scored in the arithmetic of the predictions (TF32). After the joints, the sealed set, the law's pick and the plain sum's pick are assembled again in
f32, both forms; if an f32 value changes the side of a line, that is written first.

Reading rules. The verdict is on the point value; the standard error over windows is given beside, and a line whose 95 % interval straddles its
threshold is also called "not resolved". T5 counts equality as holding. If the two picks are the same set, T4 is "not scored: same set"
and the report says in its first lines that the law added nothing to this decision beyond the plain sum. If T1 fails, T3 to T6
are still read, as a decision taken with a law that does not describe this object. If the two forms disagree on T3, that is written first.
The before and after (sealed set against the law's pick, KL and top-1) is given in both forms, each named.

T7's file, if it opens: written by mkfile.py, not by int4swap, a departure from the words of LINES.md accepted in the addendum under three
conditions: the writer first rebuilds the sealed file to its sha256; the pick's file is read back bit for bit; the census binary loads it and the
paired tool accepts both dumps. It is submitted only on a separate approval.

## 6. Known before
- A KL of the sealed projections was read on 2026-11-13 on the TEST split, other bench (4,096-token windows, position 0 free): .2685 nat, with shares
  recovered by type (down_proj 23 %, o_proj 2.5 % of the sealed KL). The preparing agent read it before writing the odds above. No law has a free
  constant, so it enters no prediction. The low share of o_proj is why the agent's odds on T3 are high.
- At the 8B, down_proj was worth more MMLU per byte than o_proj (2026-09-24).
- First smoke (6b32308716600d2fc6ecad7b, 84 s): stopped in setup, all gates green, on a wrong constant of the preparing agent (the bytes a graft adds, taken
  without the 24 header bytes). No KL.
- Second smoke (6b32317916600d2fc6ecae79, 590 s, rc 0): the chain on blocks 10 to 15 alone, a six-block network, never the object. Seen there, *measured*:
  joints .465 to .754 nat; v4 +3.8 to +4.6 % on every allocation, F -.7 to -1.6 %, plain sum -6.3 to +2.4 %; sealed set .754 to .465 for the law's
  pick, top-1 25.5 to 37.1 %; the law's pick and the plain sum's pick were the same set. These numbers were known before the odds were closed; the odds were
  written before the smokes and are left as they were.
- Dry run on this Mac, Qwen3-0.6B-Base, 3-bit rounding against int4, 8 windows of 512, *measured*: v4 +7 to +12 %, law's pick 1.415 nat against 1.493 for the
  plain sum's and 1.760 for the invented starting set. A check of the code on another object with heavy damage, not a result.

## 7. Not claimed
Nothing on MMLU unless T7 runs. Nothing on GSM8K, another size, another text. KL on WikiText-2 is not quality: this repository counts six cases
where a quantity of the perplexity family and MMLU moved in opposite directions. The law's pick is the best set this search found, not the optimum.
The served file, its kernel and the cited repositories do not change.

## 8. Command, cost
Main form, submitted first:
```
MODE=full bash ~/llvq-sub1bit-runs/tetra4b/code/job.sh        # a100-large, TF32 products, 70 min, 2.92 $ at the timeout
```
Fallback, only if guard (b) stops the first and the coordinating session approves; not a deviation:
```
MODE=full32 bash ~/llvq-sub1bit-runs/tetra4b/code/job.sh      # a100-large, f32 products, 100 min, 4.17 $ at the timeout
```
In the fallback guard (a) and the f32 repeats do not exist, and the lines are scored in f32. Image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime, through ops/run.py bench.
Smoke's clock: about 13 s a pass of 32 windows in f32 over 36 blocks (*estimated* from six), hence 85 min in f32 and about 40 min in TF32 (*estimated*, TF32 never
timed on a card). Spent before: 674 s, .47 $ (*computed*).

## 9. Deviations
This file is not edited after its stamp. A deviation is written beside it, in a file of the same name ending in -ECARTS.md. A job that stops before PRED-A may be
rerun on the same code; one that stops after a joint has been printed is reported as it is.
