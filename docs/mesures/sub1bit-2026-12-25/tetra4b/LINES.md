# The memory law on the sealed Qwen3-4B (Tetra + int4): a blind test on a new size and coder, and one decision. Lines frozen before any measurement

Main session, 2026-12-28. Operator's go, his words: "Ok tu pourrais lancer en parallèle ? Ça donnerais des infos
interessantes en plus. Fait bien les relevés", then "Le 4B", after being told 3 to 5 dollars on a card (6 to 7
with GSM8K, which is NOT included here). Ceiling set by the main session: 5 dollars, counted by job timeouts,
smokes included. WikiText-2 validation only; the test split is never read.

## Question
1. Does the probe law v4 (v4/V4.md, the duel's code) predict the joint KL of an object it has never met: a 4B
   model, coded by Tetra with trained row scales on 168 matrices and int4 g128 on 84?
2. At the sealed file's exact byte budget, does the law choose a set of int4 matrices with a lower measured KL
   than the sealed set, and than the set the plain sum of single sensitivities chooses?

## Objects
- Original: Qwen/Qwen3-4B. Before: the sealed 4B (sha256 886391a8..., 2.7320 b/param served, 63.37 MMLU).
- Two versions of every candidate matrix, in torch, on the card: its Tetra reconstruction (with its row scale,
  from the file the sealed one was grafted on) and its int4 g128 reconstruction (the graft's own arithmetic).
  Gate before any number: the torch int4 of the 84 grafted matrices equals the sealed file's, and the dense
  reconstruction equals the repository's reference digest, bit for bit or to the tolerance the repository's
  own gate uses.
- Candidate space: the agent pins it in the prereg from the sealed graft's own list (int4swap.txt): the types
  the product grafts, per block, free choice of blocks, byte budget equal to the sealed one within 0.1 %.
- Bench: as the duel (32 train and 32 validation windows of 1,024, KL on positions 1::4, position 0 restored),
  adapted to 36 blocks; every deviation from the duel's bench is listed in the prereg. Top-1 agreement with the
  original on the same positions, beside every KL.

## Order inside the job (enforced by the code, each file hashed in the log before the next step)
a. Singles, fits and probes on train windows; predictions of v4, F, K0 and the plain sum for the sealed set.
b. The law's pick and the plain sum's pick (search budget capped, pinned), and their predicted KL; plus four
   allocations drawn at random at the same budget (seed pinned), predicted by every law.
c. All predictions written and hashed. Only then: the assembled models, their joint KL and top-1.

## Lines (main session's odds)
- T1. v4 is within 15 % of the sealed model's joint KL. Odds .60.
- T2. v4 is nearer than the plain sum on the sealed model. Odds .80.
- T3. The law's pick has a lower measured KL than the sealed set. Odds .60.
- T4. The law's pick has a lower measured KL than the plain sum's pick. Odds .40.
- T5. Over the seven measured allocations (sealed, two picks, four random), v4's predictions rank the measured
  KL at least as well as the plain sum's (Spearman). Odds .65.
- T6. Top-1 agreement of the law's pick is over the sealed set's by at least .2 point. Odds .40.
- T7, only if T3 holds by 3 % of KL or more, and only inside the ceiling: MMLU census of the law's pick, as a
  real file made by the product's own graft tool, paired with the sealed dump: not lower than 63.37 by more
  than the paired interval, and higher with p under .05. Odds .25: this repository counts six cases where a
  quantity of the perplexity family and MMLU moved in opposite directions.
If T1 fails, T3 to T6 are still read and written as what they are: a decision taken with a law that does not
describe this object. Nothing here changes the served files or the cited repositories.
