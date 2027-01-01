# NOTES, design2/C: what the field knows and the chantier does not use (2026-12-26)

## Verdict (ten lines)
1. Import first: more calibration windows in the block stage (512 to 1,024). Expected -0.04 to -0.10 nat; derived from
   the chantier's own overfit gap of 0.20-0.23 nat [63]; NanoQuant measured -0.125 nat for 4x windows. Free in bits.
2. Import second: allocation at bit parity across blocks, priced on the refitted assembly (F6), with ShamAN-Q's
   depth-prior allocator (-2.5 ppl at 0.6B) as the baseline to beat, not uniform. Expected -0.03 to -0.07 nat.
3. Import third: tempered (power 1/2) two-sided metric when coding the kept neurons, ShamAN-Q's largest single step
   (-0.095 nat at 1.7B). Expected -0.02 to -0.05 nat. All three read the Tetra48 word as is.
4. Stacked, with partial absorption by the global stage (F4), estimate -0.06 to -0.17 nat on 0.59: test 19.6 to 21.6.
5. No PTQ paper reaches the ratio 1.58 (under 20) on a model under 2 B at about 1 b/w: best 1.78-1.81 (ShamAN-Q,
   0.6B and 1.7B). Model size does not rescue PTQ at this rate.
6. Only long QAT of all latent weights does: 1.39 on OPT-1.3B at 1 b/w (LittleBit, ~200 M tokens), 1.46 on Qwen3-0.6B at
   0.55 b/w after 1 B tokens and 1.74 after 107 M (public reimplementation, 66 h on a GTX 1080).
7. So under 20 at 1 b/w on the 0.6B is possible, but the literature's only proof uses 10⁸-10⁹ tokens. At about 3-5 k
   tokens/s (estimate for a 0.6B student with its teacher on the M3 Max), 10⁸ tokens is one to two days of Mac GPU:
   outside "a few hours", inside "small means" if the operator accepts a two-day run. My probability of under 20 by
   imports 1-3 alone: 0.2. With a 10⁸-token stage that also moves the kept floats or codes: 0.5 to 0.6.
8. Correction to the record: ShamAN-Q does NOT give every layer the same rate (DESIGN.md D1 says it does).

## What the reading changes for the design pass
- The chantier's distinct assets are the container (whole neurons, 2-bit lattice, closed-form refit) and the
  zero-step law. The leaders' distinct assets are budget (9x steps), data (more windows), and a better metric. Two of
  those three are imports with no decoder change.
- The most informative cheap experiment this reading suggests is #1 (windows), because it tests a fact of the chantier
  ([63]) against a published gain, and its expected size is larger than D1's.
- A long stage must move something structural to survive (F4; ShamAN-Q appendix E: feature distillation, trainable
  norms, last-block logit loss all within noise when only scales move). Hidden-state MSE only pays with weights moving
  (OneBit: -0.28 nat in full QAT).
- Allocation along depth is a first-order lever in the pruning literature (SlimGPT: 38.8 against 123 ppl at 50 % for
  the schedule alone) and the published directions disagree (SlimGPT cuts more late; ShamAN-Q gives more bits late).
  The chantier's measured creation of loss late in depth [50] favours ShamAN-Q's direction; the earlier hand-made
  schedules [3, 23] moved bits in blocks, not by a price.

## Honest limits of this pass
- 24 papers read in full by the definition of READ.md (one short of the 25 asked), 12 by sections, 1 README.
- Several numbers were read in tables whose rows were cut by the HTML conversion; they are marked "not verified".
- The QAT data point on Qwen3-0.6B is a public reimplementation, not a paper, with its own FP reference (20.95):
  only its ratio is used, and whether embeddings are counted is not stated.
