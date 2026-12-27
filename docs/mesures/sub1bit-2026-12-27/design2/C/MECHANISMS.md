# MECHANISMS: what the field measured, against this frame (2026-12-26)

Gains are *reported* by the source. "Expected here" is my *estimate* in nats of final excess on the 0.6B at 1.0 b/w,
from a base of about 0.59 nat at equal steps (22.8) or 0.73 at the measured budget (26.19). Decoder: "as is" = Tetra48
reads it unchanged; "change" = new kernel path; "no" = incompatible. Already tried: point of ../../FINDINGS.md.

| # | mechanism | source and gain | at what compression | cost in steps | Tetra48 | already tried | conflicts with COMMON |
|---|---|---|---|---|---|---|---|
| 1 | more calibration windows / tokens for the block stage | NanoQuant t.9: 128 -> 512 windows -0.125 nat (7B, 1 b); t.7: 0.26 -> 1.05 M tokens 14.29 -> 12.62 (4B); GLVQ: 100 k -> 4 M tokens 5.94 -> 5.64 | 1 b/w | 1x to 4x the block stage compute | as is | partly: [62] on two blocks says steps, not windows; but the assembled model overfits its 128 windows by 0.23 nat [60, 63] | none |
| 2 | spectral tempering (power 1/2) of the coding metric, KL-Shampoo token weights | ShamAN-Q t.4, 1.7B: -0.095 nat tempering alone, -0.14 nat with the KL fit | ~1 b/w | none (eigendecompositions) | as is | no; derived metric for q, k, v exists [29], I3 Fisher [71] untempered | none; F6 says a single-group metric mis-ranks groups, but this acts inside one matrix |
| 3 | non-uniform allocation at bit parity, measured probes x depth prior (late blocks more) | ShamAN-Q 5.2: -2.5 ppl at 0.6B (~-0.10 nat); GLVQ: salience allocation -0.03 nat; SlimGPT t.6: depth schedule decides 38.8 vs 123 ppl at 50 % | ~1 b/w | probes: minutes | as is | no (D1 proposed, not run); hand-made depth schedules failed [3, 23] | F6 (map mis-ranks: price on the assembly); F7 (bits to attention made it worse) |
| 4 | full-precision tuning of the block before coding, repeated between groups | NanoQuant t.6 (huge with init), ShamAN-Q E: 7 rounds vs 4 +0.28 ppl | 1 b/w | part of block steps | as is | yes (pipeline trains the still-float matrices after each stage) | none |
| 5 | STE / latent refinement of the codes, joint with scales | NanoQuant t.6: 15.07 -> 13.58 with mitigation (8B); flips 0.5 to 7 % | 1 b/w | block steps | as is (codes change, word unchanged) | partly: lattice moves [26], code ceiling 0.096 nat [38], one factor in floats [47] | none, but a lattice move is 1.81x the coding error [26]: STE on a 2-bit lattice is not a small step |
| 6 | hidden-state MSE + logit KL | OneBit A.6: -0.28 nat in full QAT; LittleBit lambda = 10; Minitron: no gain unless depth pruned; ShamAN-Q E: within noise for scale-only KD | 1 b/w | free | as is | no in the global stage; block stage uses block MSE | none |
| 7 | long QAT of all latent weights (10⁸-10⁹ tokens) | LittleBit OPT-1.3B ratio 1.39 at 1 b/w; reimplementation Qwen3-0.6B ratio 1.46 at 0.55 b/w after 1 B tokens, 1.74 after 107 M | 0.55-1 b/w | 10⁸-10⁹ tokens (days on one GPU) | as is if the codes are re-chosen by STE through the lattice | no | frame: "small means" |
| 8 | error decay of GPTQ feedback late in a block | QTEA t.7: -0.46 / -2.74 zero-shot points | 1.7 b | none | as is (coder only) | no | none |
| 9 | iterative prune and retrain in stages | Minitron BP 8: two steps beat one at 73 % cut; DarwinLM | 50-75 % | ~2x | as is | no (P4 of the first design pass) | none |
| 10 | width cut, not depth | Minitron t.10; FFN benchmark: R/C beat D on 7-8B | 30-50 % | | as is | yes [F1] | none |
| 11 | LS ridge refit of the consumer after deletion | FFN benchmark: halves the selector gap; ZipLM, OSSCAR, CORP | 30-50 % | none | as is | yes [F3, 146, 151] | none |
| 12 | value channels in a free basis (head PCA into v and o) | FLAT-LLM, MoDeGPT; FLAT-LLM 30 % + GPTQ 3 bit 13.43 vs GPTQ 2 bit NaN at equal size | 20-40 % | none | as is | built, untrained [89, 95, 97] | none |
| 13 | learned per-group lattice basis, mu-law companding | GLVQ: -0.04 and -0.04 nat at 2 bits | 1-2 b | | change (per-group 24x24 transform before the word, or a scalar curve) | no | the fixed served word |
| 14 | sparse FP8 residual on salient columns | QTEA t.4: +18 to +12 zero-shot points over pure ternary | +0.1 b | | change (sparse path) | no | spends bits outside the lattice |
| 15 | learned invertible activation transform before coding | BTC-LLM: 9.23 -> 6.60 (7B, 0.8 b) | sub-1 b | | change (online transform) | partly: fixed random rotation in the coder | none |
| 16 | residual second path | LittleBit t.5: -1.3 ppl OPT-1.3B, harmful at 0.1 b | sub-1 b | | as is | no | F1 (products lose to whole units) |
| 17 | magnitude envelopes / per-rank middle scale | MDBF small gains; ShamAN-Q: middle scale +3.5 to 5 ppl | 1 b | | as is | partly [22] middle diagonal +0.1 % | none |
| 18 | sink-aware distillation (skip position 0 in the MSE) | LittleBit reimpl.: 2,238 -> 820 at 300 steps | 0.55 b | free | as is | yes, stronger form: stored first-token state [70], --firsts [44] | none |
| 19 | calibration from self-generated or mixed text | NanoQuant t.10 (C4 mix trades WikiText for C4); Recover-LoRA synthetic data | | free | as is | partly: merge-order prior, untrained [92, 120] | none |
| 20 | continued pretraining instead of adapters at severe cuts | Shortened LLaMA t.3 | >50 % | 10⁹ tokens | as is | no | frame |

## Ranking of the untried, transferable mechanisms (expected gain here, reasoning)

1. **#1 more calibration data in the block stage (512 to 1,024 windows, same steps or more).** Expected -0.04 to
   -0.10 nat. Reason: the chantier's own fact [63] is a 0.20 to 0.23 nat KL gap between windows seen and unseen by the
   block stage after the global stage, and the global stage does not repair it. NanoQuant's table 9 gives -0.125 nat for
   4x the windows. The two-block test of [62] measured steps vs windows on the first two blocks only, where the gap is
   about 4 % [63]; the gap builds with depth. Cost: compute only; no bit; decoder as is. This is a measured-fact-derived
   import, not a sweep: the fact is the overfit gap.
2. **#3 allocation at bit parity priced on the assembly, with a late-depth prior as control.** Expected -0.03 to -0.07.
   ShamAN-Q's -0.10 at 0.6B came on products whose rank costs are linear; neuron counts have the same separable rate
   curve [94]. The chantier's price (one backward pass on the refitted assembly, F6) is a better estimator than
   ShamAN-Q's per-layer Gauss-Newton probe, which F6 says mis-ranks in place. The depth prior is the cheap rival to run
   beside it: [50] says 54 % of the loss is created after block 20 and 19 % by block 27 alone.
3. **#2 tempered two-sided metric when coding kept neurons.** Expected -0.02 to -0.05. ShamAN-Q's largest single step
   was tempering (-0.095 nat at 1.7B). In the chantier gate, up and down are coded under the plain input Hessian;
   [67] says gate+up is the costliest stage. The tempering argument (the coding error is 0.4-0.5 of the weight, far
   outside the Fisher's trust region) applies even more to 2-bit lattice words. Risk: F4 may absorb it.
4. **#6 hidden-state MSE in the global stage** only together with #7 or with code refinement. Alone, with scales only,
   ShamAN-Q measured it within noise: expected 0 to -0.02.
5. **#8 error decay in the coder** (-0.01 to -0.02), and **#9 two-stage amputation** (-0.01 to -0.03). Cheap, small.

Out of frame but decisive: **#7 long QAT** is the only mechanism with a published ratio under 1.58 on a model of this
size (1.46 at 0.55 b/w on Qwen3-0.6B after 1 B tokens; 1.39 on OPT-1.3B at 1 b/w). Expected here: -0.15 to -0.30 nat
at 10⁸ to 10⁹ tokens, from those ratios.
