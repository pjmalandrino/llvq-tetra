# LINES-THRESHOLD: the crossover between contraction and growth, on a third family. Frozen Sun Dec 27 09:32:10 CET 2026, before any run.
Operator's go: 2026-12-27 about 09:31 ("Go"). Mac, 0 dollar, after K1 frees the GPU. WikiText-2 test never read.
Origin: the second reader's two-term expansion; journal points 180 and 181 (post hoc on Qwen3-0.6B-Base and
h2o-danube3-500m-base). Third family: HuggingFaceTB/SmolLM2-360M, never read by the shuffle bench.
Known to the main session when this was written: points 169 to 181, among them the ASSEMBLED energy ratios of the
duel on SmolLM2 (median r2_true: .5 b/w .44; rounding 3 bits 1.31; GPTQ 3 independent 1.16; GPTQ 3 sequential 1.00;
rounding 4 bits 1.02). NOT known: any single-group reading under d and -d on SmolLM2.

## Measure (the shuffle bench, shuffle/probe2.py, copied, not edited)
Every coded group alone, RAW error and residual, 8 train windows of 1,024, the true inherited displacement d and its
opposite at scales .125, .25, .5, 1. Coders: grouped rounding 4 and 3 bits, grouped GPTQ 3 bits (independent), one
1-bit container (MLP "neurons"; for attention the 1-bit container that exists on disk for this model, named before
the run). L(s) = (r2(d) - r2(-d))/2, Q(s) = (r2(d) + r2(-d))/2 - 1. a_c = -.25 L(.25)/Q(.25), median over the groups
with Q(.25) > 0, read on the RAW error (the residual beside it).

## Lines
 T1 scaling, s = .25 to 1: median Q(1)/Q(.25) in [12, 20] and median L(1)/L(.25) in [2.5, 4.5], in at least 6 of
    the 8 cells (4 coders x MLP, attention), raw error.
 T2 order of a_c: 1 bit > rounding 3 bits > GPTQ 3 bits, for MLPs and for attention.
 T3 values, MLPs: a_c(1 bit) over 1.2; a_c(GPTQ 3) under .8; a_c(rounding 3) between .5 and 1.6.
 T4 level against type: a_c(rounding 4) over a_c(rounding 3) between .5 and 2, MLPs and attention.
 T5 the crossover names the regime: over the 8 cells, rank correlation between a_c and the share of groups whose
    net energy change at s = 1 is negative at least .7; and every cell with a_c over 1.5 has that share over 2/3,
    every cell with a_c under .7 has it under 1/3.
 T6 the odd part does not change sign: L(1) < 0 on at least 2/3 of the MLP groups for each of the four coders.
 T7 link with the assembly (the duel's SmolLM2 arms, numbers already known, so this line tests only the mapping):
    1 bit a_c over 1 with assembled median r2 under 1; GPTQ 3 independent a_c under 1 with assembled median r2
    over 1.
Dead: T2 or T6 failing kills the two-term reading as a general account. T3 or T4 failing alone means the numbers
belong to the model, not to the coder type.
