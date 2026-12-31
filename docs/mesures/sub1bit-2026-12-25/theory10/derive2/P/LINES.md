# LINES of the two-way cut on 24 new quadruplets and of swap 1, sealed before any run on the real model

Sealed by the main session on 2026-12-30, hashes in SEAL.sha256 beside this file. Source: SPEC.md section 5 (Opus
agent), copied without change below. Operator's go: journal point 353. Stages: cut24 gate, real, map, step; then
swap gate, one. Swap 2 is not run tonight. Windows: P/lot.json and N/lot.json, WikiText-2 train only.
Main session's note, written before the run: SW3 (the full operator against one scalar a group) is the line that
decides whether "the operator carries the mechanism" may be written; SW2's nulls read near zero by geometry in
width 1,024 and are a low bar. Swap 1 runs on panels already seen: it tests mechanism, not generalisation.

> **EXPERIMENT 1.** 24 new quadruplets (P/quads.json), 16 train windows (P/lot.json), .5 b/w, 3 groups restored. PRIMARY set: the 18 quadruplets without group 1. The 6 of S0 and all 24 are given beside. No screening on C. The point value decides; brackets resample quadruplets and windows together; "separated" means that the bracket excludes the threshold. No fitted scale.
> - **P1.** R1 of real DIRECT alone on real NL > .5. KILLED if it is at or under 0, or at or under the R1 of FIXED alone (that is rms FIXED at least rms DIRECT): "the direct part carries NL" was a property of panels selected on |C|. Between: unresolved. P1 is a statement of size.
> - **P2, CENTRAL.** R1 of the map's DIRECT on the real DIRECT > 0 AND the same sign on at least 2/3 of the panels. KILLED if R1 is at or under 0. R1 above 0 with fewer signs: mixed.
> - **P3.** R1 of map GN + map DIRECT on the real contrast C at least .3, and above the R1 of map GN alone. KILLED if R1 is at or under 0, or if adding the map's DIRECT does not improve on its GN alone.
> - **P5, stratum S0.** On the 6 quadruplets with group 1: debiased rms GN above debiased rms NL, AND R1 of DIRECT on NL under .5. Holds: block 0 is another regime. KILLED if both fail: q07 was one quadruplet, not a rule. One of the two: mixed.
> - **P6.** Over the 24, Spearman of the depth of the shallowest gated group with the size ratio (rms a position, DIRECT over FIXED, nodes averaged) > .5. KILLED under .2. Beside: the 18 without group 1. If only the 24 pass, the line is about block 0, not about depth, and is written so.
> - **Reported either way**: every panel; the slopes; the map's own C; coherence of both parts; closure; h = .1 against .2; the panels whose |C| is beyond 2 window SE.
>
> **EXPERIMENT 2.** The 8 panels and 16 windows of N, q07s apart. Everything real; J_E of the downstream group replaced by A J_F.
> - **SW1, PRIMARY.** Swap 1 against real DIRECT over 7 panels: R1 at least .8, slope of real on swap in [.8, 1.25], same sign on at least 6 of 7. KILLED if R1 is under .5, or if one of the 24 random responses of matched norm does as well. Between: partial. Reason for .5: the end-to-end map, wrong in five other places as well, already scored .55 on these panels (other windows).
> - **SW2.** R1 of swap 1 minus the best median R1 of the three nulls (or 0) is above 0, bracket excluding 0. It is needed for any sentence with "the operator carries". It is not evidence on its own.
> - **SW3.** R1 of swap 1 minus R1 of the scalar cut s_k J_F is above 0, bracket excluding 0. KILLED at or under 0; between: not separated. Unless it holds, the text says "the response is a loss of gain, one number a group", and never "the matrix carries the mechanism".
> - **SW4 (only if stage two runs).** Swap 2 judged by SW1's three conditions. SW1 good and swap 2 bad: the operator fails by accumulation in the transports. Both good: the map's deficit is its node state, sources or readout.
> - **Reported either way**: q07s, every null seed's median, the next group's A, MLP and attention downstream apart, rms ratio and cosine of the vectors.
