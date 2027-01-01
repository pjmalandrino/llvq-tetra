# PREDICT-E: odd and even parts of the final damage. Frozen before any number of part 1 beyond the R0 check
Written Sun Dec 27 16:00:02 CET 2026. Lines: wgptq/LINES-CONTEXT-ADDENDUM-1.md, hash checked at 15:58.

## Lines and reading rule, verbatim
    F(0) residual removed;  F(e) the real one (R0);  F(-e);  F(Re) and F(-Re) for R = R1 (sign flips in the
    covariance eigenbasis, the same draw as in point 192) and, if time allows, R2.
    L(e) = [F(e) - F(-e)]/2 ,   Q(e) = [F(e) + F(-e)]/2 - F(0) ,   and the same for Re.
    Then F(Re) - F(e) = [L(Re) - L(e)] + [Q(Re) - Q(e)], exactly.
Deviation from the reader's wording, declared: he asks group by group at one place; this is all MLP groups at once
(one site at a time would need about 55 times the passes). A handful of single sites may be added and said so.
Models: Qwen3-0.6B-Base (arms rounding 3 bits, GPTQ 3 bits, 1 bit; fits on disk in rot/fit), then SmolLM2-360M as a
SECOND FAMILY (rounding 3 bits and the 1-bit container), where R1 itself has never been read.
 E1 (the reader's bet) Q(e) < Q(R1 e) on the MLPs of at least 2 arms of 3 on the 0.6B AND on both arms of SmolLM2:
    the real residual sits in less sensitive directions. My odds: .45.
 E2 L(e) < 0 on at least 2 arms of 3 on the 0.6B: the real residual offsets, at first order, damage already there.
    My odds: .50.
 E3 replication of point 192 on SmolLM2: R1 on the MLP residual raises the joint by more than 5 % on both arms.
    My odds: .50.
 Reading fixed now: if the advantage of the real residual is carried by L alone (Q(e) not below Q(R1 e)), "less
 sensitive directions" falls and "compensation" stays; if by Q alone, the reverse; both may hold.
 Paired on the same 8 validation windows, 2 draws where a draw exists, standard error over windows; a difference under
 2 standard errors is "not decided".
("My odds" there are the main session's.)

## Pinned choices
- CPU, 4 threads, float32. KL(original || coded) at positions 1::4 of the first 8 validation windows of 1,024 (the duel's grid), both models, each with its own tokenizer. Test split never read.
- 0.6B: arms, fits (rot/fit) and seeds of point 192, unchanged. R1 e with draws a and b is the "MLP only" R1 of that run; it must come out the same.
- SmolLM2-360M: r3 grouped rounding as on the 0.6B; one1 theory/untrained/smol1.0 (MLP neurons, attention product, 1.0 b/w), the container of threshold/. Fits by fit2.py, the same recipe: 24 train windows for the maps, 64 others for the covariance. Same seeds for the signs, dimension 960.
- At each MLP group k of the run in progress: x = H + d, E = coded(x) - original(x), explained part = -Q g + b |H| - Q' G, residual e = E - explained part. "Removed" (F(0)): the group writes original(x) + explained part. "-e": original(x) + explained part - e. R1 e: signs flipped on e only, in the eigenbasis of its covariance; -R1 e: the opposite of that vector. The explained part is recomputed with the d of the run in progress; its maps never move.
- Consequence, declared: with all MLP groups changed at once, e is the residual of the run in progress, so e under "-e" is not minus the residual of the real run downstream of the first change. L and Q are the odd and even parts of the INTERVENTION, not of one fixed vector. F(Re) - F(e) = [L(Re) - L(e)] + [Q(Re) - Q(e)] stays exact.
- Attention groups: coded, untouched. Block 0's attention original; its MLP is an MLP group like the others.
- Statistics: per window, mean of the 2 draws for R1 (and R2); L, Q and their differences formed by window; standard error over the 8 windows. A difference under 2 standard errors is "not decided".
- E1: sign of Q(e) - Q(R1 e) by arm. E2: sign of L(e). E3: R1 e against e, over 5 % by the point on both SmolLM2 arms; "not decided" if 5 % is within 2 standard errors of an arm that decides.
- Order: 0.6B r3, one1, g3i0 (zero, +-e, +-R1 a and b, +-R2 a and b); SmolLM2 fits, then the same.
- EXTRA, not lines, if time allows: single sites. Only ONE MLP's residual is changed, everything before it being the plain coded model, so e is one fixed vector and L, Q are its exact odd and even parts. 0.6B blocks 3, 9, 15, 21, 26; SmolLM2 blocks 3, 10, 17, 24, 30; zero, -e, +-R1 a and b.

## My forecast
| | P | numbers |
|---|---|---|
| E1 | .45 | Q(e) < Q(R1 e) on r3 .70, one1 .65, g3i0 .60 (0.6B); .65 on each SmolLM2 arm |
| E2 | .55 | L(e) < 0 on r3 .60, one1 .55, g3i0 .50; size under 5 % of the joint |
| E3 | .40 | R1 e over e: r3 +7 % (0 to +14), one1 +4 % (-1 to +9) |
Split of the gap on r3, 0.6B (+9.2 %): 60 % even, 40 % odd, weakly held. F(0) well under F(e): the residual is worth 30 to 50 % of the joint.
Known when writing: point 192's joints, among them R1 and R2 on MLP groups only (0.6B); no reading of 0, -e, -R1 e, -R2 e, nothing on SmolLM2 with a transformed residual.
Files frozen with this one: base2.py, fit2.py, rote.py.
