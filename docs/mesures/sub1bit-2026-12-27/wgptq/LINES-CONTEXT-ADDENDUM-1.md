# Addendum 1 to LINES-CONTEXT.md part (b), written Sun Dec 27 15:58:10 CET 2026, before any of these passes is run. Nothing earlier is edited.
From the second reader's reply to journal point 192. Why is the real residual cheaper than a rotated one of the same
statistics: because it points where the rest of the network is less sensitive (an even effect), or because it offsets
an error already there (an odd effect)? The same odd/even split as for the crossover, applied to the FINAL damage.
With F the joint KL of the assembled coded model when the residual of every MLP group is replaced by a given field
(explained part and v4's response term kept, attention groups untouched, stream recomputed downstream):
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
