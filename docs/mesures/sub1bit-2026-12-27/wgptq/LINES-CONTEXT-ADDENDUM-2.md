# Addendum 2 to LINES-CONTEXT.md part (b), written Sun Dec 27 16:40:56 CET 2026, before any of these passes. Nothing earlier is edited.
From the second reader's reply to journal point 195 (the real MLP residual offsets, at first order, damage already
there: L(e) = -10.6, -8.0, -4.9 % of the joint on rounding 3 bits, the 1-bit container, GPTQ 3 bits). Question: WHAT
does it offset, and is the offsetting carried by the residual itself or by its response to the inherited error?
Known and relevant (main session): the three arms have NO sequential calibration (plain rounding, independent GPTQ,
containers built on the clean stream), so the compensation does not need sequential calibration; and the joint is
above the sum of singles on all of them, so the NET interaction between errors is positive: a compensation of the
residual must coexist with parts that add up coherently.
Model Qwen3-0.6B-Base, arms rounding 3 bits and the 1-bit container first, GPTQ 3 bits if time allows; 8 validation
windows, paired; e = the MLP groups' residual, split as before (explained part and response term apart).
Contexts B, the damage present when +e and -e are applied to the MLP groups, L_B(e) = [F(B + e) - F(B - e)]/2:
 B0  nothing else: clean model plus the MLP residual only (taken on the clean stream).
 B1  the attention groups' whole error only.
 B2  the MLP groups' explained part only (lost response and constant), no attention error.
 B3  everything (the assembled model of point 195).
And two ways to feed e in B3: RECOMPUTED on the stream really seen (as in point 195), and FROZEN at its value on the
clean stream, eps(h), token by token.
Scale check asked by the reader: in B3, e multiplied by .5 as well as 1: L should halve and Q quarter if the two-term
reading holds at this size.
 F1 in B0, |L(e)| is under 2 % of F(B0 + e): with nothing to offset there is no first-order term. My odds: .70.
 F2 with the residual FROZEN at eps(h), L in B3 loses at least half of its size: the offsetting is carried by the
    residual's RESPONSE to the inherited error (the interaction term, v4's memory and energy), not by eps(h) itself.
    My odds: .55. If it holds, the morning's local contraction and this compensation are one mechanism.
 F3 which context carries most of B3's L: the attention error (B1), the explained part (B2), or neither alone.
    My odds: B1 .35, B2 .40, neither (it needs both, or the other MLP residuals) .25.
 F4 scale: L(.5 e)/L(e) between .4 and .6 and Q(.5 e)/Q(e) between .2 and .3 on both arms. My odds: .55.
