# PREDICT-F: what the MLP residual offsets. Frozen before any number of part 3
Written Sun Dec 27 16:46:33 CET 2026. Lines: wgptq/LINES-CONTEXT-ADDENDUM-2.md, hash checked at 16:43.

## Lines, verbatim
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
("My odds" there are the main session's.)

## Pinned choices
- CPU, 4 threads. Qwen3-0.6B-Base, rounding 3 bits, then the 1-bit container, then GPTQ 3 bits: fits, 8 validation windows and KL of point 195, unchanged. Block 0's attention is original in every context. Position 0 reset after every group.
- At each group of each run, x = H + d, d the error of that run. Attention: whole coded output in B1 and B3, original output at x in B0 and B2. MLP: original(x), plus the explained part in B2 and B3 only, plus s e.
- Explained part: -Q g + b |H| - Q' G with G = original(x) - g, always recomputed on the stream really seen in that run, also when e is frozen. Q' was fitted at the full displacement of the assembled model and is used as it is in B2.
- Three ways to feed e, in the four contexts:
  rec: coded(x) - original(x) - explained(x), recomputed on the stream of that run (point 195's way).
  clean: FROZEN at eps(h) = coded(H) - original(H) + Q g - b |H|, token by token. The change of the residual under d is then absent.
  true, EXTRA, not a line: FROZEN at the residual of the plain assembled run, token by token. With +e in B3 it gives back the plain joint; -e is then minus that same vector, which "rec" does not guarantee.
  Under a frozen e the stream goes on normally downstream: later groups see it, and only the MLP residuals are imposed.
- F1: read with e clean (the text says "taken on the clean stream"). F(B0) is 0 by definition.
- F2: |L| with e clean at most half of |L| with e rec, in B3, in nats, on both arms (rounding 3, 1 bit).
- F3: read with e rec, in nats: L_B1/L_B3 and L_B2/L_B3. A context "carries most" if its share is over .5 and the other's is not; both over .5 is written as such; none over .5 is "neither". The clean and true feedings are beside.
- F4: B3, e rec, scale .5 against 1, both arms; the true feeding, one fixed vector, beside. In "rec" the .5 multiplies the residual recomputed on that run's stream.
- L = [F(B+e) - F(B-e)]/2, Q = [F(B+e) + F(B-e)]/2 - F(B), by window, standard error over 8 windows. A line is judged on the point; "not decided" is added when the threshold lies within 2 standard errors (F1, F2) or when a ratio's jackknife interval over windows crosses it (F3, F4).

## My forecast
| line | P | numbers |
|---|---|---|
| F1 | .50 | L/F(B0+e) between -4 and +2 % |
| F2 | .40 | clean keeps 60 % of L on r3 |
| F3 | B1 .20, B2 .50, neither or both .30 | shares on r3: B1 .3, B2 .5 |
| F4 | .50 | L ratio .5 on both; Q ratio .25 to .32, the clause at risk |
Known when writing: points 192 and 195, all of parts 1 and 2 of this directory (SmolLM2 included), the single sites of rounding 3 bits. Nothing with a partial context or a frozen residual.
Gate run before this freeze (r3): e "rec" and "true" in B3 give back the plain joint to 6e-8 and 2e-8. Files frozen with this one: ctx.py, judgeF.py.
