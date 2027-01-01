# OPEN QUESTIONS for the operator

**Superseded on lots, budgets and tests by `LINES.md` (2026-12-30).** Lots there: pilot = second halves of validation chunks 0 to 63; confirmation = second halves of chunks 64 to 127; no test split.


1. **What does "recover the 4B's 63.37 without training" mean?** The published file carries trained row scales, and its untrained twin was never scored.
   *Recommendation: take reading U (match the untrained twin at equal bytes) as the pass line and 63.37 untrained as the stretch goal.*

2. **Is the encoder part of AutoQuant, or only the allocation?** Our results put most of the possible gain in the int4 writer and in inherited-error compensation, not in the chooser.
   *Recommendation: yes, include both as separate switches, and report the allocation alone beside.*

3. **May the 0.6B mission run on the Base model?** The hand-made recipe is on the instruct model, while the bench and its caches are on Base.
   *Recommendation: use Base, and re-encode the hand-made type pattern on it as the reference.*

4. **Which text selects?** A choice made on WikiText lowered the 4B's KL by 15.5 % and did not move MMLU.
   *Recommendation: keep WikiText for the 0.6B lines, print a four-letter KL on ARC questions beside from day one, and settle the selection text before the 4B.*

5. **What cost bar for the hybrid?** The shared encoding dominates, so S5 costs about .7 times S1 on totals and about .3 times on pricing alone.
   *Recommendation: seal both numbers, .8 on totals with a KILL at 1.0, and .5 on pricing alone, as lines A3 and A3b now read.*

6. **Is the allocation bound by today's fast kernel?** The fused 4E loader requires v_proj in int4 and was not seen to accept int4 on q, k, gate or up.
   *Recommendation: leave the allocation free on the 0.6B, and print beside each result whether 4E can serve it.*

7. **Does the first experiment start before the lines are sealed?** It reads sizes on one draw and opens the evaluation lot.
   *Recommendation: seal A4, A5 and W1 first, run it on validation chunks 128 to 191, and keep chunks 192 to 255 for the three-draw verdict.*

8. **When does Rust change?** Per-matrix encoding in `smoke` touches the artifact checks and needs the release suite.
   *Recommendation: only after the 0.6B verdict, on its own branch, and before the 4B stage.*
