s=open("NOTES.md").read(); r=open("rest.md").read()
s=s.replace("@@TOK@@","block 0 attention .74, .40, .66 (Q06, SM, Q17), median of the other attentions .14, .11, .11; MLP: block 0 .58, .98, .57, median of the others .19, .20, .19.")
r=r.replace("@@P@@",".74, .66; medians .11 to .20; SM .40 over .11").replace("@@P2@@","holds").replace(".48, .37 | holds, barely on Q06",".48, .37 (Q17, not predicted: .45) | holds, barely")
r=r.replace("clipped at 10 %: @@U@@","moves clipped at 10 %: .38").replace("@@U2@@","MISSED")
r=r.replace("""2. The span test of section 6: decides whether the ratio is geometry or the 512 steps.""","""2. The degrees-of-freedom test of section 6 (three short GPU runs): decides whether the ratio is set by the number of scales.""")
a=s.index("Along the line from start to end"); b=s.index("- \"N only\"")
s=s[:a]+"""Along the line from start to end (10 windows): s = .5 takes 83 % of the gain, s = 1.5 loses .04, s = -1 costs 3.3 nat.
  The same relative moves shuffled among the channels, clipped at 10 %, cost .38 nat (unclipped 12.2: a few large moves landing on the wrong channels). So the moves are not small for the network; the gain (.37) is what is left of an aligned gain of about twice that and a cost of the same size as a random move's (reading, one draw).
- The ratio is NOT derived. Refuted here: shrinkage (gains), confidence (theory5), linear post-processing, a fixed span along the rate. What is left is a balance between what the scales can align and what moving them costs, and a held-out loss that stops falling (CN_s0: .788 of the start at 512 steps, .760 at 2,048), so the budget of steps is not the main limit.
  The measurement that would tell: run the stage with a random half, quarter and eighth of the scales trainable, at 1.0 and at 2.0 b/w (no code change beyond a mask, about 6 min of GPU a run). Share returned growing with the count: it is degrees of freedom. Flat: a few directions do it, and they can be looked for.
- On Q17 at zero steps (blind repeat of the readout test): offset, gains, full linear map of the final state give -4, -4, +2 % of the loss, where the stage gives 25 %.
"""+s[b:]
s=s.replace("N is not noise, it is a function no single gain can express; 609,280 numbers can reach part of it.","N is not noise in the statistical sense: that is why tuning can reach part of it.")
s=s.replace(" (tau and tt above the other attentions), and it is why A0 leaves the level rule: .93 of its loss is its linear part (Q06)."," on three models (tau and tt above the other attentions), and it is why A0 leaves the level rule: without its linear part it keeps .07 and .05 of its loss (Q06, Q17).")
s=s.replace("@@REST@@",r); open("NOTES.md","w").write(s)
