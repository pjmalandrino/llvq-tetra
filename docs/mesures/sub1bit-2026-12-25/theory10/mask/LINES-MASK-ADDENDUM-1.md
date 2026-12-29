# Addendum 1 to LINES-MASK.md. Frozen before any number of mask/ (the code check has not produced one)

Main session, 2026-12-28, after the referee's checkpoint (unify2/CRIT/NOTE.md, attacks 1 and 2). LINES-MASK.md
(6be5e60e) is not edited.

Three things the referee showed, checked by the main session on the tables for the second and third:
1. Law v1 (the duel's first law: the group's error decomposed on the CLEAN stream only, its static response Q
   used for the interaction; it never runs a coded group on a displaced stream) reads -2.0 and +4.1 % on the two
   .5 b/w containers (F: -6.9, -.1) and is not separated from F on the 25 known arms. It was left out of
   ACCOUNTING.md and was never run on the six other containers.
2. A one-constant rival, joint = 1.135 x plain sum with the constant read on the two known .5 b/w arms, is at
   4.7 % of mean absolute error on the six containers at .6, .75 and .9 b/w (F 3.0, v4 3.4): not separated.
3. For a deletion of neurons, the removed neurons' answer in the original model at the displaced stream is G
   minus the coded group's answer there (up to the coding of the kept neurons): MA and MB compute the coded
   MLP's displaced answer by another name. So they do not escape the "assembled run in disguise" objection.

Added to the run, on every container arm of mask/, beside MA, MB, MR:
- V1: the duel's v1, unchanged, with its row in the accounting table.
- C1: 1.135 x plain sum (constant fixed here, from the two .5 b/w arms; on those two arms it is in sample and
  marked so).
Lines (main session's odds):
- M6. V1 is within 15 % of the joint on at least three quarters of the container arms. Odds .65.
- M7. V1's mean absolute error is at most F's plus 3 points on the container arms. Odds .50.
- M8. C1 is within 15 % on at least three quarters of the arms outside its two fitting arms. Odds .75.
What is written whatever comes out: under 1 bit, which is the cheapest predictor within 15 % (C1 with one
constant read on two assembled arms; V1 with no displaced coded pass and no assembled arm; F with one displaced
pass), and whether F or v4 is separated from each of them (paired bootstrap over windows and over arms).
