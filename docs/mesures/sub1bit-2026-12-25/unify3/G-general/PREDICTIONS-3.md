# Sealed predictions, lead G-general, addendum 3: C = K0/sum and R = K0/joint on arrays already on disk

Arrays: theory10/sat/windows/{known,blind}_*.npz and theory10/ladder/windows/{known,blind}_*.npz (keys `s` = single-group KLs by
group and window, `K0`, `joint`). Only names and shapes were listed. Already KNOWN to me from the notes and from two text tables
(so not blind): on the two .5 b/w containers K0 is +185 and +168 % and the joint is 1.135 x the sum (C about 3.2, R about 2.8);
at 4 bits and more K0 errs by 3.9 % and the sum by 8.6 % in mean absolute value; independent GPTQ at 3 bits has K0 too LOW
(-14 to -35 %); the 4B reads C .91 to .94, R 1.44 to 1.54 (seen in tetra4b/full-reading.txt). NOT known to me: any C or R of the
containers at .6 to .9 b/w, any C at 3 bits, the sequential GPTQ arms.

- D1 (gate): joint/sum = C/R on every arm.
- D2 (containers at .5, .6, .75, .9 b/w, two models, 8 arms): C > 1.5 and R > 1.5 on every arm; inside each model both fall as
  the rate rises (rank correlation with the rate -.8 or under, for C and for R). KILL: C or R under 1.2 on any arm, or either
  correlation above 0 on both models. Reason: the coherent part of the clean errors and the lost response both grow with the
  share removed. My odds .65.
- D3 (independent GPTQ at 3 bits, the g3i arms): C in [.80, 1.25] on at least 4 arms of 6: errors of independent coders add up
  incoherently through the original network, and the joint being above K0 there is all in R. KILL: fewer than 3. My odds .6.
- D4 (sequential GPTQ at 3 bits, the g3s arms): C under .90, and under the C of the same model's independent arms (median),
  on the 0.6B and on SmolLM2: a coder calibrated on the damaged stream writes a correction of the upstream error; taken alone on
  the clean stream each single pays for a correction of nothing, while carried together by the original network the corrections
  meet the errors they were made for. KILL: C_seq above C_indep on both models. My odds .6.
