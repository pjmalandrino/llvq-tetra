# LINES-F3, addendum 1 (written before any arm has run; main.sh was only waiting for the GPU)
The order of the queue changes, nothing else: `main2.sh` runs ONE known arm first as a gate (q_r3x1.5, no build: its
rerun joint, K0 and v4 must reproduce duel/windows within .5 %, or the job stops before any new arm is assembled),
then the six NEW arms of tranche 2 (q_r3x1.0, q_g3i5, s_g3i5, q_r4x1.9, s_r4x1.9, l_g3i1), then the seven other known
3-bit arms of tranche 1 as far as the allowance goes. Reason: the main session's word that the blind arms are the
part that counts, and my count that 14 arms and 7 builds may exceed 9000 s; with the first order the arms cut would
have been the blind ones. f3.py, judge.py, the harness and every line G1 to G6 are unchanged (LINES-F3.sha256 still
holds for them). The lines on known arms (G1, G2, G3, G5) are judged on the known arms that ran.
