# F-threebits: second addendum (written after out/p2.txt was read, before theory10/direction/d/res_*.npz is opened)

Seen since PREDICTIONS-2.md: out/p2.txt, out/p1_w1_m0.txt. A1, A2 and the first clause of A3 are KILLED on the block
grain of duel/windows/truth_*.npz (PI/R is negative on q_g3i0, -.0046 on both seeds); A4 holds (+.57); P2 fails
its line (+.18 for +.30) without being killed. The block grain is another object than the group grain (in the first
third of depth the two cross terms have opposite signs on the same arm); the note says why.
Known from theory10/direction/RESULTS.md (not blind): on the law's own residual (dres.py, 16 validation windows, map
fitted on 24 train windows) the term a blind draw drops, 2 <o, w>, is negative on 27 MLPs of 27 for GPTQ 3 bits
(median -.32 % of the output error energy) and negative on only 12 attention groups of 27 ("15 undecided").
Not seen: the array, its columns ow_clean, ow_moved, uu_raw, the sums, the depth profile.

Quantity, group k of res_g3i0.npz (the 0.6B, independent GPTQ 3 bits): y_k = ow_moved_k / uu_raw_k, the cross term
between the fresh part w that law v4 draws blind and the carried part (d + G + Zp G + (c - 1) eps), over the energy
of the carried gap |d + G|^2. It is the referee's C3 at the MATRIX grain: what is left along the carried gap once
the D x D map has taken its share. A positive y is energy the law does not have.

B1 attention: y_k > 0 on at least 15 of 27 groups; median over blocks 8 to 27 in [+.0015, +.012] (between an
   eighth and the whole of the scalar reading, whose median is +.012); sum of y_k over the attention groups of
   blocks 2 to 26 in [+.05, +.26] (the leak of v4 is .109 in log energy over those blocks; a factor 2 either way,
   since nothing decays in this sum and the MLPs subtract). KILL: median over blocks 8 to 27 <= 0, or the sum <= 0.
B2 attention against MLPs: the sum over attention groups (blocks 2 to 26) of y_k exceeds the absolute value of the
   sum over MLP groups: the net of the 50 groups is positive. KILL: net <= 0 (then the term a blind draw drops
   makes the law too HIGH on this arm, as journal 210 read on MLPs, and C3 is dead at the matrix grain).
B3 depth: Spearman between y_k of the attention of block k and v4's loss made in block k (diag), blocks 2 to 26,
   at least +.30. KILL: under 0.
B4 rounding (res_r3.npz): the sum over the attention groups of y_k is negative or under a quarter of GPTQ's.
   KILL: at least GPTQ's.
