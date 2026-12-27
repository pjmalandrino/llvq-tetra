# Addendum 3 to LINES-THRESHOLD.md, written Sun Dec 27 11:27:54 CET 2026, before any run. Earlier files are not edited.
From the second reader's note on K0. For one coded matrix behind RMSNorm with weight error E, S = E^T E, the energy of
the error is F(h) = h^T S h / h^T h, and exactly
    F(h + a d) - F(h) = [ 2 a h^T B d + a^2 d^T B d ] / |h + a d|^2,   B = S - lambda_h I,  lambda_h = F(h),
so the even term has the sign of lambda_d - lambda_h (lambda_d = d^T S d / d^T d) and the crossover is
a_c = -2 h^T B d / d^T B d, unchanged when S is multiplied by a constant (checked by the main session).
Free reading in the same run, on the matrices that read the stream directly (q, k, v, gate, up), after the norm and
its gains, scale 1, token by token then median over tokens and over blocks: R = lambda_d / lambda_h, computed from
|E d|^2, |E h|^2 without building S; and the single-matrix a_c beside the group's measured one.
 X7 order of the median R, MLP matrices (gate, up): GPTQ 3 bits > rounding 3 bits > 1-bit container. My odds: .60.
 X8 the 1-bit container has median R under 1 (its error reads the signal more than the displacement) and GPTQ 3 bits
    has median R over 1.5, MLP matrices. My odds: .45.
 X9 over the cells (coder x matrix type), the single-matrix a_c and the group's measured a_c have a rank correlation
    of at least .6. My odds: .40 (the group is not one matrix: gating and the down projection come after).
