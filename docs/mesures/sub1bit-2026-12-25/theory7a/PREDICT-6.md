# Frozen 08:02, after contr.py on Q06 neurons (conjecture SHRINK refuted there: r alone .92, shrink alone .13, r mirrored 5.59, shrink kept + r random 2.77).
New conjecture RESPONSE. Exact identity (telescoping): with h the intact stream, d the inherited error, e_i(h) = g_hat_i(h) - g_i(h),
   d_{i+1} = d_i + [g_hat_i(h_i + d_i) - g_hat_i(h_i)] + e_i(h_i).
So the assembled error is the SAME sources e_i(h_i) as in the map, transported by the COMPRESSED network; the map transports each by the ORIGINAL network. Changing the sign of
a whole error changes the source AND turns the later groups' response from g_hat into 2 g - g_hat (more gain). Separate them (resp.py): group writes
   g(h+d) + eps e(h) + eta [e(h+d) - e(h)] ;  eps = source sign, eta = response (1 compressed, 0 original, -1 mirrored).
X1 with eta = 1 the sign of the sources stops mattering much: F(eps=-1, eta=1) / F(1,1) under 1.6 (whole-error mirror: 3.27 neurons, 2.82 products).
X2 random eps with eta = 1 : mean joint falls at least two thirds of the way from the whole-error random mean (1.81, 4.02) to the true joint (1.18, 1.93).
X3 eps = 1 with eta = 0 (same sources, original network): at least 1.8 times the true joint.
Refuted line by line. If X1 and X2 hold, "coherence" is not a property of the errors' directions but of the compressed network's smaller gain.
