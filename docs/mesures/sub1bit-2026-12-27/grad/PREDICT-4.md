# PREDICT-4, frozen Sun Dec 27 08:47:40 CET 2026, before mirror.py has run. Post hoc idea from an2.py on r3: rounding's own S is nearly flat (gate -.013, up -.057, q +.020, k +.037) while the clean internal activity abs(u)^2 falls as fast as the error (-.193 both).
Idea: the inherited error lowers what the CLEAN weights read. Replace S by the signal metric S_W = Gamma W'W Gamma (same formula, W for dW).
| line | prediction | range | P |
|---|---|---|---|
| W1 | slope of abs(W y)^2/abs(h)^2 under d: negative on 22 of 27 or more for gate, up, q, k, v (d of r3) | medians -.1 to -.6 | .6 |
| W2 | its mean part is carried by d_e, share over .8 of the sum | .8 to 1.2 | .7 |
| W3 | Spearman with the slope of the internal activity, better of gate and up | over .5 | .55 |
If W1 fails, the activity falls through the nonlinearity (gate, softmax) and not through selective reading.
