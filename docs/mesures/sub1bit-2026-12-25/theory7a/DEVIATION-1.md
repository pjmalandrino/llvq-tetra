# Deviation 1, 07:19, written after void/meas_Q06_neurons_weightflip.log (singles +/- and joints only, no sign draw read)
The brief's flip W_fp + eps (W_hat - W_fp) is not a flip of the error. The attention coder writes v and o in another gauge (v' = M v, o' = o M^-1), so W_hat - W_fp
contains a change of basis that leaves the function unchanged at eps = +1 and destroys it at eps = -1 (sum of flipped attention singles 610 nats; joint flipped 17.1).
In the MLP the product gate * up * down flips three factors at once (19.5 for 0.77). Weight error is not gauge invariant; output error is.
Replacement, same frozen lines H1 to H5: the group writes g(h) + eps (g_hat(h) - g(h)), both read on the CURRENT stream h. eps = +1 is exactly the compressed model, 0 the original.
KL read on positions 1::2 (time). Nothing else changes.
