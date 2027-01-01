# PREDICT-6, frozen before scale_test.py is run (design2/A)

Free diagonal metric scaling (folded into the norm weight for gate and up, into the up/down neuron symmetry for down)
before the Tetra48 coder, MLP of blocks 3, 20, 26, kept neurons of the current container, a in {0.25 .. 1}.
1. Gate: a = 0 reproduces bounds.py's coded true-metric sums (0.0729, 0.0693, 0.0612) within 3 %.
2. The best a lowers the summed true-metric coding distortion by 0 to 15 % (central 5 %), none by more than 25 %.
