# Frozen after Pleias, before any reading of SmolLM2-360M by this bench
Seen after the fact on two models: K1/K0 (the response factor) depends on the kind of error and hardly on the model: neurons .320 .283, products .307 .281, rdel .204 .195, gaus .559 .559, rdelr .326 .303, gausr .317 .314 (mirror 1.61 2.37, no).
Line R3. On SmolLM2-360M at 1.0 b/w (splices theory/untrained/smol1.0, one coder draw, other calibration): K1 = K0 r_kind, r the geometric mean of the two models. Four blind kinds, rdel, gaus, rdelr, gausr. Refuted if the order of the four is wrong or two of four are outside 10 %.
Rivals reported beside: A, joint/S' per kind averaged over the two models; B, the two-factor fit of Q06. The line is only worth something if its mean error on the four is at most two thirds of A's.
Not blind: neurons (theory4b: joint 2.06, sources carried by the original 6.84). Products are not on disk for this model. Mirror: no line (expected to fail).
Numbers written by pred3.py into numbers_s.txt and hashed before jt3.py s starts.
