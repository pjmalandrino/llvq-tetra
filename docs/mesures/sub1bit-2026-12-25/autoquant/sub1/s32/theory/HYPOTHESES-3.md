# Third round: which side moves in the mirror, and the .970 container (2027-01-01, 01:22)

Known when writing: every line of `mirror.out` and `read_removal.out` (so the level of the fixed and live sides is NOT a prediction here).

## Derivation
Fixed sources: d' = d + DF(d) + s e, s = +1 or -1 (times t). Live: the same plus s DE(h). Parity argument:
- If F answered linearly, s -> -s would give d -> -d, DF -> -DF, and every product <d, e s>, <DF, e s> would be UNCHANGED. So the cross terms
  <d + DF, e> do not change sign by themselves. The main session's supposition is wrong at that order.
- Only the EVEN part of the answer, S = (DF(d+) + DF(d-)) / 2, can split the two fixed networks. Damage of either sign makes a block lose its clean
  answer: with |F(h)| <= |F*|, <DF, F*> <= 0 (Cauchy-Schwarz, proved), so S points against F*. The error of a removal coder also points
  against F* (cosine -.47 to -.61, journal 404). Hence <S, +e> > 0: the frozen error adds to the forgetting. With -e it makes up for it.
- So the supposition is right in substance, through the even part. This raises the LEVEL of fixed +e and lowers that of fixed -e.
- It does not explain fixed against live at a given sign: there e is the same in both, and only s DE differs.
Model: ln L = m + s O + r R, s the sign of the frozen clean error, r the sign of the moving part (r = 0: fixed). O: orientation. R: response.
  From mirror.out at t = .5, real coder: O = +.93, live odd part O + R = -.18, so R = -1.10. The live sides look equal because O and R cancel.

## Predictions on stored arrays, `removal.npz` (array G, one window, not read for these products)
Q1. -<DF, F*> > 0 in at least 50 of 54 groups, on the real and on the fixed road.
Q2. The part of <DF, e> that goes through F*, <DF,F*><F*,e>/|F*|^2, over <DF, e>, pooled by kind on the fixed road: in [.4, 1.1].

## One CPU run, .5 container, t = .5, 2 windows (`cross.py half`)
R1. d+ and d- of the two fixed networks: pooled cosine in [-.95, -.5]. The even part S has <S, F*> < 0 in at least 50 of 54 groups.
R2. Frozen errors split token by token into the part along F* and the part orthogonal to it, each brought back to the norm of e. Half log ratio
    of fixed(+)/fixed(-): at least twice as large for the part along F* as for the orthogonal part.
R3. CROSSED networks, the decisive ones. (+,-): h + F(h) + t e - t DE. (-,+): h + F(h) - t e + t DE.
    Mine (two separate effects, additive in log): (+,-) above 3.5 nat; (-,+) under .22 nat.
    Rival ("the alignment of the frozen error is the whole story, the response does not matter"): about 2.1 and .33, as fixed.
    Rival 2 ("only the response matters"): (+,-) equals live -.5 (1.08) and (-,+) equals live +.5 (.76).
    Refuted if (-,+) is above .30 or (+,-) under 2.3.

## .970 container, windows 0 and 1 of V/lot2.json (`cross.py hand`)
T1. Fixed / live: at +1 in [2.4, 3.8] (3.09 known on 16 windows); +.5 in [1.4, 2.6]; -.5 in [.35, .8]; -1 in [.1, .7]. Refuted if a negative side is above 1.
T2. R is negative and O positive at t = .5, from the six networks. Crossed (-,+) under fixed (-).
Confidence: Q1 90 %, Q2 65 %, R1 80 %, R2 65 %, R3 70 %, T1 60 % for the four intervals, 85 % for the signs, T2 75 %.
