import subprocess
s=open('NOTES.md').read()
s=s.replace('@@VERDICT@@','''## 0. Verdict
1. Compounding. The PAIR confident positions x depth switches it on, weakly: 1.31 to 1.34 (12 and 24 blocks, two seeds at 12) against .87 to 1.14 for every well-trained soft net. Real: 1.84 to 2.50. So the toy has one half of the mechanism.
2. The mechanism is at the READOUT, not in the blocks. On the real models the errors' energies add (.98 to 1.29) and the price per unit of energy doubles (1.86 to 1.94). No per-block gain sets the factor.
3. The two halves on real models: softmax excess (x 1.44 to 1.65), which confident positions switch on in the toy (chi 1.58 to 1.63 against 1.50 to 1.73 real); and forgetting adding in amplitude (x 1.21 to 1.52), which no toy here has at the real size.
4. On the nine saved real readings, Z = exp(Q^) - 1 with Q^ from the singles and nothing fitted: within 15 %. Post hoc; frozen for unseen models. It fails on errors that keep their place once Q^ is above .7.
5. Container order. My first report was wrong to say the toy has it backwards: its low-rank singles lacked the closed-form refit the real map gives to both containers. With the refit in both, low rank ends UNDER deletion after repair in 14 of 15 pre-norm nets (ratio .76 to .98, one at 1.06; real .79 and .85), and ABOVE it in 4 of 4 nets without pre-norm. Ingredient: the pre-norm.
''')
s+='''## 5. The ingredient table (computed; table.py over *.amp2.log; 6 blocks and width 64 unless said)
'''+open('table.log').read()+'''
Names: soft source unless said. sup: source rank 128, width 32. lag: needs the token 8 back. copy: repeated segments. rich: vocabulary 1,024, stronger context, width 96. sharp: two fifths of the previous tokens decide sharply. combo: rich and sharp, 12 blocks. base400, copy300: under-trained. _s1: second seed. d12, sharp12: 12 blocks; d24, sharp24: 24.
"in place" is the same clean-stream errors not moved, .6 nat in all: 1.7 to 6.4 (theory7a reads 3.1 and 3.3 for true sources in the original network): it grows with depth and confidence.
- Real at .5 to .8 nat: V 4.5 to 4.8, factor 1.84 to 2.50, chi joint 1.50 to 1.73, forgetting share of Q .26 to .36, exp(Q^)-1 over Z .85 to .96.
- copy300 (1.32) is outside the domain: .6 nat is more than all it knows (C = .57). base400 (1.26): the same, C = .84. Under-training gives the forgetting half (share .39) without the softmax half.
- The smallest toy above 1.3 inside its domain: 12 blocks, width 64, vocabulary 256, sharp source (3 to 4 min of training). 24 blocks add nothing (1.33).
- Without theory6's rescaling by the damaged norm the factor of the sharp nets is 1.11, not 1.3: part of the protocol's factor is the injected error growing with the stream. Real value without it: not measured here.
- What the toys still lack: V of 4.5 (they reach 1.1 to 3.1) and lam that add above 1 (toy joint/sum .84 to .98, real 1.18 to 1.29). The exponential law overshoots by 11 to 18 % on sharp nets and by 40 to 130 % on soft ones: it needs confident positions, as Theorems A and B say.

## 6. The container order
kappa after repair at S/C = .25 (real 1.0 b/w: S/C about .25 on the 0.6B). Raw joints show no stable order (R/N from .83 to 1.1 with pre-norm), as on the real 0.6B (1.10 and 1.15, theory7a). The gap is made by the sequential refit on the compressed stream: it gives back more to low rank.
Reading, not proof: with a pre-norm the repair lowers the loss of low rank, and without it the inherited error is amplified and the refit chases it (kappa 1.4 to 3.0). The LEVEL is not reproduced: toys read 1.0 to 1.4 for deletion against .94 to 1.0 real.

## 7. Lines, held and refuted
| line | verdict |
|---|---|
| A1 soft nets under 1.3 (a, b, c1, d, f) | HELD |
| A1 copy above 1.3; sharp above 1.3 | REFUTED (1.10, 1.17) |
| A1 e, copy at 300 steps under 1.3 | REFUTED by the letter (1.32, outside the domain) |
| H1 energy ratio .8 to 1.3, excess in the price | HELD, all nets at .6 (base400, copy300 leave it at 1.2 nat) |
| H2 noise on the intact final state predicts the price within 15 % | REFUTED where it matters (sharp .99 for 1.28, copy 1.02 for 1.26) |
| B1 rebuilt Q within 15 % on toys | REFUTED (11 to 31 % high) |
| B2 rich above 1.3 | REFUTED (1.07; V only 2.54) |
| B3 sharp grows from .6 to 1.2 | REFUTED (1.17, 1.14) |
| B4 replaced before use (DEVIATION-A2.md) | void |
| D1, G2 d12, d24 under 1.1 | HELD (.90, 1.02) |
| D2 sharp12 above sharp, under 1.3 | first half held, second REFUTED (1.34) |
| D3 combo the largest, above 1.3 | REFUTED (1.23, 1.30) |
| E1, E2, E3 second seeds | HELD, 3 of 3 |
| E4 the other pre-norm nets R under N | REFUTED on d24 (1.06); held on sharp12, combo, d12 (.98) |
| E5 kappa 1.3 as the border | REFUTED (sharp12 reads 1.42 with pre-norm) |
| G1 sharp24 in 1.4 to 2.0 | REFUTED (1.33); its order step was stopped for time |

## 8. Predictions
PREDICT-real.md, sha256 6f16320f..., six lines. The main one: the unfitted law on an unseen model.

## 9. Limits and next rung
One seed for most nets; one draw of the container levels; thresholds in S/C chosen by me. The real decomposition uses three models and theory6's 1,024 positions. V in it is theory5's, on other positions of the same text.
The missing half (forgetting that adds, V near 4.5) needs a source with far more context information than a 256 to 1,024 word toy: the next rung is SmolLM2-135M, with theory6/split.py unchanged (not downloaded, not run).
'''
open('NOTES.md','w').write(s)
