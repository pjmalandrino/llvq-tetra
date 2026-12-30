# Addendum 2, outcome: the map set to zero (K0), rk-A

**Verdict: UNDETERMINED by the sealed criterion.** (k1) holds, (k2) fails. The conjecture "A, and not the original's downstream nonlinearity alone, gives P3 its NL" is supported for the size of NL and not
established for its pattern over panels.

*Measured*, output gate, .5 b/w container, 12 panels, first 8 EVAL windows, against the real terms on the same windows. Brackets: window bootstrap, panels fixed.
| term | full map: r, R1, sign | A = 0: r, R1, sign |
|---|---|---|
| NL | .78 [.49, .83], .61 [.11, .68], 10 of 12 | .56 [.08, .71], -1.13 [-6.57, .14], 6 of 12 |
| GN | .92 [.79, .96], .83 [.60, .90], 10 of 12 | .41 [.05, .67], -.83 [-5.64, .20], 8 of 12 |
| C | .86, .70, 10 of 12 | .73, .10, 8 of 12 |
On 16 windows (RESULTS.md) the full map's NL read .77 / .57 / 9; A = 0 was sealed on 8 windows only.

| line | odds | verdict |
|---|---|---|
| (k1) R1 of K0's NL below the map's | .85 | HOLDS: -1.13 against .61, difference [.33, 6.86] |
| (k2) K0's NL has r under .50 | .60 | FAILS: r .56. The r difference, map minus K0, is [-.00, .53] |

What limits the test
- K0's NL is about 3.6 times too large (least-squares scale .28). Its mean D is 5.20 nat against 1.89 real and 2.07 for the map. A = 0 therefore moves the model to another damage level. The ablation does not separate A's direct factor in z_ab from its effect on the level, through q - p and the downstream state.
- K0's closure is poor: rms gap 35 % of its rms C, against 5 % for the real model on 32 windows. Its GN and NL are rough.

Conduct
- main_c.py unchanged (dce774fa, checked against SEAL-ADDENDUM-2). Its lock guard was an assert inside it. run_rk.py (1171e539) executes the same source with that one assert off, on the main session's instruction. The ledger was not altered. The readout ablation.py was hashed before the run (SEAL-ADDENDUM-2-RUN.sha256, 10:40:16).
- The container was untarred again and removed. 488 s of lock, 12:19 to 12:27; 11,004 s in all; 0 dollar. rk-A.npz is 374ebd05.
