# LINES-F3, addendum 3 (2026-12-29, 00:56; after eight arms had run: the six new ones, q_r3x1.5 and q_g3i0)
At the main session's request the job yielded the GPU as soon as the fourth blind arm of the third launch was
written (yield.sh: launcher 28299 and its two descendants stopped by PID at 00:54:02; the known arm s_g3i0 that had
just started is lost; the lock was no longer ours afterwards). Reason: four other sealed jobs wait for the lock,
among them the class test. `main4.sh` runs the six known 3-bit arms left (s_g3i0, q_g3s0, s_g3s0, l_g3i0, l_g3s0,
s_r3x1.14) and starts only when BOTH theory10/class/RESULTS.md and theory10/choice/RESULTS.md exist; if they do not
exist by 05:30 it writes NOTSTARTED4 and exits. Allowance: 4,900 s (9,000 less 1,345 and 2,730 used). f3.py,
judge.py, the harness and the lines G1 to G6 are unchanged. Seen when this is written: all eight finished arms and
judge.out; the lines that these six arms can still decide are G1 (a), (b), G5 (b), (c); nothing is re-sealed.
