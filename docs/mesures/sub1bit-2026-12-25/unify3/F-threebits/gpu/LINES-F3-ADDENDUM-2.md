# LINES-F3, addendum 2 (2026-12-29, 00:03; after three arms had run: q_r3x1.5 known, q_r3x1.0 and q_g3i5 new)
At 00:00 the shared environment /private/tmp/.../scratchpad/sub1bit-venv lost its files (cleanup of /private/tmp) and the
eleven arms still queued failed at import within two seconds (CUT.first). Nothing measured was lost or altered.
The environment was rebuilt OFFLINE from uv's cache into unify3/F-threebits/venv: the same 42 packages at the same
versions (torch 2.16.0, numpy 2.5.5, scipy 1.18.1, transformers 5.27.1, safetensors 0.8.0, tokenizers 0.23.3), no
download. `run3.sh` is run.sh with that interpreter; `main3.sh` runs what is left: the known arm q_g3i0 FIRST as the
gate of the rebuilt environment (it must reproduce duel/windows within .5 %), then the four blind arms left
(q_r4x1.9, s_g3i5, s_r4x1.9, l_g3i1), then the six other known arms, 7,600 s allowed (9,000 less the 1,345 used).
f3.py, judge.py, the harness and the lines G1 to G6 are unchanged. I have now SEEN the three finished arms (the main
session has their table): the lines stay as sealed; what I know when the rest runs is written here and nowhere used.
