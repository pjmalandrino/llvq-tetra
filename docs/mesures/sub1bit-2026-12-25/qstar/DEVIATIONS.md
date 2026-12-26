# Written 2026-12-26 09:28:41 CET, after only block 3 at 1.0 b/w was read, nothing at 0.5 or 1.5
The splices cost 35 s each on a shared GPU, so the full grid would take over 3 h. `qstar.py` was stopped after 8 arms of block 3 (gate.log) and
`qstar2.py` takes over with the same coder and the same map file. Changes:
- 0.5 and 1.5 b/w are read on the 16 validation windows only. The train windows are read at 1.0 only, for the gate.
- s2.67, s4 and tetrak3 are left for last (dropped first, as the order allows). At 1.0 on the train windows the journal has them.
- Cuts only at the 2-bit counts (696, 1488, 2280). Quantization alone for tetra, s2, s3, plus s1 and tetrak7 which keep every neuron at 1.5 b/w.
- The gate is applied block by block; a miss stops the run.
