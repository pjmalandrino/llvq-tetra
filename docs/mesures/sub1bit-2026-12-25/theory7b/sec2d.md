
### 2d. After repair (w3.py, w3.log; measured; `down` columns of the kept neurons re-solved in closed form on the compressed stream, no coder)
| signs, same map before repair | before A, B | after A, B |
|---|---|---|
| ref | 1.772, 1.792 | 1.215, 1.147 |
| quadratic max | 5.992, 5.679 | 2.214, 1.639 |
| quadratic min | 3.532, 3.494 | 1.444, 1.357 |
W9 (max over min at least 1.25 on B; refuted under 1.10): 1.21 on B, 1.53 on A: MISSED, not refuted. W10 HELD. Over the three arms the spread falls from 3.2 to 1.43 on B: repair removes most of it, not all. A map-only rule for the repaired level still has a floor of 18 % on this family (T5).

### 2e. What a rule must know, in numbers
- Quadratic range at the measured map (T3, reads.py, computed): 0 to 64 nat for S = 1.43. A joint of 1.3 S needs a weighted mean cosine of 0.0068 between transported errors, and 5 % on the level needs that cosine to about 0.0011. No structural argument fixes a cosine to one part in a thousand:
  this is why 0.94 is not derivable at second order, before the response is even counted.
- Cost, measured on the same machine: one sweep of 56 single splices 235 s, one assembly about 6 s (set A, w1.log).
- Extra measurements that do NOT help: random-sign assemblies (at order 2 their mean is S again, T4; in fact they cost 2.0 times the true joint because reversed groups amplify). Half assemblies: same price as the assembly, and noisy.
- For Z0 the assembly must include the closed forms. That is the zero-step run itself. This is the end of the level law as a prediction; it stays as a per-container calibration (one assembled model fixes the constant).
- Are our misses at the floor? The 13.5 % on products comes from using another container's constant: the theorem allows it and W5 shows 7 to 15 % on raw splices. The 7 % on Pleias is NOT explained by a redraw (0.7 %): it is a difference between models, and these measurements, made on one model, give no floor for it.
