# Addendum 3 to tetra4b/LINES.md. Frozen before any KL of the 4B (two smokes on a six-block network; the object has not been assembled)

Main session, 2026-12-28, after the second smoke (job 6b32317916600d2fc6ecae79, a100-large, rc 0, 590 s
billed, about .41 dollar *computed*; spent in all about .47 dollar).

1. Arithmetic. The smoke's clock puts the full job at about 85 min in plain f32 on the A100 (*estimated* from
   13 s a pass of 32 windows), over the 70 min timeout. Accepted: TF32 products inside the groups only, for
   the original and the coded model alike; the law's fits, the probes' moments and every KL stay in f32.
   Conditions, all in the job's code before it is submitted:
   a. the job measures, on the real 4B and before any single, the KL between the original run in f32 and in
      TF32, and stops above 1e-4 nat;
   b. the job times one TF32 pass of 32 windows before any prediction and stops (non-zero rc, no KL of a coded
      model printed) if the projected whole exceeds 62 min;
   c. after the joints, the sealed set, the law's pick and the plain sum's pick are assembled again in plain
      f32, both forms, KL and top-1 printed beside. The lines are scored on the TF32 values (the arithmetic
      the predictions were made in); if an f32 value changes the side of a line, that is written first.
   Timeout 70 min, 2.92 dollars at the timeout: unchanged. The ceiling does not move.
2. If the law's pick and the plain sum's pick are the same set (as on the six-block network of the smoke),
   T4 is written "not scored: same set", and the report says in its first lines that the law added nothing to
   this decision beyond the plain sum.
3. Seen on the six-block network before this addendum, not the object: v4 +3.8 to +4.6 % on every allocation,
   F -.7 to -1.6 %, plain sum -6.3 to +2.4 %; the two picks were the same set. Listed in the prereg.
