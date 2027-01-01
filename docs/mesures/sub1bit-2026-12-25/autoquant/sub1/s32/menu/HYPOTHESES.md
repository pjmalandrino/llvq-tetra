# Extended menu: hypotheses (written before any computation on the extended menu)

Known when writing: the stored prices (`prix-308.csv`, `prices/s1.csv`), the S3ROB table, the arms' F and C4 results in
the common brief, and a hand calculation on block 10 only (bits of the formulas, S1 differences read by eye). No solver
has been run on an extended menu, no new cell priced. Labels: everything below is *estimated*.

Fact added to the brief's: the MLP and v+o FLOORS bind too in S3ROB. 10 MLP groups sit at 1,128 neurons (blocks 7 to 15,
17) and 8 v+o groups at 360 channels (2, 8, 12, 13, 15, 16, 23, 27).

Candidate levels: q+k 168/120 and 120/72 (120/84 is not codable: `read_table` wants both ranks a multiple of 24);
MLP 840 and 2,760; v+o 240 and 840. Cap, format, decoder and S3ROB rule unchanged.

## Hypotheses
H1. The floor was choosing. With 168/120 allowed and its S1 price measured, at least 12 of the 27 q+k groups at 240/168 go
    under it. Point guess 16 groups. With 120/72 also allowed, 6 or fewer go there, among the blocks where S3 and REP price
    q+k at almost nothing (4, 5, 7, 9, 10, 22, 27).
    Refuted if fewer than 7 groups of 28 go under 240/168 on the measured prices.
H2. The bits freed by q+k: about 10 Mbit (16 x 0.643), 2.4 % of the cap. Refuted outside 4 to 18 Mbit.
H3. They go to MLP neurons first (at least 60 % of the net bits), in blocks 18 to 27 and 0 to 5; the rest to v+o.
H4. The measured S1 curve is steeper than a power law under rank 240: median KL(168/120) / KL(240/168) at least 1.25, the
    power law of the two lowest stored levels giving about the same or less. If the measured ratio exceeds 1.45 by median,
    H1 falls with it: the floor was then close to the right place.
H5. The predicted max-min gain, in units of the old S3ROB gains, rises by 3 to 10 %. The new menu contains the old one, so it
    cannot fall; under 2 % the menu was not worth an arm by price alone.
H6. F KL of the arm: .835, interval .815 to .860, against S3ROB's .847. I do not expect to pass under .80. Refuted as an
    improvement if F KL is at or above .847. H1 can hold and H6 fail: that would say q+k is underpriced below 240.
H7. The MLP floor is used as well: with 840 allowed at least 3 of the 10 groups at 1,128 go to it on extrapolated prices.

## What would refute "the floor was choosing"
Fewer than 7 q+k groups under 240/168 with measured prices; or at least 7 groups there, with an arm whose F KL is above
S3ROB's: the selector then wanted the level and was wrong to, and the floor acted as a guard.
