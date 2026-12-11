# Deviations from `preregistration-inkling-brouillon-mac-2026-12-11.md`

1. The reference step for the drafter's cost. The drafter (torch) and the engine (Rust) cannot share a process, so
   two extra reference runs of the engine (`inkverify verify --ctx 500 --kmax 3 --rounds 5`, `d1-1`, `d1-2`) were
   alternated with two drafter-cost runs at 500 positions. The drafter's share of a decode step is the quotient of
   their medians. A first drafter-cost run at 500 and 4,000 positions came before them and is kept.
2. The projection's drafter cost at K other than 3 and 7 is a linear interpolation (extrapolation at K = 1 and 2)
   between the two measured block lengths.
3. The cost run's random taps stand in for real ones: the drafter's arithmetic does not depend on their values.
4. The chat kind reached only the writing category: six prompts in the file's order filled the 2,000 positions.
   Every code generation hit the 400-token cap inside its thinking part, so code has no text part.
