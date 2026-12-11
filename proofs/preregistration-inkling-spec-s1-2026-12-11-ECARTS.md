# Deviations from the S1 prereg (preregistration-inkling-spec-s1-2026-12-11.md)

## 1. A third several-row arm, fT, in the same job (2026-12-11, before any card job of S1)

The coordinator held S1 back so that one job measures both verifier candidates. The job now runs, beside the arms of
the prereg, the arms fT (T in 1, 2, 3, 4, 8): a T-row pass built on the fused one-row kernels, bit for bit by
construction, preregistered on its own in `preregistration-inkling-spec-ft-2026-12-11.md`.

What changes for S1:

- Measured code: commit `d61cdd83` instead of `47cd8dad`. The prompt-path arms run the same code: the diff adds the
  rows modules and the fT arm of `--rows-ab`, and touches no path the arms dseq, d1, pT and lT take.
- The arm rotation holds 5 more arms, so each arm's neighbours in the rotation change. The ratios stay per round
  over the dseq of the same round.
- The phase clock and the census also take f4 and f8. After the rounds, the fT commit check runs once per context.
- Cost: 12 to 19 minutes on `l4x1` ($0.16 to $0.25), 10 to 16 minutes on `l40sx1` ($0.30 to $0.48), *estimated*,
  under the same 30-minute timeout.
- The job refuses to start unless both preregs and their `.ots` are committed.

Nothing of the S1 decision rule, controls or predictions changes. Its second row ("S2 verifies through a several-row
form of the fused one-row step") is now arm fT of the same job.

## 2. Stage S2 runs in the same job, after the rows arms (2026-12-11, before any card job of S1)

The coordinator builds one image for the rows arms and `--spec K`. After the `--rows-ab` run, the job runs
`inkrun --spec 3` (preregistered in `preregistration-inkling-spec-s2-2026-12-11.md`), with its own preflight after
the rows preflight. The drafter file comes from the bucket at its sha256. The timeout goes from 30 to 40 minutes; the
estimate of the whole job becomes 16 to 25 minutes on `l4x1` ($0.21 to $0.33) and 13 to 20 minutes on `l40sx1`
($0.39 to $0.60). Nothing of the rows arms changes; the same holds for arm fT
(`preregistration-inkling-spec-ft-2026-12-11.md`), whose cost line this replaces.
