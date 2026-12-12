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

## 3. Arms uT and the union spec arms (2026-12-11, before any card job of S1)

The coordinator asked for the next lever in the same image: each expert of the rows' union read once. Arms uT (T in
1, 2, 3, 4, 8) are fT with `fused_cuda::set_moe_rows_union(true)`: a device-built table of the union, gate and up
and down reading each union expert's words once for every slot naming it, and each row's weighted sum in the served
order. On the host replay the union's outputs equal the served one-row steps byte for byte (command `M`, three new
mutants killed). They run in the same rotation and census (u4, u8) and are compared to the reference rows like fT.
The spec run takes `--spec-moe both`: arms k3, k5, k7 (once a slot) and u3, u5, u7 (union), all under the token
gate. Estimate of the whole job: 18 to 28 minutes on `l4x1` ($0.24 to $0.37), 15 to 23 minutes on `l40sx1`
($0.45 to $0.69), under the 40-minute timeout. Prediction (this agent, L40S): c(u4) 0.1 to 0.5 below c(f4), c(u8)
0.4 to 1.2 below c(f8); every u row bit-identical to the reference; uK above kK by 0.05 to 0.25 in the ratio over plain.

## 3. Card: L4 instead of L40S (2026-12-11, at submission)

The l40sx1 job 6b1c8020cc12545d65634d01 was cancelled before it started: no L40S capacity. The job ran on l4x1
(6b1c83a5cc12545d65635ba8), 17.9 minutes, 0.24 $. The predictions were signed for the L40S; they are read on L4
decode steps and marked so in `docs/mesures/inkling-nuit-cuda-2026-12-12.txt`.
