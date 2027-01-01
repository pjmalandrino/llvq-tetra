# Prospective test of the two-way cut: DRAFT (2026-12-30, 16:36). NOT sealed, NOT launched

The operator decides. This draft waits for the three derivation agents (A, B, C); the lines marked OPEN take their output.
Mac GPU only, 0 dollar. The AutoQuant confirmation lot and the WikiText-2 test split stay closed.

## Object
The exact two-way cut of `DERIVATION.md`: NL = NL_fixed + NL_direct, with NL_direct = <q - p, Z - Z_T>.
The three-way cut is dropped: Z_F is not run. A panel then costs 9 forward points a node instead of 17.

## What is new against the test of 2026-12-30
- Quadruplets never drawn before, from a seeded rule, with NO screening on the contrast C.
- Windows never read: a new lot from the train split, disjoint from every lot named in `interact/lots.json` and `autoquant/lots.json`.
- Uncertainty by quadruplets and windows together (quadruplets are the clusters).
- Three containers: .5 b/w first (replication), then 1.0 b/w and GPTQ 3 bits on a subset.

## Panels (to fix before the seal)
28 new quadruplets, small context (3 groups), 8 windows each. The 18 quadruplets of `interact/panels.json` are excluded.
| stratum | rule | count |
|---|---|---|
| S0 | holds group 1 (the MLP of block 0) | 6 |
| S1 | earliest group among groups 2 to 5, group 1 absent | 6 |
| S2 | four MLPs, earliest group from block 3 on | 8 |
| S3 | two attention and two MLP groups, earliest group from block 3 on | 8 |
Stage 2: 12 of them (3 a stratum, drawn before stage 1 is read) on the two other containers.

## Lines (thresholds to fix before the seal; all read on every panel, no screening)
- P1: NL_direct alone against NL, real, R1 above .5. KILL: under 0 means "direct carries NL" was a property of 12 selected panels.
- P2 (central): the map's NL_direct against the real one, R1 above 0 and same sign on at least two thirds.
- P3: map GN + map direct against the map's whole split, both against C, paired difference. No fitted scale anywhere.
- P4: the best scale of the map's direct part, read with its quadruplet bracket. Line: the bracket holds 1 or it does not.
- P5, stratum S0 apart: |GN| above |NL| on most panels; the map's GN closer to the real GN than the intact Gram A0 is.
- P6, OPEN (agent C): the dominance criterion, computed without the interaction, against |direct| / |fixed| a panel.
- P7, OPEN (agent B): the diagnostic of J_E against A o J_F along transported errors, a group, against the map's miss.
- P8: path. The same cut on the weight path for 8 quadruplets (form is path-free, value is not: by how much).

## Known risk, written before any number
Without screening, many panels will have C and NL inside their noise (20 of 32 this morning). A pooled R1 is carried by
the large panels. So every line is also given on the panels whose C is beyond 2 window SE; that rule reads C only.

## Cost, *estimated* from the clocks of theory10/frozen (210 s a panel at 16 windows with 17 points a node)
About 55 s a panel and kind at 8 windows and 9 points. Stage 1: 28 panels x 2 kinds, about 3,100 s. Stage 2: 12 panels
x 2 containers x 2 kinds, about 2,700 s, plus the maps of two containers (cost to read in curv/gpu_seconds.txt).
Path line P8: about 900 s. Gates: about 900 s. Total near 2 h of GPU lock, in two sittings. 0 dollar.

## Revision after agents A, B, C (2026-12-30, 16:51). Still a DRAFT, not sealed
- P6 becomes: criterion X of agent C against the per-position SIZE ratio (Spearman above .6). Panels are NOT ranked on
  the ratio of means (split-half agreement .34 on the 12 panels).
- P7 becomes swap 1 of agent B: everything real, only the downstream J_E replaced by A J_F; scale and R1 against the
  real direct part. Swap 2 (A in every transport) on a subset.
- NEW P9, the noise arm (agent C): on 8 quadruplets the gated errors are replaced by noise of equal size. Line: the
  direct part's coherence (mean over per-position rms) falls toward the fixed part's. If it does not, "the direct
  part is coherent because the lost response is systematic" is dead.
- NEW P10: coherence itself as a sealed line on the new panels (direct above fixed), next to the size ratio.
- Stencil: one panel a stratum also at h = .1 (the step leaves an h^2 error on DIRECT).
- P8 (weight path) uses agent A's T variant for any path and a fixed gauge.
- Strata follow agent C: earliest gated group = 1; in 2 to 8; in 9 to 24; later.
- Cost, *estimated*: two-way cut on 24 quadruplets 2,300 s, noise arm 780 s, swap 1 about 1,500 s, weight path 800 s,
  gates 900 s. About 1 h 45 of GPU lock at .5 b/w, before the other containers.
