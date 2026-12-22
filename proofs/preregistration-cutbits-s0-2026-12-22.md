# Prereg cutbits-s0: do the cut-bits codes keep their Gaussian gain on real rotated blocks of Qwen3-0.6B? (2026-12-22)

Status: written before any measurement on real blocks, and before the Gaussian control of section 4. Stamped as
section 8 says. A timestamped prereg is no longer edited; a deviation is written in
`preregistration-cutbits-s0-2026-12-22-ECARTS.md`.
Go: the operator, typed in the session on 2026-12-22 ("go, écris le prereg et lance l'étape 0 ici").
Cost: $0. CPU of the session's cloud container (4 cores, 15 GB, no GPU), no card, no job. Estimated wall clock
about 1 h: 15 to 30 min to build the recorder, 10 to 30 min for the dump, about 20 min for the encodes.
Measured code: `ops/cutbits/` (`enc.c`, `lib.py`, `s0.py`, `configs.json`) and
`llvq-llm/examples/f1recdump.rs`, at the commit that carries this file.

## 1. Question

On Gaussian blocks, letting 1 bit of level information cross each of Tetra's two cuts reads -0.19 dB against
Tetra at 47 bits with a 17 KiB table, and 2 bits with a 57 KiB table read -0.30 dB (*measured*, session of
2026-12-22, seeds 11 and 12, 3,000 blocks each; exploratory, no prereg). Do the same codes keep that gain on the
blocks the served encoder actually receives?

This is stage 0 of three. Stage 1 (Tetra against `leech1c12` on the 0.6B, three calibration draws, KL to FP16)
asks whether the 0.6B can resolve a 0.38 dB codebook gain at all. Stage 2 encodes the 0.6B with a cut-bits code.
Neither is covered by this prereg, and each needs its own go and its own prereg.

## 2. Data

`llvq-llm/examples/f1recdump.rs`, unchanged, on the CPU:

```bash
cargo build --release -p llvq-llm --features fast-linalg --example f1recdump
LLVQ_THREADS=4 target/release/examples/f1recdump <brut>/ 20000 64 2048 cpu
```

It records the compensated, rotated 24-blocks of transformer block 0 of Qwen3-0.6B as the GPTQ loop hands them
to the quantizer (wikitext-2 train, 64 x 2048 contiguous prefix, rotation seed 0x110feed, nogs, damping 1e-2,
f32), with the row scale announced for each, and writes a uniform stride sample of 20,000 over the seven
matrices. The error feedback is that of `leech1c12`, the codebook the recorder wraps, not Tetra's. The model
revision is the one `hf-hub` resolves for `Qwen/Qwen3-0.6B`; its commit and the sha256 of the three output files
go in the journal. `docs/mesures/f1-encodeur-blocs-reels-2026-09-05.txt` recorded the same sample on Metal
(sha256 65d4c16c...); a CPU run need not match it to the bit, and the journal says whether it does.

## 3. Measurement

```bash
python ops/cutbits/s0.py gauss 11 3000 <brut>/gauss-11.csv
python ops/cutbits/s0.py gauss 12 3000 <brut>/gauss-12.csv
python ops/cutbits/s0.py real <brut>/blocks-0.6b-b0.f64 <brut>/rowscale-0.6b-b0.f64 <brut>/meta-0.6b-b0.csv <brut>/real.csv
```

Each block is divided by its row scale and multiplied by sqrt(24). Arms: Tetra (`sectionbench.tetra_sections`),
`joint(21)` and `joint(22)`, and the 16 cut-bits configurations of `ops/cutbits/configs.json`, each at the two
budgets whose bit counts bracket 47, interpolated linearly in dB to 47 bits. Exact search at seven trial scales,
the served norm gain rule with two Lloyd centroids fitted on the norms of the same blocks.

Primary arms:
- **S2c10**: 1 bit a cut (bin edges 6 | 10), table of 4,404 rows, about 17 KiB.
- **S4c14**: 2 bits a cut (bin edges 3, 7, 9 | 14), table of 14,674 rows, about 57 KiB.

Primary metric: the paired dB of each primary arm against Tetra at 47 bits, the block errors weighted by the row
scale squared (the error in weight units), all 20,000 blocks, with a 95 % interval of +-1.96 se (delta method).
Secondary, reported and not used by the rule: the unweighted dB, the dB by matrix, the 14 other configurations,
the block-norm coefficient of variation (chi_24 gives 0.145) and the coordinate kurtosis (Gaussian 3).

## 4. Controls

1. **Gaussian reproduction.** On seeds 11 and 12, Tetra's MSE reads 0.0850 within 0.0005, and the two-seed mean
   of S2c10 reads -0.185 within 0.01 dB and that of S4c14 -0.303 within 0.01 dB, the figures of the
   exploratory session. If it fails, the moved code is not the code that produced the figures, and nothing is
   read.
2. **Dump integrity.** The recorder's own checks pass (every block of the seven matrices recorded, counts per
   matrix equal to the loop's), and the number of all-zero blocks and of zero row scales is reported.

## 5. Signed prediction

The rotation makes real blocks Gaussian (`f1-encodeur-blocs-reels`: kurtosis 3.01). So:

| quantity | predicted |
|---|---|
| S2c10 against Tetra, weighted, dB at 47 bits | -0.18 [-0.24, -0.12] |
| S4c14 against Tetra, weighted, dB at 47 bits | -0.30 [-0.36, -0.24] |
| unweighted, both arms | within 0.03 dB of the weighted |
| block-norm CV | 0.15 [0.13, 0.17] |
| coordinate kurtosis | 3.0 [2.9, 3.2] |

## 6. Decision rule

With D1 the primary dB of S2c10 and D2 that of S4c14:

| result | reading |
|---|---|
| D1 <= -0.12 and its interval below 0 | the 1-bit code keeps its gain on real blocks; stage 1 may be proposed to the operator |
| D1 > -0.12 or its interval contains 0, and D2 <= -0.20 with its interval below 0 | only the 57 KiB code keeps a gain; operator decision |
| neither | the cut-bits codes do not keep their gain on real blocks; stages 1 and 2 are not proposed for them |

Whatever the row, a primary arm whose real reading differs from its Gaussian two-seed mean by more than 0.05 dB
is reported as "real blocks differ from the Gaussian source" for that arm.

## 7. What this does not establish

- Model quality. This is a block MSE, and `docs/CERVEAU.md` Q4 records that codebook changes under about 0.4 dB
  have not carried their sign to perplexity or MMLU.
- More than one transformer block, one model and one calibration text; compensation by `leech1c12`.
- The decoder: its cost, its table reads and its word layout are not counted. The bits are counted exactly from
  the set, which is enough for an MSE at equal rate and not for a format.
- The reopening condition of the closed reshaped-codebook lead (`docs/ETAT.md` section 6: a per-section
  saturation rate on the encoded blocks of a sealed file above the Gaussian one). This step does not measure it.
- Prior art: the principle (shaping gain against constellation expansion, coarse energy information across
  sub-blocks) is classical; see the session's prior-art reading. This prereg makes no novelty claim.

## 8. Timestamp

The file is committed and pushed to `claude/awesome-johnson-ypnfj0` before the first command of section 3 runs,
and an OpenTimestamps stamp is requested from the session if its network reaches a calendar. If it does not, the
pushed commit is the only timestamp before measurement, and the stamp is left to the operator; the journal says
which.
