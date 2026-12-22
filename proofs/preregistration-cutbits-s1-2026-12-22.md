# Prereg cutbits-s1: can Qwen3-0.6B resolve a 0.38 dB codebook gain? Tetra against leech1c12 over three calibration draws (2026-12-22)

Status: written before any measurement of this stage. Stamped as section 9 says. A timestamped prereg is no longer
edited; a deviation is written in `preregistration-cutbits-s1-2026-12-22-ECARTS.md`.
Go: the operator, typed in the session on 2026-12-22 ("non vas-y ici"), after stage 0
(`docs/mesures/cutbits-s0-2026-12-22.txt`), which read its row 1 conditional on its deviation E1.
Cost: $0. CPU of the session's cloud container (4 cores, 15 GB, no GPU), no card, no job. Estimated wall clock
12 to 15 h: about 2 h an encode (stage 0 recorded one transformer block in about 4 min on this machine, 28 blocks
for the 0.6B) times six, plus seven perplexity passes. The first encode's time is reported and the estimate
revised in the journal.
Measured code: `llvq-llm/src/bin/smoke`, `llvq-llm/src/bin/ppl.rs`, `llvq-llm/src/bin/oracle.rs`, unchanged, at
the commit that carries this file.

## 1. Question

Stage 0 found the 1-bit cut code 0.18 dB below Tetra in block MSE on real blocks. `docs/CERVEAU.md` Q4 records
that, at 4B, codebook changes under about 0.4 dB did not carry their sign to perplexity: `leech1c12` (Planes14's
codebook, 0.38 dB below Tetra on Gaussian blocks) read a worse perplexity than Tetra, on one draw.

Before any encoder is written for a cut-bits code, this stage asks whether the 0.6B, with draws paired, resolves
the 0.38 dB that separates two codebooks that already exist, and in which direction. If it does not, a 0.18 dB
code has nothing to show on this model.

## 2. Arms and the single variable

Arm T: `tetra1` (Tetra word map, 47 bits of label and 1 gain bit). Arm P: `leech1c12` (1 gain bit, shell <= 12,
5 levels). Both 48 bits a block. Every other setting is the same: Qwen/Qwen3-0.6B at the revision `hf-hub`
resolves (stage 0 read c1899de2), all 196 projections as lattice codes (no int4), calibration dclm-edu 64 x 2048,
rotation on, nogs, damping 1e-2, f32, CPU, 4 threads.

Draws: `LLVQ_CALIB_SEED` = 1, 2 and 3, random window offsets in the bounded dclm-edu read. The three draws share
the same bounded text, so their windows overlap; the spread they show is that of this instrument, not of
independent corpora.

## 3. Commands

```bash
cargo build --release -p llvq-llm --features fast-linalg --bin smoke --bin ppl --bin oracle
target/release/oracle Qwen/Qwen3-0.6B 64 cpu
LLVQ_MODEL=Qwen/Qwen3-0.6B target/release/ppl 4096 12 cpu none wikitext2                     # FP reference
for d in 1 2 3; do for arm in tetra1 leech1c12; do
  LLVQ_MODEL=Qwen/Qwen3-0.6B LLVQ_CALIB=dclm-edu LLVQ_CALIB_SEED=$d LLVQ_THREADS=4 \
    LLVQ_ARTIFACT=<scratch>/s1-$arm-d$d.llvq target/release/smoke 64 2048 1 4096 cpu nogs $arm 999 rot
  LLVQ_MODEL=Qwen/Qwen3-0.6B target/release/ppl 4096 12 cpu <scratch>/s1-$arm-d$d.llvq wikitext2
done; done
```

Order: draw 1 T, draw 1 P, draw 2 T, draw 2 P, draw 3 T, draw 3 P, so each finished draw is a complete pair.
`smoke` scores one window itself (a cross-check, not read); the twelve windows are scored by `ppl` from the
written artifact. The artifacts stay outside the repository; their sha256 go in the journal.

## 4. Metric

For each draw d and window w of the 12 non-overlapping 4,096-token windows of the WikiText-2 test split,
Delta(d, w) = NLL_P(d, w) - NLL_T(d, w), in nats per token, from `ppl`'s per-window lines. Negative means
`leech1c12` reads the lower loss, the direction its lower Gaussian MSE predicts.

Per draw: the mean over the 12 windows with a paired 95 % t interval (11 degrees of freedom).
Pooled: for each window the mean of Delta over the three draws, then the mean over windows with a 95 % t interval.
Reported beside: each arm's perplexity per draw, its spread across draws, and the FP reference.

## 5. Controls

1. `oracle` on the CPU prints MATCH for Qwen/Qwen3-0.6B (hard rule 10, oracle first on every backend).
2. The FP reference reads 18.93 within 0.02 (`draft-0p6b-2026-11-07`: 18.932 in f32, 18.934 in f16).
3. Each `smoke` run resolves the codebook named in section 2, quantizes 196 matrices, and prints the same
   effective bits per weight for both arms within 0.001.
4. Every `ppl` run scores 12 windows with the same token fingerprint as the FP reference.

If control 1, 2 or 4 fails, nothing is read. If control 3 fails for an arm, that arm's draw is not read.

## 6. Signed prediction

A guess, with Q4 as its only basis. The pooled Delta reads -0.02 nats [-0.08, +0.05], and the 0.6B does not
resolve the two codebooks on all three draws. Each arm's perplexity spreads by more than 3 % across the draws.

## 7. Decision rule

| result | reading |
|---|---|
| on all three draws the per-draw interval excludes 0, Delta < 0 | the 0.6B resolves a 0.38 dB codebook gain and the lower MSE wins; stage 2 (a cut-bits encoder, 0.18 dB) may be proposed to the operator |
| on all three draws the per-draw interval excludes 0, Delta > 0 | the 0.6B resolves the two codebooks and the lower MSE loses, as Q4 at 4B; stage 2 is not proposed, since block MSE does not order these codes here |
| otherwise | not resolved; stage 2 is not proposed for the cut-bits codes on this model |

The pooled interval is reported in every row and does not override it.

## 8. What this does not establish

- MMLU or any task score: perplexity only, and Q5 records perplexity as a weak proxy for MMLU here.
- Anything about the 4B or larger: Tetra doubles the 0.6B's perplexity (draft-0p6b), a regime of its own.
- Independent calibration corpora: the three draws overlap.
- The cut-bits codes themselves: no cut-bits code is encoded in this stage.

## 9. Timestamp

The file is committed and pushed to `claude/awesome-johnson-ypnfj0` before the first command of section 3 runs
(the build excepted). The OpenTimestamps calendars were refused by this session's network in stage 0; the pushed
commit is the timestamp before measurement, and the stamp is left to the operator.
