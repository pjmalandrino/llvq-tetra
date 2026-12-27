# PRIOR.md: prior work for the candidates that survived TRIED.md (B, 2026-12-26)

Read after design2/C (NOTES, LADDER, MECHANISMS, WHITESPACE), as the coordinator asked. Depth of my own reading is
stated per paper: "method+table" means the method section and the main table, read through a fetch tool that
summarises; "abstract" means no more. Numbers are *reported* by the source. No query held a name or this project's
names.

## What design2/C already settles (I take it as read, not re-read)
- No post-training method reaches the ratio 1.58 (under 20) on a model under 2 B at about 1 b/w. Best: ShamAN-Q 1.81
  (0.6B), 1.78 (1.7B).
- The only published route under 1.58 at this size is long QAT of all latent weights: LittleBit 1.39 on OPT-1.3B at
  1.0 b/w (~2e8 tokens); a public reimplementation 1.74 then 1.46 on Qwen3-0.6B at 0.55 b/w after 1.07e8 and 1e9 tokens.
- "Deleting beats coarse coding" is published as a principle (DBW 2610.06026, on SVD components, ~3 bits kept).
- ShamAN-Q allocates ranks across depth at bit parity (-2.5 ppl at 0.6B).

## Surviving candidates and their closest work

### B3 / C2: re-choosing the discrete codes under the global loss (now: a long stage on the neuron container)
- PV-Tuning, arXiv 2405.14852 (NeurIPS 2024), method+table. Alternates a P step (continuous parameters by Adam on the
  global objective) and a V step (codes re-chosen after linearising around a gradient step; only a subset of weights
  whose relative update stays under tau = 0.01, picked by the size of their Adam update). Table 1, Llama-2-7B (FP 5.12),
  WikiText-2: VQ at 1.58 bits, continuous only 8.17, STE 7.76, PV 7.38, PV+STE 7.32 (excess 0.467 -> 0.358 nat, -23 %);
  AQLM 2.01 bits 6.69 -> 5.90 (-0.13 nat). Table 2: 1.02 bits 8.28 (ratio 1.62). Calibration data from RedPajama; 7B
  on one GPU; the longest 70B run 2 days on 8 GPUs.
- NanoQuant, ShamAN-Q, LittleBit (read by design2/C): STE on binary factors; NanoQuant 8B: 15.07 -> 13.58 with STE.
- Published: everything about moving codes under a global loss, on scalar, binary and VQ codes. Not found: PV or STE
  with a Leech-lattice word, on a container of whole kept neurons with a closed-form refit start, and the question of
  whether "deleting beats coarse coding" (our F1, measured after SHORT training) still holds after a long stage.

### B5: deleting whole blocks to rebudget the others
- 2406.17415, abstract: layer-wise mixed precision; "quantizing to lower bits beats pruning unless extreme 2-bit
  quantization is used", where pruning becomes competitive.
- CLP 2510.23652 (search summary only): contiguous layer pruning (25 %) followed by 4-bit GPTQ, small loss on 7B/13B.
- PBS2P 2502.01705 (search summary only): binarisation plus semi-structured pruning, progressive.
- Published: depth pruning, depth pruning plus quantization at 4 bits. Not found: block deletion used to rebudget a
  sub-1-bit container. My own measurement (ARITH.md) kills the candidate before this matters.

### B9: token-keyed lexical memory (n-gram lookup)
- Engram, arXiv 2601.07372 (search summary of method): N-gram embeddings indexed by hashed local context (multi-head
  hashing, tokenizer compression), gated by the hidden state; trained from scratch at 27B; tables of up to 1e11
  parameters offloaded to host memory. Gains on knowledge and reasoning benchmarks at iso-parameters.
- Follow-ups: Memory Grafting 2605.20948, Lngram 2605.24869 (titles and summary only).
- Published: the mechanism, at pretraining scale with huge tables. Not found: a token or n-gram table used to restore
  what a sub-1-bit compression forgets, billed in the same account. ARITH.md kills it on its own numbers.

### C3 (new, from the coordinator's question): making a long stage cheap by choosing what it trains on
- "Rethinking Selective Knowledge Distillation", arXiv 2602.01395, method+table. SE-KD supervises only the top 20 %
  positions by student entropy; sample selection by mean student entropy cuts wall time by 69 % (22 h 52 to 7 h 01,
  Qwen3-8B teacher, Qwen3-1.7B student, 8e7 FineWeb-Edu tokens) and an offline cache by 83 %, at equal or slightly
  better quality (PPL 7.3 -> 6.9). The student is not compressed; teacher entropy is the weakest signal.
- SelecTKD 2510.24021, TSD-KD 2603.13260 (summary only): token weighting by teacher confidence or student uncertainty.
- Published: entropy-selected positions and samples for KD of an uncompressed student. Not found: selection in a QAT
  stage of a compressed student; selection driven by the measured concentration of the compression loss (my read:
  10.6 % of positions carry 58 % of the excess, calc/bigram3.log).

### Bit width under long QAT (bears on the Tetra-free arm)
- ParetoQ 2502.02631, abstract only: in QAT, 1.58, 2 and 3 bits share a size-accuracy frontier and beat 1 and 4 bits;
  a transition between 2 and 3 bits: at 2 bits or below the representation changes drastically during QAT.
- 1-Bit Wonder 2602.15563 (cited in FINDINGS [100]): favours more parameters at the lowest width in pretraining.
- Bearing: our F1 and F2 (half the neurons at 1.5 to 2 bits beat all neurons at 1 bit) were measured after short
  training. The literature does not say whether that order survives 1e8 tokens; ParetoQ's frontier puts 1.58 and 2
  bits level and binary behind, which is the same direction as F2, at another rate.

## Exact statement of what is and is not published (for the two designs I keep)
- Design A (long stage on the repaired container, lattice re-chosen PV-style, loss-concentrated sampling): every part
  is published separately (PV-Tuning; selective KD; closed-form refit starts). Not found together, and not found:
  (i) a long stage started from a closed-form repaired deletion container, whose start Z0 is measured to set the
  final level within 5 % after short training (F5); (ii) the test of F1 under a long stage; (iii) a lattice word in a
  PV loop.
- Design B (same stage, scalar 2-bit or ternary grid, Tetra-free): published in all parts (STE on scalar grids,
  ParetoQ). Its only new element is the container start.
