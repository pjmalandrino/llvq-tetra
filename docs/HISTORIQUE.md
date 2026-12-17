# History

The project's chronological thread, one entry per period, from 2026-09-26 on; the entries from 2026-07-24 to 2026-09-25
are in [archive/historique-2026-07-24-to-09-25.md](archive/historique-2026-07-24-to-09-25.md). The current state is in [ETAT.md](ETAT.md), the lab rules in [METHODE.md](METHODE.md), the writing rules in [STYLE.md](STYLE.md). Entries are appended at the bottom and the past is not rewritten.

## 2026-09-26. The repository catches up with its paper

Three journals the paper's provenance table names had never been committed: the 14B reference census, the 14B base
census and the 14B row-scale training. They were on the Mac, untracked. Every journal, dump and preregistration the
paper cites is now in the repository, and the four stamps attest the bytes committed.

The living documents were three weeks behind the object. `ETAT.md` still gave `Planes14` as the served configuration at
55.59 MMLU, `README.md` and `CLAUDE.md` still pointed at the earlier file. They are rewritten on the sealed Tetra
objects and brought back to the lengths `STYLE.md` sets: ETAT 566 lines to 134, ROADMAP 407 to 117, README 187 to 126,
CLAUDE 161 to 146. The entries of this file between 2026-09-05 and 09-17 were out of chronological order and are
reordered.

## 2026-09-26 and 27. A reasoning test: GSM8K through the served kernel

The three sealed files score **82.49, 88.63 and 92.04 on GSM8K** through the served kernel, against 92.12, 93.25 and
95.30 for FP16 and 89.01, 92.95 and 95.38 for AWQ in vLLM (*measured*,
[gsm8k-wave1](mesures/gsm8k-wave1-2026-09-26.txt), [gsm8k-wave2](mesures/gsm8k-wave2-2026-09-26.txt)). It is the
first quality score read on the served object over a whole test split. The paired gap to FP16 is 9.63 points at 4B,
1.4 times its MMLU gap. At 8B and 14B it is 4.62 and 3.26, and does not differ from the MMLU gap.

A new harness generates and grades through the kernel (`bin/gsm8k`), vLLM generates the references on the same prompt
ids (`ops/gsm8k_vllm.py`), and one grader scores every arm (`bin/gsm8kpair`). A free Metal pilot priced the campaign
first ([gsm8k-pilot](mesures/gsm8k-pilot-2026-09-26.txt)). The engine gate held: FP16 reads 91.51 in our dense path
against 92.12 in vLLM. The campaign cost 14.26 $.

## 2026-09-28. One size up at the same memory

The review of paper 2 found no comparison at equal memory. The committed dumps answer it for free: one size up, our
file beats AWQ on MMLU and ties it on GSM8K (*measured*, [sizeup](mesures/sizeup-2026-09-28.txt)). Our 8B scores 1.44
points above AWQ's 4B and our 14B 1.87 above AWQ's 8B; on GSM8K they tie at −0.38 and −0.91. The reasoning loss takes
back the larger model. Our 14B in 5.04 GB scores 5.52 MMLU points above FP16's 4B in 8.04 GB and ties it on GSM8K.
The 4B and 8B share one KV cache, so the step from 4B to 8B costs weights only. Paper 2 carries it as section 6.4 and
Table 5, marked as not preregistered.

## 2026-09-28. Paper 2, every number audited

1,132 numbers of paper 2 were checked against their CSVs, journals and code, by eight auditors,
eight skeptics and a blind sample; about a hundred corrections went in, each checked by hand
against its source (*computed*, [paper2-audit](mesures/paper2-audit-2026-09-28.txt)). The main
ones: the calibration spread of three draws is a range of 5.83 points, not "2.92", which is its
standard deviation; the 4B MMLU was scored one step before sealing; the cited LLVQ scores use the
0-gain-bit codebook; the cost of the Tetra split was measured, not only estimated. Four results
are new: the shell bound is m <= 26, found by an exhaustive pass that replaces a sweep which was
not a bound; Tetra against Planes14 on the 2,280 sample is +2.11 [-0.95, +5.17], not separated;
the size-up budgets move by one hundredth once summed from unrounded bytes; and the decode costs
about 150 instructions a block, not 141. The paper now runs to 19 pages. Two fresh readers
then checked every changed line and caught three more contradictions, among them the tail
width in the caption of Table 2.
The same day, the 24 cited works and the 67 provenance rows were checked against their
publications and files: 55 problems, one dead URL (the CUDA guide), and a dozen attributions
narrowed to what the cited work says, the chief one that the cited QTIP scores and the timed QTIP
kernel are two different codes. 20 pages.

## 2026-09-28. Paper 2, from 20 pages to 14

The same paper in 14 pages, with no number changed and three intervals added (FP16 minus AWQ, from paper2-gaps.csv).
Four readers proposed 212 cuts and four skeptics tried to refute each; five editors applied the kept ones and five
verifiers checked every diff. The provenance table (2.3 pages) moved to `paper2/PROVENANCE.md` and the commands to
`paper2/README.md`. The tile figure, the scale figure and panel (a) of Figure 2 went, their values kept in the text.
The defects paragraph, an erratum about a draft never distributed, the second training and four limitations that
restated a caveat of the body went too. Each caveat of the audit is stated once. The intro and the conclusion now name
section 6.4, marked as chosen after measuring. Appendix A and its QTIP row, the full predictions table and Figure 4
stay.

## 2026-09-28. Paper 2, four review points and a proofreading pass

A reviewer's four points, all taken, and the paper grows back to 15 pages. "Tie" becomes "not separated", defined once:
no equivalence test was run, and the GSM8K intervals of the one-size-up pairs reach down to -2.14 and -2.35 points. The
14B divergence at token 78 is reported as an observation: it moves to token 137 with f16 tables, the prefill gate shows
logit differences up to 1.35 between two paths of the kernel, and the margin at token 78 was never measured. The paper
now says the int4 choices were made on MMLU test questions, with no held-out split; the one measured case, `o_proj`,
reads +3.12 on the questions that chose it and +1.55 on the other 11,762 (*measured*,
[oproj-int4-full](mesures/oproj-int4-full-2026-09-17.txt)). GSM8K chose nothing. With AWQ's tables in 4 bits, our files
would need 64 to 65 % of its bits per parameter, not about half (*computed*, [sizeup](mesures/sizeup-2026-09-28.txt)).
A proofreading pass fixed six slips, among them the running header, whose small-caps ligature extracted as "qantized".

## 2026-09-28. Stage 0 of the transformers plan: the sealed 4B as safetensors

The served 4B has a faithful safetensors image, 1602 fields rebuilt bit for bit by an independent Python reader
(*measured*, [hf-safetensors-4b](mesures/hf-safetensors-4b-2026-09-28.txt)). The directory is 1.422 GB against the
sealed file's 1.418, so the object stays compressed: `bin/export` writes 8 GB of f16 and is an interchange artifact,
this one is a distribution candidate. Three format decisions were taken before the code and recorded in the prereg: our
own tensor naming, the disk's bytes as the code payload rather than the served `tetra48` layout, and the rotation
carried as its two tables rather than its seed. `code_stream` and `code_widths` are now public in `llvq-artifact`, and
`write_matrix_raw` calls them, so a packer cannot disagree with the format about a width or a byte order. The gate was
read three ways, one mutant each, all caught; the f16 fields caught a real defect first, the reader casting f16 to u16
instead of reading its bytes, which hashed a scale of 0.001 as a zero. One signed prediction missed: the
`quantization_config` block is 131 KB against a predicted 20 to 60, from pretty printing. Nothing loads the directory
through `from_pretrained` yet, which is stage 1.

## 2026-09-30. Stage 1: transformers reads the packed 4B and answers

`from_pretrained` on the packed directory gives the weights the artifact defines and the tokens our
engine gives: 253 of 253 dequantized weight digests identical to `decode_matrix`, and 256 of 256
greedy ids identical to `bin/run` over four prompts, f32 on the CPU on both sides (*measured*,
[hf-quantizer-4b](mesures/hf-quantizer-4b-2026-09-30.txt)). No missing key and no unexpected key.
The Leech decode is ported to numpy over the tables `bin/tetratables` dumps from
`llvq_search::tetra`, 19 KB shipped with the package rather than with every model, because the map
belongs to the codebook. Bit-exactness was predicted and held on the first run, including the one
place named as the risk: the `k` by `k` mix, accumulated term by term rather than through a matrix
product, which a library would be free to reassociate. Two facts about `transformers` 5.17 shaped
the code: `create_quantized_param` no longer exists, so a quantizer replaces its modules and the
ordinary loader fills them, and that loader keeps the dtype of an existing buffer, which is what
lets the f64 row scales survive a load at f16. Replacing the `nn.Embedding` broke the tie to
`lm_head`, since `tie_weights` runs before the quantizer's post-load hook, so the quantized
embedding goes through the conversion pipeline instead, three keys to one parameter. The Python
side lives in `llvq-hf/` and is extracted at stage 5.

## 2026-09-30. Stage 2: the served shader decodes the 4B under PyTorch

`torch.ops.llvq.tetra_decode` dispatches `tetra48_probe`, the shader's own decoder entry point, and
every one of the 118,665,216 blocks of the packed 4B decodes to the point the numpy path gives:
2,847,965,184 coordinates, exact, in 38.4 s (*measured*,
[hf-metal-decode-4b](mesures/hf-metal-decode-4b-2026-09-30.txt)). No MSL was written for it. The two
sides of that gate were already pinned to `llvq_search::tetra` before the stage began, one by
`llvq-metal/tests/tetra48_matches_rust.rs` and the other by stage 1's control 2, so the gate closes a
triangle. The plan's gate for this stage was unachievable and was narrowed rather than widened:
stage 1's dequantization is an f64 chain and Metal has no f64. The fused matvec moved to a stage 2
bis, blocked on `upload_int4` staging `d_in · 4` bytes against a 32 KB threadgroup limit, which
refuses all three sealed files on the Metal fused path. One defect was found and fixed on the first
dispatch: the transcode from the disk stream to the served layout is not a byte reversal, because the
gain bit moves from bit 0 of the disk value to bit 47 of the Tetra word.

## 2026-09-30. M1: the 4B answers with its Tetra weights never materialized

`tv_tetra48_metal`, the served shader, runs in a `transformers` forward pass: 256 greedy ids of 256
against `bin/run`, the 168 Tetra projections resident in 0.749 GB against 11.4 dense, 5.436 GB
allocated on the device against 16.1 computed for the dense arm, and the load down from 153.7 s to
6.5 because the fused path never dequantizes (*measured*,
[hf-metal-m1-4b](mesures/hf-metal-m1-4b-2026-09-30.txt)). What remains dense is the 21 % of int4
records, whose Metal kernel is blocked by a 32 KB staging limit, and the embedding. The rotation runs
in torch f32 rather than through `rot_apply_metal`, at 0.15 ms of the 0.25 a matvec costs.

The lot's real finding is about the method. Dropping the tail costs 8.79 % of the output on `k_proj`
and 3.53 % on `down_proj`, per row, and the token gate misses it over eight ids on all four prompts
and over all 64 on two of them. Stages 0 to 2 and M1 all gated on token identity; the per-row check
finds that same defect in 20 seconds with a 3,400-fold margin. Whether it becomes a gate is an open
decision.

## 2026-09-30. M2 and stage 4: no projection dense on Metal, the served CUDA kernel from torch

The 4B holds no projection dense on Metal any more. `tv_q4_metal_tiled` sits beside the served `tv_q4_metal` and gives
the same f32 values at tiles 256, 2,048 and 8,192 wherever the served kernel runs. The model gives the same 256 ids of
256, and the device allocation falls from 5.436 GB to 2.750, with all 252 projections resident in 1.158 GB
(*measured*, [hf-metal-m2-4b](mesures/hf-metal-m2-4b-2026-09-30.txt)). The four signed predictions held. One control
nearly went void: a mutation located by the kernel's name landed on both kernels, so the reference moved with the
subject. `checkq4guards.py` now closes the region at the next entry point.

On CUDA, `nvcc` compiles the served `llvq_tetra48.cuh` outside NVRTC and keeps its arithmetic: per-row 3.74e-04,
3.41e-04 and 3.53e-04 relative on three shapes against a 1e-2 bar, identical on two L4 instances, and 256 greedy ids
of 256 against `bin/run` (*measured*, [hf-cuda-4b](mesures/hf-cuda-4b-2026-09-30.txt)). The served header gained one
qualifier, `__device__` on `TETRA48_ORDER`, which changes no arithmetic. 168 of 252 projections are fused there,
because no torch op binds the int4 kernel. Seven launches cost $0.30, and two of the three build errors they found
are now held by tests on the Mac.

## 2026-10-01 to 10-02. The 4B published, and the package named

The out-of-tree route is complete and verifiable by a stranger. Two public repositories,
[Qwen3-4B-LLVQ-Tetra](https://huggingface.co/Pier-Jean/Qwen3-4B-LLVQ-Tetra) for the safetensors that
stay compressed and [Qwen3-4B-LLVQ-Tetra-sealed](https://huggingface.co/Pier-Jean/Qwen3-4B-LLVQ-Tetra-sealed)
for the single file the Rust engine reads. **The Hub computed the sealed file's SHA-256 itself and it
is paper 2's**, `886391a8c03f66dc`: until 2026-10-02 that digest named a file on one laptop, so nobody
outside could check it. The published repository loads unauthenticated from an empty cache, 252
records replaced, no key missing or unexpected (*measured*,
[hf-cleanroom-4b](mesures/hf-cleanroom-4b-2026-10-01.txt)).

**Three defects found by asking what a stranger gets, not by reading the code.** `import llvqhf`
registered nothing, and failed soft: `transformers` warned "Unknown quantization type, got llvq ...
we will skip the quantization", loaded the file as dense and raised fifty lines later about a
corrupted checkpoint. Four stages of measurement had passed over it, because every script of the
package imported `.quantizer` by hand. `hfpack` writes a 64 byte `tokenizer_config.json`, a stub,
where the real one is 9,732 bytes and carries the chat template, so the repository as packed would
have shipped a tokenizer where `apply_chat_template` fails. And the wheel carried no CUDA source at
all: `_extension_cuda` looked for the repository two directories up, which under `site-packages` is
nonsense, so a pip user had no CUDA arm.

**A loadable fixture, and the fixture is the lesson.** No test in either language had ever called
`from_pretrained`; `fixtures/tiny` describes nothing on purpose and the real object is 1.4 GB.
`fixtures/mini` is a coherent one-layer Qwen3 of 148 KB whose every dimension is forced: 136 = 17 x 8
so the rotation's odd part is real where a power of two gives the trivial 1 by 1, two different
non-empty tails at 16 and 8, int4 only where `d_in` is a whole number of groups. The first version of
its test left `import llvqhf` out and, run alone, **passed its forward pass on random numbers** with
three tests of five green. A forward pass that runs proves nothing; the gate is `missing_keys` and
`unexpected_keys`.

**The package is `llvq-tetra` from 2026-10-02**, directory and module and distribution name, against
`llvq-hf` and `llvqhf` before. Preregistrations, journals and archived documents keep the old paths:
they are dated records and rule 2 forbids editing a stamped file. The six CUDA sources now ship
beside the two Metal shaders, in the repository's two-level shape so that `tv_tetra48_h.cu`'s own
relative includes resolve, and `the_shipped_cuda_closure_is_complete` recomputes the include closure
from the bytes rather than trusting the hand written list. Stage 4 had passed on a card for $0.30
over seven launches, five of which bought three build errors and one a queue of 3 h 47.

## 2026-10-03 and 04. A published model that loads as random, and a conversation

A caller that imports `transformers` alone gets the published 4B as a randomly initialized model, with no exception:
254 missing keys reinitialized at Qwen3's own std of 0.0200, 1,119 unexpected, and logits in an ordinary range
(*measured*, [hf-tripwire](mesures/hf-tripwire-2026-10-03.txt)). `transformers` registers quantization methods by
import, never by entry point. The next step planned was a quality figure through `lm_eval`, which does not import our
package, so it would have scored noise. `auto_map` cannot close the trap while `model_type` is `qwen3`. The operator
decided on 2026-10-03 to add it and keep the type: `trust_remote_code=True` now loads the model, verified from the Hub
with an empty cache, and a caller who passes nothing still gets the random model, as the card says.

`llvq_tetra.chat` talks to the 4B. On two prompts beside the FP16 checkpoint, greedy, FP16 answered visibly better
(an impression, [hf-chat-4b](mesures/hf-chat-4b-2026-10-04.txt)). The dense arm loads in 151.6 s against 4.5 for
FP16, because it rebuilds 252 matrices before the first token; the fused arm loads in 7.7 s and generates more slowly.
The upstream issue for `transformers` was drafted on 2026-10-04 and not posted
([`upstream/transformers-llvq-tetra/`](upstream/transformers-llvq-tetra/)).

## 2026-10-04 to 10-06. Review campaign, paper 2 version 2, release v0.0.2

An automated review of paper 2 contested no number. Answering it in full was priced at about $285. The operator
funded $9, and the campaign spent $4.57 (*measured*, `docs/data/jobs.csv`).

The three sealed files got a perplexity, 12.58, 9.71 and 8.44, all read on the L40S. The 4B FP16 and AWQ references
had been labelled as Apple-GPU readings; both were L40S readings of 2026-08-06, so no ratio crosses devices. The last
build step raises perplexity at 4B and 8B while it gains MMLU. On a quantized 8B file, Metal and the L40S agree to
0.01 % (*measured*, [ppl-bases-carte](mesures/ppl-bases-carte-2026-10-05.txt)).

The kernel bench moved from 216 to 252 matrices for `Tetra`, on the bare encode. Its time went from 3.424 to 3.734 ms,
its rate from 2.148 to 2.150 b/weight, and its tile gain from 128 to 64 on sm_89 from +16.1 % to +17.6 % (`Planes14`:
1.5 % to 1.1 %). A mixed int4 arm was written for the purpose, then dropped on the operator's instruction.

On an A100, `Tetra` beats our FP16 kernel 1.11× but not cuBLAS 1.14×, and the served files decode below FP16 in vLLM
(*measured*, [a100](mesures/a100-2026-10-06.txt)). The prediction that `Tetra` would lose to FP16 there was wrong
against our own FP16 kernel.

The 8B and 14B files went public on the Hub beside the 4B. The 4B card had said the two were deleted in a disk
cleanup, but they had sat in the job bucket all along. A first publish of the sm80 Space uploaded a local virtualenv,
19,618 files, and the Hub's secret scanner flagged numpy's own test names in it. The folder was removed, and `publish`
now refuses a perimeter over 1,000 files.

A second number audit of the paper found seven errors, none in a table
([paper2-audit](mesures/paper2-audit-2026-10-06.txt)), before a redundancy pass and a style pass. Merged into `main`
as `344499d` and released as `v0.0.2`, with the paper as a PDF.

## 2026-10-07. The transformers route comes to `main`

The operator decided to merge `hf-safetensors` into `main`, and `llvq-tetra/` stays a package of this repository. That
reverses the decision of 2026-09-30 to keep the branch off `main` and extract the package. Three facts of 2026-10-02
made extraction a source of drift: the wheel ships a copy of the served kernels made by `bin/tetratables`, the `mini`
fixture is written by a Rust test, and `hfpack`, which makes the published object, cannot leave the workspace. Only the
glue would go to `transformers` in tree, the way `aqlm`, `vptq`, `spqr` and `higgs` keep their own packages.

The registry gains the six stage 4 rows `main` lacked, $0.30: $246.75 over 227 priced jobs. The safetensors card moves
to `docs/hub/qwen3-4b-safetensors.md`, byte for byte the Hub's README. The upstream issue and its PR go out together,
once PyPI holds 0.1.0.

Five defects of the package were fixed before the first upload, because a version on PyPI cannot be changed. The
import registered "llvq" unconditionally while `transformers` raises on a name it already holds, so 0.1.0 would have
failed to import on the first `transformers` that carries the method in tree. The import guard swallowed any
`ImportError`, so a `transformers` too old for the package, one without `transformers.core_model_loading`, left the
method unregistered and `from_pretrained` loading a random model in silence. `torch` and `transformers` were an optional
extra, while the card's install line is `pip install llvq-tetra` alone. And the floors, `torch>=2.5` and
`transformers>=5.0`, admitted torch 2.5.1, which breaks against transformers 5.x; they are now the versions measured,
2.14 and 5.17. Two tests were added, 48 pass, and three mutants, one per decision of the guard, were each caught by
exactly one test. The fifth came from `twine check --strict` on the built wheel: two project URL labels held a comma,
which core metadata reads as the separator between label and URL.

The full suite ran twice. The first pass stopped at the first failing binary, so the second ran without fail-fast:
180 suites, 1,036 tests passed and 6 failed (*measured*). Three read the August archive `~/qwen3-4b-llvq.bin`, absent
from this machine: `real_rows_match_the_sealed_q8_file`, `transcode_of_the_sealed_model_matches_planes14` and
`rotation_keys_partition_the_sites`. The operator deleted them. Three CUDA rotation tests raced: four tests compiled
the same host driver into one fixed path while another one ran it. The driver is now built once per test binary, and
`golay70_decoder_matches_rust.rs`, which had the same pattern with two callers, got the same fix. The fix passed five
runs at 16 threads. The old behaviour also passed five runs on an idle machine, so the race cannot be forced here.

`llvq-tetra` 0.1.0 went to TestPyPI, the token read from a local `.env` that git ignores. TestPyPI serves the bytes
that were built, and installed from it into an empty environment, with nothing compiled, the package loads the
published 4B and gives the 256 ids of `bin/run` (*measured*, [hf-testpypi](mesures/hf-testpypi-4b-2026-10-07.txt)).
The check found a version the prereg had not seen: transformers 5.19.0, out the evening before, is what
`pip install llvq-tetra` resolves. It ran as a second arm, written beside the prereg before any load, and gave the
same 256 ids, so 0.1.0 needs no upper bound.

On the operator's go, the same bytes went to PyPI. PyPI serves the digests TestPyPI served, and
`pip install llvq-tetra` in an empty environment pulls torch 2.14.1 and transformers 5.19.0 and loads the fixture with
no missing or unexpected key (*measured*, [hf-pypi](mesures/hf-pypi-0.1.0-2026-10-07.txt)). The install line of
both Hub cards, and of the shim's `ImportError`, had promised that package since 2026-10-02: it is true now.

## 2026-10-30 to 11-02. The decode step trimmed, attention ungrouped from `repeat_kv`, and a field to serve it

Four jobs on the L40S, one of them a failed first attempt, $1.55, all on the sealed 4B and its config. They answer the two cheapest questions a throughput
audit of 2026-10-29 raised: what the served step wastes on work it does not need, and what the KV cache costs at the
context the product promises.

**The trims.** Three removals, each bit for bit, give the 4B 122.4 tok/s [122.3-122.4] against 114.2 [113.6-115.2],
the path every published figure ran: the causal mask is not rebuilt when it is all zero in decode, `tv_q4_h` reads f16
where 84 conversions to f32 preceded it, and cudarc's event tracking is off on a stream that is alone (*measured*,
[trims-contexts](mesures/trims-contexts-2026-10-30.txt)). Singly they read 1.0283, 1.0230 and 1.0115; together 1.0716,
against 1.064 for their product. The same job measured the served decode at four prompt lengths for the first time:
122.5, 82.7, 61.4 and 33.2 tok/s at 5, 2,048, 4,096 and 8,192, with the first token at 0.03, 8.15, 16.91 and 34.86 s.
At 8,192 the cache takes 72.9 % of a decode token, which is what designated it as the next lever.

**Attention over the cached heads.** The shipped path concatenates the history every step and then copies each key and
value head to its four query heads, twice: `repeat_kv` in candle 0.9.2 is a `cat` of four copies. Two forms that copy
nothing were measured against it on a `Grow(256)` store, which grows by whole chunks and is written in place. The
grouped form, which stacks the query heads of one key head as rows of one matmul, reads 134.4 tok/s at a 5-token prompt
and 77.5 at 8,192, against 121.9 and 33.1, and returns the same 256 tokens at all four lengths (*measured*,
[gqa-ab](mesures/gqa-ab-2026-11-01.txt)). The shared form, which keeps the expanded matmul's shape, is slower
everywhere and was dropped.

**Neither unexpanded form is bit for bit on the card, and that changed a gate.** The shared form was bit for bit on the
Mac's CPU and is not on the L40S: cuBLAS rounds a batch of 8 key heads differently from 32 expanded ones, up to
6.6e-2 on a logit. Per-head shapes do not fix it. Both forms therefore fell under decision T8 of the audit, and the
operator took it as "tolerance plus control": a bounded tolerance replaces identity at the bit, provided a quality
control passes first. The control ran on WikiText-2 through the served kernel, 12 windows of 4,096, paired window by
window: +0.0000 % by prefill, bit for bit, and +0.0095 % [-0.0048 ; +0.0238] by decode, both inside the 0.12 % band of
[`ETAT.md`](ETAT.md) §4, with 99.788 % top-1 agreement over 49,140 steps (*measured*,
[gqa-ppl](mesures/gqa-ppl-2026-11-01.txt)). One prediction missed and is reported beside the decision, not inside it:
a few isolated decode steps move one logit by up to 13.13, where [0.04, 0.5] was predicted. Nothing explains it yet,
and the comparison that would read it, the published path against itself across its two paths, has not been run.

**Two traps.** The first grouped prefill failed on the card and not on the Mac, for $0.09: the first append to a `Cat`
cache returns the value projection as a transposed view, which candle's CUDA matmul refuses and its CPU gemm accepts
(`rows_contiguous`, commit `2f8bdd3`). A green test on a Mac proves nothing about a layout on a card. The second is
older and cost nothing this time: any new `KvStore` variant breaks the exhaustive matches of `fusedrun`'s A2 modes, and
the CUDA half of `llvq-llm` has no compiler on this machine, so the image build is where it shows, 17 minutes later.

**How it is served.** The operator chose a field of the served config over an engine default, on 2026-11-02. An
optional `attention` field names the form; absent means `expanded`, so the six configs that predate it keep their
logits and their digests, and `qwen3-4b-tetra-e4.json` still reads `098fe49c`, the digest the jobs check. A seventh
file, `configs/qwen3-4b-tetra-e4-grouped.json`, is the same object with `"attention": "grouped"`. The store is read
from the form and never written beside it, so no config can name a pair no measurement ran. `shared` is refused by
name. `grouped` is refused by name on Metal, where it has never been measured. `Served::apply` is the one place the
pair reaches a model, and the three served doors call it; `bin/gsm8k` applied `LLVQ_KV_PREALLOC` to its served arm
until then and now refuses that variable beside `LLVQ_CONFIG`.

**The door, measured.** A fifth job, $0.54 against $0.87 announced, ran the served door under each config and then
the context sweep beside each. The grouped config reads 133.3 tok/s against 121.5 after a 5-token prompt, and by the
sweep 134.5, 113.8, 98.0 and 77.5 against 122.5, 82.7, 61.4 and 33.2 at 5, 2,048, 4,096 and 8,192 (*measured*,
[served-grouped](mesures/served-grouped-2026-11-02.txt)). The two 256-token texts are the same bytes, so the grouped
config inherits the reference line `8784ffc4` and gate 4 does not change. The expanded arm reproduced the sweep of
2026-10-30 to every printed digit, in another job and another image, which is what says the served door and the bench
door measure one object. All fourteen predictions landed. The prefill is untouched, 35.02 s to the first token at
8,192 against 34.84, and it is now the largest single item of a long-context answer.

**The 4B now serves the grouped configuration**, decided the same day, and the publication perimeter was split to
allow it. Paper 2 cites three Hub repositories by URL and three file digests, and nothing else: those three cards and
the safetensors one are frozen, and a new repository,
[Qwen3-4B-LLVQ-Tetra-served](https://huggingface.co/Pier-Jean/Qwen3-4B-LLVQ-Tetra-served), carries the same bytes
under a card that is rewritten whenever a measurement replaces a figure. It went up the same day, commit `159afed4`,
seven files: the two configurations, the sealed file, and the `LICENSE`, `.gitattributes` and `SHA256SUMS` of the
cited repository so the structure matches. The Hub reports the file's digest as `886391a8`, the paper's, and the four
frozen repositories were read back at their prior commits afterwards. Only 267 MB crossed the wire: the Hub already
stored the object.

The switch took on a debt, written into ETAT §2 beside the number: the 4B's 133.3 tok/s is the grouped form, while
its 63.37 MMLU and 82.49 GSM8K are the expanded form's, and no task score has ever run under the grouped one. Its
whole licence is the paired perplexity inside ±0.12 %. Settling it costs about $2 for GSM8K through the kernel and
about $20 for an MMLU census.

## 2026-11-04: the 32B shared-memory wall, lifted in code

`docs/format-noyau.md` §8 said two ways out of the `rot_apply` wall were named and neither designed: an f16 staging of
the rotation, or a split into two kernels. Neither was taken. The rotation now stages in device memory where the
card refuses its shared staging (`rot_apply_dev`), and the int4 matvec stages its activation as f16 bits there
(`tv_q4_hs`). Both are byte-identical to the kernels they replace on the host at every width up to 31,744, and both
are selected only where those kernels are refused, so no served object moves. The f16 staging of the rotation was
dropped because it rounds every stage. No card has run either kernel yet; the identity job is drafted, not stamped.

2026-11-04, later the same day: lot 1 ran both kernels on the L40S. Each returned the host's bytes at every width
checked, 25,600 included, and `rot_apply_dev` took 45.43 µs at 25,600 (*measured*,
[lot1](mesures/lot1-4b-2026-11-04.txt), prereg `proofs/preregistration-bigmodel-2-2026-11-04.md`). The 32B is still
never encoded, and nothing has served it end to end.

## 2026-11-04. The grouped attention at 8B and 14B, and its GSM8K at three sizes

The grouped form serves all three sizes since 2026-11-04, and its GSM8K matches the expanded form's at each.

**GSM8K at 4B.** The grouped config scores 81.96 % (1,081 of 1,319) against 82.49 % for the expanded one, -0.53 pp
[-1.07 ; +0.00], McNemar p = 0.092, 10 discordant problems against it and 3 for it (*measured*,
[gsm8k-grouped](mesures/gsm8k-grouped-2026-11-04.txt)). Rule G1 holds, so the GSM8K half of the 2026-11-02 debt is
settled. The interval touches zero and leans against the grouped form.

**8B and 14B.** The grouped form keeps paired WikiText-2 perplexity inside ±0.12 % on both sealed files. By decode it
reads -0.0048 % [-0.0117 ; +0.0021] at 8B and +0.0023 % [-0.0062 ; +0.0109] at 14B; by prefill it is bit for bit
(*measured*, [gqa-8b](mesures/gqa-8b-2026-11-04.txt), [gqa-14b](mesures/gqa-14b-2026-11-04.txt)). At 8,192 it decodes
×2.156 and ×2.140 faster. A light MMLU of 285 questions picks the same answer on every question under both configs:
65.55 % at 8B, 74.13 % at 14B (*measured*, [served-grouped-8b](mesures/served-grouped-8b-2026-11-04.txt),
[served-grouped-14b](mesures/served-grouped-14b-2026-11-04.txt)). The operator granted the T8 at both sizes the same
day. The served doors read 105.8 and 62.5 tok/s against 98.3 and 58.6 for the expanded configs, with the same
256-token texts. They replace the 95.0 and 57.2 tok/s of 2026-09-25, measured before the trims.

**GSM8K at 8B and 14B**, run in lot 1 that evening: 88.55 % against 88.63 %, -0.08 pp [-0.61 ; +0.46], and 91.96 %
against 92.04 %, -0.08 pp [-0.22 ; +0.07], both p = 1.000 (*measured*,
[gsm8k-grouped-8b](mesures/gsm8k-grouped-8b-2026-11-04.txt),
[gsm8k-grouped-14b](mesures/gsm8k-grouped-14b-2026-11-04.txt)).

## 2026-11-04 and 05. A split-KV attention kernel, served from position 1,280

On the morning of 2026-11-05 the served 4B took its own decode-attention kernel from position 1,280, with the grouped
arithmetic below. 4E replaced that config the same afternoon.

**First readings.** The kernel returns the CPU replay's bits on every call checked. It reads the cache at η 0.406 of
864 GB/s at 8,192, where FlashInfer's decode kernel reads 0.810 on the same card (*measured*,
[attn-bench](mesures/attn-bench-2026-11-04.txt), [fi-decode-anchor](mesures/fi-decode-anchor-2026-11-04.txt)). In
the served 4B it gave 95.8 tok/s against 78.0 at 8,192 and ×0.93 after a 5-token prompt. A revised fold raised η to
0.545 and the 8,192 reading to 104.2 against 77.7, and left the short loss at ×0.9408 (*measured*,
[lot1](mesures/lot1-4b-2026-11-04.txt)). Its T8 control did not run: its condition at 5 tokens failed.

**The threshold.** Rows below position 1,280 now take the grouped arithmetic, bit for bit. The kernel config reads
134.7 against 135.0 tok/s after 5 tokens with the same tokens, and 104.0 against 77.5 at 8,192, ×1.3419 (*measured*,
[attn-t8-r2](mesures/attn-t8-r2-2026-11-04.txt)). Paired perplexity on the positions the kernel takes reads -0.0013 %
[-0.0074 ; +0.0047] at 4,096 and +0.0001 % [-0.0076 ; +0.0077] at 8,192. The operator granted that T8 on 2026-11-05,
and `configs/qwen3-4b-tetra-e4-kernel-from1280.json` became the 4B's served config that morning. Its door read 133.7
tok/s (*measured*, [served-4e](mesures/served-4e-2026-11-05.txt)).

**Below the threshold.** With every decode row on the kernel, paired perplexity reads +0.0318 % [-0.0151 ; +0.0786] on
32 windows of 1,280 and +0.0018 % [-0.0053 ; +0.0088] on 12 windows of 4,096 (*measured*,
[attn-t8-below-4b](mesures/attn-t8-below-4b-2026-11-05.txt)). The point at 1,280 missed its prediction. The operator
extended the T8 below 1,280 at 4B only, the licence 4E needs for a short prompt. No task score exists past 1,280,
because GSM8K never reaches that position.

**Beside it.** Lot 1's token-boundary gestures read ×1.0120 [1.0082-1.0128] together with the same tokens, and none
is served under its prereg's rules (lot1). `tv_tetra48_seg` returned the separate launches' bits on 72 of 72 groups
on the card ([seg-tetra](mesures/seg-tetra-2026-11-04.txt)). One more row on the batched path costs 3.93 ms at position
0 ([tk-sweep](mesures/tk-sweep-4b-2026-11-04.txt)).

## 2026-11-04 and 05. The persistent kernel 4E serves the 4B at 178.0 tok/s

The 4B decodes one token a cooperative launch since 2026-11-05. Its door reads 178.0 tok/s, against 133.3 for the
grouped config of 2026-11-02 (*measured*, [served-v4](mesures/served-v4-2026-11-05.txt),
[served-grouped](mesures/served-grouped-2026-11-02.txt)). The operator's target was 300.

**Route P.** One launch over the 4B's 252 matrices is bit-exact and takes 2.394 ms, against 3.009 for the 144 fused
launches, streaming 410 GB/s (*measured*, [pers-l1](mesures/pers-l1-2026-11-04.txt)). Rule H projected 222 to 258
tok/s for 4E from that rate (*estimated*). The rate came from a bench at 32 warps a SM, and 4E runs 16
([revue-debit](archive/revue-debit-2026-11-05.md) §6).

**First 4E readings.** The first was void: a timing round decoded different tokens
([pers-4e](mesures/pers-4e-2026-11-05.txt)). A stale argmax key was the cause (`3e186a0`). The retry decoded the same
tokens at ×0.993 of the eager path ([pers-4e-r2](mesures/pers-4e-r2-2026-11-05.txt)). Phase stamps then showed 4E's
own attention phase taking 2,355 µs of a short token and 72 % of a token at 8,192
([pers-4e-r3](mesures/pers-4e-r3-2026-11-05.txt)).

**v2 and v3.** v2 put attention on the split-KV kernel's mapping and prefetched in the row loop. It reads 178.7
against 132.1 tok/s at 5 tokens, ×1.353, and 131.8 against 103.5 at 8,192, ×1.273, same tokens (*measured*,
[pers-4e-v2](mesures/pers-4e-v2-2026-11-05.txt)). v3 read 179.2 and 135.4
([pers-4e-v3](mesures/pers-4e-v3-2026-11-05.txt)). Alone, v2's row loop streams 379 GB/s; inside 4E the same rows move
about 260 (*measured* and *computed*, [pers-rowloop](mesures/pers-rowloop-2026-11-05.txt)). The served door under the
v3 config read 169.0 tok/s against 133.7 for the served kernel config, with the same tokens at every length and 40 of
50 GSM8K pilot problems right under both (*measured*, [served-4e](mesures/served-4e-2026-11-05.txt)).

**The shaker, and v4 served.** One job timed v3, v4 and v5 with inner stamps. v4 over v3 reads ×1.060 [1.059-1.062]
at 5 tokens, 189.8 tok/s in the measurement form. v5 adds ×1.001 and stays a measurement, refused by name in a config
(*measured*, [shaker-4e](mesures/shaker-4e-2026-11-05.txt)). The operator served v4 on 2026-11-05 through
`configs/qwen3-4b-tetra-e4-4e-v4.json`. Its door reads 178.0 [178.0-178.3] tok/s in 1.38 GB. Its sweep reads 180.8,
169.5, 162.1 and 139.5 at 5, 2,048, 4,096 and 8,192, with the first token at 35.04 s at 8,192 (*measured*,
[served-v4](mesures/served-v4-2026-11-05.txt)). Its text equals v3's everywhere, and every prediction landed. No full
task census has run under 4E, and the 8B and 14B have never run it.

**v6.** Folding ln1, ln2 and the MLP down input into one round trip a thread gives 212.6 tok/s against 190.2 for v4,
×1.118 [1.117-1.118], and 152.0 against 138.9 at 8,192, same tokens (*measured*,
[pers-4e-v6](mesures/pers-4e-v6-2026-11-05.txt)). The down input fell from 796.0 to 254.6 µs a token and missed its
200 µs gate, so by its prereg v6 is not proposed.

The card work of 2026-11-04 and 05 took 25 jobs and $21.27. The registry reads $273.30 over 262 priced rows of 267
(*computed*, `docs/data/jobs.csv`).

## 2026-11-05 and 06. The Metal night: the sealed 4B fused on the Mac, then MLX

The sealed 4B decodes fused on the M3 Max at 52.07 tok/s with its one retained row-loop port, against 7.81 for the
dense reconstruction, with the same 256 tokens (*measured*, M2 of [metal-nuit](mesures/metal-nuit-2026-11-06.txt)).
That ratio is raw: the dense arm copies its f16 head table every token, and Metal has no same-head arm. Everything ran
locally at $0, and nothing is served on Metal.

**The int4 wall.** The fused Metal path was refused at load, because 12 int4 `down_proj` records exceed d_in 8,192.
They now route to a tiled int4 kernel at 2,048 columns a tile, and the served Metal kernels keep their bytes. All 27
mutants of the new kernels and host code were killed before the stamp.

**Attention forms.** On Metal the grouped form returned the expanded form's logits bit for bit on 49,140 decode steps
over 12 windows of 4,096 (*measured*, M5). It decodes ×1.750 faster at 2,048 and ×2.380 at 4,096 (M4). The Metal port
of the split-KV kernel reads ×0.864 after 5 tokens and a wash at 2,048 and 4,096, with paired perplexity +0.0051 % in
its T8 (M6). The Metal door still refuses both forms. Two NOT SERVED configs wait for the operator.

**Prefill.** Two prefill kernels cut the first token of a 4,096-token prompt from 59.73 s to 37.24 s, then from 34.56 s
to 31.53 s, with the same tokens (*measured*, M9 and M10). The two steps chain to about ×1.74 (*computed*). A decode
token is GPU-bound: the host takes 5.43 ms of 15.18 (M12).

**MLX.** mlx-lm's Qwen3-4B 4-bit decodes 123.27 tok/s against our 65.49 after a 5-token prompt (M14). The operator
chose MLX as the Mac's engine on 2026-11-06. A prototype runs our Tetra kernel inside mlx-lm's Qwen3. It decodes 93.92
tok/s after 5 tokens and 70.26 at 4,096, and reads a 4,096-token prompt in 4.11 s at a 3.20 GB peak (*measured*, M16).
mlx-lm reads 129.45, 98.38 and 3.96 s at 3.67 GB, at about 4.5 b/param against our 2.7. The MLX path is not bit-exact
with the Rust engine. On the 5-token house prompt its 256 tokens differ from the Rust engine's in a degenerate
repetition (M15). No perplexity has been read through it.

## 2026-11-07. 4E v6 written as a config for the 4B

Until 2026-11-07 the living state read 4E v6 as a measurement against its missed gate. Its lever left the MLP down
input at 254.6 µs against a prereg gate of 200, so by that prereg's rule v6 was not proposed for serving
([pers-4e-v6](mesures/pers-4e-v6-2026-11-05.txt)). On 2026-11-07 the operator gave the go to implement v6 on the 4B
regardless. `configs/qwen3-4b-tetra-e4-4e-v6.json` is the v4 config with `"rows": "v6"`, and `served.rs` accepts it.
v4 stays served until the door of `ops/jobs/served-v6.sh` reads.

The door read the same day for $0.41 (job 6aeeea70, 825 s of card). It gives 197.2 tok/s against 178.0 for v4, and
150.9 against 139.5 at 8,192, with v4's tokens at the door and every length and v4's 50 pilot completions
([served-v6](mesures/served-v6-2026-11-07.txt)). Every prediction held. Serving it is the operator's call.

## 2026-11-07. plan-300's step 1: no row lever

`docs/plan-300.md` was written on 2026-11-07 with 300 tok/s at the door reachable at the bit on its high bound, 306 to
322 tok/s, if a row lever existed. Step 1 ran the same day on the operator's go (job 6aef03fa, $0.25). No arm on the
Tetra row loop reached the ×1.15 bar; the best, a 128-bit tile layout, read ×1.002 over v2. By the prereg's rule B,
300 at the bit is out on every bound the plan anchors. The int4 tile layout read ×1.338 over 4E's int4 row and is a
lever; no counter beat the grid barrier by 0.3 µs ([step1-micro](mesures/step1-micro-2026-11-07.txt)). 4E v7 (K2) and
v8 (K3a) are coded and bit-exact on the host, not run.

## 2026-11-07. plan-300's step 2: v8 runs, v7 does not load

Step 2 ran the same day on the operator's go (job 6aef3f69, $0.22). v8, v7's staged constants plus a three-stage
cp.async ring in attention, kept the eager tokens and read ×1.076 over v6 at 5 prompt tokens and ×1.025 at 8,192,
227.9 against 211.8 tok/s in the measurement form. v7 alone did not install at 512 threads under the card's ptxas.
K2's gate, read on v8, held: the down input fell from 255 to 150 µs. K3a's gate failed: attention's slowest CTA over
mean reads 4.40, and the job spread is what remains. v8 stays a measurement
([step2-4e](mesures/step2-4e-2026-11-07.txt)).

## 2026-11-07. plan-300's step 3: the int4 tiles hold in situ, the route stops short of 300 at the bit

Step 3 ran the same day on the operator's go (job 6aef51d3, $0.28). v9, v8 with the int4 rows on step 1's tiled
words, kept the eager tokens and read ×1.035 over v8 and ×1.118 over v6 at 5 prompt tokens, 238.6 tok/s in the
measurement form, about 220 at the door (estimated). v6 under v8's shared memory read ×1.000: v8's slower rows on its
stamps were its stamp symbol's spill. The leads left at the bit give about 235 to 258 tok/s at the door (estimated);
300 needs speculation or fewer bytes ([step3-4e](mesures/step3-4e-2026-11-07.txt)).

## 2026-11-07. 4E v9 with one copy of the int4 bytes, the 8B and the 14B named out

The operator asked for v9 on main at 4B, 8B and 14B, with one copy of the int4 bytes. Step 3's measurement form had
held them twice: the served words for the eager path, a tiled copy for 4E, 0.385 GB more on the 4B. Under a config
whose rows are `v9` the loader now tiles the words on the host and uploads them once. The eager path reads them
through `tv_q4_ht` / `tv_q4_hht`, which keep every product and its order; only the addresses move. On the host they
return the served readers' bytes at every int4 width of the three sealed files, and 9 mutants of the tiled reader die.
Each load checks the tiled reader on the card against the served one on a file-order copy, then frees the copy. The
file and its b/param do not move. `configs/qwen3-4b-tetra-e4-4e-v9.json` is written; its door job,
`ops/jobs/served-v9.sh`, is prepared and not run.

4E did not hold on the other two sealed files at first. The 8B holds `o_proj` in Tetra and an untied head; the 14B fits
v9's shared memory (96,064 B of 101,376) and its int4 down rows, but its head is untied too. The operator asked the
same evening for all three sizes. 4E gained the head's own pointers and a Tetra o phase, the MLP's Tetra down at the
context's width; on the host the token loop with both equals the served chain for v4, v6, v8 and v9. The 8B and 14B
v9 configs and their doors, which also read the kernel form's perplexity band against the grouped form, are ready. While wiring this, a test of the v6 branch named `llvq_cuda` without the macOS-or-cuda gate
of pjmalandrino/llvq#12; it would have broken the Linux CI at the merge, and it carries the gate now.
`ops/check-linux-cuda.sh` type-checks the cuda half of `llvq-llm` on the Mac, which no tool did before.

## 2026-11-07. v9 served at 4B, 8B and 14B

The three doors ran the same evening on one image, for $2.65 (jobs 6aef7864, 6aef7ae2, 6aef7ae4). Every gate held:
4E returned the eager path's tokens at every length at each size, the 4B kept the v6 config's text and held the int4
words once (1.980 GB under v9 and under v6), and the kernel form from position 0 stayed inside the perplexity band
against the grouped form at 8B and 14B. At the door v9 reads 221.5, 142.5 and 86.3 tok/s against 197.4 for v6 and
105.9 and 62.8 for the grouped configs, in the same jobs ([served-v9](mesures/served-v9-2026-11-07.txt),
[-8b](mesures/served-v9-8b-2026-11-07.txt), [-14b](mesures/served-v9-14b-2026-11-07.txt)). On the operator's message
the v9 configs became the served ones at all three sizes. Before, the 4B served v4 at 178.0 tok/s and the 8B and 14B
their grouped configs at 105.8 and 62.5.

## 2026-11-07. The MLX door, on the operator's ruling of a tolerance on Metal

The operator ruled open decision 1 of the Metal plan on 2026-11-07: « Sur métal, on a validé mlx donc implem le
aussi ». Until then the plan recorded no ruling on tolerance against bit for bit on Metal, and the M15 prereg had
written "served under the M6 tolerance" as if it were ruled.

The prototype became a door. `ops/mlx_tetra/serve.py` reads `configs/mlx/qwen3-4b-tetra-e4-mlx.json` and refuses by
name every value it does not carry, the Rust keys, any other object, another mlx or mlx-lm, and any `LLVQ_*`
variable. `check.py` gained a reference outside MLX, the `llvq-tetra` decoder that matches Rust bit for bit, and on
the mini fixture a whole forward pass against `transformers`. Before, it compared the MLX kernels only with each
other, so a defect in the shared shaders could pass it. A first mutation run killed 22 of 23 mutants (*measured*). The survivor
gave k the gains of q in the stacked dispatch, invisible on a fixture whose records share their centroids; the check
now scales k's gains apart, and the second run killed 23 of 23 (*measured*, [mlx-door](mesures/mlx-door-2026-11-07.txt)).

The T8 reading ran the same morning on the operator's go, 16.5 minutes, $0. The pooled perplexity read +0.0078 % by
decode and +0.0133 % by prefill against the Rust Metal path, but windows 6 and 7 fell outside +-0.12 % by both paths,
at +0.27 % and -0.13 % (*measured*, [mlx-t8](mesures/mlx-t8-2026-11-07.txt)). By its prereg the door is not served. The same two
windows move by about 0.2 % between two Rust engines, so the gate itself went back to the operator.

The operator chose to keep MLX under a gate on the paired interval, stamped before a reading of windows 13 to 24,
which the first reading had not seen. Against the Rust dense reconstruction in f16 on Metal, the door read
-0.0103 % [-0.0847 ; +0.0642] by decode and -0.0099 % [-0.0842 ; +0.0644] by prefill, inside +-0.12 %
(*measured*, [mlx-pooled](mesures/mlx-pooled-2026-11-07.txt)). The MLX door has served the 4B on the Mac since that reading.

Both readings ran `configs/mlx/qwen3-4b-tetra-e4-mlx.json` at sha256 `d7bd5b5c…`, whose `note`, printed at every
launch, named the per-window gate that failed. A review before the merge rewrote the note alone to name the paired
gate that passed: sha256 `8542b7f9…`, every key the door reads unchanged. The same review moved every argument check
of `serve.py` before the model loads, including the reference file of a reading, and added four refusals (26 of 26
mutants killed, *measured*,
[mlx-door](mesures/mlx-door-2026-11-07.txt)).

## 2026-11-06 and 07. The `llvq` runtime, and a faster CI

`llvq-runtime` came to main (pjmalandrino/llvq#10). The `llvq` binary pulls the three sealed files against pinned
digests and serves them with Ollama's and OpenAI's routes, an OpenAPI document and a chat page. Since
pjmalandrino/llvq#15 it loads the v9 configs on CUDA, greedy only; on Metal it runs the expanded config. CI runs four
jobs in parallel in about 8 minutes, tests under a `ci` profile without LTO (pjmalandrino/llvq#12, #13).

## 2026-11-07. The documentation made light

The four HTML courses (`cours-comprendre-llvq`, `cours-tetra`, `cours-layouts-runtime`, `architecture-c4`) were
replaced by one Markdown document, `docs/how-it-works.md`. Removed with them: the two 27B plans of 2026-09-28, never
adopted; `plan-debit-noyau.md`, whose open leads `plan-300.md` and `ROADMAP.md` now carry; `modele-erreur.md`
(2026-09-15), `inference-cost-reduction-2026.md` (July 2026) and `runbook-rownorms-2026-09-22.md`. `ETAT.md`,
`ROADMAP.md`, `METHODE.md`, `STYLE.md`, `README.md` and `CLAUDE.md` were rewritten shorter on the state of the day.
`AGENTS.md`, a stale copy of `CLAUDE.md`, now points to it.
On the operator's go, 31 entries of `docs/archive/` that nothing outside the archive cites were removed: hand-overs,
drafts, posts and plans of July to November, 33 files and 6,765 lines.

## 2026-11-07. The runtime audit: eight bugs fixed, the text work 350 times cheaper at 8k

The audit of `llvq-runtime` fixed eight bugs, each with a test that failed first, and killed 12 of 12 mutants
([runtime-audit-2026-11](runtime-audit-2026-11.md)). A busy model stopped or deleted stayed in memory out of the cap,
and a second copy could load beside it. A request abandoned in the queue cut the live conversation's cache. Two pulls
of one file could corrupt it, and `llvq pull --from` hard-linked a source that a re-seal could change after its check.
The engine decoded the whole answer at every token, 679 µs a token at 7,936 tokens; the incremental decode takes 1.9 µs
for the same text (*measured*, [runtime-overhead](mesures/runtime-overhead-2026-11-07.txt)).

## 2026-11-07. A CPU backend for the runtime, in place of the dense reconstruction

Asked the same day whether a laptop without a dedicated GPU runs the models. Until then such a machine took
`sealed::load` on the CPU, which rebuilds every projection as f16. Measured for the first time on the 4B: 0.71 tok/s
in a 10.6 GB peak, candle's f16 matvec on one core (*measured*, [cpu-tetra](mesures/cpu-tetra-2026-11-07.txt)).

`llvq-llm` gained `tetra_cpu.rs` and `fused_cpu.rs`. The Tetra word is decoded through three lookups in a 128 KiB
table built from `llvq_search::tetra`'s public objects, not from the GPU kernels, and the activation is put in trio
order once a call. NEON on aarch64, AVX2 + FMA on x86_64, scalar otherwise, rows spread over a rayon pool of
`LLVQ_THREADS`. The int4 records and the int4 embedding are read the same way. `served::load_resolved` sends
`Device::Cpu` there in every build, and the runtime's `Backend::Dense` became `Backend::Cpu`, with a `cpu` config
per entry of `library.json`. Its tests hold the matvec within 2e-6 of `decode_matrix`'s product; 10 of 10 mutants
killed.

At f16 the first reading moved one 4,096-token window by -0.47 % of perplexity against the dense f16, past every
gap between two Rust engines. The same window at f32 read -0.0017 % against the dense f32: the matvec was right, and
candle's CPU f16 arithmetic around it was not. The CPU path runs at f32, which also decodes faster there: 8.6 tok/s at
12 threads and 5.1 at 4, in 1.86 GB, under the bench lock the Mac's sessions share, and -0.0021 % [-0.0022 ; -0.0019] of the dense f32 over 12 windows
(*measured*). Nothing ran on x86, and Windows was never built.

## 2026-11-07. A batching branch: the batched decode of the 4B and its tensor-core kernel

The operator opened a batching axis on 2026-11-07. AWQ in vLLM was measured first at B = 1 to 32 on the L40S: 203.0
to 5,128.7 tok/s aggregate, 541.9 to 427.9 GB/s (*measured*, [batch-awq](mesures/batch-awq-2026-11-07.txt), $0.08).

The branch added a batched step (B sequences, one cache slot each, one row each a step), a batched attention that is
the served kernel's body with one sequence per grid z, and `tv_batch_mma.cu`: Tetra blocks and int4 nibbles decoded
once into shared memory as exact integers, multiplied on the tensor cores, the rotated activation in two f16 halves.
Host probes held the kernel to a double reference (16 of 16 mutants killed) and the attention to the one-row bits (5
of 5). One job read both arms ($0.48): the existing multi-row path plateaus at 231.9 tok/s, the tensor-core kernel
reaches 1,256.5 at B = 32, both with the batch-1 tokens on every row (*measured*,
[batch-tetra](mesures/batch-tetra-2026-11-07.txt)). The gate passed. The kernel's step costs 15.6 ms at B = 1 against
AWQ's 4.9 in vLLM, which leaves Tetra below AWQ in aggregate: 1,256.5 tok/s against 5,128.7 at B = 32, 54.2 GB/s
against 427.9 (*measured*, same journal).

## 2026-11-08. Batching for the L40S: a staged GEMM, B to 128, continuous batching in the runtime

The operator made batching the project's priority on 2026-11-08 ("régler le batch pour défoncer la L40S"). The first
kernel read each weight row's block from global memory one lane a row, with no prefetch. `tv_batch_gemm.cu` stages
the words of a K chunk in shared memory two chunks ahead, folds every scale into f16 weights, runs one MMA pass, takes
up to 128 rows, and launches q, k, v and gate, up as one launch each (17 of 17 mutants killed on the host). The
attention gained a slot-indexed entry, and `llvq serve` a pool of slots under `LLVQ_BATCH`: a request joins a free
slot and leaves without stopping the others.

Two jobs ($1.48 of a $5 envelope) read the gate and the bench at three sizes. The GEMM is x1.67 to x1.81 the first
kernel, keeps every door row equal to batch 1 and perplexity within +-0.0053 %, and scores 40/50 on the GSM8K pilot.
It stays about two times below AWQ in aggregate at every size and B: 3,996.7 against 10,146.2 tok/s on the 4B at
B = 128 (*measured*, [batch-l40s](mesures/batch-l40s-2026-11-08.txt)). The 4B step costs 9.2 ms at B = 1, about 5 ms
of it eager launches, and grows 0.2 ms a row against AWQ's 0.06.

Three more jobs the same day ($1.99; branch $3.47 of $5). The activation in f16 and 128-row tiles gained 12 to 41 % at
B = 128 ([batch-l40s-v2](mesures/batch-l40s-v2-2026-11-08.txt)). The operator then asked for a lone request on 4E and
for two CTAs a SM. The GEMM learned to read 4E v9's tiled int4 words, so the served v9 configs carry the batch: alone,
a request decodes at 224.4 / 142.4 / 88.1 tok/s on the 4B / 8B / 14B, against 106 / 74 / 44 on the GEMM
([batch-l40s-v3](mesures/batch-l40s-v3-2026-11-08.txt)). Two CTAs a SM lost 5 to 17 % and the tiled order about 1 %,
read apart in one job ([batch-l40s-v4](mesures/batch-l40s-v4-2026-11-08.txt)); the occupancy lead is closed.

## 2026-11-07. Speculative decoding with the 0.6B: the bits hold, the speed does not

- Operator's go: test the speculative decode with the 0.6B. Qwen3-0.6B sealed in Tetra on the Mac: 0.252 GB,
  3.099 b/param, perplexity 40.30 against 18.93 for its f16 checkpoint ([draft-0p6b](mesures/draft-0p6b-2026-11-07.txt)).
  `seal` no longer carries a head the model ties to its embedding.
- `pers_4ev.cu`, 4E's verify pass: up to 4 rows of the decode in one launch, each row the served chain's bits on the
  host (11 mutants killed). `speculative.rs`: greedy acceptance, both caches rewound. `bin/specrun`, the gate.
- On the L40S ([spec-gate](mesures/spec-gate-2026-11-07.txt), $2.37 with a first run void at the drafter's load):
  every speculative arm made the greedy tokens at the three sizes, four prompts, k = 1 to 3, and on the 50 GSM8K
  pilot problems. Decode at the best k, x0.595 (4B), x0.629 (8B), x0.625 (14B) of greedy; +0.24 to +0.27 GB on the
  card. A 2-row verify pass costs 1.95 to 2.25 greedy tokens (it spills, runs the prologues and attention per row),
  the drafter 2.5 ms a launch. Not proposed for serving.

## 2026-11-08. The llama.cpp duel: IQ2_S at our bits, three sizes, one L40S

- Prereg stamped before the first job; four deviations, each written before the run it touched: our side on the
  batching Space (D1), run 1 stopped at its first bench by a VRAM line in the JSON (D2), a variable that never reached
  the retry (D3), and a `llama-server` slot starved at its default batch, reproduced on the Mac (D4).
- llama.cpp's nearest rung to our bits is IQ2_S at all three sizes. Against it Tetra wins perplexity and MMLU at
  every size (+9.08, +4.13, +2.89 points) and GSM8K at 4B and 8B; the 14B GSM8K is not separated. IQ2_S decodes 33.5
  to 63.9 tok/s faster after 5 tokens, and wins peak memory everywhere but the 4B after 5 tokens. unsloth's
  UD-IQ2_XXS loops under greedy decoding at 4B (9.17 GSM8K). $17.55
  ([duel-iq2](mesures/duel-iq2-2026-11-08.txt)).

## 2026-11-08. The prefill's card memory at 8,192 tokens: three score tensors, cut to one bit for bit

- The duel against llama.cpp IQ2_S measured 11.48 / 12.66 / 17.09 GB of card memory after an 8,192-token prompt at
  4B / 8B / 14B, against 3.52 / 4.71 / 6.90. The excess was the grouped prefill keeping three f16 score tensors alive
  (6.44 GB at 4B, *computed*), and the stream-ordered pool keeping the first chunk's under the second (*estimated*).
  That model lands on the three measures ([pic-vram-8k](mesures/pic-vram-8k-2026-11-08.txt)).
- The served path now writes the masked softmax back in place, builds the causal mask in f16, syncs the stream
  before each prefill chunk and after each cache growth, and frees the attention's locals before the MLP. The same
  logits bit for bit on the host and on Metal at the real 4B shape, 56.65 to 14.79 GB there (*measured*). On the
  L40S ($2.04): 5.95 / 7.39 / 10.54 GB, inside the computed 5.65 / 7.09 / 10.08 +-0.5, and the logits of the in-place
  softmax equal the whole tensor's (*measured*).
- `"prefill_attention": "kernel"`, NOT SERVED, sends the prompt rows to the decode-attention kernel: no score tensor.
  On the card 4.77 / 7.15 / 9.30 GB against 3.67 / 5.20 / 7.81 computed, 1.14 to 1.21 times slower to the first
  token, its logits the same in chunks of 512 and of 4,096. Not proposed; the excess is not traced.

## 2026-11-08. What the format's maths can buy in throughput

A study at $0 ([`recherche-debit-maths.md`](recherche-debit-maths.md)). The eager Tetra loop's time is linear in its
SASS count a block on the four F1 floor arms, within 2.5 % (*computed*, [sass-tetra-int8](mesures/sass-tetra-int8-2026-11-08.txt)).
Rows at DRAM speed would cap the doors at 278, 196 and 121 tok/s (*estimated*). The int8 activation with `dp4a` takes
the block from 237 to 152 instructions (*computed*), projected 248, 168 and 103 tok/s on the arithmetic (*estimated*),
not at the bit. Two exact levers give 234, 151 and 90 at most. Nothing ran on a card.

## 2026-11-08. Second pass on the throughput study

The first pass gave in-situ Tetra rows the eager loop's instruction share, 64.3 %, which the stream floor forbids:
bounded by the bytes at 671 to 864 GB/s the share is 36 to 51 % at 4B ([sass-tetra-lean](mesures/sass-tetra-lean-2026-11-08.txt)).
The int8 lever drops from 248 / 168 / 103 to 235 / 154 / 94 tok/s at the central figure, and the decode-free ceilings
from 278 / 196 / 121 to 260 / 174 / 105 (*estimated*). New: the word relabeled at load with the Golay patterns by
linearity (237 to 207 instructions, exact), and an int16 dot through `dp2a` (145, rounding 2.0e-5). The best lever,
both with lane rotation, projects 239 / 157 / 95. Turyn, hexacode, Walsh-Hadamard, table-of-dots and sublattice
decodes are closed by computation.

## 2026-11-08. Breaking the throughput ceiling: the budget of a token

Section 11 of [`recherche-debit-maths.md`](recherche-debit-maths.md). At batch 1 the hard limit is the weight bytes,
628 / 359 / 188 tok/s at 864 GB/s; the rest of the 4B's 4.51 ms door is implementation. The single-token floor of
this engine is about 370 / 222 / 124 tok/s (*estimated*). Past it, only multi-token verification: with B1's integer
dot shared across rows and a one-layer drafter, 454 / 288 / 171 at α = 0.7 (*estimated*), gated on a 2-row verify
under 1.15 greedy tokens (spec-gate measured 1.95). The sealed 4B's Tetra words carry 47.4 bits of entropy of 48
(*computed*, `bin/tetraentropy`): lossless coding above Tetra is closed, and so is self-speculation from the lattice.

## 2026-11-08. The integer-dot verify rows on the card: between the gates

[spec-micro](mesures/spec-micro-2026-11-08.txt), $0.48 over two runs, the first nul on a wiring panic. An extra verify
row with B1's integer dot costs 0.187 of 4E's Tetra row, against 0.381 for a second f32 row (*measured*): BETWEEN the
prereg's 0.15 and 0.26, about 0.34 ms in situ at 4B (*estimated*). The integer dot keeps 91.6 % of the rows identical
to the served ones, the rest one binary16 ulp away. Alone, none of B1's levers clears its bar: i16 x1.143 for x1.15,
lean x1.020, rotation x0.856. Projected doors with a one-layer EAGLE-3 head at α 0.6: 319 / 198 / 121 tok/s; with
prompt lookup at α 0.3 to 0.5: 251-300 / 159-187 / 96-113 (*estimated*, `plan-speculation.md`). Three Apache-2.0
EAGLE-3 heads exist for Qwen3 4B, 8B and 14B, +0.24 / 0.22 / 0.19 b/param in int4 (*computed*). The route goes on only
on the operator's call.

## 2026-11-08. Prompt lookup on the card: the copy-heavy prompts only

[spec-lookup](mesures/spec-lookup-2026-11-08.txt), the 4B alone under the operator's $0.75 cap, $0.49. Prompt lookup
keeps the greedy tokens on six prompts and 50 GSM8K problems. Tokens a verify at k = 3: 2.56 on a code edit and 3.04 on
a retrieval answer (α 0.71 and 0.82), 1.18 to 1.51 on chat, code, summary and GSM8K (α 0.15 to 0.35) (*measured*,
α *computed*). On today's verify the decode stays under greedy except on retrieval (x1.012). With the integer-dot
verify the copy-heavy prompts would reach 395 and 469 tok/s at 4B, free text about greedy's door (*estimated*).

The 8B and 14B the same day ($1.76 of the operator's $2.60): identity at both sizes. Tokens a verify at k = 3 on the
code edit 2.54 and 1.98, on the retrieval answer 3.52 and 2.61, 1.09 to 1.48 on free text (*measured*). Projected with
the integer-dot verify: 241 and 334 tok/s at 8B, 115 and 150 at 14B on those two prompts (*estimated*).

## 2026-11-08 to 11-09. The speculative night: closed on today's verify, for $1.04

The operator's go: finish speculation and its tests within $15. One card job and one Mac bench were enough.

- [eagle-alpha](mesures/eagle-alpha-2026-11-08.txt), $0. The Apache-2.0 head `AngelSlim/Qwen3-4B_eagle3`, on the
  sealed 4B through the MLX door, replayed on the greedy text. α 0.43 to 0.61 on free text, 0.67 to 0.81 on GSM8K and
  copies (*measured* / *computed*). On today's verify it projects x0.72 on chat (*computed*). The conditional card job
  J3 was not run.
- [spec-final](mesures/spec-final-2026-11-08.txt), $1.04. Identity at 4B, 8B and 14B on every prompt, phase launch and
  GSM8K completion. An extra verify row costs 0.74 / 0.89 / 0.98 of a 4E token, with 92 to 95 % in qkv, o, gateup and
  down; attention and RoPE take under 0.5 % (*measured*). Prompt lookup with no-draft rounds on 4E and a trigram probe
  policy reads x0.94 / 0.96 / 0.92 / 0.88 of greedy decode on chat, code, summary and GSM8K at 4B, x1.108 on
  retrieval; the house prompt reaches 250.4 tok/s at the door (*measured*). Rule B is not met: lookup closes.
- B1 was cut for the night: the integer dot changes the logits, so it needs a new served object (4E's single-token
  path and the verify, perplexity and MMLU gates at three sizes), weeks of work, not a test.
- The served decode stays greedy 4E v9. The next lever is the K-row loop, on the operator's go.

## 2026-11-09. Draft trees on the Mac: step A of the tree verify holds, $0

[eagle-tree](mesures/eagle-tree-2026-11-09.txt). The same head and greedy text as eagle-alpha, drafting EAGLE-2 trees
instead of a chain: 16 rows emit 2.28 tokens a pass on chat and 3.15 on GSM8K at 3 head steps, against 1.69 and 2.42
for the chain of 3 (*measured*). A tensor-core verify with each prologue run once a row would cost 1.27 [1.03-1.60]
greedy tokens at 16 rows (*estimated*), and the 4B would decode about 352 tok/s on chat [275-435] (*computed*). The
plan is [`plan-verify-tree.md`](plan-verify-tree.md); its first card job, about $0.30, is drafted and not
timestamped. The int4 head's run was interrupted when the Mac froze and was dropped: a quantized head's acceptance
stays unmeasured.

## 2026-11-09. Tree verify S0: the kernel passes its host gates, $0

[tree-verify-s0-host](mesures/tree-verify-s0-host-2026-11-09.txt). `pers_4et.cu` verifies a tree of up to 32 rows in
one launch: projections on the tensor cores with d_in slices folded in order, prologues once a row, the row's keys in
logical order, the accepted rows' K and V moved in the next launch. On the Mac, through `host_grid.h` and an MMA
modelled from the PTX fragments: rows keep their bits at R = 1 to 32 and under slot permutations, a tree row equals
the root it becomes, R = 1 sits within 1.1e-3 to 3.5e-3 relative RMS of 4E's logits with its argmax, and 10 mutants
of 10 die (*measured*). The host fixture's SiLU table became SiLU itself for the closeness gate. A fold-order mutant
first survived: the units were dealt slice after slice, so the last slice always arrived last; they are now dealt
block after block. Nothing has run on a card; S1 still needs its Rust mirror, loader and bench.

## 2026-11-09. Tree verify S1 on the card: the rows are nearly free, the pass is not; the route stops, $0.12

[verify-tree-s1](mesures/verify-tree-s1-2026-11-09.txt). One L40S job (6af20dab, 4 min billed, registry $307.25), on
the operator's go "Oui lance s1", launched from the session "Tetra décodage et vitesse de sortie". At the chat context
an extra row costs 0.0196 of a 4E token, inside its signed interval, but a one-row pass costs 2.80 4E tokens against a
signed 1.09, c_8 2.92 and c_16 3.09 (*measured*). The prereg's rule reads FAIL (c_16 > 1.60 and c_8 > 1.48): the route
stops. Identity holds and the one-row pass makes 4E's token at 64 of 64 positions. The bench stopped at 4E's stamped
token, which `p4e_phase_report` refuses below two tokens, so the rag context and the phase tables are missing
(deviation 1); a second context can only raise the larger value the rule reads. Where the pass's fixed cost goes is
not measured; the tree symbol's 736 B of local memory a thread and its 3 extra grid waits a layer are suspects by
reading. A rerun with two stamped tokens would locate it, and needs the operator's go.

## 2026-11-10 to 11-11. The tree pass repaired, the speculative loop set aside, the chain prefill read in place; nothing served changes, $13.96

On the operator's go of 2026-11-09 and its $25 cap: 27 card jobs, $13.96 of the cap, registry $321.21 (*computed*).
The milestones are in [jalons-debit](mesures/jalons-debit-2026-11-11.txt).

- Tree verify pass, N1 to N11 ([verify-tree-n11](mesures/verify-tree-n11-2026-11-10.txt)). A 16-row pass costs 1.73
  tokens of 4E at the chat context, from 3.07 (*measured*). Identity holds on every arm.
- Speculative loop, SP2 to SP8 ([spec-loop-sp8](mesures/spec-loop-sp8-2026-11-11.txt)). With the DFlash drafter the
  4B decodes 502 tok/s on GSM8K-200 (x2.30), 343 on the house set (x1.56), 242 in chat (x1.09); GSM8K 167 right
  against 166, p = 1 (*measured*). It peaks at 5.41 GB against 2.01 (*measured*,
  [spec-mem-m3](mesures/spec-mem-m3-2026-11-11.txt)), at 4.87 b/param with the f16 drafter (*computed*,
  [spec-memoire](mesures/spec-memoire-2026-11-11.txt)). The operator set it aside as a fast profile; the default stays
  at 2.73 b/param.
- Chain prefill: the prompt as known tokens through the tree pass, reading the served words in place, no copy. First
  token at 1,024 / 4,096 / 8,191 tokens: eager 3.951 / 17.641 / 37.037 s, 16 rows a pass 0.702 / 4.317 / 13.368, 32
  rows 0.449 / 2.720 / 7.679, 32 rows with the full attention tile 0.420 / 2.393 / 6.485 (*measured*,
  [large-prefill](mesures/large-prefill-2026-11-11.txt), [large-prefill-ft](mesures/large-prefill-ft-2026-11-11.txt)).
  The 32-row forms equal the 16-row form bit for bit (argmax, logits, K and V); paired perplexity of the 16-row form
  +0.0007 % against eager. A bench, not served.
- Refuted or failed: E1, 4E's L2 prefetch removed or moved, x1.003 and x0.978 ([large-4e-e1](mesures/large-4e-e1-2026-11-11.txt));
  D1, one K/V read for 4 rows, x1.302 at 8,191 for a x1.5 gate ([large-prefill-d1](mesures/large-prefill-d1-2026-11-11.txt));
  v9ft, the full tile in 4E, x1.004 at 8,192 for x1.05 ([large-attn-ft-4e](mesures/large-attn-ft-4e-2026-11-11.txt)).
- Nothing served changes: no config, no served module, no Hub file. 4E v9 stays the served decode.

## 2026-11-12. The sealed 4B loses its quality in the MLP; CERVEAU and MODES adopted; nothing served changes, $5.26

[ablation-qualite-4b](mesures/ablation-qualite-4b-2026-11-12.txt). One L40S job (6af550a4, 175.4 min) restored
projection groups of the sealed 4B to f16 from the checkpoint, in eight dense arms on the full MMLU split. It cost
$5.26 against $5.79 estimated (*computed*). Spend under the $25 cap of 2026-11-09 is $19.22, registry $326.47. The
rows of `docs/data/jobs.csv` sum to $326.22, $0.25 under the registry; the journal traces the gap to
[large-prefill-ft](mesures/large-prefill-ft-2026-11-11.txt), not chased.

- The MLP carries the gap. Restored to f16, gate/up recovers +3.38 [+2.75, +4.02] MMLU points, down +2.01 [+1.46,
  +2.54], the whole MLP +4.86 [+4.16, +5.57]; attention recovers +0.73 [+0.16, +1.29], qkv +0.55, o -0.13
  (*measured*). All 252 projections recover +6.72 and sit +0.04 [-0.23, +0.31] under FP16. All exceeds the MLP plus
  attention by +1.14 [+0.43, +1.85] (*computed*). Six controls are green.
- Nine of fourteen signed predictions are in. The five misses are all on attention or additivity: qkv, o and attn
  came in under their intervals, A_attn and S above theirs.
- 4E off the bit is a study, not a measurement:
  [large-4e-hors-poids-etude](mesures/large-4e-hors-poids-etude-2026-11-12.txt). Its best composed set takes the chat
  door from 224 to 241-281 tok/s (*estimated*), under x1.3 (291). Nothing was launched.
- The night of 2026-11-11 ran three rounds of ideation, and every idea ended under its bar (+3.4 MMLU, x1.3 of
  decode). The ideas were judged by estimates, not by a measurement or a verifier. The notes are
  `gains-criteres-*`, `recherche-*`, `innovation-*` and `refutation-k1-*` of 2026-11-11 in [`mesures/`](mesures/),
  with [innovation-tetra-v2-forme](mesures/innovation-tetra-v2-forme-2026-11-11.txt). The study notes
  [innovation-ecart-qualite](mesures/innovation-ecart-qualite-2026-11-12.txt) and
  [innovation-cout-encodage](mesures/innovation-cout-encodage-2026-11-12.txt) followed on 2026-11-12.
- [`CERVEAU.md`](CERVEAU.md) now holds what we believe about the subject, 59 claims each with its standing, and
  [`MODES.md`](MODES.md) the two working modes that replace the night's method. Operator's ruling: a per-model tweak
  and a law drawn from a few points are not ideas. Delegation became a standing rule ([`METHODE.md`](METHODE.md) §8).
- An independent review of the same day added the standing `proved` to `CERVEAU.md` and regraded nine claims
  against the definitions: 13 established, 2 proved, 35 supported, 6 conjecture, 3 refuted. The ablation journal now
  states both readings of the prereg's "interacting" row: to the letter it fires and the next step is global.
- Nothing served changes: no config, no served module, no Hub file.

## 2026-11-12. A research phase opens on decode speed; six speed claims of CERVEAU corrected against their journals

Mandate in [`CERVEAU.md`](CERVEAU.md) O11: decode speed, the sealed files untouchable, three days and $5 of card. The
reading step is [recherche-debit-r0-depot](mesures/recherche-debit-r0-depot-2026-11-12.txt) and
[recherche-debit-r0-litterature](mesures/recherche-debit-r0-litterature-2026-11-12.txt); the framing is
[recherche-debit-r1-cadrage](mesures/recherche-debit-r1-cadrage-2026-11-12.txt). Nothing was measured.

- The reading found six claims that said more than their journals. K2 is the bare encode, not the sealed file. K3's
  A100 ran the eager engine only. K4's ×1.002 is the row loop alone, not a 4E form. K8's +47 % of VRAM is *computed*.
  K9's factor of ten is the grouped form; the kernel form of 4E reaches 0.65 of the band at 4B.
- K10 said that a third of the Tetra rows' time was lost inside 4E, at about 260 GB/s against 379 alone. That was
  4E v2. At v9 gate/up reads 359 to 385 GB/s in the token (*computed* from stamps), so the rows are bound by their
  decode. The anomaly N5 is now the whole token at 297 GB/s against rows at 359 to 648.
- The first card run of the phase, [recherche-debit-banc](mesures/recherche-debit-banc-2026-11-12.txt) (6af5ce28,
  $0.10), fails its fidelity rule on one control of twelve, so it scores no candidate. As a description it measures
  the L40S's bare read at 751 GB/s, the sealed Tetra rows alone at 407, and the same words read with nothing decoded
  at 493 (*measured*). The decode is not what holds the rows; the way their words are read is. Six of ten signed
  predictions missed, all built on the decode-bound framing. The image recipe compiles three crates at a time since
  this run: at two the build no longer fits the Space builder's 30 minutes. Spend under the cap: $19.32 of $25,
  registry $326.57.
- The second card run, [recherche-debit-lecture](mesures/recherche-debit-lecture-2026-11-12.txt) (6af5e9e7, $0.10),
  fails its fidelity rule too, on the served window (394.0 GB/s against [368, 383]), so it kills no hypothesis to the
  letter. It describes: read as a flat stream by 128-bit loads with no side stream, the sealed Tetra words stream
  717 GB/s against 751 for the card and 480 for the served read (*measured*). The row boundary, the load width and
  the side streams each cost about x1.2. Spend under the cap: $19.42 of $25, registry $326.67.
- 2026-11-13, the third card run, [recherche-debit-corps](mesures/recherche-debit-corps-2026-11-13.txt) (6af6f074,
  $0.10), is the first whose fidelity rule passes: the served arm timed twice a round agrees to 0.5 %, and four
  journal controls sit in their windows. Seven whole bodies were scored on the sealed Tetra rows alone. The flat
  body, a thread a run of 8 blocks on aligned 128-bit loads with the row ends after a barrier, reads 470.5 GB/s,
  x1.185 [1.179-1.190] of the served row, inside a bound of 1e-5. The served row with its row end in a second pass
  reads x1.053 [1.050-1.056] bit for bit. A thread a row reads x0.35 to x0.37 (*measured*). No tok/s is
  established. Nine of twelve signed predictions held. Spend under the cap: $19.52 of $25, registry $326.77.
- The fourth card run, [recherche-debit-jeton](mesures/recherche-debit-jeton-2026-11-13.txt) (6af70da3, $0.46),
  put the two bodies in 4E's token as E1 arms and is void for its question: neither arm loads on the card. The
  driver's ptxas gives their timed symbol 8 B of local memory at 128 registers, where the devel nvcc gave 0, and
  the runtime refuses it. The run holds that the rule F1 passes in the token with a floor 0.06 % wide, and v9 at
  225.8 tok/s at 5 tokens (*measured*). The job had no load check first and ran 923 s for nothing more. Spend
  under the cap: $19.98 of $25, registry $327.23.
- The fifth card run, [recherche-debit-charge](mesures/recherche-debit-charge-2026-11-13.txt) (6af73aed, $0.16),
  was the load check of four lighter bodies (v9ep2, v9ep3, v9fl2, v9fl3, green on the Mac) and is void: the check
  compiles seven modules on seven threads, prints only at the end, and was killed by its 5 min timeout with no
  line out. No arm has a verdict. Spend under the cap: $20.14 of $25, registry $327.39.
- The sixth card run, [recherche-debit-charge2](mesures/recherche-debit-charge2-2026-11-14.txt) (6af82af3, $0.42,
  2026-11-14), is the same check with the arms one after the other and each line printed as known. Its gates pass.
  None of the four lighter bodies loads: each is refused for 8 B of local memory at 128 registers, as v9ep and
  v9fl, and v9 loads (*measured*). Shedding live values from the bodies did not move the local memory by a byte.
  The token measurement is not launched. Spend under the cap: $20.56 of $25, registry $327.81.
- The seventh card run, [recherche-debit-sondes](mesures/recherche-debit-sondes-2026-11-14.txt) (6af837d1, $0.27),
  compiles five load probes, the endpass body on one call site each. One site brings the 8 B: gate/up. The body on
  q/k, on the Tetra down or on the Tetra o alone loads at 0 B, and so does the inserted text alone (*measured*).
  Nothing is timed. Spend under the cap: $20.83 of $25, registry $328.08.
- The eighth card run, [recherche-debit-jeton3](mesures/recherche-debit-jeton3-2026-11-14.txt) (6af85b14, $0.32),
  checks three arms that leave the one-call gate/up site out: flat and endpass with gate/up in two calls, and flat
  with v9's own gate/up. None loads, each refused for the same 8 B at 128 registers (*measured*). The job stops
  after the check. Flat on q/k, down and o is refused even with v9's gate/up, so gate/up is not the only way to the
  8 B. Nothing is timed. Spend under the cap: $21.15 of $25, registry $328.40.
- The operator closed the phase on 2026-11-14, on a ceiling ([`CERVEAU.md`](CERVEAU.md) O11). No tok/s was gained
  and no candidate was timed in 4E's token. The gain on rows alone stands. Phase spend: $1.93 of $5. The registry
  figures above are this branch's; with the quality phase's rows the registry sums to $341.64 (*computed*).

## 2026-11-13 to 11-14. A research phase on quality opens and closes on a dead hypothesis; MODES allows two phases on two axes; nothing served changes, $13.49

The operator signed the mandate of a research phase on model quality, O12 of [`CERVEAU.md`](CERVEAU.md). It started
from the anomaly N1 and ran beside the phase on decode speed (O11), on five days and $10 of card under a cap of its
own, raised to $15. It closed the next day: judging gate/up on the final output, in its one-sided form, did not beat
the layer objective on the 4B. The bullets below are in the order things happened.

- [`MODES.md`](MODES.md) said until this day: "At most one research phase and one development phase run at a time:
  one card budget, one work machine." The operator replaced it. Two research phases now run together when each
  mandate carries its own card budget, the second loads no model on the work machine, and the two edit no file in
  common but `CERVEAU.md`.
- R0 of the phase is done the same day, by reading only: what the repository knows
  ([recherche-qualite-r0-depot](mesures/recherche-qualite-r0-depot-2026-11-13.txt)) and what is published
  ([recherche-qualite-r0-litterature](mesures/recherche-qualite-r0-litterature-2026-11-13.txt)). N1's Gaussian arm
  is noise on the four option logits of a dump, not on weights, and its replay on the sealed 4B needs dumps the
  repository holds. No published study answers N1 or N2. Eight claims of `CERVEAU.md` gained scope notes.
- R1's first measurement ran the same day under a stamped prereg (sha256 3323f313), on dumps, with no model:
  [recherche-qualite-n1](mesures/recherche-qualite-n1-2026-11-13.txt). N1 holds on the sealed 4B: 63.37 measured
  against 64.65 predicted by Gaussian noise of the same amplitude on the four option logits, −1.27 [−1.89, −0.65]
  (*computed* on *measured* dumps). The amplitude alone predicts 5.49 of the 6.77 points to FP16. AWQ 4B reads −0.88
  on the same split, so the gap is not LLVQ-only. Ten of thirteen signed predictions are in. `CERVEAU.md` Q7 is
  restated: its former sentence, "where it lands matters more than its size", does not hold as shares on this object.
- The operator then moved the phase's starting point from N1 to the amplitude share, the 5.49 points: where an error
  lands against chance cannot be known in advance. N1 is set aside. No budget is added yet.
- On the operator's go under $5, one card job, $0.44 (6af6f9da, prereg sha256 208751f9):
  [layer-vs-output-4b](mesures/layer-vs-output-4b-2026-11-13.txt). Restoring one projection group to FP16 in the
  sealed 4B recovers 36.29 % of the KL to FP16 for gate/up, 23.17 % for down, 8.74 % for qkv and 2.48 % for o
  (*measured*), the order of the MMLU restores. The relative layer-output error reads down > qkv > o > gate/up: it
  rates gate/up lowest. Rule D green, perplexity within 0.033 % of the candle path. Eight of seventeen signed
  predictions are in. Spend of the phase: $0.44 of $10; the rows of `docs/data/jobs.csv` sum to $326.66 (*computed*).
- The operator gave the go for a first re-encode of the 4B with gate/up judged on the final output, in its smallest
  form (gradient-weighted input Hessians, $1.65 to $1.89 *estimated*), and lifted the Mac clause of the mandate for
  its two encodes. Nothing is coded or launched yet.
- The code of that attempt passed the workspace fast loop (1,321 passed, 0 failed), clippy and ten mutants; its
  statistic job cost $0.09 (6af72f55). The operator moved the two encodes from the Mac to the card and raised the
  phase's budget to $15. Spent: $0.53.
- The attempt ran in full for $8.67: [guided-gateup-4b](mesures/guided-gateup-4b-2026-11-13.txt). Outcome LOSS under
  its prereg (sha256 dac1bca1, departures E1 and E2 stamped). The candidate, gate_proj and up_proj under
  gradient-weighted input Hessians, scores 57.11 on the full MMLU split against 58.62 for a baseline encoded the same
  day: −1.51 [−2.30, −0.70] (*measured*). Perplexity 18.08 against 16.46. Five of eight signed predictions are in; the
  lead predicted a gain. A card encode of the 4B took 77 and 80 billed minutes on `rtx-pro-6000`, $3.55 and $3.68
  (*computed* at $2.75/h). Read after the result and not preregistered: the per-token weights have an effective
  sample size of 1.58 % of the calibration tokens (*computed*). Spend of the phase: $9.11 of $15; the rows of
  `docs/data/jobs.csv` sum to $335.33 (*computed*).
- 2026-11-14, on the operator's go: one retry with each group's weights clipped at 10 times their mean
  (`LLVQ_GUIDED_CLIP`, cd70933; prereg sha256 83131dca, stamped before the encode), $4.38:
  [guided-clip-gateup-4b](mesures/guided-clip-gateup-4b-2026-11-14.txt). NOT RESOLVED: 57.95 against the baseline's
  58.62, −0.68 [−1.47, +0.14]; +0.83 [+0.03, +1.65] against the unclipped encode (*measured*). Perplexity 16.69. Seven
  of seven signed predictions are in. The gradient-weighted input-Hessian form is closed for the phase. Spend of the
  phase: $13.49 of $15; the rows of `docs/data/jobs.csv` sum to $339.71 (*computed*).
- 2026-11-14: the operator closes the phase. Outcome: a dead hypothesis, recorded in `CERVEAU.md` O12. No idea sheet.
- Nothing served changes: no config, no served module, no Hub file.

## 2026-11-14. A second research phase on quality opens on the lost contrast of the answer logits and closes on a dead hypothesis; nothing served changes, $2.48

The operator refused the lead's first three starting points for a new quality cycle, the calibration draw, probes of
gate/up and a fast verifier, as tinkering and not ideas. He then signed a mandate, O14 of [`CERVEAU.md`](CERVEAU.md)
(numbered O13 on its branch, before the long-context speed phase took that number on main),
on an anomaly read the same day from the dumps the repository holds: $10 of card, five days.

- The anomaly, N6: the sealed 4B's four answer logits regress on FP16's with slope 0.58, where AWQ 4B keeps 0.96
  ([recherche-qualite2-r0-contraste](mesures/recherche-qualite2-r0-contraste-2026-11-14.txt), *computed* on
  *measured* dumps). With every projection quantized the slope runs from 0.22 to 0.58 across 17 files and the noise
  from 1.20 to 1.77 a logit. The error-map correction and the fourfold calibration volume, two cases where perplexity
  improved and MMLU fell, lowered the slope more than the noise.
- At the sealed 4B's noise the Gaussian replay puts full contrast at 68.15 against 64.66 (*computed*, an upper bound
  of that model). [logit-snr-4b](mesures/logit-snr-4b-2026-09-12.txt) section 9 had read the attenuation in September
  and set it aside: only the ratio decides an argmax. The phase asks whether the contrast can be raised without
  raising the noise as much.
- One idea was killed at $0 the same day: coding each up_proj row from the gate_proj row of its neuron. Their mean
  absolute cosine is 0.109 on Qwen3-4B and a one-scalar prediction leaves 97.8 % of the energy.
- The literature half of R0 found the output shrink published (Wu et al., arXiv 2608.06564) and the idea as a whole
  nowhere ([recherche-qualite2-r0-litterature](mesures/recherche-qualite2-r0-litterature-2026-11-14.txt)).
- One card job, $0.46 (6af86d01, prereg sha256 cba0eb94, stamped before):
  [contrast-map-4b](mesures/contrast-map-4b-2026-11-14.txt). FP16 and the sealed 4B side by side on 570 MMLU prompts.
  The loss is complete when the answer is written, at block 25 of 36: lens accuracy 72.3 % against 63.9 %, and 73.7
  against 66.5 at the output (*measured*). The output slope is 0.81 at the write and falls to 0.61 across the last
  block by a rescale. At the answer position the quiet directions keep a slope of 0.47 at depth 12 under 2.5 times
  their energy in noise. Rule D green. Fifteen of eighteen signed predictions are in. The lead's idea of gains chosen
  for a coherent gain of 1 along the depth does not survive in that form. Spend of the phase: $0.46 of $10; the rows
  of `docs/data/jobs.csv` sum to $342.10 (*computed*).
- On the operator's go, three more card jobs, $1.71. Two restores of the sealed 4B on the full split
  ([depth-restore-4b](mesures/depth-restore-4b-2026-11-14.txt), 6af88648, $1.38): layers 25 to 35, 30.6 % of the
  projection weights, gain +0.43 [+0.11, +0.77] where the even rate of Q22 put +2.05; layers 0 to 24 gain +6.12
  [+5.41, +6.84] (*measured*). The map is supported, and Q25 is established on the sealed 4B. A reading of the
  originals alone ([lens-write-depth](mesures/lens-write-depth-2026-11-14.txt), $0.12 and $0.21): the 8B writes its
  answer at depth 25 of 36 and the 14B at depth 29 of 40, each in one block (Q26). Eighteen of eighteen signed
  predictions are in. Spend of the phase: $2.17 of $10; the rows of `docs/data/jobs.csv` sum to $343.81 (*computed*).
- GSM8K then read the same two windows ([gsm8k-depth-restore-4b](mesures/gsm8k-depth-restore-4b-2026-11-14.txt),
  6af89e7b, $0.31, three dense f16 files in vLLM): layers 25 to 35 gain +4.32 [+2.46, +6.18] where MMLU read +0.43;
  layers 0 to 24 gain +7.20 (*measured*). The MMLU pattern does not hold on generation (Q27), Q25 is bounded to MMLU,
  and no allocation of bits by depth is proposed. The lead had predicted +1.2. Spend of the phase: $2.48 of $10; the
  rows of `docs/data/jobs.csv` sum to $344.12 (*computed*).
- The operator closed the phase the same evening ("Dead on l'écrit"). Outcome: a dead hypothesis, recorded in
  `CERVEAU.md` O14, with two beliefs dropped and the anomaly N7. No idea sheet. A lens reading of generated tokens
  was proposed and not run.
- Nothing served changes.

## 2026-11-14 to 11-15. A research phase opens on decode speed at long context; an int8 KV cache holds the tolerance at 8,192 and buys 1 % of speed in the kernel; nothing served changes, $5.77

The operator closed O11 and opened a phase on decode speed after an 8,192-token prompt, O13 of
[`CERVEAU.md`](CERVEAU.md): five days and $10 of card.

- A capture mode (`LLVQ_KV_CAPTURE`) and an offline scorer were built to test a certified partial read of the cache
  (prereg sha256 c678161c). The operator judged the chance too low and the job was not run.
- A ladder of four quantized caches was scored as round trips against f16 on the sealed 4B, 12 windows of 8,192
  (`LLVQ_KV_LADDER`, prereg sha256 8913d843): [recherche-debit-kv-ladder](mesures/recherche-debit-kv-ladder-2026-11-14.txt).
  int8 keys and values +0.0126 % [−0.0485, +0.0737], inside ±0.12 %; int8 keys with int4 values +0.0206 %
  [−0.1359, +0.1774], not decided; int4 keys fail at +1.27 % and +141 % (*measured*).
- CERVEAU P4 is replaced. It read: "An int8 KV cache does not pass the served tolerance at long context: its own
  measured interval leaves the ±0.12 % band", from +0.0494 % [−0.0713, +0.1703] on 12 windows of 4,096 on Metal
  (kvq8-4b-2026-08-15).
- Five jobs were void for dataset pins written by the main session, $0.15.
- The int8 read was written as a research arm of 4E, `v9k8` (prereg sha256 4c7fe8cd), bit for bit against its
  reference on the Mac. On the card it is refused at its load check for 8 B of local memory at 128 registers, v9 at
  0 B beside it (*measured*, [recherche-debit-kv8](mesures/recherche-debit-kv8-2026-11-14.txt), $0.13). Nothing was
  timed.
- On 2026-11-15 the arm was timed as it is, the local-memory half of the load rule waived for it alone as a
  measurement mode (`+local`, prereg sha256 633c536d). x1.0109 [1.0108-1.0113] over v9 at 8,192, 164.4 against 162.6
  tok/s; x0.9668 [0.9664-0.9670] at 5 tokens, 219.4 against 226.9; v9's 256 tokens at both contexts (*measured*,
  [recherche-debit-kv8-local](mesures/recherche-debit-kv8-local-2026-11-15.txt), $0.33). It is the first token symbol
  timed with local memory.
- CERVEAU P3 changes standing, from conjecture to contradicted on one tile. It read: "At long context the decode
  attention is bound by its own bytes". The attention phase at 8,192 lost 1.8 % for 46.9 % fewer KV bytes.
- Spend of the phase: $5.77 of $10; the rows of `docs/data/jobs.csv` sum to $347.41 (*computed*).
- The operator closed the phase on 2026-11-15, outcome a dead hypothesis: a smaller KV cache does not buy decode
  time at long context. He keeps the int8 cache as a memory lead, 1,208 to 642 MB at 8,192 positions on the 4B
  (*computed*), not served. `ETAT.md` §5 and §6, `ROADMAP.md` §2.7 and `plan-300.md` §7 follow. ROADMAP §2.7 read:
  "An int4 KV cache [...] is the only lead that reaches 300 tok/s at that context".
- Nothing served changes: no config, no served module, no Hub file. No served tok/s is gained: the int8 read is a
  research arm, about 1 % faster at 8,192 and 3 % slower at 5.

## 2026-11-15. A development step: three served gains asked, two wired; the chain prefill measured at a door and served on the 4B, $1.35

The operator asked for three gains already measured on benches to be made servable: the chain prefill, the int8 KV
cache as a memory lead, and speculative decoding as an opt-in profile. Branch `dev/trois-gains-2026-11-15`.

- The chain prefill became a config field, `"prefill": "chain"` (`configs/qwen3-4b-tetra-e4-4e-v9-chain.json`), read
  by `fusedrun`, `gsm8k`, the REPL and `llvq`. Its tree modules load from a disk cache of their cubins, keyed by the
  kernel text, the NVRTC target and version, the driver and the card (`LLVQ_MODULE_CACHE`). 4B only.
- Its door job, [chain-prefill-served](mesures/chain-prefill-served-2026-11-15.txt) (6af99acc, $1.16): first token
  after 0.45 / 2.47 / 6.74 s at 1,024 / 4,096 / 8,192 tokens against 3.96 / 17.79 / 37.22 s for v9, the same 256
  tokens at each length, phase peak 3.633 GB against 6.047 at 8,192, GSM8K-200 165 against 165 with no discordant
  pair, load 509.2 s cold and 55.2 s cached (*measured*). The prereg read NOT SETTLED on one bound, a decode 2.9 and
  3.2 % faster than v9's at long context.
- The operator served it on the 4B on 2026-11-15. He accepted local memory in the tree modules alone (744 B), and a
  prefill that is not bit for bit with the eager one under the ±0.12 % band of the attention forms. `llvq` loads the
  chain config for the 4B on CUDA; `LLVQ_PROFILE=eager` is the way back.
- `llvq`'s own door was then read on a card (job 6af9b69f, $0.19, prereg sha256 07cf3e6d,
  [chain-runtime-door](mesures/chain-runtime-door-2026-11-15.txt)): it loads the chain config with no variable set,
  first content at 8,191 tokens after 6.448 s against 34.537 s for the way back, the way back and both refusals as
  written (*measured*). The prereg read FAILS on its control of repeatability, and the control failed on the eager
  server: one text with no prompt token cached, another with 3 cached. The chain gave one text in its four rounds,
  the eager server's timed one. The operator merged on that reading the same day; the departure from the prereg's
  row is in `proofs/preregistration-chain-runtime-door-2026-11-15-ECARTS.md`.
- `ETAT.md` §2 read: "On CUDA it loads the v9 configs". §4 read: "The 4B's first token at 8,192 takes 35.05 s". §5
  read: "The chain prefill, a bench, not served" and then "measured at a door, not served".
- The int8 cache got the form that frees the f16 cache at the hand-over, as a NOT SERVED config refused at every
  served door, for the 8 B of local memory in its token symbol. It is not run on a card; its prereg is a draft.
- Speculative decoding was stopped before any code: the loop returns the tree pass's greedy tokens, not 4E's, 177 of
  200 GSM8K prompts identical (spec-loop-sp8), and a loop identical to 4E needs the drafter's taps from a verify pass
  that does not produce them. The drafter's licence is recorded nowhere in the repository.

## 2026-11-15. A third research phase on quality opens on two anomalies and closes on a dead hypothesis; nothing served changes, $1.49

The operator opened a third quality phase on the two anomalies the second one left, N6 and N7, on the explanation
route: O15 of [`CERVEAU.md`](CERVEAU.md), $10 of card, five days. The second phase is O14 there; its journals say
O13, the number the long-context speed phase took on main the next day.

- R0, two agents, $0: what the repository holds
  ([recherche-qualite3-r0-depot](mesures/recherche-qualite3-r0-depot-2026-11-15.txt)) and what is published
  ([recherche-qualite3-r0-litterature](mesures/recherche-qualite3-r0-litterature-2026-11-15.txt)). The first found
  an error in a journal of the day before: the sealed 4B carries int4 records for o_proj at all 36 layers, not at
  layers 12 to 23. The journal has its erratum and Q11 its note.
- The frame ([recherche-qualite3-r1-cadrage](mesures/recherche-qualite3-r1-cadrage-2026-11-15.txt)) put N6 as one
  question: whether the MMLU deficit travels in the directions the calibration average calls cheap. Five rivals were
  written with what kills each.
- Readings at $0 on dumps already on disk, under a prereg stamped before (sha256 b2cdf2f9;
  [recherche-qualite3-dumps](mesures/recherche-qualite3-dumps-2026-11-15.txt), *computed* on *measured* dumps). Of the
  108 GSM8K problems the late restore repairs, 84 are also repaired by the early restore: nothing on disk makes the
  late blocks a place apart for generation (Q28). The first divergence from FP16's text turned out to read the
  opening word, 440 of 1,319 completions differing at their first character, and decides nothing. Eight of the
  lead's fifteen signed predictions were right.
- The patch map, one card job on the operator's go (6af9953a, $0.61, prereg sha256 0001bf6a, stamped before;
  [patch-map-4b](mesures/patch-map-4b-2026-11-15.txt), *measured*). FP16's stream is written into the sealed run on
  570 MMLU questions. At depth 12 the whole stream gives back 5.09 points [+2.10, +8.08] of a gap of 7.19. Its band
  of directions 513 to 2,560 gives back 3.33 points [+0.62, +6.05] alone, and 0.859 [0.734, 0.997] of the whole
  stream's share of shape agreement. The answer position alone gives back nothing. FP16's MLP outputs of blocks 0 to
  11 give back 0.850 [0.751, 0.935] of the depth-12 patch (Q29). One arm is not explained: FP16's attention outputs
  at the same blocks cost 12.63 points (N8). The rules were read on a share of shape agreement, after an instrument
  check on nine known restores, since an accuracy share resolves nothing on 570 questions.
- The lead drew a conjecture from it: the encoder misprices the quiet directions, and a noise laid out by the
  signal would cost less ([recherche-qualite3-r5-conjecture](mesures/recherche-qualite3-r5-conjecture-2026-11-15.txt)).
  Two agents who did not write it attacked it at $0, and it did not survive
  ([recherche-qualite3-r6-issue](mesures/recherche-qualite3-r6-issue-2026-11-15.txt)): what a band gives back
  follows the noise energy it held, 70.6, 79.3 and 70.2 a unit, and the lead's own arithmetic had counted a band
  twice. The lead had told the operator of a flaw of principle in the compressor before the attack, and corrected it
  the same day. No encode was run.
- The sensitivity map, a second card job on the operator's go (prereg sha256 1453e867, stamped before;
  [sensitivity-map-4b](mesures/sensitivity-map-4b-2026-11-15.txt), *measured*). Its first launch stopped on its own
  guard before any load (6af9be70, 79 s, $0.04): two candidate prompts of the Fisher carried the token hash of a
  scored prompt. The departure note is stamped, and the relaunch ran green (6af9c02c, $0.84). In the basis of a
  Fisher of running text a unit of deviation costs 2.34 [1.16, 3.72] times more in the 512 most sensitive
  directions. The rule reads NOT DECIDED. The Fisher's top 64 directions hold 0.516 of its trace and give back
  +0.026. The top-64 subspaces of running text and of MMLU answers overlap by 0.082 (Q30). The lead had put an
  uneven sensitivity at 55 %, and its stated reason was wrong.
- The operator closed the phase the same day ("ferme et fusionne"). Outcome: a dead hypothesis and one question not
  decided, recorded in `CERVEAU.md` O15, with one belief dropped and the anomaly N8. No idea sheet. Spend of the
  phase: $1.49 of $10; the rows of `docs/data/jobs.csv` sum to $352.73 (*computed*).
- Nothing served changes.

## 2026-11-17. The writing rules are rebased on two public skills, and paper 2 is revised; nothing served changes, $0

- `STYLE.md` rests on two MIT skills read at pinned commits: `Master-cai/Research-Paper-Writing-Skills` for
  paragraph and section structure, `blader/humanizer` for the tells of machine-written text. The rule "one idea a
  sentence" gives way to "one message a paragraph, sentences that connect". The project rules stay: no history, a
  number labelled once, no banners. The operator asked for the change.
- Paper 2's source is revised on branch `paper2/v3`: the persistent kernel and its served speeds, llama.cpp's IQ2_S
  at three sizes, long prompts, the 4B ablation, five new data figures. Its abstract, introduction, kernel and results sections are passed through the
  new rules; sections 2 to 4 are only scanned for the tells. Not released.


## 2026-11-20. The three sealed cards take a metadata pull request from the Hub; nothing served changes, $0

- A Hugging Face staff member opened the same pull request on the three sealed repositories. Each one changes
  `README.md` only: it adds `pipeline_tag: text-generation`, links paper 2 to its page
  (`huggingface.co/papers/2609.35465`), and reorders the front matter. The operator had them merged ("Oui, fusionne"),
  which lifts the freeze of 2026-11-02 for these three cards and for this change only.
- The repositories moved from `58e96ba3`, `2a6c85db` and `64fd81f7` to `0bfc3c36`, `21dc9980` and `dc0d94f7`. The
  three `.bin` files keep their sha256 (`886391a8`, `7bdb9a55`, `61db37fe`), read back from the Hub after the merge
  (*measured*). The revisions `llvq-runtime/library.json` pins are the earlier commits and still resolve to the same
  files. The safetensors repository (`acc5f663`) and the served one (`159afed4`) were not touched.
- `docs/hub/qwen3-4b-sealed.md`, `qwen3-8b-sealed.md` and `qwen3-14b-sealed.md` are the merged cards byte for byte:
  9,831, 5,625 and 5,659 bytes (*measured*). The 9,774 bytes `docs/plan-transformers.md` gives for the 4B card is its
  size on 2026-10-20.

## 2026-11-25 to 11-26. Olala v1.0 mini 7A1B read before any encode: a plan, a second word and a calibrated proxy; nothing served changes, $0

- OVHcloud released Olala v1.0 mini 7A1B on 2026-11-19 under Apache 2.0. The operator asked for an analysis and a
  plan to quantize it. Everything ran in a cloud container of 4 threads with no GPU: no paid job, no Hessian, no GPTQ
  loop on the model, no file, no task score.
- The reconnaissance read the object and its difficulty. The file holds 6,773,124,360 parameters, 80.3 % of them in
  the routed experts. Run data-free, the Tetra encoder leaves 0.0846 to 0.0854 on 14 of 20 matrices against 0.0848
  and 0.0852 on Gaussian ones, and OVH's massive activations are reproduced, 2.9e16 at the mixer branch of layer 1
  (*measured*, [olala-reconnaissance](mesures/olala-reconnaissance-2026-11-25.txt)).
- [`plan-olala-mini.md`](plan-olala-mini.md) proposes a recipe at 2.61 b/param, 2.21 GB (*computed*), a quality gate
  against the smallest public file, and six lots. Every lot waits for the operator.
- A second Tetra word on the residual takes the error from 0.0851 to 0.0074 at 4.00 b/weight, under int4 g128's
  0.0100 at 4.25 (*measured*, [olala-second-mot](mesures/olala-second-mot-2026-11-26.txt)).
- On the operator's go ("Tu peux sur cette machine ? Si oui go") the noise proxy of the reconnaissance was read
  against a real data-free encode of the routed experts of layers 6, 17 and 28, under a reading plan committed before
  the reads. The encode reads 1.037 and 0.952 times the proxy's KL at one word and two, and two words read 19 % less
  KL than int4 g128 with the same top-1 (*measured*,
  [olala-calibrage-proxy](mesures/olala-calibrage-proxy-2026-11-26.txt)). The KL levels the plan expected were wrong,
  0.0318 where 0.010 to 0.013 was written.
- `CERVEAU.md` gains C8, C9 and Q31, all three supported, and goes from 68 claims to 71. `ROADMAP.md` §4 points at
  the plan. The operator had the branch merged into main ("tu peut merge dans main pour alimenter la base de
  connaissance").


## 2026-11-26. The Tetra cut: four repairs read through a model, the lead closed; nothing served changes, $0

- The operator asked whether a change of geometry could avoid Tetra's 0.375 dB against the ball. Four repairs of
  the per-section caps were read on Gaussian blocks through a direction-density model calibrated on the ball and on
  the 4-profile selector (*computed*, [geometrie-tetra-proxy](mesures/geometrie-tetra-proxy-2026-11-26.txt)). Two earlier
  models missed their calibration and are kept beside the journal.
- None beats the selector by more than 0.03 dB: the best reads −0.21 dB. Pairing the six tetrads per block reads
  −0.16 dB with the rank table unchanged at 16 KiB, which is the one new fact. A sparse list of corrections is dead,
  because the excess is spread over blocks. Width profiles and the shared budget are known art (AMR-WB+, V.34).
- The operator closed the lead ("non ferme et ajoute dans la base de connaissance") and declined the read of the
  per-section saturation rate on a sealed file, which stays the reopening condition in `ETAT.md` §6. `CERVEAU.md`
  gains C10 as a conjecture and one dropped belief. No prereg, no job, no model load.


## 2026-11-26. Inkling 2 Mini on the Mac: served by the runtime, 30.1 tok/s, a prefix cache on disk; $0

- The operator opened a speed campaign on the Mac and centred it on Inkling ("je veux qu'il bombarde sur mac").
  Four lots ran the same day on one 64 GB M3 Max, each under a prereg stamped before its first measurement, and
  every change kept the logits bit for bit.
- `llvq serve --local` serves the model on Metal with the long-prompt settings: 13 of 13 checks
  (*measured*, [inkling-mac-serve](mesures/inkling-mac-serve-2026-11-26.txt)).
- The two CUDA levers of the prompt read were ported to Metal and stay off. Lattice launches go from 1,605,064 to
  3,456 at 9,000 tokens and the read does not follow: 0.816, 1.028 and 0.727 of the default over three alternated
  rounds (*measured*, [inkling-mac-prompt](mesures/inkling-mac-prompt-2026-11-26.txt)). The coordinating session
  had signed 70 to 110 s for that read; it stayed at 140 s [134, 149].
- The decode went from 26.66 to 30.12 tok/s [29.99, 30.18] after a 32-token prompt: `down` of the fused MoE call
  one simdgroup a slot, and 30 compute encoders a command buffer. The MoE rotations in threadgroup memory were
  refuted at the kernel bench (*measured*, [inkling-mac-decode](mesures/inkling-mac-decode-2026-11-26.txt)).
- The operator chose a prefix cache on disk for the long prompt ("Cache de préfixe"). A new session over an
  8,704-token static block has its first token after 3.90 s [3.62, 4.57] instead of 155 to 202 s, in a 1.41 GB
  file where 0.4 to 0.8 GB had been signed (*measured*,
  [inkling-mac-prefix](mesures/inkling-mac-prefix-2026-11-26.txt)). It is on by default on Metal only.
- The review before the merge found that the cache's key did not identify the weights, and the key now carries
  the files the model loads. The same 9,000-token read ranged from 109 to 305 s over the day with no cause found.
- `CERVEAU.md` gains A3 and A4, both supported, and the anomaly N9, and goes from 72 claims to 74. The operator had
  the branch pushed and merged ("Oui, pousse", "relis et merge").


## 2026-11-26 to 11-27. The Qwen3 files served on Metal grouped, the prefix cache on the CPU, a held prompt answered with no read; $0

- Three lots ran on one M3 Max under a prereg stamped before the first measurement
  ([`servi-au-bit`](../proofs/preregistration-servi-au-bit-2026-11-26.md)), at no cost.
- Part A. `llvq` serves the Qwen3 4B, 8B and 14B on Metal through `configs/qwen3-{4b,8b,14b}-tetra-e4-metal.json`,
  which carry the grouped attention and a new optional field, `metal_kernels`, naming the kernels `lutd+h+pq`. The
  matrices read 253 of 253 and 281 of 281 bit for bit, grouped against expanded max |dlogit| 0, the same tokens and
  the same text through the server. Against the expanded configs, round by round, decode after 5 tokens is x1.142,
  x1.097 and x1.077, after a long prompt x3.201, x1.689 and x1.525, and the 4B's first token at 4,096 tokens falls
  from 67.87 to 35.17 s (*measured*, [qwen-metal-servi](mesures/qwen-metal-servi-2026-11-26.txt)). The absolute
  rates of that night came from a loaded machine and are not quoted. The CPU keeps the expanded configs.
- Part B. The Inkling prefix cache is on by default on the CPU as on Metal. A restarted server gives the first token
  of a 2,316-token prompt after 20.33 s against 140.99 s cold, with the same answer (*measured*,
  [inkling-cpu-prefix-held](mesures/inkling-cpu-prefix-held-2026-11-26.txt)).
- Part C. A request whose whole prompt is held is answered from the logits kept at the end of its first read. On
  Metal the 8,791-token prompt sent again gets its first token after 0.159 s against 2.687 s, same journal.
- Two statements replaced in the living documents. `CLAUDE.md` said the grouped form is refused on Metal, where it
  had never been measured: it was measured bit for bit on 2026-11-06 and is served there since this lot, and
  `ETAT.md` §4 and §5 said the same until 2026-11-26. `ETAT.md` and `CERVEAU.md` A2 said the CPU backend was never
  run on x86: it ran on 2026-11-25, 5.80 and 6.53 tok/s on the 4B on one 8 vCPU instance at its last job
  ([llvq-cpu-x86](mesures/llvq-cpu-x86-2026-11-25.txt)).
- `CERVEAU.md` gains A5 to A8 and goes from 74 claims to 78.

## 2026-11-27. Two readings that serve nothing: Inkling's window arm on the Mac, the grouped attention on the CPU; $0

- Four lots ran the same night on one M3 Max, each under a prereg stamped before its first measurement
  ([`inkling-fenetre`](../proofs/preregistration-inkling-fenetre-2026-11-27.md),
  [`inkling-fenetre-ppl`](../proofs/preregistration-inkling-fenetre-ppl-2026-11-27.md),
  [`inkling-fenetre-runtime`](../proofs/preregistration-inkling-fenetre-runtime-2026-11-27.md),
  [`qwen-cpu-groupee`](../proofs/preregistration-qwen-cpu-groupee-2026-11-27.md)), at no cost. No default changed.
- The window arm. `inkrun --attn-window narrow` scores each chunk of query rows of Inkling 2 Mini's sliding layers
  over the keys it can see, not over every key the slot holds. A 9,000-token prompt is read in 112.41 s against
  131.48 s, x0.855 [0.854, 0.856] over four alternated pairs, and a 2,000-token prompt x0.945 [0.943, 0.951]
  (*measured*, Metal, [inkling-mac-fenetre](mesures/inkling-mac-fenetre-2026-11-27.txt)). The logits move by up to
  6.41 against a largest logit of 29.49, with the same argmax and the same 32 tokens. The peak footprint is 0.24 GB
  higher at 9,000 tokens. The decode had nothing to gain: its score kernel already reads the window only.
- Its perplexity. Paired by position against the reference, the arm reads +0.022 % [-0.045, +0.089] on two joined
  WikiText-2 texts of 6,144 tokens and +0.015 % [-0.047, +0.076] on six windows of 2,048, inside the +-0.12 % band
  the pieces carry ([inkling-mac-fenetre-ppl](mesures/inkling-mac-fenetre-ppl-2026-11-27.txt)). No difference sits at
  a chunk or piece boundary. One window alone reads +0.169 % [+0.046, +0.292].
- Its switch. `llvq serve --attn-window narrow`, hidden from the help, off by default and refused off Metal, gives
  the first token of an 8,791-token prompt after 109.24 s against 127.40 s, x0.858 [0.857, 0.859] over three
  alternated pairs ([inkling-mac-fenetre-runtime](mesures/inkling-mac-fenetre-runtime-2026-11-27.txt)). With no
  switch the server answers token for token as the build before it, and the key of a prefix file keeps its bytes.
  Under `narrow` the long prompt's greedy answer takes another token at the 35th of 46; the short prompt's does not
  move. The arm stays off: serving it needs a reading on CUDA and on the CPU, and the operator's word.
- The grouped attention on the CPU. The grouped configs load on the CPU backend as they are. After a 2,048-token
  prompt the 4B decodes x1.555 [1.550, 1.566] faster, 6.515 against 4.186 tok/s, and the 8B x1.378 [1.371, 1.385],
  4.363 against 3.165; after 5 tokens x1.033 and x1.038; the first token at 2,048 tokens does not move (*measured*, 6
  threads, f32, [qwen-cpu-groupee](mesures/qwen-cpu-groupee-2026-11-27.txt)). On the CPU the two forms are not bit
  for bit, where they are on Metal: max |dlogit| 8.1e-4 and 3.5e-4, no step whose argmax differs in 2,047, the same
  tokens. `cpurun` gains two measurement modes, `timed` and `lockstep`. The CPU keeps the expanded configs: a
  grouped one would need the paired perplexity of `ETAT.md` §4 on the CPU, about a night of this Mac (*estimated*).
- Predictions that missed, as signed in the preregs. The window arm's logit gap was predicted under 2e-3 and read
  6.41: the tiny model's drift does not carry to a model whose routing turns a small drift into other experts. Its
  peak was predicted not higher. Through the server its answer to the long prompt was predicted token for token at
  0.8 and moved. The grouped form on the CPU was given one chance in two to be bit for bit, and its
  first token at 2,048 tokens was predicted x1.1 [1.0, 1.4] faster and read x0.997.
- `CERVEAU.md` gains A9 and A10 and goes from 78 claims to 80.

## 2026-11-28. The runtime's plan catches up with its code; nothing served changes, $0

- `docs/plan-runtime.md` said the engine was batch 1, batched decoding out of scope, and tool calls served for the
  qwen3 family only. `LLVQ_BATCH` has batched Qwen3 requests on CUDA since 2026-11-08, and the inkling2 family has
  served tool calls since 2026-11-24; the plan and `llvq-runtime/README.md` now say so.

## 2026-11-28. A client that stops reading no longer holds the engine, $0

- A client that stays connected and stops reading no longer holds the engine. Until today the engine waited on it
  without limit once its 64-event channel was full, and under `LLVQ_BATCH` the whole pool waited with it (found by the
  2026-11 runtime audit, not fixed then). The engine now gives such a client `LLVQ_SEND_TIMEOUT`, 60 s by default,
  then treats it as gone; under `LLVQ_BATCH` a request whose channel is full sits the steps out and the others
  decode. A client that reads within the timeout loses no event and gets them in order. Nothing ran on a card: the
  batched engine ran on the CPU reference, and the CUDA and Metal halves were type-checked only.
- Five route tests of `llvq-runtime/tests/server.rs` slept and timed the engine. They now wait on `/api/ps`, the
  conversation cache or the reaper, and the file runs in about a minute, 52 to 62 s over eleven runs, against 141 to
  170 s over ten (*measured*, debug, shared machine).

## 2026-11-28. The repository is cleaned after an audit; no kernel text and no served config moves, $0

- An audit of the whole repository listed 46 items: 17 bugs, 8 gaps in CI, 10 in the architecture, 11 documents
  against the code. The cleanup that follows answers most of it. No `.cu`, `.cuh` or `.metal` byte and no
  `configs/*.json` changed, so the three pinned digests and the served objects are the ones of `2d2979d`. Nothing ran
  on a card or on a Mac: the CUDA and Metal halves were type-checked from Linux, and no throughput was measured again.
- What a valid input computes does not change; what an invalid one meets does. The `.llvq` reader refuses a record
  whose rotation width is zero or past its bounds, where it panicked or allocated without limit, and the writer checks
  the count it declared. The quantizer refuses a block that holds NaN or infinity. The Inkling engine notices a client
  that left during a silent decode, a stream cut before its last line is an error to `llvq run`, and the CPU matvecs
  refuse a shape whose length arithmetic wraps before they read.
- Sixteen files held more than 2,000 lines; one does, `llvq-cuda/src/bin/planesbench/linux/bench.rs`, whose `run` of
  3,166 lines is left whole because only a card can check its cut. The others became module directories by pure code
  motion, and their files now name what they import instead of `use super::*`. `llvq-artifact` no longer depends on
  `llvq-quant`: the rotation and the shape-gain block code the decoder shares with the quantizer live in
  `llvq-search`. `llvq-runtime` names `candle-core` and `tokenizers` only through `llvq-llm`.
- Each of the 217 `unsafe` sites states the invariant it rests on, written after reading the code. 27 of them, by the
  review's count, are marked `SAFETY (open)`: the device addresses 4E and the MoE layer hold with no lifetime tie, the
  embedding gather that reads any token id, the batched attention's slots and positions, eleven launchers of
  `llvq_cuda::gpu` that do not check buffer extents, and `set_var` inside the running server on Metal. No served path
  reaches them as far as the code shows, and closing them needs a card or a Mac.
- CI goes from five jobs to nine: the `llvq-tetra` suite, the CUDA half and the macOS half type-checked, and the host
  tests of `llvq-cuda` against stand-in CUDA libraries that abort if called, in five shards. None of the four has run
  on GitHub yet. On this machine the host suite reads 1,160 passed, 0 failed, 76 ignored at `fcdce78` (*measured*,
  debug, `llvq-cuda` and `llvq-metal` excluded; 1,108 before the cleanup), `llvq-cuda`'s library tests 170 passed at
  `47f1ac2` and `pers_matches_served` 68 of 68 at `47f1ac2` (*measured*, `ci` profile, stand-in libraries).

## 2026-11-28 to 11-29. The host cost is audited and cut: load, runtime, offline tools and the developer's loop; nothing served changes, $0

- A second audit read the code for what it costs outside the kernel: load time, the runtime's host work per token,
  the offline tools and the developer's loop. Throughput on a card was left out on purpose and waits for an audit of
  its own. A scorecard was frozen at `a4d06fc` before the first fix and read 5.93 of 10; it reads 8.45 at `ed5b5b1`
  (the auditor's rubric, both readings taken alone on one 4-core Linux machine). No `.cu`, `.cuh` or `.metal` byte, no
  `configs/*.json` and no format changed, and nothing ran on a card or on a Mac.
- A Tetra48 file loads in 1.232 s [1.125, 1.239] where it took 3.169 s [3.111, 3.241] (*measured*, `cpurun` under
  `configs/qwen3-4b-tetra-e4.json` to its `loaded form:` line, a 4B-shaped file of random weights in the page cache).
  The reader now takes the 48-bit words straight from the code stream instead of expanding the indices and packing
  them again; the old route stays as the reference the equality tests compare with, and the Inkling experts still read
  through it. The int4 embedding is moved instead of copied, and the peak resident memory of the same load goes from
  1,673.0 to 1,411.8 MB (*measured*). The fast reader has not read a real sealed file: the sealed-archive tests need
  `~/llvq-q4b.llvq`, which this machine does not hold.
- The runtime's stop scan costs 0.7 µs a token [0.6, 0.7] against 4.3 µs [4.2, 4.4] with sixteen stop sequences
  (*measured*, `examples/overhead.rs`): `TextStream` scans only the bytes a new token can complete instead of the whole
  answer. `store::untar` reads through a 1 MiB buffer and a pull hashes on its own thread; neither was timed. The
  served tokens do not move: the runtime's token-equality and stop tests pass unchanged.
- Offline, `Rotation::rotate_hessian` runs on threads and takes 1.159 s [1.121, 1.192] against 5.262 s [4.835, 5.381]
  at n = 9,728 with the same output digest (*measured*), and `unrotate_rows` of `llvq-tetra` works in place by blocks,
  1.394 s [1.342, 1.440] against 2.992 s [2.564, 3.045], same digest (*measured*).
- `CLAUDE.md` and the README said that the factorization without `--features fast-linalg` gives "a bit-identical
  result". It does not: at n = 512, 129,817 of the 262,144 entries of the two factors differ, by at most 4.2e-15
  (*measured*, `perfbench factdiff`). The two documents now say that the factors agree to rounding and that codes
  encoded on the two paths may differ, which is what `both_factorizations_agree` has always tested.
- The developer's loop loses its two forced rebuilds. `llvq-llm/build.rs` and `llvq-runtime/build.rs` now name what
  they depend on, so a rebuild after an edit takes 1.23 s against 44.47 s, and 0.192 s against 17.21 s in a worktree
  (*measured*). 31 binaries of `llvq-llm` that hold no test no longer link a test harness, and the dependencies are
  built without debug information in the dev profile, which takes a debug test executable from 262 MB to 65 MB
  (*measured*).
- The host tests of `llvq-cuda` keep their compiled probes in a content-addressed cache, `LLVQ_HOST_PROBE_CACHE`,
  keyed by the compiler, its arguments and the preprocessed source. One `pers_matches_served` test run again takes
  0.317 s [0.313, 0.327] against 13.03 s [12.80, 13.29], and leaves 0 bytes in the temp directory against 965,160
  (*measured*). The grid harness switches fibers by registers on x86-64 as it did on arm64: one probe run takes 4.88 s
  [4.68, 5.21] against 15.45 s [14.73, 16.12] under `swapcontext` (*measured*, shared machine), which stays as the
  fallback under AddressSanitizer and a shadow stack. The whole `pers_matches_served` binary passes 69 of 69 in 695 s
  on a warm cache against 5,005 s on an empty one (*measured*, shared machine).
- The `cuda-host-tests` job goes from five shards to eight, cut from the per-test times, and restores the probe cache.
  On `main` it was red: `tree-other` was cancelled at 120 minutes and `pers` took 107. The new cut is *estimated* at
  20 to 45 minutes a shard cold and has not run on a GitHub runner.
- The numbers above have a command in the repository: `perfbench` in `llvq-bench` (`write`, `sha`, `hrot`, `rows`,
  `factdiff`), `ops/perf_unrotate.py` and `ops/perf_ttfb.py`. `LLVQ_TEST_KEEP_DIRS` keeps the runtime tests' store
  directories, which are now removed when a test ends.
- Two slowdowns the scorecard showed were read before the wave was closed, and neither is a change of source. The
  time to first byte on a long prompt with a cached prefix, 1,464 µs against 1,367, does not reproduce: over 30 rounds
  an arm in fresh-server sessions it reads 1,419.5 µs [1,340, 1,674] against 1,459.5 [1,358, 1,860] (*measured*), and
  one session of five rounds cannot resolve 7 %. The weight row rotation reads 0.951 s against 0.891 in the
  scorecard's binary, built by rustc 1.97, and 0.879 s against 0.943 under the pinned 1.95 (*measured*): `apply`,
  `apply_transpose` and `mix` hold the same machine code at other addresses, and forcing the alignment of functions
  closes the gap. No alignment flag was committed.
- Left open: the 4E module compiled at every start and three other load items that need a card or a Mac, the digest
  of the Inkling tables computed at every load, the dense head's transpose, and `candle-transformers` as a
  dependency. The four throughput findings are parked for the throughput audit.

## 2026-11-29. CI is measured on its runner, repaired and filtered by inputs; no test is removed or weakened, $0

- Merging the host-cost wave left `main` red on two jobs (run 609), and both are repaired. `tests` failed because
  `llvq-llm/tests/env_registry.rs` found `LLVQ_HOSTGRID_UCONTEXT` quoted in a test and absent from `docs/ENV.md`: the
  full suite had been run before the last lane was integrated and not after. The `rest` shard failed because the
  runner's image is Ubuntu 26.04 with clang 21, which refuses under `-Werror` an argument the preprocessor does not
  use, where the clang 18 of the development machine accepts it; the probe cache's key now preprocesses with
  `-Wno-unused-command-line-argument`, and a test with `-lm` fails on clang 18 as well when the flag is removed
  (mutant seen red).
- The eight shards of `cuda-host-tests` have now run on a GitHub runner, 4 cores: a cold run takes 35.4 min of wall
  time and 183 to 191 runner-minutes, 89 to 91 % of them in those shards (*measured*, runs 608 and 609). The test
  steps read 16:17 to 34:28 a shard, where run 607, before the wave, cancelled `tree-other` at 120 min. This replaces
  the estimate of 20 to 45 minutes written on 2026-11-28.
- Four jobs now run only when their inputs changed: the `cuda-host-tests` shards, `core-debug`, `faer` and
  `llvq-tetra`. `ops/ci_changes.py` derives each job's inputs from the `path =` dependencies of the Cargo.toml files
  plus an explicit table for what the graph cannot see, and fails open: an API error, an unknown base or a manual run
  turns every job on. Replayed on the last 90 commits of `main` that triggered CI, the cuda-host shards are skipped
  on 45 and all four jobs on 37 (*computed*, `ops/ci_changes.py` on the history; the audit's first figure of 68 %
  did not survive the replay). `lint`, `python`, `test`, `cuda-types` and `macos-types` run on every event, and
  `ci-ok` is the one check that says the run passed: it fails when a job failed or was cancelled, or when a filtered
  job's result disagrees with the decision that gated it.
- A push to `main` is compared with the head of the last green run there, not with the previous commit, so a job
  runs again until it has been green on its current inputs. A nightly run at 03:17 UTC runs every job when `main`
  received a commit in the last 26 hours; it is what covers a file a heavy test reads that is in neither the derived
  set nor the table.
- The tests of `tree_verify_host` run their independent probes side by side, on one slot a core shared by the whole
  binary, with the same commands, the same comparisons and the first failure reported in the same order. One test,
  `a12ipg32_chain_prefill_equals_r16_and_r1`, ran seven probes one after the other on one core and bound the whole
  run at 34.2 min (*measured*, run 609; 1,273 s alone on the 4-core machine). The 48 tests of the binary take 4,412 s
  of wall time against 5,098 s on that machine (*measured*, one run each); they need 14,971 CPU seconds either way,
  so the gain is in the shard one test held up, not in the total. `chain_prefill` moves from `tree-prefill` to
  `tree-other` to even the CPU of the tree shards. The pers shards are not parallelised that way, and `pers-b`, 24
  min in run 609, is the longest shard left.
- The workflow's housekeeping changes with it. A newer push cancels the older run of a pull request and no longer a
  run on `main`, whose caches only `main`'s runs can save. The Rust cache keys hash the Cargo.toml files as well as
  the lockfiles, the uv cache is removed, the timeouts are sized from the measured cold times (55 min for a cuda-host
  shard, 5 to 20 for the others), and `cargo test` runs every test binary past the first failure, so one run names
  every failing binary.
- Not seen on a runner when this was written: the nightly guard, which first runs on the night after the merge, and
  the cold time of the new cut, *estimated* at about 25 min of wall time and bound by `pers-b`.

## 2026-12-05. Inkling 2 Mini's size ladder is read against unsloth's eight files; nothing served changes, $0

- The operator asked for a curve like unsloth's own: top-1 agreement with the native model against file size, with
  a configuration of ours in front of each of their sizes. It ran on one M3 Max in 3 h 20, under a prereg stamped
  before the first measurement and five deviations
  ([`inkling-curve`](../proofs/preregistration-inkling-curve-2026-12-05.md)). No lattice encoding was redone: a rung
  keeps some expert layers in the lattice code and the others as the native file stores them.
- Below 8.5 GB a file of ours agrees with the native model as well as unsloth's file of that size or better; from 11
  to 16 GB unsloth leads by 1.54 to 2.11 points (*measured*, WikiText-2, 8 windows of 2,048 tokens,
  [inkling-curve](mesures/inkling-curve-2026-12-05.txt)). Only the 8.143 GB point is a sealed and served file. This
  is claim X4 of `CERVEAU.md`.
- Three facts came with it. The native file stores the experts of layers 0 to 19 in NVFP4 and of layers 20 to 23 in
  FP8, and int4 g128 on those four layers costs 0.0006 to 0.0008 of KL a layer. The cost of coding one layer alone
  does not add up over the first 18 layers. Our int4 g64 tables cap the top of the curve at 96.28 %.
- unsloth pushed its files again on 2026-11-23 with one message query a loop layer; two files read again give their
  figures of 2026-11-22. Two defects of our GGUF reader surfaced on those files and are fixed (`ggufmap.py`,
  `ggufx.py`).

## 2026-12-05. The published Inkling file is named LLVQ_S, and the engine loads the two sizes below it; nothing served changes, $0

- The operator wants a range of sizes a model, named as clothes are: LLVQ_XXS, XS, S, M, L, XL and XXL. On Inkling 2
  Mini the published file is LLVQ_S. Its card on the Hub says so since this day and gives its top-1 agreement with
  the native model, 88.66 % (*measured*, [inkling-curve](mesures/inkling-curve-2026-12-05.txt)); the card was read
  back identical to `docs/hub/inkling2-mini-tetra.md`, and the index the runtime pins did not move. The runtime
  answers `inkling2:mini-s` from its next release. The alias is not `inkling2:s`: Thinking Machines ships an
  Inkling 2 Small.
- Of the rungs of the curve only LLVQ_S was a file the engine could load. The two below it code attention matrices,
  and the engine read every attention matrix from the checkpoint. It now reads a directory of attention records
  (`NativeCheckpoint::open_with_attention`, the `attention` field of a local file and of a pulled index): each
  record is decoded once at load and rounded to BF16, and a matrix given both as a record and in the checkpoint is
  refused by name. `ops/inkling/slim_checkpoint.py` writes the checkpoint without those matrices.
- LLVQ_XS is 7,749,782,188 bytes to download and LLVQ_XXS 7,136,525,396, against 8,145,313,108 for LLVQ_S
  (*measured*, the three indexes). The 144 records of 2026-11-22 decode to the reconstructions the curve was scored
  with, rounded to BF16, on 644,087,808 values (*measured*, `the_real_records_are_their_reconstructions`). Both sets
  load on Metal through `llvq serve --local` and answer one arithmetic question as LLVQ_S does (*measured*, one
  prompt each, not a score).
- What this does not give. The card memory is that of LLVQ_S: the matrices are decoded to 16 bits at load. Neither
  set was scored through the engine, whose attention kernels hold BF16 where the curve read the f32
  reconstructions, and neither ran on CUDA or on the CPU build. Neither is published. LLVQ_M and the sizes above
  it hand expert layers back in int4 g128 or in the native NVFP4, and the engine has no packed kernel for either
  form.

## 2026-12-06. The Hub card lists the seven sizes of Inkling 2 Mini, and one sentence about 2.47 is corrected; $0

- The card of `Pier-Jean/Inkling-2-Mini-LLVQ-Tetra` carries the range since this day (Hub commit 342c28f9): LLVQ_XXS
  to LLVQ_XXL with file size, bits per parameter, top-1 agreement and state, the rows of
  [inkling-curve](mesures/inkling-curve-2026-12-05.txt) (*measured*; sizes *computed* except LLVQ_S). It says that
  only LLVQ_S is a file, that no engine of ours loads LLVQ_M and above, and where unsloth's files lead. The card was
  read back identical to `docs/hub/inkling2-mini-tetra.md`, and the index the runtime pins did not move.
- The card of 2026-12-05 said its 2.47 bits per parameter divide by 26.4 billion parameters. That was wrong. The
  2.47 is the kernel accounting, 8.059 GB over the 26,070,385,152 parameters of the text model
  ([whole-model](mesures/inkling2-mini-whole-model-2026-11-22.txt)); the files on disk weigh 8.143 GB and read 2.50
  over the same parameters. The card now says so.

## 2026-12-06. LLVQ_XS and LLVQ_XXS are on the Hub, in the repository of LLVQ_S; nothing served changes, $0

- The operator chose one Hub repository for every size, as unsloth does, over one repository a size. Each smaller
  size has a directory in `Pier-Jean/Inkling-2-Mini-LLVQ-Tetra` (Hub commit 5756bb7e): `LLVQ_XS/` and `LLVQ_XXS/`
  hold an index, a checkpoint without the attention matrices the size codes, and `attention.tar`. The index names
  the files the size shares with LLVQ_S at the root, so no file is stored twice: the upload was 1.33 GB.
  `ops/inkling/files_index.py --size` writes such an index, and its run without `--size` wrote the root index again
  byte for byte. `LLVQ_S/llvq-files.json` is that root index under the size's name (Hub commit 48163af9); the files
  of LLVQ_S did not move, and the index the released runtimes pin did not change.
- The library has `inkling2:mini-xs` and `inkling2:mini-xxs`, pinned to commit 5756bb7e. `inkling2:mini`, `latest`
  and the bare name stay LLVQ_S. No release carries these entries yet: v0.1.3 and the ones before it do not read an
  `attention` field.
- Checked before the upload: a pull of both sizes from a local server laid out as the Hub, then a load on Metal and
  one question each. After it: an anonymous pull from the Hub, 246 s for LLVQ_XS (7,749,782,188 bytes) and 114 s
  for LLVQ_XXS (7,136,525,396 bytes), every file checked by size and sha256, then the same load and the same answer
  as LLVQ_S, "The trip lasts 3 hours and 25 minutes." (*measured*, one prompt each, not a score). The library test
  of the two entries fails under three mutants: the root index as XS's file, `latest` given to XXS, S's digest on XS.
- What this does not give. Neither size was scored through the engine, ran on CUDA or on a CPU, or had its speed
  measured. LLVQ_M and the sizes above it are not files.

## 2026-12-06. The seven sizes of Inkling 2 Mini are files on the Hub; the four larger ones run through a slow reference path; $0

- The operator asked for the whole range as files ("je veux toute la gamme"). LLVQ_M, LLVQ_L, LLVQ_XL and LLVQ_XXL
  are the rungs `b03`, `b11`, `b18` and `t24` of [inkling-curve](mesures/inkling-curve-2026-12-05.txt). They hand
  expert layers back as int4 g128 (layers 20 to 23) or in the native form (NVFP4, layers 0 to 19), and LLVQ_XXL
  keeps its two tables in BF16.
- The engine takes a layer's experts in exactly one of three forms, `layers`, `native` or `int4` of the local file;
  a layer given twice or nowhere is refused by name (`llvq-llm/src/inkling/expert_files.rs`, commit 1fc741e7). The
  native and int4 layers are decoded on the host, one expert at a time, and multiplied in f32: a reference path, no
  new kernel. A fused stack without `tables` reads the embedding and the head in BF16 from the checkpoint. On CUDA
  and on a CPU the same path compiles and was not run; a CPU build refuses LLVQ_XXL.
- The files. `native/L00..L19.safetensors` and `int4/L20..L23.tar` sit at the root of the repository and are shared;
  each size has its index in its directory, and LLVQ_XXL its checkpoint with the BF16 tables. The int4 records
  decode bit for bit to the reconstructions `curve.py int4` writes, 4,076,863,488 values, 0 differ; the 20 native
  files are the native checkpoint's tensors byte for byte, 11,466,199,200 bytes (*measured*, `inkint4 check`,
  `range_files.py check`). Hub commit 9af2a22c, 29 files; every file of the seven indexes is on the Hub with its
  size and sha256. The indexes of LLVQ_S, LLVQ_XS and LLVQ_XXS did not change.
- Downloads and one prompt each on Metal, an M3 Max, pulled from a local server laid out as the Hub (*measured*,
  tokens per second after the first token): LLVQ_M 9,022,839,604 bytes, 5.60 tok/s; LLVQ_L 11,468,639,836 bytes,
  1.35; LLVQ_XL 13,664,223,092 bytes, 0.72; LLVQ_XXL 16,877,734,598 bytes, 0.64. Each gave the right duration. The
  rule of the three forms fails under nine mutants.
- The library names `inkling2:mini-m`, `mini-l`, `mini-xl` and `mini-xxl`, pinned to commit 9af2a22c. The card
  lists the seven sizes as files and gives these rates (Hub commit 7937d8cc, read back identical).
- The runtime is 0.1.4 in its sources, with a draft of its notes (`llvq-runtime/release-notes-0.1.4.md`). No tag,
  no archive and no release exists; nothing was pushed.
- What this does not give. No size but LLVQ_S was scored through the engine. The four larger sizes are slower than
  LLVQ_S by a wide margin until a kernel reads int4 g128 and NVFP4 experts, and their card memory was not measured.

## 2026-12-06. The full suite on the Mac before 0.1.4: three tests fixed, and a rotation is not the same bits on macOS and on Linux; $0

- The suite (`cargo test --release --no-fail-fast -- --include-ignored`) gave 1,758 passed and 5 failed on the M3
  Max, *measured*. Two of the five want inputs and were not at fault: `inkling_coded_attention` passes once given
  its slim checkpoint, and `inkling_cpu_prefix_real` wants the real model on a CPU and was not run.
- Fixed. The refusal of an int4 layer named a different expert from one run to the next, since the experts are
  read in parallel; it now names the first in expert order, 60 runs of 60 (commit 39ff9a81). The capture test of
  `inkling_wave1` refused a golden that exists; it now checks it bit for bit and never rewrites it (e7028426).
- `perfbench` `digests_match_the_scorecard` was red on the Mac on `main` too. The cause: `Rotation::new` draws
  Gaussians through `f64::ln` and `f64::cos` of the system math library (`llvq-core/src/rng.rs`), and Apple's `cos`
  is one ulp below the correctly rounded value glibc returns on some inputs, `cos(0.5736893364145131)` for `hrot
  48`. A Python replica with a correctly rounded `cos` gives the Linux digests and with the host's gives the Mac's.
  The test now pins one value a system (7d332bce); the Linux pins did not move.
- What that means beyond the test. A rotation is not stored in a file: it is rebuilt from its seed at every read
  (`llvq-artifact/src/format/decode.rs`, the fused host path, `hfpack`, the Inkling experts). So the same file
  decodes to rotations that differ by one ulp in places between a Mac and Linux. An agent's scan counts 91 such
  rotations on the served 4B, 14 on the 8B and 122 on the 14B; the scan was not reread. The size of the effect is
  one ulp of an f64 entry; "bit for bit" holds within a system and not across the two. Nothing was changed: making
  the draw independent of the system without moving the Linux bits is an operator decision.
- `ops/run.py publish` now deletes from the build Space what left the workspace. The Space held 29 sources of older
  layouts and the CUDA build stopped on a duplicate binary name (981c7af6).
- The card run of the seven sizes is preregistered and stamped (`proofs/preregistration-inkling-range-card-2026-12-06.md`),
  its job written and rehearsed on the Mac for one size, the image built from 981c7af6 (Space sha 467a71f8). The
  launch was refused by the Hub: the prepaid credit is insufficient. Nothing ran, nothing was billed.

## 2026-12-06. The seven sizes of Inkling 2 Mini run on an NVIDIA card; $0.19

- One job on an L4 pulled each size from the Hub by its name, served it with the `llvq` 0.1.4 of our image and asked
  it one or two questions ([inkling-range-card](mesures/inkling-range-card-2026-12-06.txt), job
  `6b159900dccc34da945a35d1`). The seven pass, 4 correctness checks of 4 each (*measured*, one run). The prereg was
  stamped before (`proofs/preregistration-inkling-range-card-2026-12-06.md`); two deviations are written beside it:
  the job does not print the commit of its image, and a first launch was refused for want of credit.
- LLVQ_XXS, LLVQ_XS and LLVQ_S decode at 36 tok/s after a short prompt and hold the same card memory, 7,756 MiB
  after the load and 8,906 after the answers. LLVQ_XXS gives on the L4 the text it gave on the Mac, thinking
  included.
- LLVQ_M to LLVQ_XXL run through the host reference path on CUDA for the first time: 3.71, 0.88, 0.51 and 0.45
  tok/s, with 7,020, 5,068, 3,340 and 2,476 MiB on the card after the load and 5.2 to 12.5 GiB held by the server
  on the host. The M3 Max gave 5.6, 1.3, 0.7 and 0.6.
- Against the signed predictions: the three pass predictions held, the rates held, the card memory held for six
  sizes and missed for LLVQ_XXL (2.42 GiB, 3.5 to 7.5 predicted). The pulls of the small sizes and the length of
  the job were overestimated.
- What this does not give. No size but LLVQ_S is scored through the engine. No long prompt was timed. No release
  archive was installed, and nothing ran on a 16 GB card.
- Card spend on this model: $9.07 of $25 (*computed*). The card's source says the sizes ran on an L4; the card on
  the Hub was not changed.

## 2026-12-06. The pull request of the range is reviewed before 0.1.4: no blocker, seven corrections; $0

- An agent that had not seen our reading reviewed the branch (pull request 64) and found no blocker. Each finding
  was read in the code before it was acted on.
- Two refusals were missing, and both exist now with a test and a mutant seen red (commit 041533f7). A coded
  attention record of a layer past the model's last, or of another shape than its layer reads, loaded with no
  refusal; without the bound the load would panic on the config. A native layer file accepted a stray tensor under
  its experts' prefix.
- What the published files give under the new refusals, *measured*: the 144 real attention records pass, and the 20
  native files on the Hub hold the eight accepted tensors each, read from their headers. A build of the corrected
  code pulled LLVQ_XXS and LLVQ_M from the Hub on the M3 Max and served them: LLVQ_XXS gives the text it gave
  before the corrections, and LLVQ_M gives on Metal the text it gave on the L4, 138 tokens, thinking included.
- The library gave LLVQ_S 2.473 b/param, the kernel's accounting, beside six sizes in file bytes over the text
  model's parameters. It now reads 2.50 like the card's table (7bc6a91e). The card no longer says the two small
  sizes never ran on CUDA. The runtime README names the four larger sizes and the `native` and `int4` keys.
- `perfbench` applies the Apple pins to Apple Silicon alone; an Intel Mac was never measured. A library test whose
  second half no longer ran is rewritten, and a new one refuses an entry that lacks any one of its four pins.
- Left as it is: the capture tests of `inkling_wave1` write a golden from the current code when none exists. That
  predates this branch.

## 2026-12-06. Release v0.1.4 of the runtime: seven sizes of Inkling 2 Mini by name; $0.05

- Pull request 64 is merged (a86f2dda) after a green CI. One CI run was red before it: the ignored test on the
  real attention records read a variable, `LLVQ_INKLING_CONFIG`, that `docs/ENV.md` did not list.
- The workflow `llvq archives` built the five archives from the merge commit. The release was a pre-release while
  its archives were installed, so `releases/latest` kept serving v0.1.3, and became the latest after
  ([llvq-release-0.1.4](mesures/llvq-release-0.1.4-2026-12-06.txt)).
- NVIDIA: installed as a stranger would on an L4, 13 correctness checks of 13, LLVQ_S pulled in 23 s, 7,786 MiB
  after the load and 11,210 MiB after the 8,791-token prompt, first token after 81.72 s (*measured*, one run).
- CPU: installed on 8 vCPU of an EPYC 7R13; Inkling 2 Mini LLVQ_S, Qwen3 4B and Qwen3 8B each answered.
- Apple Silicon: the workflow's archive pulled and served LLVQ_S, LLVQ_XS and LLVQ_M on the M3 Max; LLVQ_M read
  5.6 tok/s. The Linux arm64 and macOS Intel archives build and start and served nothing.
- The card on the Hub names release v0.1.4 and says the sizes ran on an L4 (Hub commit bdbd731e, read back
  identical; the revisions the library pins still resolve). The collection note names v0.1.4 too.
- What this does not give. On NVIDIA the archive served LLVQ_S alone: the six other sizes ran on a build of the
  code before the two refusals of 041533f7. No size but LLVQ_S is scored through the engine or ran on a CPU.
- Card spend on Inkling 2 Mini: $9.12 of $25 (*computed*).

## 2026-12-06. The range is presented up to LLVQ_S; the four larger sizes are "coming soon" (operator); $0

- Operator decision, the same evening as the release: LLVQ_XXS, LLVQ_XS and LLVQ_S are what is released, and
  LLVQ_M to LLVQ_XXL are announced as coming soon. The reason is their speed, 0.45 to 3.7 tok/s on an L4 where
  LLVQ_S reads 36: they answer, and they are not usable.
- The card says three sizes are available and four are coming soon, in its title, its opening, its table and its
  limits (Hub commit a0f99ecb, read back identical). The notes and the title of release v0.1.4 say the same, and so
  does the collection note. The runtime README says the four names are not ready to use.
- What did not change. The binaries of v0.1.4 know the four names and pull them; the files stay in the Hub
  repository; the measured agreement of each size stays on the card. Withdrawing the names from the library would
  take a new release, and it was not asked.
- The condition for "available": a kernel that reads int4 g128 experts and one that reads the native form, or a
  rung of LLVQ_M without its native layer. Neither is costed.

## 2026-12-06. Release v0.1.5: the runtime stops at LLVQ_S, and LLVQ_S is the default the operator keeps; $0.10

- Runtime 0.1.5 refuses `inkling2:mini-m`, `mini-l`, `mini-xl` and `mini-xxl` by name as coming soon; the entries
  keep their pins and carry a marker (commit b689df55, one mutant seen red). Pull request 65 carried it with the
  record of v0.1.4 and is merged (d0a023a9). Release v0.1.5 is the latest
  ([llvq-release-0.1.5](mesures/llvq-release-0.1.5-2026-12-06.txt)).
- The operator first put the smallest size forward ("notre modèle phare ce sera le plus petit Inkling"). The site,
  the READMEs and the installer's hint led with `inkling2:mini-xxs` for about an hour (1aca7494).
- Then the release was installed on an L4 on LLVQ_XXS, preregistered: 12 correctness checks of 13, where the
  prereg asked for 13 (*measured*, one run). After an 8,791-token prompt, a follow-up capped at 256 tokens ends in
  its reasoning with no answer written; LLVQ_S answers it in 76 tokens. The long prompt itself reads as on LLVQ_S:
  80.2 s to the first token, 11,338 MiB after it.
- Operator decision on that result: the default shown is the size that was evaluated, LLVQ_S. The site, the
  READMEs, the installer's hint, the card and the notes run `llvq run inkling2:mini` (28f4c83b); the two smaller
  downloads stay listed and the four larger sizes stay coming soon. `install.sh` was replaced in the release for
  its closing hint alone.
- LLVQ_S on the same release and the same job: 13 checks of 13, 82.2 s to the first token of the long prompt,
  7,786 MiB after the load and 11,146 after the prompt. The CPU archive served LLVQ_S, Qwen3 4B and Qwen3 8B.
- The card on the Hub says LLVQ_S is the default and the size evaluated, names release v0.1.5 and gives what
  LLVQ_XXS did (Hub commit 04381d77, read back identical). The collection note says the same.
- What this does not give. LLVQ_XXS has no GSM8K score and its failed follow-up is one sample. The Apple Silicon
  archive of v0.1.5 served no model. A copy of a larger size pulled with v0.1.4 is still served from the store.
- Card spend on Inkling 2 Mini: $9.22 of $25 (*computed*).

## 2026-12-11. Inkling 2 Mini on CUDA: one visit in fewer kernels keeps every bit and decodes slower; stage A closed; $0.46

- A desk study counted the launches of a decode step of the fused stack (889 counted, plus 175 to 235 the counter
  does not see) and proposed nine folds of the glue into its neighbour kernels, with the same operations in the same
  order ([inkling-visite-etude](mesures/inkling-visite-etude-2026-12-11.txt)). They were built behind
  `inkrun --visit fold`, held byte for byte on the Mac by a host replay with 17 mutants killed, and preregistered
  (`proofs/preregistration-inkling-visite-a-2026-12-11.md`, stamped).
- One job a card ran them against the served path ([inkling-visite-a](mesures/inkling-visite-a-2026-12-11.txt)).
  Every logits file is identical, at 32 and 2,000 tokens, full and bounded cache, rollback included. The step falls
  from 889 counted launches to 529. It decodes at 0.9304 [0.9284, 0.9324] of the plain step on the L40S, 67.31
  against 72.46 tok/s, and at 0.9508 on the L4 (*measured*, five alternated rounds). The rule asked for 1.05: stage
  A is closed (`ETAT.md` §6), and CERVEAU gains K11.
- The step is device-bound, now measured: the host issues the plain step in 4.68 ms of 13.80 on the L40S. The folds
  that run behind a ticket cost more device time than the kernels they replace, the gate fold about 1 ms a step;
  the two epilogues and the merged message kernel gain. The prediction of 75 to 84 tok/s on the L40S was the fifth
  on this path to be too high, and the first with the wrong sign.
- The first attempts stopped at the job script's image guard, which read `inkrun`'s exit code under `pipefail`
  (deviation 1 beside the prereg). Five jobs, $0.46 (*computed*); card spend on Inkling 2 Mini $9.68 of $25.
- The code stays on branch `debit/inkling-visite-2026-12-11`, behind its switch, off by default; nothing served
  changes.

## 2026-12-11. Inkling 2 Mini's own block drafter, measured on the Mac: accepted often enough, verified too dearly; $0

- The checkpoint's `mtp.safetensors` (317.9 M BF16 parameters, a 3-layer block drafter of 8 positions fed by four
  hidden states of the target) was downloaded on the operator's go and replayed offline on the served LLVQ_S model's
  own taps. Tokens a pass at K = 7: chat 2.19, code 3.14, reasoning 3.62 (*measured*).
- The engine's 3-row step costs 5.01 decode steps at 500 tokens of context and 9.29 at 4,000 (*measured*), because
  its several-row path widens the attention matrices to f32 at every call; every block length projects under x1
  (*computed*). Gate: not worth building on this evidence, the verify step failed
  ([inkling-brouillon-mac](mesures/inkling-brouillon-mac-2026-12-11.txt), claim D5).

## 2026-12-12. The Mac and CUDA night branches become one branch; one auto rule type, three audit fixes; $0

- Branch `debit/inkling-recopie-2026-12-12` (the Mac's block drafter, copy drafts and night levers) merges into
  `debit/inkling-nuit-refacto-2026-12-12`. Each duplicate is kept once in `inkling/spec_auto.rs`: `GenOut`,
  `DraftSource`, the host argmax, and `AutoK`, now a draft count plus a rule. CUDA keeps its calibrated rule
  (`AutoK::TUNED`, 5,0.8,0,0,8,0), the Mac its bucket rule (`AutoK::METAL`, kmax 7, tau 0.3): they price a draft
  differently and neither was measured on the other backend. Both loops run behind `AutoTarget`; replay tests hold
  each to its loop before the merge. Mac gates on the real model: every xident pair equal, logits sha256
  acc472f2, every inkspec generation the plain one.
- The served NVRTC units' texts move to `inkling/units.rs`, on every build, and a test pins their six hashes.
- Audit S1: a rows commit that fails part way poisons the cache, which every forward then refuses. Audit S5: a pass
  commits neither a stop token nor the rows after it, so a second turn on the cache gives plain decoding's tokens.
  Not yet in the Mac's fixed-k loop. Audit B1: four raw records over 1 MB are kept gzipped.
- Phase 1 kept five switches: `bar`, `prefetch`, `downslot`, `down2`, `gu2` and the `all` and `best` lots were taken
  out of the switches the same day, their kernel text left in the units so the hashes do not move; `inkrun`'s
  prompt-path arms `p` and `l` were removed too.
- One decode engine, `llvq_llm::decode`: a `Target` trait (feed, step, a rows pass with taps and a token gate, max
  rows, exactness, mark and rollback, stop tokens, a prior cost of a rows pass), a `DraftSource` trait (the Inkling
  head on CUDA and Metal, the context copy for any target, the Qwen drafter model) and a `Policy` (plain, fixed k,
  auto). Inkling on CUDA and Metal, Qwen's 4E chain verify (`speculative_greedy`, `lookup_greedy`) and any eager
  `CausalLm` (one row, so plain decoding) run through it. `lookup_draft` is now a call of the copy matcher. The auto
  rules read their rows prior from the target, CUDA's L4 estimate and the Mac's slope 0.5, with the same decisions
  on their replay tests. The Mac's fixed-k loop commits only the rows the gate keeps (audit S5) and restores its
  taps and deferred rows on every exit (S7). The Mac switches of `layers::phases` are resolved once into booleans
  when they are set; the seven CUDA switches stay process-wide. `docs/inkrun.md` sorts `inkrun`'s flags into served
  options and one-measurement flags. New card scripts source `ops/jobs/lib-card.sh` for their preflight; the 32
  earlier ones are named by stamped preregs and are left as they ran.

## 2026-12-13. Inkling 2 Mini on CUDA: the server decodes speculatively behind an option, with the plain answers; $0.85

- `llvq serve --speculative on` runs the auto loop (`TUNED`, `copy-gate+head`, wide and shared rows kernels) for
  greedy Inkling 2 answers on CUDA, with the drafter named by `mtp` and `mtp_config` in the local file. It is off by
  default. On one L40S it decodes an edit at 176.9 tok/s (x2.637 over the plain server), reasoning at 124.5
  (x1.735), code at 86.5 (x1.202) and chat at 79.0 (x1.099). All 30 answers equal the plain server's, and the peak
  is 10.51 GiB against 9.85 (*measured*, job 6b1df4ff83f78225c4a1f0ab, prereg d4da0c76,
  [inkling-perf](mesures/inkling-perf-2026-12-13.txt)). Kept by its rule; the default is the operator's decision.
- The head's ledger (seventh field of `--spec-auto`) is dropped: w0 at 2,000 positions moves +0.002 against a +0.03
  bar, so `TUNED` stays the only rule (`ETAT.md` §6).
- The greedy pick on the card (`inkrun --device-pick on`) is kept off by default: x1.012 on plain decoding and
  x1.018 to x1.029 on the auto loop, with the same tokens.
- Replaced in `ETAT.md` §2, `CLAUDE.md` and claim D6: Inkling's speculative decoding was a bench that `llvq serve`
  did not run, read in `ETAT.md` as reasoning at 135.1 tok/s against 72.5 plain on the L40S
  ([inkling-nuit-cuda](mesures/inkling-nuit-cuda-2026-12-12.txt) section 14).

## 2026-12-13. Inkling 2 Mini on CUDA: the int8 attention and the speculative loop served by default; the bench's embedding erratum; $0.75

- The operator served both forms by default on CUDA ("Go int8", "Spec défaut oui"; commits `4f09464d` and
  `291582b5`). One L40S job checked them (job 6b1e45d4cc12545d6566512b, prereg ab6adb15,
  [inkling-serve-q8](mesures/inkling-serve-q8-2026-12-13.txt)). The server with no form flag runs the int8
  attention and the speculative loop and gives the `spec-int8` server's answers, 16 of 16. That server decodes
  reasoning at 130.03 tok/s, code at 92.56, chat at 86.48 and an edit at 172.89, peak 9.95 GiB, with the plain int8
  server's answers, 30 of 30. The speculative default holds by its rule. The int8 default is not confirmed as
  written: under the speculative loop it reads x0.986 of BF16 on the edit, where the rule asks x1.00 on every kind,
  so reverting `4f09464d` is the operator's decision. `--p1 five` reads x0.995 to x0.999 in the server and stays off.
- Every CUDA `inkrun` job that timed the speculative loop, twelve from 2026-12-11 to 2026-12-13, passed no
  `--embed-tables`, so it decoded the checkpoint's BF16 embedding and not the served int4 table. The list, and what
  stands, are in [ERRATUM-inkling-inkrun-embedding](mesures/ERRATUM-inkling-inkrun-embedding-2026-12-13.txt); the
  journals are not edited. The anomaly N10 is explained by it (CERVEAU D17, numbered D10 on its branch) and leaves the list.
  `card_inkrun_served` in `ops/jobs/lib-card.sh` now refuses such a line, with a self-test in CI
  (`ops/jobs/test_lib_card.py`), and `METHODE.md` §2 takes headline figures from `llvq serve`.
- Replaced in `ETAT.md` §2: the speculative loop as an option of `llvq serve`, off by default, at 176.9 tok/s on the
  edit and 124.5 on reasoning with the BF16 attention ([inkling-perf](mesures/inkling-perf-2026-12-13.txt) lead 3).
  Replaced in `ETAT.md` §5: the open question of the default, and the code ratio x1.202 against `inkrun`'s x1.383.
  Replaced in claim D6: `inkrun`'s reasoning at 135.1 tok/s (x1.865) on the L40S as the bench of the served model;
  it now names the BF16-embedding variant. Replaced in `CLAUDE.md`, `docs/inkrun.md`, `docs/ROADMAP.md` §2.10 and
  `llvq-runtime/README.md`: the speculative loop off by default, and the BF16 server's figures as the served ones.
- The rows of `docs/data/inkling-stats.csv` whose `job_id` is one of the erratum's twelve jobs were read on that
  variant (the speculative and memory rows as figures, the plain rows as step timings). The file has no flag field:
  the rows stay as they are, and the erratum is their flag. Seventeen rows of the served-forms job are added.

## 2026-12-13. Inkling 2 Mini on CUDA: the public DFlash2 drafter in the engine, dropped served; $0.98

- A replay at $0 on the Mac read DFlash2's acceptance on the sealed file's taps: 4.78 / 4.33 / 3.04 tokens a pass at 7
  drafts against the head's 3.62 / 3.14 / 2.19, a GO on acceptance
  ([inkling-dflash2-replay](mesures/inkling-dflash2-replay-2026-12-13.txt)). DFlash2 was then ported to the engine
  as a second drafter, on candle tensors, and `llvq serve` uses it when the local file names `"drafter": "dflash2"`.
- One L40S job served it beside the head: 30 of 30 answers equal on four speculative servers, but DFlash2 over the head
  reads x0.949 on reasoning and x1.017 on code in BF16, x0.947 and x0.986 in int8, under a bar of x1.10 (*measured*,
  job 6b1e5ef983f78225c4a24b01, [inkling-dflash2-card](mesures/inkling-dflash2-card-2026-12-13.txt)). Dropped by its
  rule; every signed prediction of the served ratios failed. At a fixed 7 drafts it leads the head x1.233 to x1.399.
  Its 6.9 ms block against the head's 2.1 to 3.0 ms chains, and the auto rule's cap at 5 drafts, explain the loss
  (claim D9, `ETAT.md` §6). The drafter stays selectable and off by default.

## 2026-12-13. Inkling 2 Mini on CUDA: the server verifies on the wide rows and picks on the card; STEADY dropped; $0.87

- One L40S job read three levers of the speculative server's verify pass, one server over the one before, with 30 of
  30 answers equal to the plain server's on all four speculative servers (*measured*, job 6b1e7ed283f78225c4a2791c,
  prereg c9244a3d, [inkling-rows](mesures/inkling-rows-2026-12-13.txt)). The wide rows kernels read x1.055 to x1.090
  over the shared ones, served since fd82b622 without an A/B inside the loop: kept (D10). The greedy pick on the card
  reads x1.019 to x1.060: kept (D11). The auto rule STEADY reads x0.986 / x1.012 / x0.992 / x1.001 of TUNED: dropped,
  its default switch reverted by 632586fa (D12, `ETAT.md` §6).
- The served form on branch `debit/inkling-rows-2026-12-13` decodes reasoning at 144.20 tok/s, code 102.61, chat
  95.42 and an edit 193.93, x1.836 / x1.300 / x1.210 / x2.644 over the plain server, int8 attention, peak 9.86 GiB.
- Replaced in `ETAT.md` §2: the speculative server was an option off by default, with the int8 attention and the
  greedy pick on the card off by default too, and read an edit at 176.9 tok/s, reasoning 124.5, code 86.5 and chat
  79.0 in BF16 attention on the shared kernels ([inkling-perf](mesures/inkling-perf-2026-12-13.txt)). The two
  defaults of the operator's go of the same day (int8 attention 4f09464d, speculative loop 291582b5) had not reached
  `ETAT.md`; they are written there now. The same figures are replaced in `llvq-runtime/README.md`.
- Replaced in `ETAT.md` §5 and `ROADMAP.md` §5: the speculative loop on by default and the greedy pick on the card on
  by default were open decisions. The first was taken by the operator's go, the second by this measurement under the
  operator's standing instruction to integrate a kept lever; what stays open is their publication.
- Replaced in CERVEAU K12: the greedy pick on the card was not wired into `llvq serve`.

## 2026-12-13. The day's code consolidated after the served gain; $0

- A fresh audit of the day's Rust and scripts found 57 findings, 3 of them blockers
  ([audit-code-2026-12-13](archive/audit-code-2026-12-13.md)); the small ones were fixed with a test and, where a
  guarantee was added, a mutant ([inkling-consolidation](mesures/inkling-consolidation-2026-12-13.txt)). No served
  default, kernel or unit hash moved, and the Mac's bit-identity gates hold.
- Speculative sampling and the sort-free sampler reached `llvq serve` the same day, at $0 on the Mac: the sampler draws
  a token in 0.49 ms against 3.07 at T = 1.0
  ([inkling-sampler-host](mesures/inkling-sampler-host-2026-12-13.txt)), and a replay on recorded rows read the
  tokens a pass the method gives ([inkling-spec-sampling-replay](mesures/inkling-spec-sampling-replay-2026-12-13.txt)).
- `inkrun --spec-moe` defaults to `SpecRows::SERVED` (wide) since the wide rows were served; it defaulted to `slot`
  before, so an older command line without the flag now runs other arms. The reports record `moe`.
- Replaced in `ETAT.md` §2 and `ROADMAP.md`: a sampled answer decoded one token a step, and speculative sampling was
  a lead of several days. Replaced in claim D7: its scope said the speculative option was off by default.

## 2026-12-13. Inkling 2 Mini on CUDA: sampled answers go through the speculative loop, with the plain sampler's distribution; $0.70

- One L40S job served speculative sampling with the head and with DFlash2 against one step a token, at T 1.0 and at
  T 0.7 with top_p 0.9 (*measured*, job 6b1e8e1783f78225c4a28c6d, prereg 307f92bb and its deviations D1 to D5,
  [inkling-sampling](mesures/inkling-sampling-2026-12-13.txt)). The quality gates pass: 30 of 30 greedy answers
  equal, the five-token chi-square and the four mean ln p tests. Both drafters are KEEP by the rule. With the head,
  the served drafter, reasoning reads x1.418 and x1.435 over the plain sampled server, code x1.115 and x1.142, chat
  x1.068 and x1.044, an edit of 600 tokens x1.866 and x2.006 (D13).
- The plain sampler without a full sort costs the card's CPU +0.361 ms a token at T 1.0 over a greedy step (D14).
- DFlash2 reads at or above the head on sampled answers, separated on code at T 0.7 only (D15); on greedy answers it
  still loses (D9). Which drafter serves sampled answers by default is open (`ETAT.md` §5).
- Replaced in `ETAT.md` §2 and `llvq-runtime/README.md`: "a temperature above 0 decodes one token a step"; and in
  the runtime README, "no card has measured it yet".
- Replaced in `ROADMAP.md` §2.10: the lead "speculative sampling at a temperature above 0" becomes what remains of it
  (acceptance on the device, top_k and penalties, a stopping rule fitted for sampling, more prompts and seeds).

## 2026-12-13. The day's branches joined on the consolidation branch; $0

- `debit/inkling-sampling-2026-12-13` and `debit/inkling-perf-2026-12-13` were merged into
  `debit/inkling-consolidation-2026-12-13`. The DFlash2 line had left the perf branch at 0ebbf345, before its last
  three commits: the N10 reading, the journal of job 6b1e45d4 and the erratum with its served-form guard.
- Claims D9 and D10 of the perf branch are now D16 (the int8 attention and the speculative loop as defaults) and D17
  (the BF16 embedding of the bench explains N10); the other branches had used D9 to D15 first.
- In `docs/data/inkling-stats.csv` the rows of jobs 6b1e7ed2 and 6b1e8e17 moved from `seq` 2 and 3 to 3 and 4, after
  the 17 rows of job 6b1e45d4, which ran before them; no value changed.
- The erratum file said "inkling-refactor-gate.sh never ran (no row in jobs.csv)" and "it named refactor-gate, which
  never ran". Job 6b1de78fcc12545d65661290 ran on an L40S and read the BF16 embedding like the others; the file now
  lists thirteen jobs ([erratum](mesures/ERRATUM-inkling-inkrun-embedding-2026-12-13.txt)).
- Replaced in `ETAT.md` §2: the perf branch's "answers at a temperature above 0 take the plain loop" (about 72 tok/s
  under BF16, 79 under int8), "the greedy pick on the card stays off by default and is not in the server", and the
  int8 speculative server at 130.03 / 92.56 / 86.48 / 172.89 tok/s as the served figures. The served form is now the
  wide rows with the pick on the card (144.20 / 102.61 / 95.42 / 193.93, arm s2 of inkling-rows) and sampled answers
  through speculative sampling (inkling-sampling).
- Replaced in `ETAT.md` §5: "the greedy pick on the card on by default" as an open decision (served since the rows
  job); "reverting the int8 attention default" reworded as the decision to keep it or revert 4f09464d, unchanged in
  substance; and the open code ratio x1.202 against `inkrun`'s x1.383 (CERVEAU N10), explained by D17.
- Replaced in `ETAT.md` §6: the STEADY row said "the server's loss is not explained"; it is closed as not separated
  from TUNED, inside the job-to-job spread. A row for `--p1 five` in the server is added.
- Replaced in `ROADMAP.md` §2.10: the lead "the code ratio of the server against the bench" (N10) by "the server's
  excess a pass". Replaced in `llvq-runtime/README.md` and `docs/inkrun.md`: the perf branch's "a temperature above
  zero decodes one token a step", the int8 server on the shared rows as the headline, and "`--device-pick` not wired
  into `llvq serve`". Replaced in `CLAUDE.md`: the decode paragraph, which named only greedy answers and the int8
  attention as the server's defaults.

## 2026-12-13. Windows, stage 1: the code builds for Windows on paper, nothing has run there; $0

- The CUDA backend gate is the cfg `llvq_cuda`, set by three build scripts on Linux and Windows: 351 code lines and 14
  comments that said `target_os = "linux"` for "CUDA". On Linux the cfg holds where the old gate held.
  `ops/check_os_gates.py` lists the 3 system gates left outside `llvq-platform`, each with its reason.
- `llvq-platform`, a tenth crate, holds the system calls: directories, private files, file identity, positioned reads,
  the detached background server, console colour, power throttling, store paths, the VRAM spill guard
  (`LLVQ_SYSMEM_CHECK`). The Unix bodies are the code they replace. On Windows the store moves to
  `%LOCALAPPDATA%\llvq` and the module cache to `%LOCALAPPDATA%\llvq\modules`.
- `ops/check-windows-types.sh` type-checks the workspace for `x86_64-pc-windows-msvc`, the CUDA half included, with
  zero clippy warnings. CI gained `windows` (`windows-latest`) and `windows-types`, not yet run.
  [`windows.md`](windows.md) gives the WSL2 route, the native route, `ops/windows/install.ps1` and the checklist for
  the day a Windows PC is available. Journal: [windows-stage1](mesures/windows-stage1-2026-12-13.txt).

## 2026-12-13. The Windows branch joined on the consolidation branch; $0

- `windows/stage1-2026-12-13` was merged into `debit/inkling-consolidation-2026-12-13`. The decode engine's code written
  after the Windows branch was cut gated eight more lines on `target_os = "linux"` for the CUDA backend (speculative
  sampling and the drafter choice); they say `llvq_cuda` now, and `ops/check_os_gates.py` still lists three system
  gates. That code added no system call, so `llvq-platform` is unchanged.
- The Mac and Linux gates, the four Windows type-checks and the Mac bit-identity gates on the real Inkling 2 Mini model
  hold on the merge. Nothing has run on Windows; `windows.md` stays UNVERIFIED.

## 2026-12-13. Windows, the first CI run: the CPU build runs, 11 tests failed on four causes; $0

- The `windows` job built `llvq.exe` under MSVC, ran `llvq --version` and passed the Win32 tests of `llvq-platform`.
  Of the library tests, 11 failed: 7 on CRLF line endings from the runner's `core.autocrlf=true` (kernel hashes, a
  fixture, the banner), 2 because a Windows directory became a Hub repo id (a product defect), 1 on a Unix rule that
  asked the host whether `/h` is absolute, and 1 on a 5 ns instant a Windows clock cannot hold.
- Fixed on `windows/ci-fix-2026-12-13`: a `.gitattributes` that checks out LF on every OS, with a test that refuses a
  carriage return in any kernel text by file name; Windows path shapes read as directories on every OS; the Unix rule
  judged on the text; the test instant at 500 ns. No hash moved on the Mac, and no test was gated off Windows. The
  rerun on Windows is pending. Journal: [windows-ci-first-run](mesures/windows-ci-first-run-2026-12-13.txt).

## 2026-12-13. Refactor 2: one decode loop, one options value, the card checks in one library; $0

- One skeleton, `decode::engine::drive`, runs every decode policy, greedy and sampled. The sampled rule decides before
  the draw from a `PreDraw` only, so a rule cannot read a draw's fate. Greedy tokens are bit for bit and the seeded
  sampled outputs are kept, both pinned before the change. Ten mutants are red. Audit finding C1.
- The Inkling 2 options of `llvq serve`, `inkspec` and `inkrun` are one value, `InkOptions`, built by one function.
  Each default is stated once, and inkrun's three departures are named. No `OnceLock` is left. Tests check that the
  three binaries resolve the same defaults and that the README table matches the code. No option was renamed and no
  served default changed. Audit findings C2 and B13.
- `ops/jobs/lib-card.sh` holds the job checks: the server, the memory poller, the served-form guard derived from
  the stated flags, the identity gate and the cross-check. Its test catches 18 mutants. A template passes its dry
  run. Audit findings D10 and D11.
- The card gate `inkling-refactor2-gate.sh` is written and stamped, and was not launched. It costs about $0.54, at
  most $0.90. The CUDA paths have only been type-checked.
  Journal: [inkling-refactor2](mesures/inkling-refactor2-2026-12-13.txt).

## 2026-12-13. Refactor 2 on the card: the greedy loop holds, the speculative sampled text is not reproducible per seed; $0.41

- One L40S job (6b1ede42, code 24c2c8df) ran the card gate of refactor 2. Its 30 greedy answers equal the plain
  server's, the served-form guard and both distribution gates pass, and the greedy kinds read x1.001 to x1.011 of the
  published figures. Three jobs of the served greedy form now agree within 1.2 % on every kind.
- Three of the four sampled kinds read outside the prereg's 2 % band (x0.897, x1.075, x1.076). That is no regression
  verdict. Against the sampling job, the plain server gave the same answers for the same seeds, 358 of 358, but the
  speculative sampled server gave other texts on all 28 timed answers, so the two jobs timed other texts. The likely
  cause is the auto rule's pricing from measured wall-clock costs; it is not established, and a change of the seeded
  speculative outputs by the refactor on CUDA is not ruled out. CERVEAU gains D18 and the anomaly N11.
  Journal: [inkling-refactor2-gate](mesures/inkling-refactor2-gate-2026-12-13.txt).

## 2026-12-13. The pass levers on the card: the fused commit is kept, the folded packs are dropped; $0.57

- One L40S job (6b1ef82b, code df137d3b) read two levers of the speculative server's verify pass, one server over the
  one before. The commit of a pass in one launch reads x1.043 / x1.031 / x1.042 / x1.027 on reasoning / code / chat /
  edit: KEEP. Folding the pack launches into the output projection reads x0.983 / x0.997 / x0.989 / x0.971 over it:
  DROP. Every speculative server gives 30 of 30 answers equal to the plain server's.
- The job ended with exit 1 after measuring: its `inkrun --spec` line named `--spec-draft` without `--spec-auto`, so
  V(rows) inside the loop and the cross-check are missing. Two earlier submissions stopped at their preflight
  (deviations E1, E2), $0.03 together. CERVEAU gains D19 and D20.
  Journal: [inkling-pass](mesures/inkling-pass-2026-12-13.txt).

## 2026-12-13. The L4's starting point: the served form and its kernel census; $0.48

- One L4 job (6b1f1d94, code 6ce925f3) fixed the reference later L4 jobs are read against. At temperature 0 the
  served server decodes 62.23 / 57.13 / 46.54 / 79.04 tok/s on reasoning / code / chat / edit against 41.59 / 41.83 /
  41.88 / 37.35 for the plain server (x1.496 / x1.366 / x1.111 / x2.119), 30 of 30 answers equal, peaks 9.71 and
  9.01 GiB. The L4 becomes the reference card for a 16 GB consumer card.
- Two facts move the kernel plan. On the L4 the glue is 28 % of the one-row step (7.50 of 26.40 ms of drained
  census), not half as on the L40S. A row added to a pass costs about 8 ms there, 0.36 of the L4's step, mostly in
  the experts: that bounds the speculative gain at x1.50 on reasoning, against x1.84 on the L40S.
- Of the prereg's predictions, the plain step, the plain server, the peaks, identity and the T 1.0 ratios held; the
  reasoning and edit ratios fell below their ranges, and the rows pass was cheaper at 1 row and dearer at 8 than the
  L40S's shape predicted.
  Journal: [inkling-l4-base](mesures/inkling-l4-base-2026-12-13.txt).

## 2026-12-13. Inkling 2 Mini on CUDA: the head's q on the card passes read validly, the rows' p does not, a seed gives one answer; $0.93

- One L40S job (6b1f0229cc12545d65671610, 31.1 minutes) served four sampled servers one after the other: plain, the
  head with the fixed cost table on the host path (h0), the head's q on the card (h1), and the rows' p on the card
  too (h2), with a check arm. Every pass phase was timed with host clocks.
- The prereg's gate 4 failed for the plain server and for h2 alike, with chi2 1.29e12 on 1 df. The cause is the gate:
  the first sampled token is the role marker at probability 1 - 1.55e-9. The gate keyed it by its literal text, while
  the server writes no special token. Read with the server's mapping it passes and says nothing (deviation E2). The
  literal verdict is levers OFF. Read validly, the head's q passes its rule: x1.107 / x1.090 / x1.067 / x1.083 at T
  1.0, with the host's drafts answer for answer. The rows' p reads x1.022 on reasoning and stays off. The operator
  decides on the head's q.
- The fixed table makes a seed give one answer: 7 of 7 repeats, 358 of 358 across server starts, and the plain server
  388 of 388 against the previous job. This closes N11 of the refactor 2 gate. The sampled figures of `ETAT.md` §2
  were the sampling job's under wall-clock prices: head at T 1.0 107.79 / 84.93 / 81.46 / 134.07 tok/s (x1.418 /
  x1.115 / x1.068 / x1.866), at T 0.7 109.72 / 88.22 / 80.09 / 145.53, peak 9.73 GiB. They are replaced by h0's,
  100.34 / 91.79 / 82.34 / 106.02 at T 1.0. Each seed now decodes another text, and the drafts a pass did not move.
- The "rows read" phase, 2.7 to 7.6 ms a pass, is mostly the wait for the rows pass on the device: reading up to
  2.38 fewer rows a pass does not shorten it. What sampling still adds over a greedy pass is 1.6 to 1.7 ms a pass.
  Journal: [inkling-headq](mesures/inkling-headq-2026-12-13.txt).

## 2026-12-13. The glue's sums in the tree order on the L4: dropped, and router near-ties are common; $0.51

- One L4 job (6b1f38ef, branch `noyau/inkling-liaison-2026-12-13`) read the glue's float sums as fixed trees against
  the served chain order. The plain step reads x1.0173 against the keep rule's x1.10: DROP. The glue's drained time
  fell 0.36 ms a step, and two tree kernels (post-attn, msg) were slower than their chain kernels.
- The tree order sends 920 of 14,352 expert visits to another set of experts, where the prereg predicted 0 to 15;
  the chain margins there start at 3.87e-07. So 30 of 34 answers change between the orders, while KL mean is
  0.000308 and top-1 296 of 300. Any change of the glue's sum order is class B with other expert choices.
- A first launch was refused on the Mac for the missing `--any-flavor` (deviation E1), at no cost. CERVEAU gains D26.
  Journal: [inkling-liaison](mesures/inkling-liaison-2026-12-13.txt).

## 2026-12-14. The int8 attention four weight rows a warp on the L4: bit-identical, +2 %, dropped by the letter; $0.51

- One L4 job (6b1f4b21, branch `noyau/inkling-attn-mma-2026-12-13`) read `--attn-quad on` against today's int8
  kernels. Every identity gate passed 30 of 30 and the logits were equal. The plain step reads x1.022 against the
  rule's x1.03: DROP by the letter, with no other arm failed. No kind loses; reasoning and the edit gain about 3 %.
  Serving it anyway is an open decision of `ETAT.md` §5, off if silent.
- The job printed its kernel census empty: its reading looked under a key the JSON does not have. Read from the raw
  files, the quad rows products are not faster than today's at 1 to 4 rows, against the x0.85 to x0.40 predicted.
  CERVEAU gains D27. Journal: [inkling-attn-mma](mesures/inkling-attn-mma-2026-12-13.txt).

## 2026-12-14. Verify passes of up to 16 rows on the L4, first job: the edits gain 5 %, the rest at the floor; $0.49

- One L4 job (6b1f59de, branch `debit/inkling-rows16-2026-12-13`) read `--rows-max 16` against 8. The edits read
  x1.048 and x1.052, above the x1.03 bar; reasoning, code and chat read x0.992, x0.990 and x0.993, at the x0.99 floor.
  DROP by the letter; `--rows-max` stays 8. Identity 26 of 26 on both servers.
- The three greedy kinds should have read x1.00: their passes hold 8 rows or fewer. The lever's branch is making
  those passes run exactly as under the 8-row bound, and the verdict waits for the job of the fixed code.
  Journal: [inkling-rows16](mesures/inkling-rows16-2026-12-13.txt).
- Merged beside it, not measured: `--experts-lead`, each routed expert decoded once for the slots naming it, off by
  default, refused with `--rows-max 16`; its L4 job is prepared. The night's arrival job
  (`ops/jobs/inkling-l4-arrival.sh`) reads the base job's served form against the same form with every bit-identical
  lever on.

## 2026-12-14. Inkling 2 Mini served on the Mac, and the rows pass still too dear for the speculative loop; $0

- `llvq serve` on the M3 Max decodes 33.8 / 34.8 / 35.2 tok/s on reasoning / code / chat and 28.9 on the edit,
  greedy, in 14.20 GB at the peak, against 26.9 to 27.1 on 2026-11-26 before the one-row levers. Sampled answers
  cost nothing measurable. `inkrun` in the served form gives the server's answer token for token.
- A 4-row exact verify pass costs 2.43 one-row steps, from 2.49 to 2.58: the rows routing now runs a threadgroup a
  row and the served top-8 form (6c551c0c). The expert-shared MoE, rewritten in registers (34dc17c5, off), is slower
  at 2.77, and a one-launch int4 head for the rows was reverted. D5 stands; the speculative loop is not wired on
  Metal. Journal: [inkling-mac-serve](mesures/inkling-mac-serve-2026-12-13.txt).
- The copy-only speculative loop on Metal (07abc27a): copies from the context behind the copy gate, verified by
  the rows kernels, no drafter, behind `llvq serve --speculative on --spec-draft copy-gate`, off by default. An
  8-row pass costs 3.95 one-row steps. The edit decodes x1.204 faster capped at 600 tokens and x1.402 at 2,400,
  every answer equal over two turns; reasoning, code and chat read x0.978 pooled, under the prereg's x0.98, so it
  is not served. Journal: [inkling-mac-copy](mesures/inkling-mac-copy-2026-12-14.txt).

## 2026-12-14. The night's arrival on the L4: x1.08 on reasoning, x1.11 on the edit, and the experts lead kept; $0.54

- One L4 job (6b1f72b3, image 67c796c9) read last night's served form against the same form with the night's
  bit-identical levers, in one job. Reasoning / code / chat / edit gain x1.081 / x1.042 / x1.025 / x1.108; the server
  decodes 64.31 / 56.46 / 45.85 / 85.03 tok/s, x1.600 to x2.359 over plain. Every answer is equal across the four
  servers.
- The experts lead passes its keep rule: the one-row step x1.065, the speculative server x1.009 to x1.072, the logits
  equal. The one-row step had been running its experts on slower kernels than the rows passes. CERVEAU gains D28.
  Journal: [inkling-l4-arrival](mesures/inkling-l4-arrival-2026-12-14.txt).

## 2026-12-14. Speculative sampling's card levers on the L4: both off; $0.59

- One L4 job (6b1f6890, image 67c796c9) read the head's q on the card and the draws on the card. Every gate passes.
  The head's q reads x1.027 on reasoning at T 1.0, under the x1.03 bar by less than the order of the servers may
  cost; on the L40S it read x1.107. The draws on the card read x0.966 to x0.983 on three kinds: the draw kernel costs
  2.95 ms a pass, more than the host work it removes. Both stay off.
  Journal: [inkling-sampled2](mesures/inkling-sampled2-2026-12-13.txt).

## 2026-12-14. Verify passes of up to 16 rows on the L4, second job: kept, not served; $0.49

- One L4 job (6b1f81c4, branch `debit/inkling-rows16-2026-12-13` after 9d03ddbc) ran the servers in the reverse
  order, r16 before r8. The edits read x1.052 and x1.061; reasoning, code and chat x1.013, x1.001 and x1.006.
  KEEP by the rule; the first job's floor was the order of the servers. CERVEAU gains D29.
  Journal: [inkling-rows16-r2](mesures/inkling-rows16-r2-2026-12-14.txt).
- Not served: the job ran the commit per ring without the experts lead and the quad attention, whose kernels hold 8
  rows, and both are served since 2026-12-14. `--rows-max` stays 8; 16-row lead and quad kernels are owed.

## 2026-12-14. The night's levers in the runtime: the quad attention served, the tree glue refused by the server, CI green again; $0

- `--attn-quad on` is served by default on CUDA (ETAT §5, decided): its own job missed its x1.03 bar at x1.022, and
  it is served because it is bit-identical and the arrival job's served whole ran it. With the fused commit and the
  experts lead, the L4's default server is the arrival job's a2: 64.31 / 56.46 / 45.85 / 85.03 tok/s.
- `llvq serve` refuses `--glue-sums tree` by name: the order was dropped on the L4 (D26) and is class B; it stays
  `inkrun`'s measurement mode.
- The CI had been red since 56452a7a on one test, `sampled_seeded_outputs_are_as_recorded`: macOS's `expf` differs
  by one rounding from glibc's and the Windows UCRT's on some arguments, which moved `ln p` and not the tokens. The
  test pins the tokens for every host and `ln p` per host family; a seed reproduces a sampled answer on one host.
- The README gains the served default's figures on the L4, the L40S and the Mac, each from its journal.


## 2026-12-14. Release v0.1.6 prepared: the speculative loop for a pulled LLVQ_S; $0 so far

- The Hub repository gains the draft head at its root, `mtp.safetensors` (635,801,416 bytes, the block drafter of
  thinkingmachines/Inkling-2-Mini, apache-2.0) and `mtp-config.json`, and a root index that lists them (revision
  a51a4a90, operator). The library pins `inkling2:mini` to it: 8,781,115,286 bytes to download, index sha256
  96d6faad. LLVQ_XS and LLVQ_XXS keep their pins and the plain loop: the loop was measured on LLVQ_S only.
- Before that pin, the pulled files named no drafter, so a release would have served the plain loop on every
  pulled size, with a line in the log. The engine reads the head only from the local file a pull writes, and the
  index of 2026-12-06 had none.
- `FileIndex::check` now refuses an absolute or climbing path under the drafter's four keys, as under the others.
  `ops/inkling/files_index.py --drafter head` writes the index that lists the head.
- A copy of LLVQ_S pulled before v0.1.6 stays served on the plain loop. The new index pulls into a new directory, so
  getting the loop means `llvq rm inkling2:mini` and 8.78 GB again.
- The install job gains `SPEC_CHECK=1`: the loop on with the head drafter in the server's log, then six greedy
  answers against a second server with `--speculative off`. Its prereg is stamped
  (`preregistration-inkling-install-card-v0.1.6-2026-12-14.md`). Notes, README, site and the Hub card's text say
  what v0.1.6 serves. Journal to fill after the tests:
  [llvq-release-0.1.6](mesures/llvq-release-0.1.6-2026-12-14.txt).
- Before the push, one default narrowed: on CUDA the int8 attention acted on every load, and on LLVQ_XS and
  LLVQ_XXS it re-quantized attention matrices the file codes and decodes to BF16 at load, a combination never
  measured. A file that codes its attention now reads BF16 unless `--attn-q8 on` is named, and the quad attention
  follows it off; LLVQ_S keeps the int8 default it was measured with.


## 2026-12-14. Release v0.1.6 published as Latest; its install test fails one check by the letter; $0.11

- v0.1.6 is tagged on fe02ad24, the merge of PR 68. The workflow `llvq archives` built the five archives (run
  49283478304), and `llvq -v` reads `llvq version 0.1.6 (fe02ad240ce4)`. The library pins `inkling2:mini` to Hub
  revision a51a4a90, with the draft head.
- On an L4, from the release and pulled files, the server loads the draft head and decodes LLVQ_S by the
  speculative loop by default. Its 6 greedy answers, thinking and content, equal those of `--speculative off`.
  Read in that install test, one round, not a benchmark: reasoning 66.14 against 44.76 tok/s, code 58.75 against
  45.13, chat 47.01 against 37.84.
- The job read 16 correctness checks of 17. `spec-on` wanted exactly one drafter line, and the job loads the file
  under two names (`llvq run inklingmini-2-tetra`, then requests naming `inkling2:mini`). The log holds two lines,
  both on the fused path, and no fallback line. The operator made the release Latest with that check failed by the
  letter. The check now reads one line per load, and the deviation is written beside the stamped prereg
  (`preregistration-inkling-install-card-v0.1.6-2026-12-14-ECARTS.md`).
- On 8 vCPU of an EPYC 7R13 the CPU archive serves Inkling 2 Mini LLVQ_S, Qwen3 4B and 8B. Every step ran 5 to 6
  times slower than on the v0.1.5 host, the reading of the weights included, with the CPU kernels unchanged; a
  busier host is the likely cause, not separated.
- Cost: L4 $0.10, CPU $0.01. Card spend of the campaign $16.99. Journal:
  [llvq-release-0.1.6](mesures/llvq-release-0.1.6-2026-12-14.txt).


## 2026-12-17. Tetra on a JEPA world model: four preregistered campaigns on LeWM and a preprint draft; $0

- A research side branch, off the served LLM path: the 96 trunk matrices of LeWM (PushT, 18.0 M parameters) coded at
  about 2 b/weight by Tetra, the Leech ball and the field's scalar GPTQ, three rotation seeds, everything on the Mac.
  The trunk is 81.8 % of the parameters, so the whole model is at 7.54 b/param (*measured*). `bin/matquant` codes one
  matrix from a `(W, H)` pair, and `ops/lewm/` holds the Python side.
- LEWM-G, Tetra against the Leech ball: row A5, not settled. At one step the 3x8 cut costs 9.7 % of excess latent
  error. Table B is void: the f32 model plans at 85.8 %, under the 86 % floor of that prereg. Journal:
  [lewm-granularite](mesures/lewm-granularite-2026-12-15.txt).
- LEWM-C, does the scalar error compound faster: row C2 on both metrics. After adjustment for the one-step error,
  the five-step growth of scalar GPTQ is 1.57 times the lattice's on the added error, 95 % [1.22, 2.09], and 1.30
  times on the drift, [1.19, 1.44] (*measured*). A post hoc refit shows the added-error figure leans on the 3-bit
  arm. Journal: [lewm-composition](mesures/lewm-composition-2026-12-16.txt).
- LEWM-R, a row-scale correction trained on the rollout: row R3, not settled, since 3.6 % of the resamples cannot be
  fitted against a 1 % ceiling. Described outside the decision: the growth gap closes and the level gap stays.
  Journal: [lewm-correction](mesures/lewm-correction-2026-12-16.txt).
- LEWM-P, planning on 500 episodes, 30 runs: row P2. Corrected Tetra succeeds 84.5 % against 78.9 % for corrected
  GPTQ 2-bit g192, +5.67 points, 95 % [+2.67, +8.67]; f32 succeeds 85.8 % (*measured*). The correction moves no arm
  by more than 1.4 points while it cuts the five-step drift 1.8 to 3.6 times. Journal:
  [lewm-planning](mesures/lewm-planning-2026-12-16.txt).
- The preprint draft is in `preprint-lewm/`, 6 pages, its figures rebuilt from the raw reports. It is not posted.
  Its limits are written in it: one model and one task, a default GPTQ baseline with no clipping search, one planner
  seed, no device measurement.
- No claim of `docs/CERVEAU.md` moves: the four journals name none, and the served LLM objects are untouched.

## 2026-12-17. The three papers share one layout; Unfolding cites Tetra, Tetra reports a mixture of experts; $0

- The operator chose a two-column layout with a title band among four compiled on the LeWM preprint. It lives in
  `paper-style/llvq-preprint.sty`, and `paper/`, `paper2/` and `preprint-lewm/` load it. Each `make arxiv` ships the
  style file in its bundle and compiles the bundle alone. Pages: Unfolding 21 to 14, Tetra 23 to 16, LeWM 8 to 6.
- Two columns had been set aside for paper 2 on 2026-09-26, on about 60 loose lines. In this layout, 9 pt in 3.39 in
  columns, the default build reports no underfull or overfull line, and 14 lines pass TeX's badness 99 where the
  one-column build had none (*measured* on `main.log`). The cost is elsewhere: twelve floats span both columns, and
  each is declared a page before the text that reads it.
- Unfolding: the prose was reworded with the humanizer word lists and `docs/STYLE.md`, and no number moved. The numeric
  tokens of the body are the same multiset before and after, except the two figures of the new Tetra sentence, 2.150
  and 4.804 kernel b/weight. The paper now cites Tetra in its limitations and its conclusion.
- Unfolding's table check was red on `main`: `docs/data/echelle-formats.csv` had been rewritten for paper 2 (tile 64,
  a Tetra row). The paper now reads a copy frozen at commit `e2ab4314`, the run it reports, in `paper/data/`.
- Tetra: section 6.10 reports Inkling 2 Mini, one mixture of experts, on one L40S. 2.47 b/param over the text model
  (*computed*), 72.05 tok/s and a peak of 9.82 GiB in the plain loop (*measured*,
  [inkling-serve-q8](mesures/inkling-serve-q8-2026-12-13.txt)), KL 0.0880 against the published checkpoint
  (*measured*, [inkling2-mini-whole-model](mesures/inkling2-mini-whole-model-2026-11-22.txt)), GSM8K 186 against 191
  on 200 problems, not separated. No MMLU on that model. `paper2/PROVENANCE.md` carries the nine rows.
- A defect found on the way: the `osf` key of `sourceserifpro` turns old-style figures on whatever value it is given.
  The style asks for lining tabular figures by name.
- Nothing is posted. The arXiv replacements of 2609.02652 and 2609.35465 and a new Zenodo version are the operator's
  to make; `paper/zenodo-*.json|txt` and `paper/titlepage.*` still describe the first deposit.
