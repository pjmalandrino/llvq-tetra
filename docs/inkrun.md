# `inkrun`: the flags of the Inkling bench

`inkrun` (`llvq-llm/src/bin/inkrun.rs`) loads Inkling 2 Mini with its experts resident in lattice codes, generates
greedily on the CPU, Metal or CUDA, and writes one JSON report. It is a bench and a gate harness, not the served door:
`llvq serve` (`llvq-runtime`) serves the model, and reads none of these flags; its options `--attn-q8`, `--p1` and
`--speculative` choose the same forms (`llvq-runtime/README.md`). The module doc of `inkrun.rs` describes
each flag in full; this page sorts them by what they are for.

Every flag is refused when unknown, given twice, or combined with a mode it does not belong to. A flag that changes
which arithmetic runs says whether it is meant to keep every bit; the gates that check it are named beside it.

## Served options

These flags choose a form the runtime also serves, or one a served config may name. Their default is the served form,
except three: the server reads the embedding from its int4 table, a prompt's expert rows in one launch and the score
bias on the card, so a run that stands for the served model on CUDA passes `--embed-tables <dir> --moe-rows batch
--attn-bias device`. Without `--embed-tables`, `inkrun` reads the checkpoint's BF16 embedding and its greedy texts
are not the served model's ([erratum](mesures/ERRATUM-inkling-inkrun-embedding-2026-12-13.txt)). A card script
checks each such line with `card_inkrun_served` (`ops/jobs/lib-card.sh`).

Eight of these flags are the server's own: `--attn-q8`, `--device-pick`, `--attn-window`, `--fused-commit`, `--fold-packs`, `--rows-max`, `--attn-quad` and `--experts-lead` parse through
`llvq_llm::inkling::options` (`InkOptions::of_bench`), with the parsers of `llvq serve`. Their defaults here are
`options::defaults` at the bench's door: BF16 attention, the picks on the host, the commit a launch a ring, the
experts per slot, today's attention kernels, and no speculative loop outside `--spec`. These are the only departures from the server's defaults
(`options::BENCH_DEPARTS`, tested); the server commits a pass in one launch since 2026-12-13 (D19), and decodes each routed
expert once for the slots naming it and reads the int8 attention four rows a warp since 2026-12-14 (D28, D27). `inkrun`
prints the resolved three on its first line.

| flag | values (default first) | what it chooses |
|---|---|---|
| `--config`, `--checkpoint`, `--layers`, `--require-layers` | paths, count | the model, its dense weights, its resident experts, and the refusal when fewer layers would be resident |
| `--device` | `cpu`, `metal`, `cuda` | the backend |
| `--resident` | `verified`, `none` | the experts resident from their codes, or decoded on the host at every call |
| `--glue` | `candle`, `fused` | the small steps of a one-row visit; `fused` is the served form on Metal and CUDA |
| `--attn` | `candle`, `fused`, `fused+scores` | the attention of a one-row visit; `fused+scores` is the served form |
| `--head`, `--head-table` | `bf16`, `int4` and its table | the output head |
| `--embed-tables` | path | the embedding read from its int4 tables, the served form; absent, the checkpoint's BF16 embedding |
| `--kv-window` | `full`, `bounded`, `bounded=S` | the sliding slots bounded to `window + S` positions; `bounded=1024` is the served form |
| `--prefill-chunk`, `--attn-chunk` | count | a prompt read in pieces, its scores in chunks of rows |
| `--routing` | `device`, `host` | where a one-row visit's routing goes; `host` is the reference |
| `--moe` | `four`, `one` | CUDA: the routed experts in four launches or one expert at a time; `one` is the reference |
| `--moe-act`, `--moe-down`, `--moe-rows`, `--attn-bias` | see the module doc | kernel forms meant to keep every bit, the reference named in each |
| `--events` | `on`, `off` | CUDA: cudarc's event tracking; the served door of the Qwen path runs `off` |
| `--attn-q8` | `off`, `on` | the attention weights in int8 g64 (`inkling::attn_q8`). Not bit for bit. `llvq serve` serves `on` by default on CUDA under the fused stack since 2026-12-13, `--attn-q8 off` the BF16 form |
| `--p1` | `none`, `five`, lever names | CUDA: the phase 1 levers of the decode step (`inkling::p1`), each meant to keep every bit; `none` is the served path. `llvq serve --p1 none\|five` serves `none` or `five`, no single lever |

## Speculative decoding

`--spec R` runs the speculative arms of the decode engine (`llvq_llm::decode`) for `R` timed rounds after one discarded
round, the arms interleaved and rotated a prompt and a round. Every arm's tokens are compared with the plain arm's
of the same round (the token gate, `gate_identical`). `llvq serve` runs one of these arms, the auto
rule `TUNED` with `copy-gate+head` on the rows kernels `SpecRows::SERVED` names (`--spec-rows wide|shared`), by
default on CUDA when the local file names the drafter since 2026-12-13 (`--speculative off` turns it off); the
others are bench arms. Every CUDA `--spec` figure before 2026-12-13 was read without `--embed-tables`, on the BF16 embedding
([erratum](mesures/ERRATUM-inkling-inkrun-embedding-2026-12-13.txt)).

| flag | what it sets |
|---|---|
| `--spec-prompts`, `--spec-per-kind`, `--spec-max-new` | the prompt file (kinds reasoning, code, chat, edit), how many of each kind, the tokens a generation |
| `--mtp`, `--mtp-config` | the block drafter's weights and config |
| `--spec-k` | `k` drafts a pass for fixed-k arms, or `auto` for the auto rule |
| `--spec-auto` | the CUDA rule's knobs, `kmax,stop_p,plain_run[,kmin,prior,count_draft[,ledger[,steady_plain]]]` (`decode::AutoK::parse`); `5,0.8,0,0,8,0` is the headline rule; a seventh field above 0 idles the head that many passes once its realised rate falls under a plain step's (`Calibrated::ledger`); dropped on 2026-12-13 (+0.002 on w0 against a +0.03 bar, `ETAT.md` §6), so keep it at 0; an eighth field of 1 leaves the first step after the prompt unpriced (`Calibrated::steady_plain`, `AutoK::STEADY` = `5,0.8,0,0,8,0,0,1`, `llvq serve --spec-rule steady`); not served, x0.986 to x1.012 of `TUNED` served on an L40S (*measured*, [inkling-rows](mesures/inkling-rows-2026-12-13.txt)) |
| `--spec-draft` | the draft sources of the auto arms: `head`, `copy`, `copy+head`, `copy-follow`, `copy-follow+head`, `copy-gate`, `copy-gate+head` |
| `--spec-moe` | the routed experts of the rows pass: `slot`, `union`, `wide`, `shared` (comma-separated, each a set of arms); default the server's form (`SpecRows::SERVED`, `llvq serve --spec-rows`); with `wide` and `shared` both, the auto arm runs the server's form |
| `--draft-path` | the block drafter's path for every arm that drafts: `old`, `prep`, `fused` |
| `--draft-prealloc` | `on`: the block drafter's context in preallocated buffers for every arm that drafts (audit S24); `off` by default |
| `--fused-commit` | `on`: the commit of every rows pass of `--spec` and `--rows-ab` in one launch (`PassLevers::fused_commit`, `kernels/ink_commit.cu`), a table of 192 ring copies built by `inkling::commit_table::plan` and uploaded once; `off` by default here, the 192 launches a pass every bench figure before 2026-12-13 ran; the server's default since then (D19). The same copies, so the same bits; proved on the host against the served launches (`llvq-cuda/tests/ink_rows_matches_served.rs`, command `K`), and served x1.027 to x1.043 faster on the L40S ([inkling-pass](mesures/inkling-pass-2026-12-13.txt)) |
| `--fold-packs` | `on`: the two pack launches of the wide attention rows of every rows pass folded away (`PassLevers::fold_packs`): the input read in place when it starts on 16 bytes, the gate product formed inside the output projection (`kernels/ink_attn_rows_fold.cu`, `ad_out_rows_wg`, `ad_out_rows_q8wg`, `ad_out_rows_q8dg`); the pack kept for a buffer off 16 bytes. The same values; proved on the host against the pack then the served kernel (`llvq-cuda/tests/ink_rows_q8_matches_q8.rs`, commands `f`, `g`, `b`, `x`), dropped on the L40S, x0.971 to x0.997 over the fused commit ([inkling-pass](mesures/inkling-pass-2026-12-13.txt), D20) |
| `--rows-max` | `8` (default) or `16`: the most rows a rows pass of `--spec` and `--rows-ab` holds (`PassLevers::rows_max`). Under `16` a pass of 9 to 16 rows runs the 16-row units (`inkling/rows16.rs`), `--rows` takes 12 and 16 (the kinds `f` and `w` only), and the auto rule's copies grow to 15 drafts (`decode/copy.rs`, `CopyWidth`). Each row the one-row step's; proved on the host (`ink_rows_matches_served.rs`, `ink_rows_q8_matches_q8.rs`, the 16-row cases), not yet timed on a card |
| `--attn-quad` | `on`: the int8 attention four weight rows a warp, for every step and every rows pass (`Levers::attn_quad`, `kernels/ink_attn_quad.cu`); needs `--attn-q8 on`, refused with `--fold-packs on` and `--rows-max 16`; `off` by default here, `on` in `llvq serve` since 2026-12-14. The same values; proved on the host against today's kernels (`llvq-cuda/tests/ink_attn_quad_matches_q8.rs`), timed on the L4 ([inkling-attn-mma](mesures/inkling-attn-mma-2026-12-13.txt)) |
| `--experts-lead` | `on`: each routed expert decoded once for the slots naming it (`Levers::experts_lead`, [plan](plan-noyau-experts-2026-12-14.md)), in every mode: the one-row step's gate/up and down on the wide kernels (`moe_slots_wide`, then `moe_union_combine`), and a wide rows pass of two to eight rows on the lead kernels (`kernels/moe_lead.cu`, `moe_lead_wide2` at two rows, `moe_lead_wide4` above). CUDA under `--moe four` only. The same values; proved on the host against `moe_tetra_gu` and `moe_tetra_down` a row at a time (`llvq-cuda/tests/ink_rows_matches_served.rs`, command `L`), not yet timed on a card; `off` by default |
| `--device-pick` | `on`: every greedy pick of the `--spec` arms on the card (`Levers::device_pick`, `kernels/ink_pick.cu`), one u32 a row read back; `off` by default here, `on` by default in `llvq serve` (`DEVICE_PICK_SERVED`); the same tokens; x1.012 plain and x1.018 to x1.029 auto on an L40S, read on the BF16 embedding (*measured*, [inkling-perf](mesures/inkling-perf-2026-12-13.txt), [erratum](mesures/ERRATUM-inkling-inkrun-embedding-2026-12-13.txt)), x1.019 to x1.060 served ([inkling-rows](mesures/inkling-rows-2026-12-13.txt)) |
| `--glue-sums` | `tree`: the glue's float sums as the fixed trees of `kernels/ink_glue_tree.cu` over blocks of 256 threads (`Levers::glue_tree`), for one-row steps and rows passes alike; `chain` by default, the served kernels. CUDA under the fused glue only. Class B: other logits than `chain`; each tree kernel equals its CPU twin bit for bit, and a rows pass gives the plain step of the same order (`llvq-cuda/tests/ink_liaison_matches_twin.rs`). Dropped on the L4 (D26, [inkling-liaison](mesures/inkling-liaison-2026-12-13.txt)): a measurement mode of the bench, which `llvq serve` refuses |
| `--rows-levers` | the rows pass's int8 dequantize-once and rotation-in-registers forms |
| `--spec-dtype` | the drafter's dtype |

## Flags kept for one measurement

These flags exist for one journal each. They change no default and no served form.

| flag | the measurement |
|---|---|
| `--p1-ab`, `--p1-arms` | phase 1 levers alternated in one process |
| `--q8-ab`, `--q8-kl`, `--q8-kl-from`, `--q8-kl-n` | the int8 attention against BF16, timed and teacher-forced |
| `--glue-ab`, `--glue-kl`, `--glue-kl-from`, `--glue-kl-n` | the tree order of the glue's sums against the chain order, timed and teacher-forced, with the routings whose experts differ counted |
| `--rows-ab`, `--rows`, `--rows-kinds`, `--contexts`, `--reps` | the rows step against one-row steps, at each context length, `--reps` repeats a cell; every call drained after its rollback (since 2026-12-13: each arm before carried the previous call's rollback, about 3.7 ms on the L40S), `w{T}` over `s{T}` formed round by round, the phase clock and the kernel census on rows 1, 2, 4, 8, 12 and 16 (those that ran); with `--kernel-times on`, the census of the one-row steps too |
| `--draft-levers` | the drafter's paths against each other, with a lever check of every chain |
| `--spec-trace` | a plain decode that records the drafter's chain at every position, replayed off the card |
| `--alternate`, `--alt-block` | the Mac switches (`inkling::layers::phases`) flipped between blocks of steps, levers and ablations |
| `--phases`, `--prefill-phases`, `--kernel-times`, `--peak-probe` | time and memory split by part; the device is drained, so these runs are slower |
| `--rollback-gate` | the cache mark against a fresh prefill, bit for bit |
| `--routing-out`, `--routing-steps-out` | the experts chosen, per visit and token |
| `--score-from`, `--score-prompt`, `--nll-out` | perplexity scoring, no generation |
| `--save-at`, `--state-file` | the cache written and loaded mid-prompt (`inkling::snapshot`) |
| `--prefill-rows`, `--attn-window` | a kernel geometry, a narrow score window |

## Outputs

`--out` names the JSON report: the tokens, the prefill and per-step seconds, the top-1 margin of every step, the
device memory at four points, and the comparison with `reference` when the token file holds one. `--logits-out` writes
the f32 logits of the prefill's last position and of every step, raw little-endian, one row a position. The class A
gates compare two such files byte for byte.
