# Runtime optimisation study, outside the matrix kernels (2026-12-12)

Read-only study of worktree `debit/inkling-nuit-refacto-2026-12-12`. Nothing was built, run or changed. Every figure
is labelled: *measured* means read in a journal or a raw file under `docs/mesures/`, *computed* means derived here from
such figures, *estimated* means a reasoned guess, with its basis. "Read" means read in the code; "inferred" means
deduced from it.

## 0. Findings that frame everything else

1. **The server never decodes Inkling speculatively** (read). `llvq-runtime/src/inkling.rs:1202-1226` picks one token
   (`pick`) and feeds it (`self.lm.feed(&[next])`), one plain step a token. No drafter, no rows pass, no copy source:
   `llvq-runtime/src/` holds no mention of `draft`, `spec` or `forward_rows`. The figures 125 to 171 tok/s on the
   L40S are `inkrun`'s. A user of `llvq serve` gets the plain step, about 72 tok/s on the L40S in base (*measured*,
   headline final, plain arm). The server also loads neither `--p1 five` (bit-identical, x1.044 on the L4,
   *measured*) nor the int8 attention (class B). Those are operator decisions, listed here and not ranked as leads.
2. **The bench's prompt read is not the served one** (read). `inkrun` spec runs record `"moe_rows": "chunk"` and
   `"attn_bias": "host"` in their provenance (`inkling-headline-final-2026-12-12-brut/inkrun-edit-base.json`).
   `inkrun` has `--moe-rows batch` and `--attn-bias device` (`llvq-llm/src/bin/inkrun.rs:461,485`), off by default,
   and the job scripts do not pass them. The server sets both on CUDA (`llvq-runtime/src/inkling.rs:523-538`:
   `set_moe_batch_rows(true)`, pieces of 512, bounded slots, `attn_bias::set_on_device`). The bench also reads the
   prompt with `record = true` (`spec_cuda.rs:149`). So the 15.1 s `first_s` of a 1,743-token edit prompt
   (*measured*, every arm, every round) is the one-expert-at-a-time path. The same journal series measured 16.56 s
   for that path at 2,000 tokens on an L40S, against 5.88 s with batched experts and the bias on the card
   (*measured*, `inkling-cuda-ttft-2026-11-24.txt`). The prefill does batch: pieces of 512 tokens a forward, experts
   8 rows a launch (`DEFAULT_PREFILL_ROWS`, NVRTC line "prefill 4x128"). Its rate is set by the experts' matvec
   kernels (64 % of the read at 2,000 tokens, *measured*), which is kernel work and out of scope here. The server's
   own first token at 2,000 tokens on an L40S is **not measured** (L4, 8,791 tokens: 81 s, *measured*).
3. **The plain step is device-bound on CUDA** (*measured*, ETAT §6 row K11: the host issues the step in a third of
   its time). Host work inside `Inkling::forward` (the `schedule()` Vec, two uncontended mutexes a visit, trait
   objects) is hidden behind the device and is worth nothing. What the host can still cost is the **bubble between
   two steps**: from the drain the token read forces to the first launch of the next step. That bubble is where the
   leads below sit.
4. **The prior runtime audit is sound and should not be redone** (`docs/runtime-audit-2026-11.md`, *measured* on an
   M3 Max): text work 1.9 µs a token at 7,936 tokens, 2.7 µs a chunk through channel, JSON and HTTP, 0.43 ms from
   request to prefill. Streaming, detokenisation, JSON and the thread hand-off are below 0.1 % of a 12 ms step.

## 1. The x0.921 after a 2,000-token prompt

Source: `docs/mesures/inkling-headline-final-2026-12-12-brut/inkrun-mem-q8five.{txt,json}`, round 1, pass logs.
All figures *measured* in the pass log, the sums *computed*.

| arm | passes | median ms a pass | seconds |
|---|---|---|---|
| plain, 63 steps | 63 | 14.60 | 0.931 |
| auto, tapped plain steps | 17 | 15.18 | 0.258 |
| auto, 2-row passes | 29 | 20.93 (1.43 steps) | 0.607 |
| auto, 3-row passes | 2 | 23.58 | 0.047 |
| auto, drafting | 48 passes | 1.85 a pass | 0.089 |
| auto, total | 48 | | 1.011 |

- The prompt is WikiText-2 window w0, 2,000 ids, written as "reasoning" by the memory step. The drafter keeps 15 of
  33 drafts (45 %); on the held-out reasoning prompts auto delivers 3.7 tokens a pass.
- The rows passes did not lose. The 31 passes delivered 46 tokens in 0.654 s, against 0.672 s for 46 plain steps
  (*computed*). They gained 18 ms.
- The loss is the drafting, 89 ms, plus the taps on plain steps, about 10 ms (15.18 against 14.60 ms a step).
  Together that is 99 ms, net +80 ms over 0.931 s, which gives x0.921 (*computed*).
- Nothing in the speculative path grows faster than the plain step with context. A 2-row pass is 1.43 steps at
  2,000 positions against 1.52 at short context (17.88 / 11.80 ms, held-out q8+five, *computed*). Drafting is
  1.88 ms a pass at 2,000 against 1.65 at short context: +0.23 ms, which fits the drafter's O(context) copies (lead
  9) and its longer attention. The rows pass makes no KV copy and no rollback copy. It writes the rows in place;
  a rejected row is forgotten by a length cut (`RowsUndo`, `truncate_kv`), and a mark holds handles, not copies.
- The rule cannot see the loss. `AutoK::TUNED` (`llvq-llm/src/inkling/draft.rs:727`) has `count_draft: false`
  (drafting not priced) and `plain_run: 0` (no back-off). On a text where the head is weak, every pass pays about
  1.85 ms, 13 % of a step, which it never prices. The base configuration on the same prompt reads x0.986 with 20
  of 44 kept (*measured*).
- Two side facts. Round 0 of each auto arm holds one 2-row pass of 4.07 s (q8+five) or 1.63 s (base): NVRTC
  compiling the rows units at their first use (*measured* pass log, cause read). And plain on w0 at 2,000 positions
  is 16.69 ms in base, against 14.70 ms for the first 64 plain steps of the 2,109-token Python edit
  (*measured*). That gap is unexplained and lives in the plain step; the measurement it needs is a plain-only run of
  both prompts in one process.

Reading: the x0.921 is a draft-cost loss on a low-acceptance text, not a cost that grows with context. Lead 6 below
addresses it.

## 2. Leads, ranked

Ranking rule: gain over effort, and leads that apply to every model family rank above leads that apply to one.
Lead 3 carries by far the largest gain, but it is Inkling on CUDA only.

### Lead 1. Host sampling at temperature > 0: exponentials only for the candidates (every family)

- **Where.** `llvq-llm/src/repl.rs:69-83` (`Sampler::pick`) and `:156-201` (`nucleus_selected`).
- **Today (read).** For a sampled token the whole row comes to the host (`to_vec1`, 0.6 MB for Qwen, 0.8 MB for
  Inkling). Then `exp((x - max) / T)` runs on every one of the 151,936 or 200,058 logits into a `Vec<(u32, f32)>`.
  `nucleus_selected` copies that vector (`p.to_vec()`), checks it, and `select_nth`s it 1 to 5 times.
- **Change.** Select the `k + 1` largest **logits** (exp is monotone, and the existing strictness check already sends
  ties to the full sort). Compute `exp` on those `k + 1` only, and on the whole row only when the shortcut falls
  back to `nucleus_sorted`.
- **Bits.** Identical: the same f32 operations on the same kept values, the same total by the existing "settled"
  argument, the same fallback.
- **Gain (estimated).** 200,000 libm `expf` at 2 to 5 ns, plus one 1.6 MB copy: 0.5 to 1.2 ms a sampled token. Two
  usages pay it. The Qwen engine samples by default, `default_temperature` 0.7 (`llvq-runtime/src/engine.rs:440`),
  on Metal and on the CPU, where 4E does not run. At 52 tok/s for the Rust Metal 4B (19 ms a token) that is x1.03
  to x1.06. Inkling requests that send a temperature are x1.04 to x1.10 on an L40S (11.8 to 13.8 ms a step), and
  under x1.03 on the Mac (28 ms a step).
- **Effort.** 0.5 day, with a mutant on the selection.
- **Measure ($0, Mac).** `cargo run --release -p llvq-runtime --example overhead` already times the text work. Add
  `Sampler::pick` on a real logits row at T 0.7, top_p 0.9, before and after. The equality test runs the same seeds
  on both paths.

### Lead 2. More than one conversation in the cache (every family, Inkling first)

- **Where.** `llvq-runtime/src/inkling.rs:821-829` (`Worker`: one `held: Vec<Held>`, one cache) and
  `llvq-llm/src/session.rs:153` (`reuse_prefix`: one session). The prior audit listed it as its first runtime item
  and did not build it.
- **Today (read).** Two clients that alternate, or one agent with two threads, re-read their whole history at every
  switch.
- **Change.** At the clean end of an answer, keep the cache state under the key of its ids:
  - **Inkling.** The machinery exists: `write_state` / `read_cache`, the chunked digest, the key, the cap
    (`llvq-runtime/src/prefix.rs`). Save the end-of-answer state in RAM, or in the prefix directory with an LRU cap,
    and look it up by the longest common prefix before reading.
  - **Qwen.** Needs a `KvCache` state writer, the Grow buffers of 4E included.
- **Bits.** The continuation is identical: the saved object is the cache itself, cut where the conversation stopped.
- **Gain (estimated).** The first token after a switch falls from a full re-read to a load:
  - Inkling, 2,000-token history on an L40S: from about 6 s (5.88 s, *measured* at 2,000 tokens on that path) to
    about 1 s.
  - Inkling, 9,000 tokens: from 24 s (L40S) or 77 s (L4) to 2 to 5 s (*measured* re-reads; load estimated from the
    Mac's 0.86 s load of a prefix file, `inkling-mac-prefix-2026-11-26.txt`).
  - Qwen 4B, 4,096 tokens on Metal: from 35 s to a few seconds.
  - No gain for a single conversation.
- **Effort.** 2 days for Inkling, 3 more for Qwen.
- **Measure.** Mac first ($0): two alternating conversations on the server, first token of each turn. Then one L4 run
  (about $0.15) for CUDA.

### Lead 3. Speculative decoding in the server (Inkling, CUDA)

- **Where.** `llvq-runtime/src/inkling.rs:1201-1227` (the decode loop) and `:478-547` (the load).
- **Today (read).** Plain steps only.
- **Change.** Serve `Inkling::greedy_auto`'s loop at temperature 0, which is Inkling's default
  (`inkling.rs:1042`). The work is in the plumbing, not the loop:
  - Load the drafter (0.636 GB) and compile the rows units at load, not at the first pass (round 0 costs 1.6 to
    4.1 s, *measured*).
  - Read the prompt with taps (`forward_tapped` on the pieces, in place of `record = true`).
  - Keep the drafter in step with the held segments: a length cut on its keys at every rollback. After a prefix-cache
    load, either save the drafter's taps in the file or let the drafter start at the load point. The latter gives
    weaker drafts and the same tokens.
  - Feed the parser the 1 to 8 tokens of a pass (`push_ids` takes a slice), and cut at `max_new` and at stop strings
    inside a pass.
  - Keep plain steps at temperature > 0.
- **Bits.** The emitted tokens are the plain loop's: the token gate held on every prompt of every job (*measured*).
  The bounded slots accept a pass (`check_rows`: slack 1,024 ≥ 7).
- **Gain (computed from measured bench ratios, L40S, base, auto over plain).** Reasoning x1.752, code x1.346, chat
  x1.058, whole-file edit x2.305, or x2.551 with the copy gate. Memory peak 11.58 to 11.79 GB with the drafter, under
  16 GB (*measured*). Risk: x0.92 to x0.99 right after a long prompt on weak-draft text (section 1), which lead 6
  bounds.
- **Effort.** 3 to 5 days.
- **Measure (under $1).** A server A/B on an L4: the same prompts through `/api/chat`, spec on and off, eval rate and
  token equality. About 20 minutes, $0.27 (*estimated*).

### Lead 4. The greedy pick on the device (Inkling: server, plain step and rows pass)

- **Where.** `llvq-runtime/src/inkling.rs:817-820` (`host_row`) and `:944-962` (`pick`);
  `llvq-llm/src/inkling/spec_cuda.rs:36-40` (`host_picks`).
- **Today (read).** Every token, the whole f32 row goes to the host: `to_device(Cpu)`, pageable, 0.8 MB, plus a
  second copy by `to_vec1` / `to_vec2`. The first maximum is then found by a scalar loop over 200,058 values. A rows
  pass does that for T rows (4.8 MB at T = 6). The device idles through all of it, since the next step needs the
  token. Qwen already has the device version: `argmax_key.rs` with `tok_argmax_h`, 4 bytes back.
- **Change.** An f32 key kernel, `ord32(v) << 32 | (0xFFFFFFFF - i)`, max-reduced per row, with a NaN flag. It
  returns T `u32`. The `kept` gate compares them on the host (8 to 32 bytes). Keep the host row only where it is
  needed: temperature > 0, and the `Held::last` row at the end of a prompt.
- **Bits.** The same token: the first maximum, as `first_max`. A NaN is refused as now. Host replay and mutants
  follow the `argmax_key` pattern.
- **Gain (estimated).** Pageable D2H at 8 to 12 GB/s plus about 0.5 ns a compare:
  - L40S plain step: 0.2 to 0.3 ms of 11.8 to 13.8 ms, x1.015 to x1.025.
  - 6-row pass: 1.0 to 1.5 ms of about 28 ms, x1.03 to x1.05 on the speculative usages.
  - L4 (28 ms a step) and Metal (unified memory, 28 ms a step): x1.005 to x1.01.
- **Effort.** 1 to 1.5 days.
- **Measure.** The host half on the Mac ($0): time `host_picks` on a 200,058 × T f32 tensor. The whole on one L4
  job, about $0.15: `inkrun` plain and spec arms with a `--pick device|host` switch, round by round.

### Lead 5. The prefix cache on CUDA for Inkling

- **Where.** `llvq-runtime/src/inkling.rs:601-603` (`prefix_on_by_default`: Metal and CPU only, "off on CUDA, where it
  has not run").
- **Today.** A new conversation that shares a long static block (system prompt and tools) re-reads it on CUDA.
- **Change.** One card check, the same protocol as the Mac (`inkling-mac-prefix-2026-11-26.txt`). Then default on.
- **Bits.** Identical by construction: the save point is a piece boundary, and a read after a load cuts where a read
  from 0 does. Same answer on the Mac (*measured*).
- **Gain (estimated).** For an 8,770-token static block, the first token falls from about 24 s (L40S) or 77 s (L4) to
  2 to 5 s. Basis: 23.85 / 77.12 s for 9,000 tokens (*measured*), and a state file under 1 GB read at disk speed
  plus the chunked digest.
- **Effort.** 0.5 day.
- **Measure.** One L4 job, about $0.15: cold, saved, loaded, with token equality.

### Lead 6. Price the drafting in `--spec-k auto`, or back off when the head loses (Inkling, CUDA)

- **Where.** `llvq-llm/src/inkling/spec_auto.rs:338-370` and `draft.rs:727` (`TUNED`: `count_draft` false,
  `plain_run` 0).
- **Today.** Section 1: 1.85 ms a pass of unpriced drafting gives x0.921 on a weak-draft text.
- **Change.** Either price drafting at its measured EMA, which `Costs::draft` already keeps, or switch the head off
  for N passes when the realised rate, drafting included, stays under plain. The `misses` counter exists; only
  `plain_run` is 0.
- **Bits.** The tokens are identical whatever the rule decides (the gate).
- **Gain (estimated).** Bounds the loss: the w0 reading from x0.921 to x0.97 to x1.0. The held-out cost is unknown:
  the trace replay that chose `plain_run 0` had no long weak-draft prompt.
- **Effort.** 0.5 day.
- **Measure.** A trace run that adds two long WikiText prompts, about $0.15 on an L4. Then `ops/inkling/spec_sim.py`
  replays rules on the Mac at $0.

### Lead 7. Pipelined load of the resident experts (Inkling)

- **Where.** `llvq-llm/src/inkling/resident_cuda.rs:645-649`: layer after layer, each expert read
  (`read_to_end`), transcoded, uploaded.
- **Today.** Read 17.7 s, transcode 4.6 s, upload 11.9 s, 34.2 s in series (*measured*,
  `inkling-cuda-moe4-2026-11-23-brut/inkrun-four.json`). The default `LLVQ_KEEP_ALIVE` is 5 minutes, so an idle
  server reloads.
- **Change.** A reader thread one layer ahead, plus larger or pinned uploads.
- **Bits.** Identical: the same bytes.
- **Gain (estimated).** max(17.7, 16.5) gives about 18 s, so about 16 s off a 37 to 47 s load. More if the uploads
  are batched (11.9 s for about 7 GB is 0.6 GB/s).
- **Effort.** 1 day.
- **Measure.** The `UploadStats` split is already printed by `inkrun` ($0.05 on an L4), or the Mac for the read half.

### Lead 8. The compiled-module cache for Inkling's NVRTC units

- **Where.** `Cuda::on_stream` in `inkling/attn_bias.rs:127`, `attn_dense.rs:1164,1194`, `attn_scores.rs:253`,
  `attn_scores_rows.rs:53`, `attn_dense_rows.rs:107,131`, `glue.rs:985,1039`, `glue_rows.rs:111`,
  `draft_cuda.rs:40`, and in `fused_cuda/{head,moe,moe_rows,runtime}.rs`.
- **Today.** NVRTC compiles every unit at every start. The 4E chain uses `on_stream_cached` (`llvq-cuda/src/gpu.rs:350`).
- **Change.** Route these units through `on_stream_cached` with `LLVQ_MODULE_CACHE`.
- **Bits.** A cubin linked from the same PTX in place of the driver's JIT at load. Expected identical; check one
  logits digest.
- **Gain.** The rows units alone cost 1.6 to 4.1 s at their first pass (*measured*); the load units' share of the
  load is not measured (*estimated* 2 to 4 s).
- **Effort.** 0.5 to 1 day.
- **Measure.** Time each `on_stream` at load, on one L4 run.

### Lead 9. The drafter's O(context) copies (Inkling, CUDA, speculative only)

- **Where.** `llvq-llm/src/inkling/draft.rs:414-415` (`append`: `self.keys[i] = Tensor::cat(...)`, a full copy of
  each layer's keys and values at every append) and `:484-485` (`attend`: `cat` of the context with the block's keys,
  then `contiguous`, at every drafted block).
- **Today.** Two copies of the drafter's cache a pass: 25.4 MB at 2,000 positions, 50.9 MB at 4,509 (*measured*
  cache size).
- **Change.** Buffers allocated by grain and written in place, as `SlotCache` does. In `attend`, write the block's
  keys after the context in the same buffer and read a view.
- **Bits.** The emitted tokens are unchanged whatever the drafter computes. The drafter's own bits should be checked
  against the old path: a strided view may change cuBLAS's algorithm.
- **Gain (estimated).** About 0.1 ms a pass at 2,000 positions on an L40S, about 0.5 ms at 8,800 (about 220 MB moved
  a pass at 0.8 TB/s), so x1.01 to x1.02 on long agent prompts. Twice that share on an L4.
- **Effort.** 1 day.
- **Measure.** The draft census of `inkrun --draft-levers` at two prompt lengths, one L4 job, about $0.15.

### Bench-only lead (no user gain): the prompt read of `inkrun` spec jobs

- **Today.** Every arm and round re-reads the prompt on the unserved path: 15.1 s at 1,743 tokens, 17.7 s at 2,000
  (*measured*).
- **Change.** Pass `--moe-rows batch --attn-bias device` in `ops/jobs/inkling-headline*.sh`, which is the served
  setting and bit-identical. Or read the prompt once and clone the cache and the drafter (`SlotCache: Clone`,
  `Drafter::fork`) for each arm.
- **Gain (computed).** In the headline-final job, about 24 edit reads × 15 s plus 4 memory reads × 18 s, about 430 s
  of 2,562 s billed (17 %), about $0.21 a job. Reported `first_s` would then be the served first token.

### Not ranked

- **Cancel between prefill pieces.** Prior audit item 2: frees the engine, gains no tok/s.
- **Two concurrent requests on Inkling** queue behind each other. A multi-sequence rows step would put two
  conversations in one pass (a 2-row pass costs 1.40 steps on the L4 for one sequence, *measured*). This is kernel
  work, 5 to 10 days.

## 3. Leave alone

- Streaming, detokenisation (`TextStream`, `TurnParser` decoding pending ids only), stop-string scan, JSON and HTTP:
  the prior audit measured them at the µs level.
- The Qwen CUDA decode: 4E at 64 tokens a launch with the device key argmax. The text-in-bursts trade-off is a UX
  choice, not a rate lever.
- The prefix cache's chunked, parallel digest, and the table digests hashed beside the read (LOAD-05).
- The rows pass's commit: in place, no rollback copy, `RowsUndo` cuts lengths only. The marks hold handles.
- The cache growth by half and the bounded slots' relocation every `slack` positions: amortised under 0.01 % of a
  step (*estimated*: about 100 MB copied once per 1.5x growth at 2,000 positions).
- Host micro-work inside `Inkling::forward`: the step is device-bound (K11), and stage A of the visit study closed at
  x0.93.
- The server's prompt settings on CUDA (pieces, batched experts, bias on the card): already the served ones.
- In-memory prefix reuse across turns, in both engines, and the logits kept for a prompt sent again.

## 4. Measurements nobody made, which several leads depend on

1. The server's decode rate and first token on CUDA (L40S or L4) against `inkrun` plain. The Mac reads 26.9 to 27.1
   against 26.66, so equal.
2. The served prompt read at 2,000 tokens with pieces of 512 on an L40S.
3. The split of the bubble between two plain steps: the D2H of the row, the host argmax, the first launch.
4. The `exp` and selection time of `Sampler::pick` on a real row.
5. The NVRTC seconds of each Inkling unit at load.
6. Why plain on w0 at 2,000 positions is 2 ms slower than plain on the edit prompts at 2,109 positions.
