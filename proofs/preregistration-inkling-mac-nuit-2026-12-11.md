# Prereg: the one-row decode step of Inkling 2 Mini on the Mac, night of 2026-12-11

Written before the first A/B measurement of the night. Not edited after its timestamp; deviations go in
`-ECARTS.md` beside it.

## Question

The served size `LLVQ_S` (2.473 b/param, `~/.llvq/models/sha256-1e9314db...`) decodes about 26 to 30 tok/s on this
M3 Max through the runtime's Metal stack. Which changes shorten the one-row decode step, and by how much, keeping the
logits byte for byte (class A)? One class-B change (the attention weights in int8) is built and read too, behind its
own rule. The several-row path (prompt reading, verification of drafts) is another session's and is not touched.

## What is already measured tonight (the phase table, before this prereg)

`inkrun` on the served files and the served settings of `llvq-runtime` (fused glue, fused attention and scores, int4
head and embedding tables, pieces of 512, scores by 128 rows, sliding slots bounded with a slack of 1,024), 32-token
prompt. In-model ablation: each part replaced by zeros of its shape in alternating blocks of 8 steps, 7 rounds, one
process (`docs/mesures/inkling-mac-nuit-2026-12-11-brut/ablate1.json`). Step 34.39 ms median [33.51, 38.33]; part
removed, median delta of the rounds (*measured*):

| part | ms a step |
|---|---|
| MoE call (rotations, gate and up, activation, down, sel) | 10.48 [10.05, 11.89] |
| attention whole (products, finish, cache append, scores, output) | 12.82 [11.04, 14.67] |
| of which scores | 2.35 [-0.98, 3.29] |
| of which output product | 1.87 [-3.09, 3.05] |
| glue `pre` | 2.39 [-1.37, 3.61] |
| glue `post_attn` with gates and router | 3.71 [0.29, 4.06] |
| glue `post_mlp` | -0.40 (no gain) |
| head int4 | 0.68 [-5.23, 1.28] |

The host issues a step's operations in 4.1 ms of the 38.9 ms step (`base1.json`, `issue_seconds`): the step is bound
by the GPU, not by the host. A dependent dispatch costs 1.6 to 2.0 us on this GPU whether or not it opens a new
compute encoder (`encbench`, Swift, 960 dispatches, 5 rounds): merging encoders is worth nothing by itself.

The machine is shared tonight: another session measures on the same GPU under the guard, and processes outside the
guard load it at times (a reference step read 35 to 76 ms in two disturbed runs).

## Object and method

Branch `debit/inkling-mac-nuit-2026-12-11`, worktree `.claude/worktrees/inkling-mac-nuit`, from `origin/main`
b22309da. Release build, `--features metal`, of `inkrun`. Every GPU process goes through `~/.llvq-guard/heavy.sh`,
after `uptime` and `memory_pressure -Q`; inside the guard the arm waits up to 2 minutes for six samples of GPU
utilisation under 15 % (`arm.sh`), and writes what it saw in `<label>.machine`.

Each lever is a named switch read at its dispatch site (`inkling::layers::phases::LEVERS`), default the served path.
`inkrun --alternate none,flip_<lever> --alt-block 4` flips it in alternating blocks of 4 decode steps in ONE process,
the arms in the same order every round; the figure of a round is each arm's median step over its block without the
block's first step. At least 15 rounds a read (at least 7 if a run is cut short by the machine). The ratio of a round
is variant over reference; the journal gives the median ratio, its range formed round by round, and the count of
rounds where the variant is faster.

Identity, class A: the logits file of the alternating run (`--logits-out`, every row of the prompt and the steps)
has the sha256 of a run of the same length with every switch off. Where a kernel replaces another, a twin test
compares every f32 of the two kernels on synthetic inputs at the model's shapes, and a mutant of the new kernel is
seen red, its sites counted.

## Levers, in the order they are built, with my signed predictions (ms saved a step at 32 tokens)

1. `gu_dev`: gate and up of the fused MoE call read the activation from device memory, no threadgroup tile and no
   barrier (the change that made `down` 1.49 times faster on 2026-11-26). Same lanes, same order, same butterfly.
   Prediction: 0.8 to 2.5 ms; P(> 1.0 ms) = 0.5.
2. `kv_direct`: the attention finish writes the key and the value of the row straight into the slot's cache buffers,
   which removes the transpose copy and the two `slice_set` launches of every visit. Prediction: 0.2 to 0.8 ms;
   P(> 0.4) = 0.4.
3. `rot_f32`: the MoE input rotation reads the f32 row and rounds it to f16 itself, which removes candle's cast
   launch. Prediction: 0.05 to 0.4 ms; P(> 0.2) = 0.4.
4. `top8_sel`: the routing's packing (`sel`) folded into `top8`. Prediction: 0.05 to 0.3 ms; P(> 0.15) = 0.4.
5. `dev_argmax`: the greedy choice on the device (first maximum), 4 bytes read back instead of the 0.8 MB row.
   Prediction: 0.1 to 0.6 ms; P(> 0.3) = 0.4. Read through the token stream, since the logits are unchanged by it.
6. Glue: the inverse norms of the block states computed once per block instead of at every visit, or another class-A
   cut the phase table points to after levers 1 to 5. Prediction: 0.2 to 1.0 ms; P(> 0.5) = 0.3.
7. Class B, `attn_q8`: the seven attention matrices quantized to int8 (one scale a row group) at load, read by int8
   twins of the two product kernels. Prediction: 2.0 to 4.0 ms; P(> 3.0) = 0.4. Memory after load down 0.55 to 0.7 GB.

End of night, every kept lever on, against tonight's served path in the same process: 32 to 37 tok/s at 32 tokens
from a reference near 29; P(>= 33 tok/s) = 0.5. Metal memory after load unchanged at +-0.05 GB for the class-A levers.

## Decision rule

A lever is class A when the identity above holds. A class-A lever whose identity fails is withdrawn, whatever its time.

A class-A lever is kept when its median round ratio is at most 0.99 and at least 70 % of its rounds are faster. A kept
lever becomes the default of its switch. Otherwise it stays off and is reported with its numbers.

A class-B lever is kept as a default only if its median round ratio is at most 0.92 and the mean KL divergence of the
served path's next-token distribution to the variant's, over at least 300 teacher-forced positions of a text, is at
most 0.005 nats. Otherwise it stays off. Either way the operator decides whether a class-B lever is served; this rule
only decides what the branch's default is.

After the last lever: an end-of-night alternation, every kept lever against all off, at 32 tokens and at a 2,048-token
prompt, and the memory read after load. `cargo clippy --all-targets` with `metal`: zero warnings; the CUDA half
type-checked from the Mac if shared code is touched.

Stop rules: the guard's lock held by another job is waited for, never broken; a memory-pressure warning stops the
night's runs.

## Cost

$0. Local only, on the operator's Mac, which stays in use. No HF job.
