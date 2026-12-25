# ops/sub1bit: Tetra codes under 1 bit a weight

Exploratory tools, not preregistered. They code Qwen3-0.6B-Base under 1 bit a weight with Tetra words and read its
perplexity on a CPU. The study they produced is `docs/mesures/recherche-tetra-sous-1-bit-2026-12-24.txt`, its raw
logs are in `docs/mesures/recherche-tetra-sous-1-bit-2026-12-24-brut/`. No product crate and no CI job depends on
this directory.

## Where the work stands

The best object of 2026-12-24 is a product of two matrices coded with 44-bit Tetra words on all 196 projections,
0.988 b/w, trained inside each block and then tuned by its scales. Its perplexity, the runs that led to it and
what stays open are in the note's first section. Three leads were ranked and none was run: the block stage at the
published budget (128 windows, 8 epochs), which needs a GPU; more rate for the first blocks; one scale a rank of
each product.

## Files

| file | role |
|---|---|
| `sandbox.py` | codes the model block after block with the real `matquant` arms and reads WikiText-2 perplexity; `--train scales\|comp` trains inside each block, `--firsts` adds one-token sequences for the first position, `--spec-blocks` overrides the spec on a range of blocks, `--save-recon` and `--load-recon` store and reload the coded projections |
| `global_tune.py` | tunes the row and column scales of a stored reconstruction against the original model's logits |
| `collect_hessians.py`, `factor_duel.py` | one matrix at a time on Qwen3-1.7B: direct code, product with Tetra factors, product with binary factors |
| `tetra_k_gauss.py` | Gaussian distortion of the Tetra-k words, through `ops/sections/sectionbench.py` |

The Rust side is `llvq-search/src/tetra/narrow.rs` (the exact encoder of a word of 14 + 3k bits) and the `matquant`
arms `tetrak0` to `tetrak10`.

## Resuming on another machine

Nothing below was run on macOS: the runs of the note were made on a 4-core Linux container with 15 GB. The scripts
are CPU PyTorch and name no operating system, so they should run as they are, and the first run is the check.

```bash
cargo build --release -p llvq-llm --features fast-linalg --bin matquant
uv venv /tmp/sub1bit --python 3.12
VIRTUAL_ENV=/tmp/sub1bit uv pip install torch transformers numpy scipy safetensors pyarrow huggingface_hub
PY=/tmp/sub1bit/bin/python; R=/tmp/sub1bit-runs; mkdir -p $R

$PY ops/sub1bit/sandbox.py --fetch                       # the model and WikiText-2, once; later runs are offline
$PY ops/sub1bit/sandbox.py --selftest --out $R/selftest  # unit checks on block 0

# gate: two blocks, no training. The note's machine read 47.483223; another BLAS may differ in the last digits.
$PY ops/sub1bit/sandbox.py --threads 1 --cache $R/cache --spec "*=mq:tetrak3:pad" --blocks 2 --calib 4 \
    --eval-windows 8 --out $R/gate

# run A of the note: 0.988 b/w, compensation and first position, then the global scales
$PY ops/sub1bit/sandbox.py --cache $R/cache --fp-ppl --eval-windows 20 --calib 32 --holdout 2 --loss-windows 2 \
    --train comp --steps0 8 --steps 12 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
    --spec "*=lr:1.0:mq:tetrak10:44" --out $R/A
$PY ops/sub1bit/global_tune.py --cache $R/cache --eval-windows 20 --save-recon --recon $R/A/recon --out $R/A_global
```

The versions of the note's runs were torch 2.16.0, transformers 5.27.1, numpy 2.5.5, scipy 1.18.1, safetensors
0.8.0, pyarrow 27.0.0 and huggingface_hub 2.8.0 on Python 3.12.3. Run A took 108 minutes at 2 threads beside
another run, the global stage 19 to 23 minutes at 3 threads; peak memory was 4.5 GB and 7.0 GB. A run has no resume: an
interrupted one restarts at block 0. The coded projections of the note's runs (about 1.7 GB a run) were not kept, so
any further stage starts by running A again.

## On macOS (2026-12-24, M3 Max, 16 cores, 64 GB)

The scripts run as they are on macOS arm64, with the same package versions, and the gate does not reproduce the
Linux figure. The gate reads 46.338585 where the note's machine read 47.483223, 2.41 % lower (*measured*). The Mac
reproduces itself: the same figure at 1 and at 4 threads, twice. The original model reads 11.005998 on 8 windows
against 11.006368, so the forward pass agrees to 0.003 %. The gap is born in the coded matrices: on the first two
blocks of the note's `k3` run (16 calibration windows) the first matrix differs by 2.8e-5 in relative error, the last
of block 0 by 1.1e-2 and those of block 1 by up to 5.0e-2. Which of the two sides, the Rust encoder on another
architecture or the Hessians PyTorch accumulates, makes the first difference is not established. A figure read on
one machine is therefore compared with figures of the same machine only, and the Mac's gate value is 46.338585.

Times at 4 threads (*measured*): the build 150 s, the selftest 67 s, the gate 52 s, and 35.3 s a block with run A's
training (0.23 s a step, where the container spent 2.3 to 2.6), with a peak of 5.8 GB on two blocks. Run A on 28
blocks is about 18 minutes at that pace (*estimated*); the global stage was not timed here.

## Traps met

- Run one heavy job at a time. Three jobs on four cores made `global_tune.py` spend 43 minutes without a line of
  log; alone it takes about 20.
- `global_tune.py --windows 128` was never seen to finish. The default 64 windows is the tested path.
- `--spec-blocks` ran once, on 4 blocks. Check its rates on first use.
- With `--firsts` the window term of the loss is the token loss on positions 1 onward whatever `--loss` says.
- `mq:<arm>` without `:pad` bills an f16 tail of 0.25 b/w on the 1,024-input matrices.
- Every figure is one seed. The seed spread measured on the bench without training was 8 to 12 %.
