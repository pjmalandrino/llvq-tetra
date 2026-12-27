# Launch commands, for the main session, after the operator's go. None has been run; only the dry runs were.

Every command starts in the worktree. The lines below are for **channels**. If the rule gives products: replace `channels` by
`products` everywhere, drop `TIMEOUT_OVERRIDE=7h`, skip step 2.

```bash
cd /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
```

## 0. The variant (after the stacked run ends, about 16:40)
```bash
grep -a 'perplexity\|  sum ' ~/llvq-sub1bit-runs/CH48_s0/log.txt ~/llvq-sub1bit-runs/CH48_s0_g2048/log.txt | cut -c1-240
```
V is the number after the arrow. Channels if V <= 21.45 and the rate is <= 0.975, otherwise products.

## 1. What to ask the operator
The go, a spending cap (11.80 $ covers the worst case), 128 calibration windows (the draft) or 512, and permission to commit the prereg.

## 2. Smoke of the channels on the card (about 11 min, 0.15 $; 0.60 $ at worst)
```bash
DRY_RUN=1 JOB_SCRIPT=/dev/null MODE=smoke VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=9e11a364993f0b80597e52863ce4df0c20ecb6fc ops/jobs/sub1bit-cuda.sh
MODE=smoke VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=9e11a364993f0b80597e52863ce4df0c20ecb6fc ops/jobs/sub1bit-cuda.sh
```
Go on only if the job log ends with `job rc 0` and names value channels in v and o of block 3.

## 3. Prereg: fill, stamp, commit (the launcher needs both files committed, not pushed)
```bash
cp ~/llvq-sub1bit-runs/final/PREREG-DRAFT.md proofs/preregistration-sub1bit-nine-2026-12-27.md
grep -n '____\|^DRAFT' proofs/preregistration-sub1bit-nine-2026-12-27.md
shasum -a 256 proofs/preregistration-sub1bit-nine-2026-12-27.md
ots stamp proofs/preregistration-sub1bit-nine-2026-12-27.md
git add proofs/preregistration-sub1bit-nine-2026-12-27.md proofs/preregistration-sub1bit-nine-2026-12-27.md.ots
git commit -m "Prereg the final sub-1-bit run: nine times the block steps, two seeds, WikiText-2 test read once"
```
Fill between the first and the second line. The second must then show only the two lines "sha256 of this file" and "OpenTimestamps", which go
to the journal: writing in the file after the stamp breaks it. The commit takes the session's attribution lines.

## 4. The two submissions (side by side, about 3.5 h)
Dry runs:
```bash
DRY_RUN=1 JOB_SCRIPT=/dev/null TIMEOUT_OVERRIDE=7h MODE=nine VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=9e11a364993f0b80597e52863ce4df0c20ecb6fc ops/jobs/sub1bit-cuda.sh
DRY_RUN=1 JOB_SCRIPT=/dev/null TIMEOUT_OVERRIDE=7h MODE=nine VARIANT=channels FLAVOR=l4x1 SEED=1 IMAGE_SHA=9e11a364993f0b80597e52863ce4df0c20ecb6fc ops/jobs/sub1bit-cuda.sh
```
For real (**each line spends money**):
```bash
PREREG=proofs/preregistration-sub1bit-nine-2026-12-27.md TIMEOUT_OVERRIDE=7h MODE=nine VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=9e11a364993f0b80597e52863ce4df0c20ecb6fc ops/jobs/sub1bit-cuda.sh
PREREG=proofs/preregistration-sub1bit-nine-2026-12-27.md TIMEOUT_OVERRIDE=7h MODE=nine VARIANT=channels FLAVOR=l4x1 SEED=1 IMAGE_SHA=9e11a364993f0b80597e52863ce4df0c20ecb6fc ops/jobs/sub1bit-cuda.sh
```
A dry run does not check the prereg, the Space or the output directory; the real one does, before submitting. To rerun an invalid seed, add `TRY=2`.

## 5. Follow from the Mac
`hf jobs logs` does not follow a job here: it prints what exists and returns. Run it again.
```bash
hf jobs inspect <job id>
hf jobs logs <job id> | grep -aE 'S = |  sum |done:|perplexity|rates|job rc' | cut -c1-200 | tail -15
```
About 5 min in: S and the account. Then about 6.5 min a block (*estimated*). **If block 3 ends later than 50 min after the start, the job will not fit
in 7 h: tell the operator.** Expect about 32 min.

## 6. Fetch and check (repeat with s1)
Not `hf buckets cp` on large files: it has stalled here before. The first line only prints the plan.
```bash
hf buckets sync hf://buckets/Pier-Jean/jobs-artifacts/sub1bit-nine-channels-l4x1-c128-s0 ~/llvq-sub1bit-runs/N9_channels_s0 --exclude 'blocks/recon/*' --dry-run
hf buckets sync hf://buckets/Pier-Jean/jobs-artifacts/sub1bit-nine-channels-l4x1-c128-s0 ~/llvq-sub1bit-runs/N9_channels_s0 --exclude 'blocks/recon/*'
(cd ~/llvq-sub1bit-runs/N9_channels_s0 && grep ' global/' SHA256SUMS | shasum -a 256 -c - | grep -v ': OK')
```
The last line prints nothing when every file matches.

## 7. Reload on validation (each seed; the Mac GPU must be free)
```bash
/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python ops/sub1bit/sink_global.py --device mps --threads 4 --cache ~/llvq-sub1bit-runs/cache --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --recon ~/llvq-sub1bit-runs/N9_channels_s0/global/recon --out ~/llvq-sub1bit-runs/N9_channels_s0_reload --windows 2 --holdout 1 --steps 0 --eval-split validation --eval-windows 20
```
The two numbers must be equal, and within 0.1 % of the job's final validation perplexity. That Python environment sits in a temporary
directory that a reboot can empty; if it is gone, rebuild it before the test read.

## 8. The final test read, ONCE, when both seeds have passed 6 and 7
There is no dry variant: step 7 is its rehearsal. Do not run these lines to try them.
```bash
/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python ops/sub1bit/sink_global.py --device mps --threads 4 --cache ~/llvq-sub1bit-runs/cache --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --recon ~/llvq-sub1bit-runs/N9_channels_s0/global/recon --out ~/llvq-sub1bit-runs/N9_channels_s0_test --windows 2 --holdout 1 --steps 0 --eval-split test --eval-windows all
/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python ops/sub1bit/sink_global.py --device mps --threads 4 --cache ~/llvq-sub1bit-runs/cache --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --recon ~/llvq-sub1bit-runs/N9_channels_s1/global/recon --out ~/llvq-sub1bit-runs/N9_channels_s1_test --windows 2 --holdout 1 --steps 0 --eval-split test --eval-windows all
```
Expected line: `perplexity T -> T on 146 windows (FP 12.660088)`. The endpoint is the median of the two T, both shown.

## 9. Rows for `docs/data/jobs.csv` (in the worktree, which already holds the two smoke rows of 2026-12-25)
billed_min is the running time rounded up; cost is running_secs x 0.80 / 3600, both from `hf jobs inspect`. Save the raw logs in the named file first.

The new jobs, to fill:
```
<date>,<job id>,sub1bit-smoke-channels-l4x1-c16-s0,l4x1,<min>,<usd>,sub1bit-nine-<date>.txt,"SUB1BIT SMOKE CHANNELS (L4, <n> s, image 9e11a364) : recipe_ch.py sur CUDA, 4 blocs ; rc <n>"
<date>,<job id>,sub1bit-nine-channels-l4x1-c128-s0,l4x1,<min>,<usd>,sub1bit-nine-<date>.txt,"SUB1BIT NEUF FOIS LES PAS, graine 0 (L4, <n> s, image 9e11a364) : <rate> b/w, validation <x> puis <y> ; rc <n>"
<date>,<job id>,sub1bit-nine-channels-l4x1-c128-s1,l4x1,<min>,<usd>,sub1bit-nine-<date>.txt,"SUB1BIT NEUF FOIS LES PAS, graine 1 (L4, <n> s, image 9e11a364) : <rate> b/w, validation <x> puis <y> ; rc <n>"
```
The eleven jobs of 2026-12-25 that the file lacks (times *measured*, costs *computed*):
```
2026-12-25,6b2e83f8b24e6835cb689644,sub1bit-map-smollm2-360m-b1p0-l4x1-s0,l4x1,48,0.63,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 2852 s, image 9e11a364) : carte complete, SmolLM2-360M a 1.0 b/w"
2026-12-25,6b2e84c0b24e6835cb689845,sub1bit-map-llama-3p2-1b-b1p0-l4x1-s0,l4x1,188,2.50,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 11231 s, image 9e11a364) : carte complete, Llama-3.2-1B a 1.0 b/w"
2026-12-25,6b2e8faab24e6835cb68b717,sub1bit-point-smollm2-360m-b0p5-l4x1-s0,l4x1,23,0.30,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 1332 s, image 9e11a364) : point entraine 0.5 b/w, validation 136.13 puis 61.15"
2026-12-25,6b2e8fab1ba84414f293309e,sub1bit-point-smollm2-360m-b0p75-l4x1-s0,l4x1,27,0.36,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 1608 s, image 9e11a364) : point entraine 0.75 b/w, validation 63.96 puis 37.74"
2026-12-25,6b2e8fadb24e6835cb68b719,sub1bit-point-smollm2-360m-b1p0-l4x1-s0,l4x1,32,0.42,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 1877 s, image 9e11a364) : point entraine 1.0 b/w, validation 41.85 puis 28.98"
2026-12-25,6b2e8fae1ba84414f29330a6,sub1bit-point-smollm2-360m-b1p5-l4x1-s0,l4x1,41,0.54,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 2452 s, image 9e11a364) : point entraine 1.5 b/w, validation 23.94 puis 20.14"
2026-12-25,6b2e8fbcb24e6835cb68b734,sub1bit-map-smollm2-360m-b0p5-l4x1-s0,l4x1,38,0.50,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 2270 s, image 9e11a364) : carte, SmolLM2-360M a 0.5 b/w"
2026-12-25,6b2e8fbe1ba84414f29330b8,sub1bit-map-smollm2-360m-b0p75-l4x1-s0,l4x1,44,0.58,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 2617 s, image 9e11a364) : carte, SmolLM2-360M a 0.75 b/w"
2026-12-25,6b2e8fbfb24e6835cb68b748,sub1bit-map-smollm2-360m-b1p5-l4x1-s0,l4x1,61,0.81,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 3650 s, image 9e11a364) : carte, SmolLM2-360M a 1.5 b/w"
2026-12-25,6b2eb81e1ba84414f293c244,sub1bit-point-llama-3p2-1b-b1p0-l4x1-s0,l4x1,124,1.65,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 7418 s, image 9e11a364) : point entraine 1.0 b/w, validation 45.38 puis 26.77"
2026-12-25,6b2eb820b24e6835cb694faf,sub1bit-point-llama-3p2-1b-b1p0-l4x1-s0-z0,l4x1,122,1.62,sub1bit-cuda-2026-12-25.txt,"SUB1BIT (L4, 7287 s, image 9e11a364) : zero pas de gradient, 1.0 b/w, validation 37.40 puis 26.85"
```
