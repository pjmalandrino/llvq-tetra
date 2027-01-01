# Step 2 on an L4: HAND against S2, prepared and not launched (2026-12-31)

Nothing was submitted, built, uploaded, pushed or committed. Spent: 0 $. The only runs were `DRY_RUN=1` of the job script
(`ops/run.py bench --check`, offline), `ops/check_image_lists.py`, and `recipe_alloc.py --account-only` on CPU (4 threads,
nice), which reads the model config only.

## 1. The change

Worktree `.claude/worktrees/sub1bit`, branch `claude/brave-goldberg-req98w`, uncommitted:

| file | change |
|---|---|
| `ops/jobs/sub1bit-cuda.sh` | optional `ALLOC=ops/sub1bit/tables/<table>.json`, +26 lines |
| `ops/sub1bit/recipe_alloc.py` | new: `build/recipe_alloc.py` with one line changed (below) |
| `ops/sub1bit/tables/alloc_S2.json` | new: byte copy of `prices/alloc_S2.json`, sha256 `9308fc69...20ebcea` (equal to `prices/ALLOCATIONS.sha256`) |
| `ops/sub1bit/tables/uniform.json` | new: byte copy of `build/tables/uniform.json`, sha256 `10cb4473...56cf` (equal to `build/CODE.sha256`) |
| `ops/Dockerfile.sub1bit` | `COPY --from=build /src/ops/sub1bit/tables/*.json /opt/sub1bit/ops/sub1bit/tables/` |
| `ops/run.py` | `"ops/sub1bit/tables/*.json"` added to `UPLOAD_ALLOW` |

The two lists of the trap: the Dockerfile `COPY` and `UPLOAD_ALLOW`. `recipe_alloc.py` needs neither change: it is
already covered by `COPY --from=build /src/ops/sub1bit/*.py` and `"ops/sub1bit/*.py"`. Only the tables needed a line in
each. `python3 ops/check_image_lists.py` passes after the change ("image lists agree", 13 mutants).

What `ALLOC` does in the job script:
- refused unless `VARIANT=channels` and `MODE` is `smoke`, `stacked` or `nine`; refused unless the path is under
  `ops/sub1bit/tables/` (the only table directory the image holds). Each refusal was tried.
- the block stage runs `recipe_alloc.py --channels --alloc /opt/sub1bit/ops/sub1bit/tables/<table>.json`, every other
  option (BLOCK, RULES, COMMON, the global stage) unchanged.
- the host pins the sha256 of the table and of `recipe_alloc.py`; on the card, before the block stage, the job prints
  both hashes and stops if either differs from its pin (a stale image fails there, in seconds). The table is copied to
  `alloc.json` beside the outputs. `recipe_alloc.py` itself also prints `allocation <path>, sha256 <hash>` and the table.
- the job name gets `-alloc-<table>`: `sub1bit-stacked-channels-l4x1-c128-s0-alloc-s2`. Without `ALLOC` the name and
  the job script are as before, except three empty lines `ALLOC_TABLE=''`, `TABLE_SHA=''`, `ALLOC_SHA=''`.

### recipe_alloc.py against the worktree's recipe_ch.py

- The worktree's `ops/sub1bit/recipe_ch.py` is at sha256 `5aefbcfb...7714`, committed (`e58000b9`), the same hash
  `build/DIFF.md` names as the base. `diff` of the two files gives 131 changed lines, all listed in `DIFF.md`.
- No line of the diff touches the device: no `cuda`, `mps`, `.to(` or `torch.` call (grep of the diff). The table code
  sets ranks, neuron counts and channel counts before each block; the GPU work is the inherited code of `recipe_ch.py`.
- One line is Mac-only: `SOURCE = Path("/Users/.../worktrees/sub1bit/ops/sub1bit")`, the directory imports come from.
  On the card that path does not exist. Python would still find the modules (the script's own directory is on
  `sys.path`), but the image would carry a meaningless personal path. The repository copy replaces it with
  `SOURCE = Path(__file__).resolve().parent`, which on the Mac is the same worktree directory. That is the only
  difference from `build/recipe_alloc.py`. New sha256: `8936fd5a8a013992b083fd105de088c12acd8da03fc64291dd6b03695aaf5b6a`
  (`build/recipe_alloc.py`: `483f7102...`). 
- Check, *measured* on CPU: the repository copy run from another directory with `--account-only --alloc
  ops/sub1bit/tables/alloc_S2.json` prints sum 427,140,608 bits, 0.969888 b/w, 57,600 unused under the cap, the same
  lines as `build/arms/S2_s0.account.txt`.
- `--blocks 4` (smoke) keeps the 28 layers and codes the first four, so the 28-row table is accepted; `build/RESULT.md`
  ran exactly this on the Mac (`gate/smoke_nu.log`, nu_draw1 on blocks 0 to 3). S is frozen at 3, so block 3 stores the
  first position and the smoke's global stage has something to read.

## 2. Dry runs

All in the worktree, all rc 0. The job scripts are in `train/l4-dry/`. `hand-stacked-s0.sh` and `s2-stacked-s0.sh` differ
only in the pin lines, the job name, `SCRIPT` and the image placeholder.

```
DRY_RUN=1 JOB_SCRIPT=$D/hand-stacked-s0.sh MODE=stacked VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=9e11a364993f0b80597e52863ce4df0c20ecb6fc ops/jobs/sub1bit-cuda.sh
  sub1bit-stacked-channels-l4x1-c128-s0: job script of 15187 bytes
  bench --check: sub1bit-stacked-channels-l4x1-c128-s0 on l4x1, timeout 3h, at worst 2.40 $, ...; nothing submitted

DRY_RUN=1 JOB_SCRIPT=$D/s2-stacked-s0.sh ALLOC=ops/sub1bit/tables/alloc_S2.json MODE=stacked VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=NEW_IMAGE_SHA ops/jobs/sub1bit-cuda.sh
  allocation table ops/sub1bit/tables/alloc_S2.json, sha256 9308fc69...20ebcea; recipe_alloc.py sha256 8936fd5a...5aaf5b6a
  sub1bit-stacked-channels-l4x1-c128-s0-alloc-s2: job script of 15404 bytes
  bench --check: ... on l4x1, timeout 3h, at worst 2.40 $, ...; nothing submitted

DRY_RUN=1 JOB_SCRIPT=$D/s2-smoke-s0.sh ALLOC=ops/sub1bit/tables/alloc_S2.json MODE=smoke VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=NEW_IMAGE_SHA ops/jobs/sub1bit-cuda.sh
  sub1bit-smoke-channels-l4x1-c16-s0-alloc-s2: job script of 15396 bytes
  bench --check: ... on l4x1, timeout 45m, at worst 0.60 $, ...; nothing submitted
```

### The real commands (each spends money; after the go, after section 3)

`<SHA>` is the Space sha the rebuild produces. Both arms on the new image, so the only difference is the table.

| # | command (from the worktree) | timeout | worst case at the timeout | expected |
|---|---|---|---|---|
| 1 | `ALLOC=ops/sub1bit/tables/alloc_S2.json MODE=smoke VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=<SHA> ops/jobs/sub1bit-cuda.sh` | 45 min | 0.60 $ | about 10 min, 0.13 $ |
| 2 | `PREREG=proofs/<step-2 prereg>.md MODE=stacked VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=<SHA> ops/jobs/sub1bit-cuda.sh` | 3 h | 2.40 $ | about 85 min, 1.15 $ |
| 3 | `PREREG=proofs/<step-2 prereg>.md ALLOC=ops/sub1bit/tables/alloc_S2.json MODE=stacked VARIANT=channels FLAVOR=l4x1 SEED=0 IMAGE_SHA=<SHA> ops/jobs/sub1bit-cuda.sh` | 3 h | 2.40 $ | about 80 min, 1.10 $ |

Total: about 2.4 $ expected, 5.40 $ at worst (*computed* from the timeouts at 0.80 $/h). 2 and 3 go side by side after 1
ends with `job rc 0`; wall time about 1.5 h plus the queue.

### Duration of a stacked channels job on l4x1, *estimated*

`cuda_port/estimate.py --smoke smoke2/blocks/result.json smoke2/global/result.json --usd 0.80` prints: stacked, about
77 min and 1.03 $, plus start-up. Basis: the phases *measured* on the L4 products smoke (job 6b2e78c3, image 85dc636b,
4 blocks, 16 windows: 0.036 s a training step, 184 s of coder for 4 blocks, 0.242 s a global step, 321 s outside the
phases), scaled to 28 blocks, 128 windows, 896 steps a block and 2,048 global steps. This scaling family landed 2 to 11 %
under the real time on 6 paid L4 jobs (`final/COST.md`). Channels adds about 7 % (`final/COST.md`), start-up 2 to 5 min:
about 85 min, 1.15 $ for HAND. S2 skips the search for S (S frozen at 3; part of the 321 s, about 5 min on the Mac
budget), hence about 80 min. Range for either arm: 80 to 100 min, 1.05 to 1.35 $. Never measured: a stacked channels job
on an L4; the channels smoke ran on an A100 (481 s), and the only channels runs on a card are the two nine-step A100 jobs.
The 3 h timeout covers even the pessimistic channels slowdown of `COST.md` (x1.76 on the block stage: about 140 min).

## 3. Before a real submission

1. **Commit the six files** (operator's go). `ops/run.py publish` refuses an uncommitted perimeter
   (`dirty_in_upload_perimeter`); `--allow-dirty` would ship a COMMIT file that says so. The rest of the perimeter is
   clean: the last commit touching it is `b386e636` (2026-12-25), so the new image is 9e11a364's sources plus these
   additions, if 9e11a364 was built from `b386e636`. Its `COMMIT` file on the Space says; not read here (it is a Hub call).
2. **Rebuild the Space**, from the worktree root: `uv run ops/run.py publish --recipe Dockerfile.sub1bit
   Pier-Jean/llvq-runner-sub1bit`. Cost 0 $ (the Hub builds Spaces for free, `cmd_publish`); time about the 12 min of
   the `matquant` compile. The sha to pass as `IMAGE_SHA`: `uv run --with huggingface_hub python -c "from huggingface_hub
   import HfApi; print(HfApi().space_info('Pier-Jean/llvq-runner-sub1bit').sha)"` once the build is `APP_STARTING` or
   `RUNNING` (`RUNTIME_ERROR` afterwards is normal, `BUILD_ERROR` is a failure). The real launcher checks that the Space is
   at that sha (`card_image_is`). Record it in `cuda_port/image.sha` and in the prereg.
3. **Smoke of the ALLOC path** (command 1): about 0.13 $, 0.60 $ at worst. Go on only if its log shows the two pin lines,
   `S = 3`, the table printed by `recipe_alloc.py`, `cap 427198208 bits, unused 57600`, the first position stored in
   block 3, and `job rc 0`. The HAND path needs no smoke of its own: its job script is unchanged, and it ran on the A100
   from image 9e11a364.
4. **Prereg.** The launcher demands `PREREG` only for `MODE=nine`; for `stacked` it is optional, and when given it must
   be committed with its `.ots` (`card_prereg_committed`). The lab rule and `PREREG-SUB1.md` ask for one anyway: "Step 2
   (not part of this seal): ... under its own prereg, with its cost announced and the operator's go." To write, stamp
   (`ots stamp`), commit, then pass as `PREREG=` to commands 2 and 3. Two points it must settle:
   - `PREREG-SUB1.md` says step 2 is "the same training as the final run". The final run (N9, 2026-12-27) was nine
     times the block steps; this brief is the Mac budget (`stacked`, `--steps0 128 --steps 192`). The prereg must name
     the budget and record this as a departure, or the job must be `MODE=nine` (6 h timeout, about 2.8 $ an arm on L4,
     4.80 $ at worst, `COST.md`).
   - `PREREG-SUB1.md` runs step 2 only "on the arm that passes C1 and C3"; the first pass is one seed and cannot state
     C1 (`ADDENDUM-1.md` section 0). The prereg must say on what S2 was chosen.
   - Also its prediction (journal: final = a Z0, ratio 0.69 to 0.77 in excess nat), seed 0 only, and that HAND is
     rerun on the card (the Mac HAND is not a paired arm for a card S2: other device, other numbers).
5. **The `jobs.csv` rows** after the jobs, and the cap: the operator names a spending cap (none on record for this project).

## 4. Fetching and reading on the Mac

Per arm (repeat with the HAND name). Block recon is needed for the block-stage reading, so it is not excluded:
about 3.3 GB an arm (1.6 GB of recon per stage, *measured* on N9_channels_s0). **The Mac has 25 GB free** (`df`, today):
two arms fit, but `run_train.sh` stops under 10 GB.

```bash
C=~/llvq-sub1bit-runs/autoquant/sub1/train/card; N=sub1bit-stacked-channels-l4x1-c128-s0-alloc-s2
hf buckets sync hf://buckets/Pier-Jean/jobs-artifacts/$N $C/$N --dry-run
hf buckets sync hf://buckets/Pier-Jean/jobs-artifacts/$N $C/$N
```

Then the four lots, with `train/eval_l4.sh` (new, not run): it checks every file against the job's `SHA256SUMS`, writes
the gate line of the global stage as `run_train.sh` does, takes the GPU lock of `build/lock.sh`, and calls
`build/eval_lots.py` on both stages of both arms in one process (the original's states are computed once):

```bash
~/llvq-sub1bit-runs/autoquant/sub1/train/eval_l4.sh HANDL4=$C/sub1bit-stacked-channels-l4x1-c128-s0 S2L4=$C/sub1bit-stacked-channels-l4x1-c128-s0-alloc-s2
```

It maps the card layout onto `run_train.sh`'s call: `NAME_s0=<dir>/blocks@<dir>/blocks/log.txt` (the block log holds
`] perplexity X on 20 windows`) and `NAME_s0_g2048=<dir>/global@<dir>/global.gate.log`. Output: `train/eval-l4/`
`HANDL4_s0`, `HANDL4_s0_g2048`, `S2L4_s0`, `S2L4_s0_g2048` (`.npz`, `.json`). Cost: Mac GPU about 130 s a model
(`build/RESULT.md`), so about 9 min for four. `eval_lots.py`'s first gate compares its V20 perplexity on MPS to the card's
log at 1e-3 relative; card to Mac reload agreed to 5e-7 on N9 (19.243014 against 19.243004, *measured*).
The comparison is S2L4 against HANDL4, paired by window on lot F, as the first pass.

## Open risks

- L4 availability: on 2026-12-27 the L4 channels smoke waited 24 min with no free card and was cancelled; the run went to
  the A100. Both arms must be on the same card type; if the L4 queue is empty, both move (A100 not estimated here).
- No stacked channels job has ever run on an L4: the duration is a scaling of a products smoke.
- The new image's `COMMIT` was not compared with 9e11a364's; if 9e11a364 came from a dirty tree, `matquant` could differ.
  Both arms on the new image removes the question for the pair, not for comparisons with older card runs.
- Prereg wording (section 3.4): stacked against "the same training as the final run", and the C1 condition.
