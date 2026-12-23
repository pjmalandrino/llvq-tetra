# Deviations from preregistration-cutbits-s1-2026-12-22.md

The prereg is not edited. Each deviation is dated and written here.

## E1, 2026-12-22T15:01Z, before any quantized perplexity was read: a `seal` step between `smoke` and `ppl`

Section 3 passes the artifact `smoke` writes straight to `ppl`. That artifact holds only the quantized
projections, and `ppl` refuses it: `s1-tetra1-d1.llvq carries no config.json` (`ppl-tetra1-d1.txt`, exit 1 after
9 s, no window scored). The command was wrong in the prereg; the draft-0p6b protocol it was taken from seals the
artifact first.

Each artifact is therefore passed through `LLVQ_MODEL=Qwen/Qwen3-0.6B target/release/seal <in>.llvq <out>.llvq`,
which carries every tensor the quantizer did not touch (embedding, norms, config, tokenizer) from the checkpoint,
unchanged, and `ppl` scores the sealed file. No `embedq`: the embedding stays as the checkpoint stores it, the
same for both arms. The queue script keeps running and its failed `ppl` lines are not read; a second script,
`seal-ppl.sh` in the brut directory, seals and scores each artifact once its encode has exited 0, writing
`seal-<arm>-d<d>.txt` and `ppl-sealed-<arm>-d<d>.txt`. Both share the 4 cores, so the wall clock of each encode
is no longer comparable to the first one's.

Nothing else changes: arms, draws, metric, controls, prediction and decision rule are those of the prereg.

## E2, 2026-12-23T03:10Z, before the third draw of leech1c12 was scored: the container restarted mid-encode

The session's container restarted between 01:06Z and 03:07Z and killed both scripts. Five of the six encodes and
their perplexities were finished and pushed (last commit 9de7abc5); the encode of `leech1c12` on draw 3 had reached
block 17 of 28 (`smoke-leech1c12-d3-interrupted.txt`). Its partial artifact is kept aside, not resumed and not read.

That one arm is run again from block 0 with the prereg's command, then sealed and scored as E1 says
(`rerun-d3.sh` in the brut directory, log `rerun-d3.log`). Running from scratch rather than through
`LLVQ_RESUME` keeps the arm on the exact path of the five others. The queue script's and `seal-ppl.sh`'s logs end
where the restart cut them.
