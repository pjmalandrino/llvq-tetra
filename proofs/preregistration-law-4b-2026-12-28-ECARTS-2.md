# Second deviations file of preregistration-law-4b-2026-12-28.md (sha256 de107cb8fe72ffc88245f8e98ad05b4cf2ed22e8e52f6d41ee1e67282c151f61)

Written 2026-12-28 12:18 CET, after T1 to T6 were read and before any MMLU of the law's pick. Approved by the coordinating session.

1. The image. T7 was prepared on Pier-Jean/llvq-runner-cuda-qualite at c0fb594fe50371bc0171de58167dfe7e1ed6f9e6 (2026-11-14, commit 8107e19). That Space now
   stands at fdc3266a185e53d39ba4a0ab4f557a6bcd2ef6db (2026-11-16, commit c309f15). The launcher refused the census before submitting it, 0 $. The census runs on
   fdc3266a. The committed sealed dump came from the image of the ablation of 2026-11-12, earlier than both.
2. What differs between 8107e19 and c309f15. Unchanged: llvq-llm/src/bin/mmlu.rs, sealed.rs, embedquant.rs, llvq-artifact, Cargo.lock. Changed on the path of the
   dense census: llvq-llm/src/model.rs and kvq.rs. The preparing agent read the first 150 changed lines of those two files: measurement modes of the KV cache and an
   empty hook, the f16 cache path apparently unchanged. The rest was not read and nothing was run to check it. The changed files of the build tree are listed below.
3. A control arm is added. One job, the law's pick first, then the sealed file (886391a8), same image, same card, l40sx1, timeout 64 min.
   Rule, written now: the control must read 63.3742 micro (8,899 of 14,042) with picks equal, question by question, to the committed dump
   docs/data/mmlu-dumps/mmlu-4b-abl-control-FULL.csv (sha256 e2abc978add4e189d346f43d64638e9d16b778a7f3359fbb8c1fb53e5c1cfd74).
   - If it does, the frozen pairing stands (the pick against the committed dump) and the same-image pair is given beside.
   - If it does not, only the same-image pair is valid, and that is written first.
   - If the timeout takes the control, the pairing with the committed dump is given and called unverified for the image.
4. The pick's file: sha256 e4c79537ac0818c5c02fadfb2d901091cedc54a009b99c978abf8ec734689ff6, 1,417,917,365 B, written by job 6b324475de475a52db2ed5b1 after it rebuilt the
   sealed file to 886391a8, and read back record by record.
5. Launcher: ~/llvq-sub1bit-runs/tetra4b/code/job-t7b.sh, sha256 04f9704e573dfdb68c918f5c3efede91be721aee557be3fe7d25d7f4e51d6fee.
   T7's line and its threshold do not change.

Files of the Space that differ between the two builds (A added, M modified; from raw/t7-space.txt):
- M COMMIT
- M Dockerfile
- M configs/README.md
- A configs/qwen3-4b-tetra-e4-4e-v9-chain.json
- A configs/qwen3-4b-tetra-e4-4e-v9-kv8-NOT-SERVED.json
- M llvq-bench/src/bin/e8gptq.rs
- A llvq-cuda/kernels/bwprobe.cu
- A llvq-cuda/kernels/pers_4e_k8.cuh
- A llvq-cuda/kernels/pers_4e_rc.cuh
- A llvq-cuda/kernels/pers_4e_rc2.cuh
- A llvq-cuda/kernels/rowcand.cu
- M llvq-cuda/src/attn_ref.rs
- A llvq-cuda/src/bin/rowbench.rs
- M llvq-cuda/src/gpu.rs
- A llvq-cuda/src/kv8_ref.rs
- M llvq-cuda/src/lib.rs
- A llvq-cuda/src/modcache.rs
- M llvq-cuda/src/pers.rs
- A llvq-cuda/src/rowcand.rs
- M llvq-cuda/tests/host_pers.cpp
- M llvq-cuda/tests/host_pers_4e.inc
- A llvq-cuda/tests/host_pers_rc4e.inc
- A llvq-cuda/tests/host_pers_rowcand.inc
- M llvq-cuda/tests/pers_matches_served.rs
- A llvq-cuda/tests/rowcand_gate.rs
- M llvq-llm/examples/f1recdump.rs
- M llvq-llm/src/bin/errmap.rs
- M llvq-llm/src/bin/fusedrun.rs
- M llvq-llm/src/bin/gsm8k.rs
- M llvq-llm/src/bin/prefillbench.rs
- M llvq-llm/src/bin/smoke.rs
- M llvq-llm/src/calib.rs
- M llvq-llm/src/gsm8k.rs
- A llvq-llm/src/kvcapture.rs
- A llvq-llm/src/kvladder.rs
- M llvq-llm/src/kvq.rs
- M llvq-llm/src/lib.rs
- M llvq-llm/src/model.rs
- M llvq-llm/src/persist4e_cuda.rs
- M llvq-llm/src/repl.rs
- M llvq-llm/src/served.rs
- M llvq-llm/src/served_decode.rs
- M llvq-llm/src/session.rs
- M llvq-llm/tests/g5_calibration.rs
- M llvq-llm/tests/guided.rs
- M llvq-llm/tests/int4_wiring.rs
- M llvq-llm/tests/kv_cache.rs
- M llvq-llm/tests/resume.rs
- M llvq-llm/tests/served_config.rs
- M llvq-llm/tests/session.rs
- M llvq-llm/tests/tetra_wiring.rs
- M llvq-quant/src/gptq.rs
- M llvq-quant/src/quantizer.rs
- M llvq-quant/tests/g5_design_c.rs
- M llvq-quant/tests/g5_gptq.rs
- M llvq-quant/tests/g5_retraction.rs
- M llvq-quant/tests/g5_spherical.rs
- M llvq-quant/tests/g6_artifact.rs
- M llvq-runtime/library.json
- M llvq-runtime/src/engine.rs
- M llvq-runtime/src/library.rs
- M llvq-runtime/src/main.rs
- M llvq-runtime/tests/batch_server.rs
- M llvq-runtime/tests/common/mod.rs
- M llvq-runtime/tests/pull.rs
- M llvq-search/src/tetra/encoder.rs
