#!/bin/bash
R=$HOME/llvq-sub1bit-runs; Q="Qwen/Qwen3-0.6B-Base da87bfb608c14b7cf20ba1ce41287e8de496c0cd"; S="HuggingFaceTB/SmolLM2-360M f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
for b in 1.0 0.5 1.5 0.75; do $R/z0.sh $Q $b; $R/z0.sh $S $b; done
