#!/bin/bash
R=$HOME/llvq-sub1bit-runs
$R/z0g.sh Qwen/Qwen3-0.6B-Base da87bfb608c14b7cf20ba1ce41287e8de496c0cd 1.0
$R/z0g.sh HuggingFaceTB/SmolLM2-360M f8027fd0eaeea54caa13c31d31b9fdc459c38b49 1.0
$R/z0g.sh Qwen/Qwen3-1.7B-Base ea980cb0a6c2ae4b936e82123acc929f1cec04c1 1.0
