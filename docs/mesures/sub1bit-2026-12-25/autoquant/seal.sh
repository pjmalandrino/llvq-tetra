#!/bin/bash
# hashes the lines, the odds, the code, the lots, the budgets, the option cache and the gate outputs. Refuses if a gate is not green.
cd /Users/pjmalandrino/llvq-sub1bit-runs/autoquant; [ -e SEAL.sha256 ] && { echo "already sealed"; exit 1; }
grep -q "GATE build PASS" log/gate_build.txt && grep -q "MUTANT KILLED" log/gate_build_mutant.txt && grep -q "GATE blindness PASS" log/gate_blind.txt && grep -q "GATE lots PASS" log/gate_lots.txt && grep -q "DEV PASS" log/bench_dev.log && grep -q PASS log/gate_account.txt || { echo "a gate is not green"; exit 1; }
{ shasum -a 256 LINES.md PREDICT.md DESIGN-AMENDMENT-1.md harness.py account.py encode.py opt.py bench.py analyze.py run_gpu.sh budgets.json lots.json confirm_audit.json HISTORICAL.md test_opt.py test_lots.py gate_account.py gate_build.py gate_build_mutant.py log/gate_*.txt log/dev_cpu.txt log/bench_dev.log log/dev.json d/clock_hess0.json d/clock_enc0.json d/opt0/*.safetensors ../schur/matquant_pinned; echo "sealed $(date)"; } > SEAL.sha256
shasum -a 256 SEAL.sha256; tail -1 SEAL.sha256
