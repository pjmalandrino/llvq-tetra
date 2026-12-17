"""Mutation check of the capture tests (prereg LEWM-G control 6).

    <venv python> ops/lewm/tests/run_mutants.py

Each mutant replaces exactly one site of lewm_quant.py, the capture tests
must go red, and the file is restored byte for byte (sha256 checked) before
the next. Exit status 0 only if every mutant was applied (one site, file
changed) and killed, and the restored file passes.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "lewm_quant.py"
TEST = HERE / "test_capture.py"

MUTANTS = [
    (
        "H from the unquantized earlier block (substitution disabled)",
        "        mod.weight.copy_(w.to(device=mod.weight.device, dtype=mod.weight.dtype))",
        "        mod.weight.clone()",
    ),
    (
        "H from the wrong layer (hook on the previous stage's first linear)",
        "handles = [model.get_submodule(n).register_forward_pre_hook(make_hook(n)) for n in names]",
        "handles = [model.get_submodule(stages[si - 1][1][0] if si else n).register_forward_pre_hook(make_hook(n)) for n in names]",
    ),
]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pytest() -> int:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(TEST)],
        cwd=HERE.parent, capture_output=True, text=True,
    ).returncode


def main() -> int:
    original = TARGET.read_bytes()
    h0 = sha(original)
    ok = True
    if pytest() != 0:
        print("baseline: tests red before any mutant")
        return 1
    for label, old, new in MUTANTS:
        sites = original.decode().count(old)
        try:
            if sites != 1:
                print(f"NOT APPLIED ({sites} sites): {label}")
                ok = False
                continue
            mutated = original.decode().replace(old, new).encode()
            TARGET.write_bytes(mutated)
            applied = sha(TARGET.read_bytes()) != h0 and new in TARGET.read_text()
            rc = pytest()
            killed = rc != 0
            print(f"{'KILLED' if killed else 'SURVIVED'} (applied={applied}, sites={sites}, pytest rc={rc}): {label}")
            ok &= applied and killed
        finally:
            TARGET.write_bytes(original)
            restored = sha(TARGET.read_bytes()) == h0
            print(f"  restored byte-identical: {restored}")
            ok &= restored
    rc = pytest()
    print(f"after restore: pytest rc={rc}")
    ok &= rc == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
