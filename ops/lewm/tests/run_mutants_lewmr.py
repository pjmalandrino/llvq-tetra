"""Mutation check of LEWM-R's code (prereg LEWM-R §10).

    <venv python> ops/lewm/tests/run_mutants_lewmr.py

Each mutant replaces exactly one site, the named tests must go red, and the
file is restored byte for byte (sha256 checked) before the next. Exit 0 only
if every mutant was applied and killed, and the restored files pass.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RT, CR = HERE.parent / "rollout_tune.py", HERE.parent / "correction_report.py"
T_RT, T_CR = HERE / "test_rollout_tune.py", HERE / "test_correction_report.py"

MUTANTS = [
    (RT, T_RT, "uniform step weights", "    return t / t.sum()", "    return torch.ones_like(t) / len(t)"),
    (RT, T_RT, "encoder detached", '"emb": emb[:, None]}', '"emb": emb[:, None].detach()}'),
    (RT, T_RT, "parametrizations left in train mode", "    model.eval()  # the parametrization",
     "    pass  # the parametrization"),
    (RT, T_RT, "fold ignores theta", "        out[k] = (w.to(torch.float32) * s[:, None]).to(w.dtype)", "        out[k] = w"),
    (RT, T_RT, "tune split halves swapped", "return sorted(order[N_VAL_EPISODES:]), sorted(order[:N_VAL_EPISODES])",
     "return sorted(order[:N_VAL_EPISODES]), sorted(order[N_VAL_EPISODES:])"),
    (RT, T_RT, "control 2 ignores other tensors", "others_equal = all(", "others_equal = True or all("),
    (RT, T_RT, "optimizer never steps", "        opt.step()", "        pass"),
    (CR, T_CR, "R4 without the 0.80 point", ' and v["I"] <= 1 / MARGIN', ""),
    (CR, T_CR, "R4 on one metric", 'if all(v["I95"][1] < 1', 'if any(v["I95"][1] < 1'),
    (CR, T_CR, "control 4 without the A condition", "d_c <= CONTROL4_D * d_b and a_c < a_b", "d_c <= CONTROL4_D * d_b"),
    (CR, T_CR, "overlap against the lattice maximum", "lat_min = min(M[a][:, lo].mean() for a in lattice)",
     "lat_min = max(M[a][:, lo].mean() for a in lattice)"),
    (CR, T_CR, "unpaired bootstrap", "mb, mc = hb.metric(w), hc.metric(w)", "mb, mc = hb.metric(w), hc.metric(w[::-1])"),
    (CR, T_CR, "unfittable ceiling 10 %", "unfittable_share > 0.01", "unfittable_share > 0.1"),
    (CR, T_CR, "control 1 not voiding", "if failed & {1, 2, 3, 6}:", "if failed & {2, 3, 6}:"),
    (CR, T_CR, "R5 upper bound loosened", 'v["I90"][1] <= MARGIN', 'v["I90"][1] <= 2'),
]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pytest(test: Path) -> int:
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:warnings", str(test)],
                          cwd=HERE.parent, capture_output=True).returncode


def main() -> int:
    ok = True
    for target, test, name, old, new in MUTANTS:
        src = target.read_bytes()
        text = src.decode()
        n = text.count(old)
        if n != 1:
            print(f"NOT APPLIED ({n} sites): {name}")
            ok = False
            continue
        target.write_text(text.replace(old, new))
        try:
            killed = pytest(test) != 0
        finally:
            target.write_bytes(src)
        assert sha(target.read_bytes()) == sha(src)
        print(f"{'killed  ' if killed else 'SURVIVED'} {name}")
        ok &= killed
    clean = all(pytest(t) == 0 for t in (T_RT, T_CR))
    print(f"restored files pass: {clean}")
    return 0 if ok and clean else 1


if __name__ == "__main__":
    sys.exit(main())
