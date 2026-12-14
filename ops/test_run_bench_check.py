"""`ops/run.py bench --check`: the refusals a submission makes, made without submitting.

A job script's dry run calls `bench --check` with the arguments it would submit (`card_bench` in
ops/jobs/lib-card.sh). Found on 2026-12-13: a glue job's launch was refused for its flavor, l4x1 without
`--any-flavor`, after a dry run that never asked `run.py`. These cases run the real script with the real argument
parser. Then each mutant, a refusal taken out of a copy of `run.py`, must turn at least one case red.

Standard library only, as the `python` CI job runs it: `--check` returns before anything is imported from the Hub.
"""

import pathlib
import subprocess
import sys
import tempfile

RUN = pathlib.Path(__file__).resolve().parent / "run.py"

# (name, extra arguments, exit code wanted, text the output must hold)
CASES = [
    ("l40sx1 passes", ["--flavor", "l40sx1"], 0, "nothing submitted"),
    ("l4x1 without --any-flavor is refused", ["--flavor", "l4x1"], 2, "refused: l4x1 is not in"),
    ("l4x1 with --any-flavor passes", ["--flavor", "l4x1", "--any-flavor"], 0, "on l4x1, timeout 55m, at worst 0.73 $"),
    ("a card under the kernels' capability is refused", ["--flavor", "l40sx1", "--kernels-cap", "90"], 2,
     "refused, l40sx1: sm_89 against kernels declared for sm_90"),
    ("a timeout of two units is refused", ["--flavor", "l40sx1", "--timeout", "2h30m"], 1, "ONE unit"),
]

# (name, text of run.py, its replacement): each removes one refusal.
MUTANTS = [
    ("the whitelist", "    if args.flavor not in BENCH_FLAVORS and not args.any_flavor:\n",
     "    if False:\n"),
    ("the compute capability", "    if not ok:\n        return f\"refused, {args.flavor}: {why}\"\n",
     "    if False:\n        return f\"refused, {args.flavor}: {why}\"\n"),
    ("the timeout", "        mins = _timeout_minutes(args.timeout)\n        usd_h", "        mins = 1.0\n        usd_h"),
]
# No mutant takes out `--check`'s return: a mutant that falls through would reach `run_job`, a real submission
# wherever huggingface_hub is installed.


def run(script, extra):
    timeout = []
    if "--timeout" not in extra:
        timeout = ["--timeout", "55m"]
    argv = [sys.executable, "-I", str(script), "bench", "--check", "--image", "hf.co/spaces/x/y", *timeout, *extra,
            "--bucket", "ns/bucket", "--name", "check-case", "echo one", "echo two"]
    p = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout + p.stderr


def failures(script):
    bad = []
    for name, extra, code, text in CASES:
        rc, out = run(script, extra)
        if rc != code or text not in out:
            bad.append(f"{name}: exit {rc} (wanted {code}), output {out.strip()[-200:]!r}")
    return bad


def main():
    bad = failures(RUN)
    for b in bad:
        print("FAIL", b)
    print(f"{len(CASES) - len(bad)} of {len(CASES)} cases pass on ops/run.py")
    src = RUN.read_text()
    survivors = []
    with tempfile.TemporaryDirectory() as d:
        for name, old, new in MUTANTS:
            n = src.count(old)
            if n != 1:
                survivors.append(f"{name}: the mutant matches {n} sites, not 1")
                continue
            m = pathlib.Path(d) / "run.py"
            m.write_text(src.replace(old, new))
            red = failures(m)
            print(f"mutant {name}: {len(red)} case(s) red")
            if not red:
                survivors.append(f"{name}: survived")
    for s in survivors:
        print("MUTANT", s)
    if bad or survivors:
        sys.exit(1)
    print(f"ok: {len(CASES)} cases, {len(MUTANTS)} mutants seen")


if __name__ == "__main__":
    main()
