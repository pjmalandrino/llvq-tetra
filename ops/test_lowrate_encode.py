"""The refusals of ops/lowrate-encode.sh, without Rust: `python3 ops/test_lowrate_encode.py`.

Standard library only, as the `python` CI job runs it. Each test copies the script into a fresh git repository in a
temporary directory (the script runs from its own repository's root and reads its git state) and points it at a stub
`smoke` through SMOKE=, a shell script that answers the codebook probe the way the real binary does (`blocks must be
> 0` for a codebook it accepts, its own message for one it refuses) and otherwise writes a few lines and exits with
the code the test asks for. The tests that run an arm need /usr/bin/time and are reported as not run without it.
Exit 0 when every test that ran passes.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "lowrate-encode.sh"
FIVE = ["leech1c12", "leech1c6", "leech0c4", "leech0c3", "leech0c2"]

STUB = """#!/bin/sh
# smoke's positional order: n_calib calib_len n_eval eval_ctx device mode codebook blocks rotation
case "$7" in
  *L1) echo "Error: codebook \\"$7\\": no class survives" >&2; exit 1 ;;
esac
if [ "$8" = 0 ]; then echo "Error: blocks must be > 0 — 0 quantizes nothing" >&2; exit 1; fi
echo "stub smoke $*"
echo "codebook                 = stub $7"
echo "effective rate           = 1.0000 bits/weight"
exit "${STUB_EXIT:-0}"
"""


class Sandbox:
    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lowrate_")
        self.root = Path(self._tmp.name)
        self.repo = self.root / "repo"
        (self.repo / "ops").mkdir(parents=True)
        shutil.copy(SCRIPT, self.repo / "ops" / "lowrate-encode.sh")
        (self.repo / "prereg.md").write_text("a prereg\n")
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "first")
        self.stub = self.root / "smoke"
        self.stub.write_text(STUB)
        self.stub.chmod(0o755)
        self.out = self.root / "out"

    def git(self, *args: str) -> None:
        subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True)

    def run(self, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        e = {k: v for k, v in os.environ.items() if not k.startswith("LLVQ_")}
        e["SMOKE"] = str(self.stub)
        e.update(env or {})
        return subprocess.run(
            ["bash", str(self.repo / "ops" / "lowrate-encode.sh"), *args],
            cwd=self.root, env=e, capture_output=True, text=True,
        )

    def close(self) -> None:
        self._tmp.cleanup()


FAILURES: list[str] = []
NOT_RUN: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        FAILURES.append(name)
        if detail:
            print("     " + detail.replace("\n", "\n     "))


def refused(r: subprocess.CompletedProcess[str], needle: str) -> bool:
    return r.returncode == 2 and "refused:" in r.stderr and needle in r.stderr


def main() -> int:
    sb = Sandbox()
    try:
        out = str(sb.out)
        model = "Qwen/Qwen3-0.6B"

        r = sb.run("--dry-run", model, out, *FIVE)
        check("dry run of the five arms runs nothing", r.returncode == 0 and not sb.out.exists()
              and all(f"qwen3-0.6b-{cb}/smoke.log" in r.stdout for cb in FIVE), r.stdout + r.stderr)
        check("dry run prints the campaign's positionals", " 64 2048 12 4096 metal nogs leech0c3 999 rot" in r.stdout)

        r = sb.run("--dry-run", "--rehearsal", "--limit", "20", model, out, "leech0c3")
        check("rehearsal forces --limit to 3", r.returncode == 0 and " leech0c3 3 rot" in r.stdout, r.stdout + r.stderr)

        for bad, needle in [("leach0c3", "lattice family only"), ("leech0c14", "shell 14"), ("leech0c1", "shell 1"),
                            ("leech9c3", "9 gain bits"), ("leech0L3c4", "lattice family only"), ("int4g128", "lattice family only")]:
            r = sb.run("--dry-run", model, out, bad)
            check(f"codebook {bad} refused by the grammar", refused(r, needle), r.stderr)
        r = sb.run("--dry-run", model, out, "leech0c3", "leech0c3")
        check("a codebook given twice is refused", refused(r, "given twice"), r.stderr)
        r = sb.run("--device", "cuda", "--dry-run", model, out, "leech0c3")
        check("--device cuda refused", refused(r, "accepted metal and cpu"), r.stderr)
        r = sb.run("--n-calib", "4x", "--dry-run", model, out, "leech0c3")
        check("a malformed size refused", refused(r, "not a positive count"), r.stderr)

        r = sb.run("--dry-run", model, out, "leech0c3", env={"LLVQ_INT4_TYPES": "v_proj"})
        check("a stray LLVQ_* variable refused", refused(r, "LLVQ_INT4_TYPES"), r.stderr)

        r = sb.run(model, out, "leech0c3")
        check("a measurement without --prereg refused", refused(r, "no --prereg"), r.stderr)
        r = sb.run("--prereg", str(sb.repo / "absent.md"), model, out, "leech0c3")
        check("a prereg that does not exist refused", refused(r, "does not exist"), r.stderr)
        r = sb.run("--prereg", str(sb.repo / "prereg.md"), model, out, "leech0c3")
        check("a prereg without its .ots refused", refused(r, "no timestamp"), r.stderr)

        r = sb.run("--rehearsal", "--device", "cpu", model, out, "leech1c5L1")
        check("a codebook the binary refuses is refused", refused(r, "the binary refuses it")
              and "no class survives" in r.stderr and not sb.out.exists(), r.stderr)

        (sb.out / "qwen3-0.6b-leech0c3").mkdir(parents=True, exist_ok=True)
        r = sb.run("--rehearsal", "--device", "cpu", model, out, "leech0c2", "leech0c3")
        check("an existing arm directory refused before any arm runs",
              refused(r, "already exists") and not (sb.out / "qwen3-0.6b-leech0c2").exists(), r.stderr)
        shutil.rmtree(sb.out)

        (sb.repo / "stray.txt").write_text("x\n")
        r = sb.run("--rehearsal", "--device", "cpu", model, out, "leech0c3")
        check("a dirty tree refused", refused(r, "uncommitted changes"), r.stderr)
        r = sb.run("--dry-run", "--allow-dirty", model, out, "leech0c3")
        check("--allow-dirty lets a dirty tree through", r.returncode == 0 and "dirty" in r.stdout, r.stdout + r.stderr)
        (sb.repo / "stray.txt").unlink()

        if not os.access("/usr/bin/time", os.X_OK):
            NOT_RUN.append("the arm runs (no /usr/bin/time on this machine)")
        else:
            (sb.repo / "prereg.md.ots").write_text("stamp\n")
            sb.git("add", "-A")
            sb.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "stamp")
            r = sb.run("--prereg", str(sb.repo / "prereg.md"), "--device", "cpu", model, out, "leech0c3", "leech0c2")
            arm = sb.out / "qwen3-0.6b-leech0c3"
            run_txt = (arm / "run.txt").read_text() if (arm / "run.txt").exists() else ""
            check("a stamped prereg runs both arms", r.returncode == 0
                  and (sb.out / "qwen3-0.6b-leech0c2" / "smoke.log").exists(), r.stdout + r.stderr)
            check("run.txt names commit, clean tree, prereg, command and exit",
                  all(s in run_txt for s in ["commit ", "git status --porcelain empty", "prereg.md sha256",
                                              "LLVQ_MODEL=Qwen/Qwen3-0.6B", "LLVQ_CALIB=dclm-edu", "exit        0"])
                  and "REHEARSAL" not in run_txt, run_txt)
            check("smoke.log holds the binary's output and time.txt the time report",
                  "stub smoke" in (arm / "smoke.log").read_text() and (arm / "time.txt").stat().st_size > 0)
            r = sb.run("--prereg", str(sb.repo / "prereg.md"), "--device", "cpu", model, out, "leech0c3")
            check("a second run onto the same arm refused", refused(r, "already exists"), r.stderr)
            shutil.rmtree(sb.out)

            r = sb.run("--rehearsal", "--device", "cpu", model, out, "leech0c4", "leech0c3", env={"STUB_EXIT": "1"})
            check("a failed arm stops the run and names it", r.returncode == 1
                  and "FAILED: arm qwen3-0.6b-leech0c4" in r.stderr
                  and not (sb.out / "qwen3-0.6b-leech0c3").exists()
                  and "REHEARSAL" in (sb.out / "qwen3-0.6b-leech0c4" / "run.txt").read_text(), r.stderr)
    finally:
        sb.close()

    for n in NOT_RUN:
        print(f"NOT RUN {n}")
    print(f"{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
