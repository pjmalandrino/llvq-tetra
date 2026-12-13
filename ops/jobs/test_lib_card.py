# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""The served-form guard of ops/jobs/lib-card.sh: `python3 ops/jobs/test_lib_card.py`, exit 0 when it holds.

`card_inkrun_served` refuses an inkrun `--spec` or timing line that stands for the served model and lacks the
served form (`--embed-tables <dir> --moe-rows batch --attn-bias device`). Every CUDA inkrun job of 2026-12-11 to
2026-12-13 timed the speculative loop without `--embed-tables`, so it decoded the checkpoint's BF16 embedding
(docs/mesures/ERRATUM-inkling-inkrun-embedding-2026-12-13.txt).

The cases run the real function in bash. Then each code mutant, a form of that omission put into the real
lib-card.sh, must make at least one case fail; a mutant whose text matches no site fails the self-test by name.
Standard library and bash only.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

LIB = Path(__file__).resolve().parent / "lib-card.sh"

SERVED = ["--embed-tables", "/s/tables", "--moe-rows", "batch", "--attn-bias", "device"]
BASE = ["--config", "c", "--checkpoint", "m", "--layers", "l", "--device", "cuda", "--out", "o.json"]


def drop(args: list[str], flag: str) -> list[str]:
    """args without `flag` and its value."""
    i = args.index(flag)
    return args[:i] + args[i + 2:]


# (name, arguments, None when the guard must pass, or a word its refusal must name)
CASES = [
    ("a served --spec line", BASE + ["--spec", "3"] + SERVED, None),
    ("a served --q8-ab line", BASE + ["--q8-ab", "3"] + SERVED, None),
    ("a line that times nothing", BASE + ["--n", "32"], None),
    ("--spec without --embed-tables", BASE + ["--spec", "3"] + drop(SERVED, "--embed-tables"), "--embed-tables"),
    ("--embed-tables with no value", BASE + ["--spec", "3", "--embed-tables", "--moe-rows", "batch",
                                            "--attn-bias", "device"], "--embed-tables"),
    ("--spec-trace without --embed-tables", BASE + ["--spec-trace", "7"] + drop(SERVED, "--embed-tables"),
     "--embed-tables"),
    ("--q8-ab without --embed-tables", BASE + ["--q8-ab", "3"] + drop(SERVED, "--embed-tables"), "--embed-tables"),
    ("--spec with --moe-rows chunk", BASE + ["--spec", "3", "--embed-tables", "t", "--moe-rows", "chunk",
                                             "--attn-bias", "device"], "--moe-rows"),
    ("--spec without --attn-bias", BASE + ["--spec", "3"] + drop(SERVED, "--attn-bias"), "--attn-bias"),
]

# (name, text in lib-card.sh, its replacement): each must turn at least one case red.
MUTANTS = [
    ("the --embed-tables check removed", "  case $tables in '' | -*) why='no --embed-tables <dir>' ;; esac\n", ""),
    ("--spec no longer a timing run", "      --spec | --spec-trace", "      --spec-trace"),
    ("an empty value accepted", "case $tables in '' | -*)", "case $tables in '')"),
    ("--moe-rows not checked", '  [ -n "$why" ] || [ "$rows" = batch ] || why=', '  [ -n "$why" ] || true || why='),
    ("--attn-bias not checked", '  [ -n "$why" ] || [ "$bias" = device ] || why=', '  [ -n "$why" ] || true || why='),
    ("the refusal does not exit", "  echo \"refused: inkrun $timing", "  return 0; echo \"refused: inkrun $timing"),
]


def run(lib: Path, args: list[str]) -> tuple[int, str]:
    r = subprocess.run(["bash", "-c", '. "$0"; card_inkrun_served "$@"', str(lib), *args],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def failures(lib: Path) -> list[str]:
    out = []
    for name, args, word in CASES:
        code, text = run(lib, args)
        if word is None and code != 0:
            out.append(f"{name}: refused, must pass: {text.strip()}")
        if word is not None and (code == 0 or "refused" not in text or word not in text
                                 or "--embed-tables <dir> --moe-rows batch --attn-bias device" not in text):
            out.append(f"{name}: must be refused naming {word} and the served form, got exit {code}: {text.strip()}")
    return out


def main() -> int:
    bad = failures(LIB)
    real = LIB.read_text()
    with tempfile.TemporaryDirectory(prefix="lib_card_") as tmp:
        for name, old, new in MUTANTS:
            sites = real.count(old)
            if sites != 1:
                bad.append(f"self-test: mutant '{name}' matches {sites} sites, wants 1")
                continue
            mutant = Path(tmp) / "lib-card.sh"
            mutant.write_text(real.replace(old, new))
            if not failures(mutant):
                bad.append(f"self-test: mutant '{name}' survived every case")
    for b in bad:
        print(b, file=sys.stderr)
    if bad:
        return 1
    print(f"card_inkrun_served holds ({len(CASES)} cases; self-test: {len(MUTANTS)} mutants, each caught)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
