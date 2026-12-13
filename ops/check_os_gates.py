# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Every operating-system gate of the Rust code, against a list that gives each one its reason.

`python3 ops/check_os_gates.py`, exit 0 when every gate is listed and every listed gate exists.

Since 2026-12-13 the code gates on what a build has, not on the system it runs on: the CUDA backend is the
`llvq_cuda` cfg that three build scripts set on Linux and Windows (docs/windows.md). A line that names Linux,
Windows or Unix in a cfg, or reaches into `std::os::unix` or `std::os::windows`, is either an operating-system
call with a reason to be one, or a backend gate spelled as a system, which is the habit this check exists to stop.
macOS gates are not checked: on macOS the system and the Metal backend are one thing.

What it reads: every `.rs` file and every `Cargo.toml` under the `llvq-*` crates, tracked or not, comment lines
skipped. `llvq-platform/src/` is allowed whole, since it is where the system is named on purpose. Each entry of
`ALLOW` is a file, the trimmed text of the line, how many times that line appears there, and why. An occurrence
with no entry fails, and so does an entry whose line is gone or appears a different number of times, so the list
cannot go stale. Before it scans, the script checks itself on a stray gate it writes in memory: if that stray gate
passed, the check would be passing everything.
"""
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# A cfg that names Linux, Windows or the Unix family, or a path into the system-specific half of std.
GATE = re.compile(
    r'target_os\s*=\s*"(?:linux|windows)"'
    r"|target_family"
    r"|std::os::(?:unix|windows)"
    r"|\bcfg!?\((?:[^()]*\()*[^()]*\b(?:unix|windows)\b"
    r"|\bcfg_attr\((?:[^()]*\()*[^()]*\b(?:unix|windows)\b"
)

# Where naming the system is the point of the file.
WHOLE = ("llvq-platform/src/",)

# (file, trimmed line, count, reason)
ALLOW = [
    ("llvq-cuda/Cargo.toml", "[target.'cfg(any(target_os = \"linux\", target_os = \"windows\"))'.dependencies]", 1,
     "cudarc builds on Linux and Windows only, and features resolve on the host too, so the table is the gate"),
    ("llvq-llm/Cargo.toml", "[target.'cfg(any(target_os = \"linux\", target_os = \"windows\"))'.dependencies]", 1,
     "llvq-cuda, hence cudarc, is a dependency only where cudarc builds"),
    ("llvq-runtime/src/store.rs", "#[cfg(unix)]", 1,
     "blob identity from dev, inode and ctime: a true OS site, moves to llvq-platform"),
    ("llvq-runtime/src/store.rs", "use std::os::unix::fs::MetadataExt;", 1,
     "the same blob identity"),
    ("llvq-runtime/src/store.rs", "#[cfg(not(unix))]", 1,
     "the same blob identity, zeros elsewhere"),
    ("llvq-runtime/src/prefix.rs", "#[cfg(unix)]", 3,
     "prefix cache files 0600 and directories 0700, and the test of the mode: a true OS site, moves to llvq-platform"),
    ("llvq-runtime/src/prefix.rs", "#[cfg(not(unix))]", 2,
     "the same two functions where there are no mode bits"),
    ("llvq-runtime/src/prefix.rs", "use std::os::unix::fs::OpenOptionsExt;", 1, "mode 0600"),
    ("llvq-runtime/src/prefix.rs", "use std::os::unix::fs::DirBuilderExt;", 1, "mode 0700"),
    ("llvq-runtime/src/prefix.rs", "use std::os::unix::fs::PermissionsExt;", 1, "the test reads the mode back"),
    ("llvq-cuda/tests/common/mod.rs", 'let null = if cfg!(windows) { "NUL" } else { "/dev/null" };', 1,
     "the null device clang++ -### reads, in the host-compile tests: a file name the system decides"),
    ("llvq-llm/tests/inkling_coded_attention.rs",
     'std::os::unix::fs::symlink(&e.record, d.join("attention").join(format!("{}.llvqrec", e.name))).unwrap();', 1,
     "an ignored test that links multi-GB records only the Mac holds; a symlink needs a privilege on Windows"),
    ("llvq-llm/src/inkling/resident.rs", "use std::os::unix::fs::FileExt;", 1,
     "positioned reads of the expert file, in a Metal-only module: a true OS site, moves to llvq-platform"),
]


def gates(text: str, toml: bool) -> list[str]:
    """The trimmed lines of `text` that hold a gate, comment lines skipped."""
    out = []
    for line in text.splitlines():
        t = line.strip()
        if t.startswith("//") or (toml and t.startswith("#")):
            continue
        if GATE.search(t):
            out.append(t)
    return out


def scan() -> Counter:
    found: Counter = Counter()
    for crate in sorted(ROOT.glob("llvq-*")):
        if not (crate / "Cargo.toml").is_file():
            continue
        for p in [crate / "Cargo.toml", *sorted(crate.rglob("*.rs"))]:
            rel = p.relative_to(ROOT).as_posix()
            if "/target/" in rel or rel.startswith(WHOLE):
                continue
            for t in gates(p.read_text(encoding="utf-8"), p.suffix == ".toml"):
                found[(rel, t)] += 1
    return found


def verdict(found: Counter) -> list[str]:
    allowed = {(f, t): n for f, t, n, _ in ALLOW}
    errs = []
    for (f, t), n in sorted(found.items()):
        if (f, t) not in allowed:
            errs.append(f"{f}: unlisted OS gate, {n}x: {t}")
        elif allowed[(f, t)] != n:
            errs.append(f"{f}: listed {allowed[(f, t)]}x, found {n}x: {t}")
    for (f, t), n in sorted(allowed.items()):
        if (f, t) not in found:
            errs.append(f"{f}: listed {n}x, found nowhere (remove the entry): {t}")
    return errs


def self_check() -> None:
    """The check must catch a stray gate and must pass a comment and a backend gate."""
    stray = '#[cfg(target_os = "linux")]\nfn f() {}\n#[cfg(all(not(windows), feature = "x"))]\n'
    benign = '// #[cfg(target_os = "linux")]\n#[cfg(llvq_cuda)]\n#[cfg(target_os = "macos")]\n'
    assert gates(stray, False) == ['#[cfg(target_os = "linux")]', '#[cfg(all(not(windows), feature = "x"))]'], \
        gates(stray, False)
    assert gates(benign, False) == [], gates(benign, False)
    found = Counter({("llvq-x/src/a.rs", '#[cfg(target_os = "linux")]'): 1})
    assert verdict(found), "a stray gate passed: the check is broken"


def main() -> int:
    self_check()
    found = scan()
    errs = verdict(found)
    for e in errs:
        print(e, file=sys.stderr)
    if errs:
        print(f"{len(errs)} problem(s); a backend gate is `llvq_cuda`, an OS call goes to llvq-platform",
              file=sys.stderr)
        return 1
    print(f"{sum(found.values())} OS gate line(s) outside llvq-platform, all listed with a reason")
    return 0


if __name__ == "__main__":
    sys.exit(main())
