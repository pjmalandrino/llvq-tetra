"""Which heavy CI jobs a change needs: `python3 ops/ci_changes.py decide|verdict|inputs`.

Run by the `changes` and `ci-ok` jobs of `.github/workflows/ci.yml`, standard library only (Python 3.12).

`decide` lists the files the event changed and turns on each filtered job whose inputs one of them touches. A job's
inputs are DERIVED where they can be, from the Cargo.toml files, by following every `path =` dependency (normal,
build and target-specific tables, and the dev-dependencies of the tested packages themselves, which are the only
dev-dependencies Cargo builds). A tested package contributes its whole directory. A crate reached only as a
dependency contributes what Cargo compiles of it for another crate's tests, its library: the crate directory minus
`tests/`, `examples/`, `benches/`, `src/bin/` and any other target file outside the library's directory, plus every
file its remaining sources `include_str!`, `include_bytes!` or `#[path]` into those excluded places. A layout the
script does not understand (a `[lib] path` outside `src/`, a missing library, an include whose argument is not a
string literal, a source that names `CARGO_MANIFEST_DIR` and may read any file of its crate) falls back to the whole
directory. On top of that, each job has a short explicit table of what the graph cannot see (kernel text, files a
test opens by path outside its crate, the scripts the job runs, fixtures), each entry with the test that reads it.
An explicit entry that matches no tracked file is an error, so a rename cannot silently empty an input set. A change
to a global input (the workflow, this script, the root Cargo.toml, Cargo.lock, rust-toolchain.toml) turns every job
on.

The bases. A pull request is compared from its merge base with the base branch to its head: the whole pull request,
not its last push. A push to main, and a nightly run that finds no commit in its window, are compared from the head
commit of the most recent run of this workflow on main that concluded `success` (events push, schedule or
workflow_dispatch; a pull request's run never counts, since a fork's branch can be called main), read from the
Actions API by the workflow and handed over as JSON. The argument: a green run at S means every job either passed at
S or was skipped because none of its inputs changed since that run's own base, itself green; by induction the
inputs at S are tested. Diffing S..HEAD therefore runs a job again until it has been green on its current inputs,
whether the runs after S were red, cancelled or replaced while pending. A nightly run turns every job on when the
branch received a commit in the last `--since-hours` hours.

It fails open: every job runs on a `workflow_dispatch`, and whenever the base is missing or unknown (the API lookup
failed or returned nothing usable, the green commit is not in the clone or not an ancestor of the head, a pull
request's base or head is not in the history).

What it cannot see: a file a heavy test reads that is in neither the derived input set nor the explicit table. Such
a change turns nothing on here, and only the nightly complete run tests it.

`verdict` is the `ci-ok` aggregator: it reads the `needs` context as JSON and fails when a job failed or was
cancelled, when `changes` did not succeed, or when a filtered job's result disagrees with the output that gated it.

`inputs` prints each job's input set, derived and explicit, for a reader.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

# A change to any of these can change what every job builds or how it runs.
GLOBAL = (
    ".github/workflows/ci.yml",
    "ops/ci_changes.py",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
)

# The jobs of ci.yml that run on every event, whatever changed. `test` scans every .rs file of the repository
# (llvq-llm/tests/env_registry.rs), so no input set short of the whole tree describes it.
ALWAYS = ("lint", "python", "test", "cuda-types", "macos-types", "windows-types", "windows")


@dataclass(frozen=True)
class Job:
    output: str  # the name of the `changes` job's output that gates it
    packages: tuple[str, ...]  # the workspace packages it tests; their closure's directories are inputs
    explicit: dict[str, str] = field(default_factory=dict)  # path (file or directory) -> the test that reads it


# The filtered jobs of ci.yml, by job id.
JOBS: dict[str, Job] = {
    "cuda-host-tests": Job(
        output="cuda_host",
        packages=("llvq-cuda",),
        explicit={
            "llvq-llm/kernels": "kernel text: llvq-cuda's library `include_str!`s four units of it, and "
            "tests/common/mod.rs copies it into every mutant tree and hashes it into each probe",
            "llvq-llm/src/fused_cuda": "llvq-cuda/src/tile.rs, no_launch_in_the_host_is_bounded_by_the_served_constant, "
            "reads every file of it",
            "llvq-llm/src/model": "llvq-cuda/src/tile.rs, no_launch_in_the_host_is_bounded_by_the_served_constant",
            "llvq-llm/src/bin/fusedrun": "llvq-cuda/src/tile.rs, no_launch_in_the_host_is_bounded_by_the_served_constant",
            "llvq-tetra/tests/fixtures/mini/model.safetensors": "llvq-cuda/tests/rowcand_gate.rs reads the mini "
            "fixture's lattice records",
            "ops/run-cuda-host-tests.sh": "the job's test command; it sources no other script",
        },
    ),
    "core-debug": Job(
        output="core_debug",
        packages=("llvq-core", "llvq-search", "llvq-quant", "llvq-artifact", "llvq-bench"),
        explicit={
            "llvq-cuda/kernels/llvq_e1c.cuh": "llvq-artifact/tests/e1c_cuda_mirror.rs `include_str!`s it",
        },
    ),
    "faer": Job(
        output="faer",
        packages=("llvq-quant",),
    ),
    "llvq-tetra": Job(
        output="llvq_tetra",
        packages=(),
        explicit={
            "llvq-tetra": "the package, its tests, its fixtures and its packaged data (the kernel copies the wheel "
            "ships are checked against the digests in its own tetra-tables.json, not against llvq-llm/kernels)",
            "ops/hf_cleanroom_check.py": "llvq-tetra/tests/test_checks.py loads it by path",
        },
    ),
}


class Refused(Exception):
    """A configuration error: the script stops and names it."""


# ---------------------------------------------------------------------------------------------------------------
# The workspace graph.


@dataclass
class Member:
    name: str
    dir: str  # relative to the root, POSIX
    deps: set[str]  # normal, build and target-specific: what building the package compiles
    dev_deps: set[str]  # dev-dependencies, also target-specific: what testing the package adds
    manifest: dict = field(default_factory=dict)


DEP_TABLES = ("dependencies", "build-dependencies")


def _norm(p: str | PurePosixPath) -> str:
    return os.path.normpath(str(p)).replace(os.sep, "/")


def _path_deps(table: dict, member_dir: PurePosixPath, by_dir: dict[str, str], where: str) -> set[str]:
    out = set()
    for dep, spec in table.items():
        if isinstance(spec, dict) and "path" in spec:
            target = _norm(member_dir / spec["path"])
            if target not in by_dir:
                raise Refused(f"{where}: the path dependency {dep} = {spec['path']!r} is not a workspace member")
            out.add(by_dir[target])
    return out


def workspace(root: Path) -> dict[str, Member]:
    """Every member of the workspace, by package name, with its path dependencies on other members."""
    top = tomllib.loads((root / "Cargo.toml").read_text())
    dirs = top.get("workspace", {}).get("members", [])
    if not dirs:
        raise Refused("Cargo.toml lists no workspace member")
    manifests, by_dir = {}, {}
    for d in dirs:
        d = _norm(d)
        m = tomllib.loads((root / d / "Cargo.toml").read_text())
        name = m.get("package", {}).get("name")
        if not name:
            raise Refused(f"{d}/Cargo.toml has no package name")
        manifests[d] = m
        by_dir[d] = name
    members = {}
    for d, m in manifests.items():
        where = f"{d}/Cargo.toml"
        pd = PurePosixPath(d)
        deps, dev = set(), set()
        tables = [m] + list(m.get("target", {}).values())
        for t in tables:
            for kind in DEP_TABLES:
                deps |= _path_deps(t.get(kind, {}), pd, by_dir, where)
            dev |= _path_deps(t.get("dev-dependencies", {}), pd, by_dir, where)
        members[by_dir[d]] = Member(by_dir[d], d, deps, dev, m)
    return members


def closure(members: dict[str, Member], packages: tuple[str, ...]) -> set[str]:
    """The packages testing `packages` compiles: theirs, their dev-dependencies, and everything those depend on."""
    seen: set[str] = set()
    stack = []
    for p in packages:
        if p not in members:
            raise Refused(f"{p} is not a workspace member")
        stack.append(p)
        stack.extend(members[p].dev_deps)
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        stack.extend(members[p].deps)
    return seen


def tracked(root: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
    return [n for n in out.decode().split("\0") if n]


def matches(path: str, entry: str) -> bool:
    entry = entry.rstrip("/")
    return path == entry or path.startswith(entry + "/")


@dataclass(frozen=True)
class Rule:
    """A crate's share of a job's inputs: its directory, minus `excludes`, plus the files in `extra`."""

    dir: str
    excludes: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    note: str = "whole crate (a tested package)"

    def hit(self, path: str) -> bool:
        if path in self.extra:
            return True
        return matches(path, self.dir) and not any(matches(path, e) for e in self.excludes)

    def describe(self) -> str:
        s = f"{self.dir}/: {self.note}"
        if self.excludes:
            s += "; minus " + ", ".join(e[len(self.dir) + 1:] for e in self.excludes)
        if self.extra:
            s += "; plus " + ", ".join(self.extra)
        return s


# The directories of the targets Cargo finds by itself, none of which is compiled when the crate is a dependency.
TARGET_DIRS = ("tests", "examples", "benches", "src/bin")
TARGET_KINDS = ("bin", "example", "test", "bench")
INCLUDE = re.compile(r"\binclude_(?:str|bytes)!\s*\(")
LITERAL = re.compile(r'\s*"([^"\\]*)"\s*\)')
PATH_ATTR = re.compile(r'#\[\s*path\s*=\s*"([^"\\]*)"\s*\]')


def library_rule(root: Path, m: Member, files: list[str]) -> Rule:
    """What testing another crate compiles of `m`: its library, or the whole directory when unsure."""
    d = m.dir

    def whole(why: str) -> Rule:
        return Rule(d, note=f"whole crate ({why})")

    lib_path = _norm(PurePosixPath(d) / m.manifest.get("lib", {}).get("path", "src/lib.rs"))
    if not matches(lib_path, f"{d}/src"):
        return whole(f"its library {lib_path} is not under src/")
    if lib_path not in files:
        return whole(f"its library {lib_path} is not a tracked file")
    excludes = [f"{d}/{t}" for t in TARGET_DIRS]
    for kind in TARGET_KINDS:
        for t in m.manifest.get(kind, []):
            if "path" not in t:
                continue
            tp = _norm(PurePosixPath(d) / t["path"])
            if any(matches(tp, e) for e in excludes):
                continue
            if matches(tp, f"{d}/src"):
                continue  # a target file beside the library's sources: the library may `mod` it, so it stays
            excludes.append(tp)
    kept = [f for f in files if matches(f, d) and not any(matches(f, e) for e in excludes)]
    extra = set()
    for f in kept:
        if not f.endswith(".rs"):
            continue
        text = (root / f).read_text(errors="replace")
        if "CARGO_MANIFEST_DIR" in text:
            return whole(f"{f} names CARGO_MANIFEST_DIR and may read any file of the crate")
        here = PurePosixPath(f).parent
        targets = []
        for mm in INCLUDE.finditer(text):
            lit = LITERAL.match(text, mm.end())
            if not lit:
                return whole(f"{f} has an include whose argument is not a string literal")
            targets.append(_norm(here / lit.group(1)))
        for mm in PATH_ATTR.finditer(text):
            targets.append(_norm(here / mm.group(1)))
            targets.append(_norm(here / PurePosixPath(f).stem / mm.group(1)))
        for t in targets:
            if any(matches(t, e) for e in excludes):
                extra.add(t)
    return Rule(d, tuple(excludes), tuple(sorted(extra)), note="library only (a dependency, not tested here)")


@dataclass
class InputSet:
    derived: list[Rule]
    explicit: list[str]

    def hit(self, path: str) -> bool:
        return any(r.hit(path) for r in self.derived) or any(matches(path, e) for e in self.explicit)


def input_sets(root: Path, jobs: dict[str, Job] = JOBS) -> dict[str, InputSet]:
    """For each job, its derived rules and explicit entries. Refuses an explicit entry no tracked file has."""
    members = workspace(root)
    files = tracked(root)
    out = {}
    for name, job in jobs.items():
        derived = []
        for p in sorted(closure(members, job.packages), key=lambda p: members[p].dir):
            if p in job.packages:
                derived.append(Rule(members[p].dir))
            else:
                derived.append(library_rule(root, members[p], files))
        for entry in job.explicit:
            if not any(matches(f, entry) for f in files):
                raise Refused(f"{name}: the explicit input {entry!r} matches no tracked file (renamed or removed?)")
        out[name] = InputSet(derived, sorted(job.explicit))
    for g in GLOBAL:
        if g not in files:
            raise Refused(f"the global input {g!r} is not a tracked file")
    return out


# ---------------------------------------------------------------------------------------------------------------
# What changed.

ZERO = "0" * 40


def git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def known_commit(root: Path, sha: str) -> bool:
    return bool(sha) and set(sha) != {"0"} and git(root, "cat-file", "-e", f"{sha}^{{commit}}").returncode == 0


def diff_names(root: Path, base: str, head: str) -> list[str]:
    # --no-renames: a file moved out of an input directory is listed under its old name as well as its new one.
    r = git(root, "diff", "--name-only", "--no-renames", "-z", base, head)
    if r.returncode != 0:
        raise Refused(f"git diff {base} {head} failed: {r.stderr.strip()}")
    return [n for n in r.stdout.split("\0") if n]


@dataclass
class Changes:
    files: list[str] | None  # None: run everything (fail open, or a schedule with a recent commit, or a dispatch)
    note: str  # what was compared, or why nothing was


# The events whose successful runs on main may serve as a base. Never pull_request: a fork's branch can be main.
GREEN_EVENTS = ("push", "schedule", "workflow_dispatch")


def green_base(root: Path, runs_json: str | None, head: str, branch: str = "main") -> tuple[str | None, str]:
    """The head commit of the most recent successful run on `branch`, if it is an ancestor of `head`.

    `runs_json` is the body of GET /repos/{repo}/actions/workflows/ci.yml/runs, or None when that call failed.
    Returns (sha, note), or (None, why) when the caller must fail open.
    """
    if runs_json is None:
        return None, "the lookup of the last green run on main failed"
    try:
        runs = json.loads(runs_json)["workflow_runs"]
        if not isinstance(runs, list):
            raise TypeError("workflow_runs is not a list")
    except (ValueError, KeyError, TypeError) as e:
        return None, f"the list of runs could not be read ({type(e).__name__}: {e})"
    green = [r for r in runs if isinstance(r, dict) and r.get("conclusion") == "success"
             and r.get("event") in GREEN_EVENTS and r.get("head_branch") == branch
             and isinstance(r.get("head_sha"), str)]
    if not green:
        return None, f"no successful push, schedule or dispatch run on {branch} in the {len(runs)} run(s) read"
    last = max(green, key=lambda r: str(r.get("created_at", "")))
    sha = last["head_sha"]
    if not known_commit(root, sha):
        return None, f"the last green run's commit {sha[:12]} is not in the clone"
    if git(root, "merge-base", "--is-ancestor", sha, head).returncode != 0:
        return None, f"the last green run's commit {sha[:12]} is not an ancestor of {head[:12]}"
    return sha, f"the last green run on {branch} (run {last.get('id', '?')}, {last.get('event')}) at {sha[:12]}"


def changes(root: Path, event: str, *, head: str = "", pr_base: str = "", pr_head: str = "",
            green_runs: str | None = None, since_hours: int = 26) -> Changes:
    if event == "workflow_dispatch":
        return Changes(None, "a manual run (workflow_dispatch) runs every job")
    if event == "schedule":
        r = git(root, "log", "-1", f"--since={since_hours} hours ago", "--format=%H %cI", "HEAD")
        if r.returncode != 0:
            return Changes(None, f"the nightly run could not read the history ({r.stderr.strip()}), so every job runs")
        if r.stdout.strip():
            sha, date = r.stdout.split()
            return Changes(None, f"the nightly complete run: the branch received {sha[:12]} at {date}, so every "
                           "job runs")
        head = git(root, "rev-parse", "HEAD").stdout.strip()
        base, why = green_base(root, green_runs, head)
        if base is None:
            return Changes(None, f"the nightly run found no commit in the last {since_hours} hours, but {why}, so "
                           "every job runs")
        return Changes(diff_names(root, base, head), f"the nightly run found no commit in the last {since_hours} "
                       f"hours, and compares {why} with {head[:12]}")
    if event == "pull_request":
        if not (known_commit(root, pr_base) and known_commit(root, pr_head)):
            return Changes(None, f"the pull request's base {pr_base[:12] or '(none)'} or head {pr_head[:12] or '(none)'} "
                           "is not in the history, so every job runs")
        mb = git(root, "merge-base", pr_base, pr_head)
        if mb.returncode != 0:
            return Changes(None, "the pull request has no merge base in the fetched history, so every job runs")
        base = mb.stdout.strip()
        return Changes(diff_names(root, base, pr_head), f"the whole pull request, {base[:12]}..{pr_head[:12]}")
    if event == "push":
        if not known_commit(root, head):
            return Changes(None, f"the pushed commit {head[:12] or '(none)'} is not in the history, so every job runs")
        base, why = green_base(root, green_runs, head)
        if base is None:
            return Changes(None, f"{why}, so every job runs")
        return Changes(diff_names(root, base, head), f"the push, from {why} to {head[:12]}")
    return Changes(None, f"the event {event!r} has no comparison rule, so every job runs")


# ---------------------------------------------------------------------------------------------------------------
# The decision.


@dataclass
class Decision:
    note: str
    run: dict[str, bool]
    why: dict[str, str]
    changed: int | None


def decide(root: Path, ch: Changes, jobs: dict[str, Job] = JOBS) -> Decision:
    sets = input_sets(root, jobs)  # validated on every event, so a stale table fails the run that has it
    if ch.files is None:
        return Decision(ch.note, {j: True for j in jobs}, {j: "every job runs, for the reason above" for j in jobs},
                        None)
    hits = [f for f in ch.files if f in GLOBAL]
    if hits:
        return Decision(ch.note, {j: True for j in jobs},
                        {j: f"global input changed: {', '.join(hits)}" for j in jobs}, len(ch.files))
    run, why = {}, {}
    for name, inputs in sets.items():
        trig = [f for f in ch.files if inputs.hit(f)]
        run[name] = bool(trig)
        if trig:
            shown = ", ".join(f"`{f}`" for f in trig[:4])
            why[name] = shown + (f" and {len(trig) - 4} more" if len(trig) > 4 else "")
        else:
            why[name] = "none of its inputs changed"
    return Decision(ch.note, run, why, len(ch.files))


def summary(d: Decision, jobs: dict[str, Job] = JOBS) -> str:
    lines = ["## Which filtered jobs run", "", d.note[:1].upper() + d.note[1:] + "."]
    if d.changed is not None:
        lines[-1] += f" {d.changed} file(s) changed."
    lines += ["", "| job | runs | why |", "|---|---|---|"]
    for name in jobs:
        lines.append(f"| `{name}` | {'yes' if d.run[name] else 'skipped'} | {d.why[name]} |")
    lines += ["", f"Always run, whatever changed: {', '.join(f'`{j}`' for j in ALWAYS)}.", ""]
    return "\n".join(lines)


def outputs(d: Decision, jobs: dict[str, Job] = JOBS) -> str:
    return "".join(f"{jobs[n].output}={'true' if r else 'false'}\n" for n, r in d.run.items())


# ---------------------------------------------------------------------------------------------------------------
# The aggregator.


def verdict(needs: dict, jobs: dict[str, Job] = JOBS) -> list[str]:
    """The reasons `ci-ok` fails; empty when it passes."""
    bad = []
    known = set(ALWAYS) | set(jobs) | {"changes"}
    for name, n in needs.items():
        if name not in known:
            bad.append(f"{name}: a job ci_changes.py does not know; add it to ALWAYS or JOBS")
        res = n.get("result")
        if res not in ("success", "skipped"):
            bad.append(f"{name}: {res}")
    for name in sorted(known - set(needs)):
        bad.append(f"{name}: not in ci-ok's needs")
    ch = needs.get("changes", {})
    if ch.get("result") != "success":
        bad.append("changes did not succeed, so no filtered job was decided")
        return bad
    for name in ALWAYS:
        if name in needs and needs[name].get("result") != "success":
            bad.append(f"{name}: runs on every event and did not succeed ({needs[name].get('result')})")
    outs = ch.get("outputs", {})
    for name, job in jobs.items():
        o = outs.get(job.output)
        if o not in ("true", "false"):
            bad.append(f"changes did not set its output {job.output} (got {o!r})")
            continue
        res = needs.get(name, {}).get("result")
        if o == "true" and res == "skipped":
            bad.append(f"{name}: {job.output} is true and the job was skipped; its `if` does not read that output")
        if o == "false" and res == "success":
            bad.append(f"{name}: {job.output} is false and the job ran; its `if` does not read that output")
    return sorted(set(bad), key=bad.index)


# ---------------------------------------------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="ci_changes.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--event", required=True)
    d.add_argument("--head", default="")
    d.add_argument("--pr-base", default="")
    d.add_argument("--pr-head", default="")
    d.add_argument("--green-runs", type=Path, default=None,
                   help="the Actions API's list of runs on main as JSON; absent or unreadable fails open")
    d.add_argument("--since-hours", type=int, default=26)
    d.add_argument("--root", type=Path, default=ROOT)
    v = sub.add_parser("verdict")
    v.add_argument("--needs-env", default="NEEDS", help="the variable holding toJSON(needs)")
    i = sub.add_parser("inputs")
    i.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv[1:])
    try:
        if a.cmd == "inputs":
            for name, s in input_sets(a.root).items():
                print(f"{name} ({JOBS[name].output}):")
                for r in s.derived:
                    print(f"  derived   {r.describe()}")
                for x in s.explicit:
                    print(f"  explicit  {x}: {JOBS[name].explicit[x]}")
            print("global: " + ", ".join(GLOBAL))
            return 0
        if a.cmd == "verdict":
            needs = json.loads(os.environ[a.needs_env])
            for name, n in sorted(needs.items()):
                print(f"{name}: {n.get('result')}")
            bad = verdict(needs)
            for b in bad:
                print(f"::error::{b}")
            return 1 if bad else 0
        green = None
        if a.green_runs is not None and a.green_runs.is_file():
            green = a.green_runs.read_text()
        ch = changes(a.root, a.event, head=a.head, pr_base=a.pr_base, pr_head=a.pr_head, green_runs=green,
                     since_hours=a.since_hours)
        dec = decide(a.root, ch)
    except Refused as e:
        print(f"::error::{e}")
        return 1
    text, outs = summary(dec), outputs(dec)
    print(text)
    print(outs, end="")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(outs)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
