"""Which heavy CI jobs a change needs: `python3 ops/ci_changes.py decide|verdict|inputs`.

Run by the `changes` and `ci-ok` jobs of `.github/workflows/ci.yml`, standard library only (Python 3.12).

`decide` lists the files the event changed and turns on each filtered job whose inputs one of them touches. A job's
inputs are DERIVED where they can be: the directories of the workspace crates its tested packages depend on, read
from the Cargo.toml files by following every `path =` dependency (normal, build and target-specific tables, and the
dev-dependencies of the tested packages themselves, which are the only dev-dependencies Cargo builds). On top of
that, each job has a short explicit table of what the graph cannot see (kernel text, files a test opens by path
outside its crate, the scripts the job runs, fixtures), each entry with the test that reads it. An explicit entry
that matches no tracked file is an error, so a rename cannot silently empty an input set. A change to a global input
(the workflow, this script, the root Cargo.toml, Cargo.lock, rust-toolchain.toml) turns every job on.

It fails open: when the base of the comparison is missing or unknown (the first push of a branch, a force-push, a
shallow history, a `before` of all zeros) every job runs, and so does every `workflow_dispatch`. A `schedule` run
turns every job on when the checked-out branch received a commit in the last `--since-hours` hours, and none
otherwise. A pull request is compared from its merge base with the base branch to its head, the whole pull request
and not its last push; a push from `before` to `after`.

What it cannot see: a file a heavy test reads that is in neither the derived closure nor the explicit table. Such a
change turns nothing on here, and only the nightly complete run tests it.

`verdict` is the `ci-ok` aggregator: it reads the `needs` context as JSON and fails when a job failed or was
cancelled, when `changes` did not succeed, or when a filtered job's result disagrees with the output that gated it.

`inputs` prints each job's input set, derived and explicit, for a reader.
"""

from __future__ import annotations

import argparse
import json
import os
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
ALWAYS = ("lint", "python", "test", "cuda-types", "macos-types")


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


DEP_TABLES = ("dependencies", "build-dependencies")


def _path_deps(table: dict, member_dir: PurePosixPath, by_dir: dict[str, str], where: str) -> set[str]:
    out = set()
    for dep, spec in table.items():
        if isinstance(spec, dict) and "path" in spec:
            target = os.path.normpath(str(member_dir / spec["path"])).replace(os.sep, "/")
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
        d = os.path.normpath(d).replace(os.sep, "/")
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
        members[by_dir[d]] = Member(by_dir[d], d, deps, dev)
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


def input_sets(root: Path, jobs: dict[str, Job] = JOBS) -> dict[str, tuple[list[str], list[str]]]:
    """For each job, (derived crate directories, explicit entries). Refuses an explicit entry no tracked file has."""
    members = workspace(root)
    files = tracked(root)
    out = {}
    for name, job in jobs.items():
        derived = sorted(members[p].dir for p in closure(members, job.packages))
        for entry in job.explicit:
            if not any(matches(f, entry) for f in files):
                raise Refused(f"{name}: the explicit input {entry!r} matches no tracked file (renamed or removed?)")
        out[name] = (derived, sorted(job.explicit))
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
    nothing: bool = False  # a schedule with no recent commit: run no filtered job


def changes(root: Path, event: str, *, before: str = "", head: str = "", pr_base: str = "", pr_head: str = "",
            since_hours: int = 24) -> Changes:
    if event == "workflow_dispatch":
        return Changes(None, "a manual run (workflow_dispatch) runs every job")
    if event == "schedule":
        r = git(root, "log", "-1", f"--since={since_hours} hours ago", "--format=%H %cI", "HEAD")
        if r.returncode != 0:
            return Changes(None, f"the nightly run could not read the history ({r.stderr.strip()}), so every job runs")
        if not r.stdout.strip():
            return Changes([], f"the nightly run found no commit in the last {since_hours} hours, so no filtered job "
                           "runs: the tree is the one the last complete run tested", nothing=True)
        sha, date = r.stdout.split()
        return Changes(None, f"the nightly complete run: the branch received {sha[:12]} at {date}, so every job runs")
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
        if not known_commit(root, before):
            return Changes(None, f"the push's base {before[:12] or '(none)'} is missing or unknown (a new branch, a "
                           "shallow history), so every job runs")
        if not known_commit(root, head):
            return Changes(None, f"the pushed commit {head[:12] or '(none)'} is not in the history, so every job runs")
        if git(root, "merge-base", "--is-ancestor", before, head).returncode != 0:
            return Changes(None, f"{before[:12]} is not an ancestor of {head[:12]} (a force-push), so every job runs")
        return Changes(diff_names(root, before, head), f"the push, {before[:12]}..{head[:12]}")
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
    if ch.files is None or ch.nothing:
        run = not ch.nothing
        why = "every job runs, for the reason above" if run else "no commit since the last complete run"
        return Decision(ch.note, {j: run for j in jobs}, {j: why for j in jobs}, None)
    hits = [f for f in ch.files if f in GLOBAL]
    if hits:
        return Decision(ch.note, {j: True for j in jobs},
                        {j: f"global input changed: {', '.join(hits)}" for j in jobs}, len(ch.files))
    run, why = {}, {}
    for name, (derived, explicit) in sets.items():
        trig = [f for f in ch.files if any(matches(f, e) for e in derived + explicit)]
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
    d.add_argument("--before", default="")
    d.add_argument("--head", default="")
    d.add_argument("--pr-base", default="")
    d.add_argument("--pr-head", default="")
    d.add_argument("--since-hours", type=int, default=24)
    d.add_argument("--root", type=Path, default=ROOT)
    v = sub.add_parser("verdict")
    v.add_argument("--needs-env", default="NEEDS", help="the variable holding toJSON(needs)")
    i = sub.add_parser("inputs")
    i.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv[1:])
    try:
        if a.cmd == "inputs":
            for name, (derived, explicit) in input_sets(a.root).items():
                print(f"{name} ({JOBS[name].output}):")
                for x in derived:
                    print(f"  derived   {x}/")
                for x in explicit:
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
        ch = changes(a.root, a.event, before=a.before, head=a.head, pr_base=a.pr_base, pr_head=a.pr_head,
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
