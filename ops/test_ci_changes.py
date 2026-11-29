"""The tests of ops/ci_changes.py and of the workflow's wiring to it: `python3 ops/test_ci_changes.py`.

Standard library only, as the `python` CI job runs it. The synthetic repositories are built in a temporary
directory with git; the decisions on the real tree read this checkout's Cargo.toml files and tracked files. The
wiring tests read .github/workflows/ci.yml as text (no YAML library on that job): every filtered job waits for
`changes` and is gated on the output the script prints, `ci-ok` needs every other job, and every job of the file
is one the script knows. Exit 0 when every test passes.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_changes as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
HOUR = 3600


# ---------------------------------------------------------------------------------------------------------------
# Synthetic repositories.


class Repo:
    def __init__(self, files: dict[str, str]):
        self._tmp = tempfile.TemporaryDirectory(prefix="ci_changes_")
        self.root = Path(self._tmp.name)
        self.git("init", "-q", "-b", "main")
        self.write(files)
        self.commit("first", age_hours=0)

    def git(self, *args: str, age_hours: float = 0) -> str:
        env = dict(os.environ)
        when = f"@{int(_now() - age_hours * HOUR)} +0000"
        env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_NAME="t",
                   GIT_COMMITTER_EMAIL="t@example.invalid", GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
        env.pop("GIT_DIR", None)
        env.pop("GIT_INDEX_FILE", None)
        r = subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=self.root, env=env,
                           capture_output=True, text=True, check=True)
        return r.stdout.strip()

    def write(self, files: dict[str, str]) -> None:
        for name, text in files.items():
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)

    def commit(self, msg: str, age_hours: float = 0) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg, age_hours=age_hours)
        return self.git("rev-parse", "HEAD")


def _now() -> float:
    import time

    return time.time()


def manifest(name: str, deps: str = "", dev: str = "", target_dev: str = "") -> str:
    text = f'[package]\nname = "{name}"\nversion = "0.1.0"\n\n[dependencies]\n{deps}\n'
    if dev:
        text += f"\n[dev-dependencies]\n{dev}\n"
    if target_dev:
        text += f"\n[target.'cfg(target_os = \"linux\")'.dev-dependencies]\n{target_dev}\n"
    return text


GLOBALS = {g: "x\n" for g in C.GLOBAL if g != "Cargo.toml"}


def toy(extra: dict[str, str] | None = None) -> Repo:
    """a: tested, dev-depends on b; b depends on c; d stands apart; e is reached by a linux dev-dependency."""
    files = {
        "Cargo.toml": '[workspace]\nmembers = ["a", "b", "c", "d", "e"]\n',
        "a/Cargo.toml": manifest("a", dev='b = { path = "../b" }',
                                 target_dev='e = { path = "../e" }'),
        "b/Cargo.toml": manifest("b", deps='c = { path = "../c" }'),
        "c/Cargo.toml": manifest("c"),
        "d/Cargo.toml": manifest("d"),
        "e/Cargo.toml": manifest("e"),
        "a/src/lib.rs": "", "b/src/lib.rs": "", "c/src/lib.rs": "", "d/src/lib.rs": "", "e/src/lib.rs": "",
        "docs/x.md": "x\n",
        "kernels/k.cu": "k\n",
        **GLOBALS,
    }
    files.update(extra or {})
    return Repo(files)


TOY_JOBS = {
    "ja": C.Job(output="ja", packages=("a",), explicit={"kernels": "a test reads it"}),
    "jd": C.Job(output="jd", packages=("d",)),
}


# ---------------------------------------------------------------------------------------------------------------
# Derivation.


def test_the_closure_follows_a_path_dev_dependency_and_what_it_depends_on():
    r = toy()
    ws = C.workspace(r.root)
    assert C.closure(ws, ("a",)) == {"a", "b", "c", "e"}, C.closure(ws, ("a",))
    assert C.closure(ws, ("d",)) == {"d"}


def test_dev_dependencies_of_a_dependency_are_not_followed():
    r = toy({"c/Cargo.toml": manifest("c", dev='d = { path = "../d" }')})
    assert C.closure(C.workspace(r.root), ("a",)) == {"a", "b", "c", "e"}


def test_a_path_dependency_outside_the_workspace_is_refused():
    r = toy({"d/Cargo.toml": manifest("d", deps='z = { path = "../z" }')})
    try:
        C.workspace(r.root)
    except C.Refused as e:
        assert "z" in str(e)
        return
    raise AssertionError("accepted a path dependency that is no member")


def test_the_real_cuda_host_closure_holds_its_dev_dependencies():
    derived, explicit = C.input_sets(ROOT)["cuda-host-tests"]
    # llvq-bench reaches llvq-cuda as a dev-dependency (and an optional one); llvq-quant only through it.
    assert {"llvq-cuda", "llvq-bench", "llvq-quant", "llvq-artifact", "llvq-core", "llvq-search"} == set(derived)
    assert "llvq-llm/kernels" in explicit and "ops/run-cuda-host-tests.sh" in explicit


# ---------------------------------------------------------------------------------------------------------------
# Decisions on the real tree.


def ran(files: list[str]) -> set[str]:
    d = C.decide(ROOT, C.Changes(files, "test"))
    return {j for j, r in d.run.items() if r}


def test_a_change_under_a_derived_crate_turns_on_its_jobs_and_no_other():
    assert ran(["llvq-cuda/src/lib.rs"]) == {"cuda-host-tests"}
    assert ran(["llvq-quant/src/lib.rs"]) == {"cuda-host-tests", "core-debug", "faer"}
    assert ran(["llvq-artifact/tests/e1c_format.rs"]) == {"cuda-host-tests", "core-debug"}
    assert ran(["llvq-tetra/llvq_tetra/metal.py"]) == {"llvq-tetra"}


def test_an_explicit_input_turns_on_its_job():
    assert ran(["llvq-llm/kernels/tv_tetra48_h.cu"]) == {"cuda-host-tests"}
    assert ran(["llvq-cuda/kernels/llvq_e1c.cuh"]) == {"cuda-host-tests", "core-debug"}
    assert ran(["llvq-tetra/tests/fixtures/mini/model.safetensors"]) == {"cuda-host-tests", "llvq-tetra"}
    assert ran(["ops/hf_cleanroom_check.py"]) == {"llvq-tetra"}


def test_a_docs_only_or_runtime_only_change_leaves_cuda_host_off():
    assert ran(["docs/ETAT.md", "README.md"]) == set()
    assert ran(["llvq-runtime/src/main.rs", "llvq-llm/src/served.rs", "configs/README.md"]) == set()


def test_a_global_input_turns_everything_on():
    for g in C.GLOBAL:
        assert ran(["docs/ETAT.md", g]) == set(C.JOBS), g


def test_a_rename_out_of_an_input_directory_is_seen():
    r = toy()
    base = r.git("rev-parse", "HEAD")
    r.git("mv", "c/src/lib.rs", "d/src/moved.rs")
    head = r.commit("move")
    ch = C.changes(r.root, "push", before=base, head=head)
    assert set(ch.files) == {"c/src/lib.rs", "d/src/moved.rs"}, ch.files
    assert C.decide(r.root, ch, TOY_JOBS).run == {"ja": True, "jd": True}


def test_a_push_compares_before_to_after():
    r = toy()
    base = r.git("rev-parse", "HEAD")
    r.write({"d/src/lib.rs": "// d\n"})
    head = r.commit("d")
    d = C.decide(r.root, C.changes(r.root, "push", before=base, head=head), TOY_JOBS)
    assert d.run == {"ja": False, "jd": True} and d.changed == 1


def test_a_pull_request_is_compared_from_its_merge_base_not_its_last_push():
    r = toy()
    r.git("checkout", "-q", "-b", "feature")
    r.write({"b/src/lib.rs": "// b\n"})
    r.commit("b")  # touches a's closure
    r.write({"docs/x.md": "y\n"})
    head = r.commit("docs only")  # the last push alone touches nothing
    r.git("checkout", "-q", "main")
    r.write({"d/src/lib.rs": "// d on main\n"})
    base = r.commit("main moves")  # the base branch moved since the fork: not part of the pull request
    d = C.decide(r.root, C.changes(r.root, "pull_request", pr_base=base, pr_head=head), TOY_JOBS)
    assert d.run == {"ja": True, "jd": False}, d.run


# ---------------------------------------------------------------------------------------------------------------
# Failing open, schedule and dispatch.


def everything(r: Repo, **kw) -> bool:
    d = C.decide(r.root, C.changes(r.root, **kw), TOY_JOBS)
    return all(d.run.values())


def test_a_missing_or_unknown_base_fails_open():
    r = toy()
    head = r.git("rev-parse", "HEAD")
    assert everything(r, event="push", before=C.ZERO, head=head)
    assert everything(r, event="push", before="", head=head)
    assert everything(r, event="push", before="1234567" * 5 + "89abc", head=head)
    assert everything(r, event="pull_request", pr_base="", pr_head=head)
    assert everything(r, event="pull_request", pr_base="f" * 40, pr_head=head)


def test_a_force_push_fails_open():
    r = toy()
    first = r.git("rev-parse", "HEAD")
    r.write({"d/src/lib.rs": "// gone\n"})
    old = r.commit("to be rewritten")
    r.git("reset", "-q", "--hard", first)
    r.write({"docs/x.md": "z\n"})
    new = r.commit("rewritten")
    assert everything(r, event="push", before=old, head=new)


def test_schedule_and_dispatch_run_everything():
    r = toy()
    assert everything(r, event="workflow_dispatch")
    assert everything(r, event="schedule", since_hours=24)


def test_a_night_without_a_commit_runs_nothing_filtered_and_says_why():
    r = Repo.__new__(Repo)  # a repository whose only commit is older than the window
    r._tmp = tempfile.TemporaryDirectory(prefix="ci_changes_")
    r.root = Path(r._tmp.name)
    r.git("init", "-q", "-b", "main")
    r.write({"Cargo.toml": '[workspace]\nmembers = ["d"]\n', "d/Cargo.toml": manifest("d"), "d/src/lib.rs": "",
             **GLOBALS})
    r.git("add", "-A")
    r.git("commit", "-q", "-m", "old", age_hours=30)
    jobs = {"jd": C.Job(output="jd", packages=("d",))}
    d = C.decide(r.root, C.changes(r.root, "schedule", since_hours=24), jobs)
    assert d.run == {"jd": False} and "no commit in the last 24 hours" in d.note, d
    assert "no commit since the last complete run" in C.summary(d, jobs)
    assert C.outputs(d, jobs) == "jd=false\n"


def test_an_unknown_event_fails_open():
    assert everything(toy(), event="merge_group")


# ---------------------------------------------------------------------------------------------------------------
# Refusals.


def test_an_explicit_entry_that_matches_nothing_is_an_error():
    r = toy()
    jobs = {"ja": C.Job(output="ja", packages=("a",), explicit={"kernels/renamed.cu": "a test reads it"})}
    try:
        C.decide(r.root, C.Changes(["d/src/lib.rs"], "test"), jobs)
    except C.Refused as e:
        assert "kernels/renamed.cu" in str(e)
    else:
        raise AssertionError("an explicit entry that matches no tracked file was accepted")
    # a prefix of a file name is not a directory: `kernel` does not match `kernels/k.cu`
    jobs = {"ja": C.Job(output="ja", packages=("a",), explicit={"kernel": "x"})}
    try:
        C.input_sets(r.root, jobs)
    except C.Refused:
        return
    raise AssertionError("`kernel` matched `kernels/k.cu`")


def test_every_real_explicit_entry_matches_a_tracked_file():
    C.input_sets(ROOT)  # raises on a stale entry


# ---------------------------------------------------------------------------------------------------------------
# The aggregator.


def needs(**over) -> dict:
    n = {j: {"result": "success", "outputs": {}} for j in C.ALWAYS}
    n.update({j: {"result": "success", "outputs": {}} for j in C.JOBS})
    n["changes"] = {"result": "success", "outputs": {job.output: "true" for job in C.JOBS.values()}}
    for k, v in over.items():
        n[k.replace("_", "-")] = v
    return n


def test_the_verdict_passes_on_success_and_on_a_filtered_skip():
    assert C.verdict(needs()) == []
    n = needs()
    n["changes"]["outputs"]["faer"] = "false"
    n["faer"]["result"] = "skipped"
    assert C.verdict(n) == []


def test_the_verdict_fails_on_failure_cancel_and_a_failed_changes():
    for res in ("failure", "cancelled"):
        n = needs()
        n["cuda-host-tests"]["result"] = res
        assert any("cuda-host-tests" in b for b in C.verdict(n)), res
    n = needs()
    n["changes"] = {"result": "failure", "outputs": {}}
    for j in C.JOBS:
        n[j]["result"] = "skipped"
    assert any("changes" in b for b in C.verdict(n))


def test_the_verdict_fails_when_a_result_disagrees_with_its_gate():
    n = needs()
    n["llvq-tetra"]["result"] = "skipped"  # output true, job skipped
    assert C.verdict(n)
    n = needs()
    n["changes"]["outputs"]["faer"] = "false"  # output false, job ran
    assert C.verdict(n)
    n = needs()
    n["test"]["result"] = "skipped"  # a job that always runs was skipped
    assert C.verdict(n)
    n = needs()
    del n["changes"]["outputs"]["core_debug"]
    assert C.verdict(n)


def test_the_verdict_fails_on_a_job_it_does_not_know_or_does_not_see():
    n = needs()
    n["newjob"] = {"result": "success"}
    assert any("newjob" in b for b in C.verdict(n))
    n = needs()
    del n["python"]
    assert any("python" in b for b in C.verdict(n))


# ---------------------------------------------------------------------------------------------------------------
# The workflow's wiring.


def jobs_of_workflow() -> dict[str, str]:
    text = WORKFLOW.read_text()
    body = text[text.index("\njobs:\n") + len("\njobs:\n"):]
    out, name, lines = {}, None, []
    for line in body.splitlines():
        m = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if m:
            if name:
                out[name] = "\n".join(lines)
            name, lines = m.group(1), []
        elif name:
            lines.append(line)
    if name:
        out[name] = "\n".join(lines)
    return out


def key(block: str, k: str) -> str | None:
    m = re.search(rf"^    {k}: (.*)$", block, re.M)
    return m.group(1).strip() if m else None


def as_list(v: str | None) -> list[str]:
    if v is None:
        return []
    v = v.strip()
    if v.startswith("["):
        return [x.strip() for x in v.strip("[]").split(",") if x.strip()]
    return [v]


def test_every_job_of_the_workflow_is_known_to_the_script():
    names = set(jobs_of_workflow())
    assert names == set(C.ALWAYS) | set(C.JOBS) | {"changes", "ci-ok"}, names


def test_every_filtered_job_waits_for_changes_and_reads_its_output():
    jobs = jobs_of_workflow()
    for name, job in C.JOBS.items():
        assert "changes" in as_list(key(jobs[name], "needs")), name
        assert key(jobs[name], "if") == f"needs.changes.outputs.{job.output} == 'true'", (name, key(jobs[name], "if"))


def test_the_jobs_that_always_run_have_no_gate():
    jobs = jobs_of_workflow()
    for name in C.ALWAYS:
        assert key(jobs[name], "if") is None and key(jobs[name], "needs") is None, name


def test_every_output_read_is_declared_by_changes_and_printed_by_the_script():
    jobs = jobs_of_workflow()
    declared = dict(re.findall(r"^      ([a-z_]+): \$\{\{ steps\.decide\.outputs\.([a-z_]+) \}\}$", jobs["changes"], re.M))
    assert all(k == v for k, v in declared.items()), declared
    assert set(declared) == {j.output for j in C.JOBS.values()}, declared
    read = set(re.findall(r"needs\.changes\.outputs\.([A-Za-z0-9_-]+)", WORKFLOW.read_text()))
    assert read <= set(declared), read - set(declared)
    printed = C.outputs(C.decide(ROOT, C.Changes(None, "test")))
    assert {line.split("=")[0] for line in printed.splitlines()} == set(declared), printed
    assert "id: decide" in jobs["changes"] and "ops/ci_changes.py decide" in jobs["changes"]


def test_ci_ok_needs_every_other_job_and_always_runs():
    jobs = jobs_of_workflow()
    assert set(as_list(key(jobs["ci-ok"], "needs"))) == set(jobs) - {"ci-ok"}
    assert key(jobs["ci-ok"], "if") == "always()"
    assert "ops/ci_changes.py verdict" in jobs["ci-ok"] and "toJSON(needs)" in jobs["ci-ok"]


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    bad = 0
    for name, f in tests:
        try:
            f()
            print(f"  ok   {name}")
        except Exception as e:
            bad += 1
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - bad} of {len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
