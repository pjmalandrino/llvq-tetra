# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""The shared checks of ops/jobs/lib-card.sh: `python3 ops/jobs/test_lib_card.py`, exit 0 when they hold.

`card_inkrun_served` refuses an inkrun `--spec` or timing line that stands for the served model and lacks the
served form (`--embed-tables <dir> --moe-rows batch --attn-bias device`). Every CUDA inkrun job of 2026-12-11 to
2026-12-13 timed the speculative loop without `--embed-tables`, so it decoded the checkpoint's BF16 embedding
(docs/mesures/ERRATUM-inkling-inkrun-embedding-2026-12-13.txt).

The job-side helpers (refactor 2 of 2026-12-13) are tested the same way: the embedded-file helpers and the size
refusal, the server's start, wait and stop and the memory poller (against stand-ins for `llvq`, `curl` and
`nvidia-smi` on PATH), the served-form guard of a server's log, derived from the flags the caller states and checked
against the load lines of llvq-runtime/src/inkling.rs, the identity gate and the bench-equals-server cross-check.

The cases run the real functions in bash. Then each code mutant, a form of that omission put into the real
lib-card.sh, must make at least one case fail; a mutant whose text matches no site fails the self-test by name.
Standard library and bash only.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

LIB = Path(__file__).resolve().parent / "lib-card.sh"
RUNTIME = Path(__file__).resolve().parents[2] / "llvq-runtime" / "src" / "inkling.rs"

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
    ("a served --glue-ab line", BASE + ["--glue-ab", "3"] + SERVED, None),
    ("--glue-ab without --embed-tables", BASE + ["--glue-ab", "3"] + drop(SERVED, "--embed-tables"), "--embed-tables"),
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
    # the job-side helpers
    ("an unpacked file not checked against its pin", '  [ "$s" = "$3" ] || {', '  true || {'),
    ("the size refusal removed", '  if [ "$n" -gt "$CARD_JOB_MAX" ]; then', '  if false; then'),
    ("a function missing from the job's text", "card_identity_gate card_cross_check)", "card_identity_gate)"),
    ("the peak is the last reading", "{ if ($1 + 0 > m) m = $1 + 0 }", "{ m = $1 + 0 }"),
    ("a dead server waited on as up", '    kill -0 "$CARD_SRV" 2> /dev/null || return 1', '    kill -0 "$CARD_SRV" 2> /dev/null || return 0'),
    ("the server left running", '      kill "$p" 2> /dev/null || true\n', ""),
    ("a form option the caller left out accepted",
     '  if [ -z "$spec" ] || [ -z "$samp" ] || [ -z "$q8" ] || [ -z "$win" ]; then', '  if false; then'),
    ("STEADY's knobs taken for TUNED's", "steady) knobs='5,0.8,0,0,8,0,0,1'", "steady) knobs='5,0.8,0,0,8,0,0,0'"),
    ("a text the log must not hold ignored", """'!'*) if grep -q -F -- "${w#!}" "$log"; then""", "'!'*) if false; then"),
    ("the head's log taken for DFlash2's", "    head) who='drafter 0.' ; echo '!drafter dflash2' ;;", "    head) who='drafter ' ;;"),
    ("the identity gate one answer short", "sys.exit(0 if same == len(P) == len(X) == n else 1)",
     "sys.exit(0 if same >= len(P) - 1 and len(P) == n else 1)"),
    ("a cross-check that compared nothing passes", "sys.exit(0 if same and not diff else 1)", "sys.exit(0 if not diff else 1)"),
    ("the pass levers not read in the log", 'greedy picks $picks$pass"', 'greedy picks $picks"'),
    ("the fused commit taken for the commit per ring", "      on) pass=', commit fused' ;;", "      on) pass=', commit per ring' ;;"),
    ("the dry run does not ask run.py", '    python3 -I "$CARD_RUN_PY" bench --check "$@" >&2 ||', '    true ||'),
    ("the dry run submits", '  if [ "${DRY_RUN:-0}" = 1 ]; then\n    python3', '  if false; then\n    python3'),
    ("a refusal of run.py not fatal", 'refuses these arguments" >&2; exit 1; }', 'refuses these arguments" >&2; }'),
    ("a pass lever on the plain server accepted", 'if [ -n "$rows$pick$rule$commit$packs$rmax" ]', 'if [ -n "$rows$pick$rule" ]'),
    ("the rows bound not read in the log", '    pass="$pass, rows max $rmax"\n', ""),
    ("the rows bound read as 8 whatever it states", '    pass="$pass, rows max $rmax"', '    pass="$pass, rows max 8"'),
    ("the tree glue not read in the log", "    tree) echo 'glue sums tree' ; echo 'glue: the sums", "    tree) echo 'glue sums tree' ; echo '!glue: the sums"),
    ("the chain glue not checked against a tree log", "    chain) echo 'glue sums chain' ; echo '!glue: the sums in the tree order' ;;", "    chain) ;;"),
]


def run(lib: Path, args: list[str]) -> tuple[int, str]:
    r = subprocess.run(["bash", "-c", '. "$0"; card_inkrun_served "$@"', str(lib), *args],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def sh(lib: Path, script: str, *args: str, env: dict | None = None, timeout: float = 30) -> tuple[int, str]:
    """`script` run in bash after sourcing lib, in a session of its own whose every process is killed after it (a
    mutant that leaves a stand-in running leaves nothing behind); a timeout counts as exit 124."""
    p = subprocess.Popen(["bash", "-c", '. "$0"; ' + script, str(lib), *args], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
    try:
        text, _ = p.communicate(timeout=timeout)
        code = p.returncode
    except subprocess.TimeoutExpired:
        text, code = "timed out", 124
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if code == 124:
        p.communicate()
    return code, text


SPEC_ON = ["--speculative", "on", "--speculative-sampling", "on", "--spec-rows", "wide", "--device-pick", "on",
           "--spec-rule", "tuned", "--attn-q8", "on", "--attn-window", "full"]
PLAIN = ["--speculative", "off", "--speculative-sampling", "off", "--attn-q8", "on", "--attn-window", "full"]
LOG_Q8 = "llvq: m: attention: int8 g64 (--attn-q8 on, class B), 168 matrices, 0.604 GB on the device\n"
LOG_HEAD = (LOG_Q8 + "llvq: m: speculative: on for greedy answers and for sampled answers (speculative sampling), drafter "
            "0.636 GB in BF16 on the fused path, auto rule TUNED (5,0.8,0,0,8,0,0,0), sources copy-gate+head, rows "
            "kernels wide, greedy picks on the card (sampled answers on the host)\n")
LOG_DFLASH2 = LOG_HEAD.replace("drafter 0.636 GB in BF16 on the fused path", "drafter dflash2 0.990 GB in BF16 on the candle path")


def with_flag(args: list[str], flag: str, value: str) -> list[str]:
    i = args.index(flag)
    return args[:i + 1] + [value] + args[i + 2:]


def answers(n: int, change: int | None = None) -> dict:
    out = []
    for i in range(n):
        out.append({"round": i // 6, "id": f"p{i % 6}", "what": "greedy", "content": f"a{i}", "thinking": "t",
                    "eval_count": 200, "done_reason": "length"})
    if change is not None:
        out[change]["content"] += "!"
    out.append({"round": 0, "id": "p0", "what": "sampled", "content": "x", "thinking": "", "eval_count": 5,
                "done_reason": "length"})
    return {"answers": out}


def job_failures(lib: Path) -> list[str]:
    out = []
    with tempfile.TemporaryDirectory(prefix="lib_card_job_") as t:
        tmp = Path(t)
        # card_pack, card_unpack: a round trip at its pin; a wrong pin stops the job.
        src = tmp / "in.json"
        src.write_text(json.dumps({"x": list(range(200))}))
        code, text = sh(lib, 'b=$(card_pack "$1"); card_unpack "$b" "$2" "$(card_sha "$1")" && cmp "$1" "$2"',
                        str(src), str(tmp / "out.json"))
        if code != 0:
            out.append(f"pack and unpack: a round trip fails: {text.strip()}")
        code, text = sh(lib, 'b=$(card_pack "$1"); card_unpack "$b" "$2" 0000', str(src), str(tmp / "bad.json"))
        if code == 0 or "STOP" not in text:
            out.append(f"unpack: a file off its pin passes: exit {code} {text.strip()}")
        # card_job_size: a script within the cap prints its size; one over it is refused by name.
        code, text = sh(lib, 'card_job_size "PRE=1" "echo body"')
        if code != 0 or not text.strip().isdigit():
            out.append(f"job size: a small script refused: {text.strip()}")
        code, text = sh(lib, 'card_job_size "$(head -c 130000 /dev/zero | tr "\\0" a)" "echo body"; echo after')
        if code == 0 or "refused" not in text or "after" in text:
            out.append(f"job size: a script over the cap passes: exit {code} {text.strip()[-200:]}")
        # card_bench under DRY_RUN=1: run.py's own refusals, and nothing submitted. `uv` is a stand-in that prints
        # SUBMITTED, so a mutant that reaches the submission is seen and submits nothing.
        fake = tmp / "fakebin"
        fake.mkdir(exist_ok=True)
        (fake / "uv").write_text("#!/bin/bash\necho SUBMITTED\n")
        (fake / "uv").chmod(0o755)
        env = dict(os.environ, DRY_RUN="1", PATH=f"{fake}:{os.environ['PATH']}",
                   CARD_RUN_PY=str(Path(__file__).resolve().parents[1] / "run.py"))
        bench = 'card_bench --image hf.co/spaces/x/y --timeout 55m --name n --bucket ns/b "$@" "echo body"; echo after'
        code, text = sh(lib, bench, "--flavor", "l4x1", env=env)
        if code == 0 or "refused: l4x1 is not in" not in text or "after" in text or "SUBMITTED" in text:
            out.append(f"bench dry run: l4x1 without --any-flavor passes: exit {code} {text.strip()[-300:]}")
        code, text = sh(lib, bench, "--flavor", "l4x1", "--any-flavor", env=env)
        if code != 0 or "nothing submitted" not in text or "SUBMITTED" in text:
            out.append(f"bench dry run: l4x1 with --any-flavor refused or submitted: exit {code} {text.strip()[-300:]}")
        # card_job_lib: the job's text defines every job-side function and parses.
        code, text = sh(lib, 'card_job_lib > "$1"; bash -n "$1" && bash -c \'. "$0"; for f in card_sha card_unpack card_mem_poll '
                        'card_mem_peak card_server_start card_server_wait card_server_stop card_served_want '
                        'card_served_guard card_identity_gate card_cross_check; do declare -F "$f" > /dev/null || '
                        '{ echo "missing $f"; exit 1; }; done\' "$1"', str(tmp / "joblib.sh"))
        if code != 0:
            out.append(f"job lib: {text.strip()}")
        # card_mem_peak: the largest reading, in GiB; nothing read is 0.00.
        smi = tmp / "smi.txt"
        smi.write_text("1024\n4096\n2048\n[N/A]\n")
        code, text = sh(lib, 'card_mem_peak "$1"', str(smi))
        if text.strip() != "4.00":
            out.append(f"memory peak: {text.strip()} for a peak of 4096 MiB, wants 4.00")
        (tmp / "empty.txt").write_text("")
        code, text = sh(lib, 'card_mem_peak "$1"', str(tmp / "empty.txt"))
        if text.strip() != "0.00":
            out.append(f"memory peak of nothing: {text.strip()}")
        # The server: stand-ins for llvq, curl and nvidia-smi. llvq writes a mark and sleeps; curl answers once the
        # mark is there; nvidia-smi prints readings and sleeps. A dead server is not waited on as up.
        bin_ = tmp / "bin"
        bin_.mkdir()
        mark = tmp / "up"
        (bin_ / "llvq").write_text(f'#!/bin/bash\necho "args: $*"\n[ "${{FAKE_DIE:-0}}" = 1 ] && exit 3\n: > {mark}\nexec sleep 60\n')
        (bin_ / "curl").write_text(f"#!/bin/bash\ntest -f {mark}\n")
        (bin_ / "nvidia-smi").write_text("#!/bin/bash\necho 1000\necho 3000\nexec sleep 60\n")
        for f in bin_.iterdir():
            f.chmod(0o755)
        env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}")
        script = ('card_mem_poll "$1/smi-s.txt"; card_server_start "$1/server.log" "$1/local.json" "$1/home" --speculative off; '
                  'card_server_wait 10; w=$?; s=$CARD_SRV; m=$CARD_SMI; card_server_stop; '
                  'sleep 0.2; alive=0; kill -0 "$s" 2> /dev/null && alive=1; kill -0 "$m" 2> /dev/null && alive=1; '
                  'echo "wait $w alive $alive"; cat "$1/server.log"')
        code, text = sh(lib, script, str(tmp), env=env, timeout=40)
        if "wait 0 alive 0" not in text or "args: serve --local" not in text or "--speculative off" not in text:
            out.append(f"server start, wait, stop: {text.strip()} (exit {code})")
        mark.unlink(missing_ok=True)
        code, text = sh(lib, 'card_server_start "$1/server2.log" "$1/local.json" "$1/home"; card_server_wait 5; echo "wait $?"; '
                        'card_server_stop', str(tmp), env=dict(env, FAKE_DIE="1"), timeout=20)
        if "wait 1" not in text:
            out.append(f"server wait: a server that exits is waited on as up: {text.strip()}")
        # The served-form guard, derived from the flags.
        logs = {}
        for name, body in (("head", LOG_HEAD), ("dflash2", LOG_DFLASH2), ("plain", LOG_Q8),
                           ("plainspec", LOG_HEAD), ("rows", LOG_HEAD.replace("rows kernels wide", "rows kernels shared")),
                           ("narrow", LOG_HEAD + "llvq: m: attention: the sliding layers score the keys of their window only (--attn-window narrow, class B)\n"),
                           ("pass", LOG_HEAD.replace("(sampled answers on the host)", "(sampled answers on the host), commit fused, packs folded")),
                           ("passoff", LOG_HEAD.replace("(sampled answers on the host)", "(sampled answers on the host), commit per ring, packs kept")),
                           ("r16", LOG_HEAD.replace("(sampled answers on the host)", "(sampled answers on the host), commit per ring, packs kept, rows max 16")),
                           ("r16cd", LOG_HEAD.replace("(sampled answers on the host)", "(sampled answers on the host), commit fused, packs folded, rows max 16")),
                           ("r8", LOG_HEAD.replace("(sampled answers on the host)", "(sampled answers on the host), commit per ring, packs kept, rows max 8")),
                           ("gchain", LOG_HEAD + "llvq: options: attention window full, glue sums chain\n"),
                           ("gtree", LOG_HEAD + "llvq: options: attention window full, glue sums tree\n"
                                     "llvq: m: glue: the sums in the tree order (--glue-sums tree, class B)\n")):
            logs[name] = tmp / f"{name}.log"
            logs[name].write_text(body)
        guard = [
            ("the head served", "head", "head", SPEC_ON, True),
            ("DFlash2 served", "dflash2", "dflash2", SPEC_ON, True),
            ("the plain server", "plain", "none", PLAIN, True),
            ("DFlash2's log for the head", "dflash2", "head", SPEC_ON, False),
            ("the head's log for DFlash2", "head", "dflash2", SPEC_ON, False),
            ("the shared rows for the wide", "rows", "head", SPEC_ON, False),
            ("a speculative line on a plain server", "plainspec", "none", PLAIN, False),
            ("BF16 stated, int8 logged", "head", "head", with_flag(SPEC_ON, "--attn-q8", "off"), False),
            ("STEADY stated, TUNED logged", "head", "head", with_flag(SPEC_ON, "--spec-rule", "steady"), False),
            ("the narrow window logged", "narrow", "head", SPEC_ON, False),
            ("--spec-rows left out", "head", "head", drop(SPEC_ON, "--spec-rows"), False),
            ("--attn-window left out", "head", "head", drop(SPEC_ON, "--attn-window"), False),
            ("--speculative off with --spec-rows", "plain", "none", PLAIN + ["--spec-rows", "wide"], False),
            ("the pass levers on", "pass", "head", SPEC_ON + ["--fused-commit", "on", "--fold-packs", "on"], True),
            ("the pass levers off", "passoff", "head", SPEC_ON + ["--fused-commit", "off", "--fold-packs", "off"], True),
            ("the commit stated fused, logged per ring", "passoff", "head", SPEC_ON + ["--fused-commit", "on", "--fold-packs", "off"], False),
            ("the packs stated folded, logged kept", "passoff", "head", SPEC_ON + ["--fused-commit", "off", "--fold-packs", "on"], False),
            ("--fused-commit without --fold-packs", "pass", "head", SPEC_ON + ["--fused-commit", "on"], False),
            ("--speculative off with --fused-commit", "plain", "none", PLAIN + ["--fused-commit", "off"], False),
            ("16 rows", "r16", "head", SPEC_ON + ["--fused-commit", "off", "--fold-packs", "off", "--rows-max", "16"], True),
            ("16 rows with the pass levers", "r16cd", "head", SPEC_ON + ["--fused-commit", "on", "--fold-packs", "on", "--rows-max", "16"], True),
            ("8 rows", "r8", "head", SPEC_ON + ["--fused-commit", "off", "--fold-packs", "off", "--rows-max", "8"], True),
            ("16 rows stated, 8 logged", "r8", "head", SPEC_ON + ["--fused-commit", "off", "--fold-packs", "off", "--rows-max", "16"], False),
            ("8 rows stated, 16 logged", "r16", "head", SPEC_ON + ["--fused-commit", "off", "--fold-packs", "off", "--rows-max", "8"], False),
            ("--rows-max without the pass levers", "r16", "head", SPEC_ON + ["--rows-max", "16"], False),
            ("--rows-max 12", "r16", "head", SPEC_ON + ["--fused-commit", "off", "--fold-packs", "off", "--rows-max", "12"], False),
            ("--speculative off with --rows-max", "plain", "none", PLAIN + ["--rows-max", "8"], False),
            ("the chain glue", "gchain", "head", SPEC_ON + ["--glue-sums", "chain"], True),
            ("the tree glue", "gtree", "head", SPEC_ON + ["--glue-sums", "tree"], True),
            ("the tree glue stated, the chain logged", "gchain", "head", SPEC_ON + ["--glue-sums", "tree"], False),
            ("the chain glue stated, the tree logged", "gtree", "head", SPEC_ON + ["--glue-sums", "chain"], False),
            ("a glue order the server does not take", "gchain", "head", SPEC_ON + ["--glue-sums", "wide"], False),
        ]
        for name, log, drafter, flags, ok in guard:
            code, text = sh(lib, 'card_served_guard "$@"', str(logs[log]), drafter, *flags)
            if (code == 0) != ok:
                out.append(f"served guard, {name}: exit {code}, wants {'a pass' if ok else 'a failure'}: {text.strip()}")
        # A form option left out is refused by name before any log is read.
        for flag in ("--speculative-sampling", "--attn-q8", "--attn-window"):
            code, text = sh(lib, 'card_served_want head "$@"', *drop(SPEC_ON, flag))
            if code == 0 or "name --speculative, --speculative-sampling, --attn-q8 and --attn-window" not in text:
                out.append(f"served want, {flag} left out: not refused by name: exit {code} {text.strip()}")
        # The derived texts are the load lines the server prints: llvq-runtime/src/inkling.rs holds each.
        rt = RUNTIME.read_text()
        for flags in (with_flag(with_flag(SPEC_ON, "--spec-rows", "shared"), "--device-pick", "off"),
                      with_flag(SPEC_ON, "--spec-rule", "steady")):
            code, text = sh(lib, 'card_served_want head "$@"', *flags)
            last = text.strip().splitlines()[-1] if text.strip() else ""
            if code != 0 or last not in rt:
                out.append(f"served want: '{last}' is not a load line of {RUNTIME.name}")
        for frag in (" and for sampled answers (speculative sampling)", ", sampled answers one token a step (--speculative-sampling off)",
                     '"attention: BF16"', '"attention: int8 g64 (--attn-q8 on', "speculative: on for greedy answers{}, drafter {:.3}",
                     "speculative: on for greedy answers{}, drafter dflash2 {:.3}", "(--attn-window narrow, class B)",
                     '"glue: the sums in the tree order (--glue-sums tree, class B)"'):
            if frag not in rt:
                out.append(f"served want: {frag!r} is no longer in {RUNTIME.name}")
        # The identity gate: 30 of 30, one answer changed, one missing.
        for name, a, b, ok in (("30 of 30", answers(30), answers(30), True), ("one answer differs", answers(30), answers(30, 7), False),
                               ("29 against 30", answers(30), answers(29), False)):
            pa, pb = tmp / "ia.json", tmp / "ib.json"
            pa.write_text(json.dumps(a))
            pb.write_text(json.dumps(b))
            code, text = sh(lib, 'card_identity_gate "$1" "$2" 30', str(pa), str(pb))
            if (code == 0) != ok:
                out.append(f"identity gate, {name}: exit {code}: {text.strip()}")
        # The cross-check: the same answer, a different one, nothing compared.
        srv = {"answers": [{"round": 0, "id": "q1", "what": "greedy", "thinking": "think ", "content": "a b", "eval_count": 3}]}
        for name, runs, ok in (("the same", [{"round": 0, "arm": "plain", "id": "q1", "text": "thinka  b", "token_ids": [1, 2, 3]}], True),
                               ("different", [{"round": 0, "arm": "plain", "id": "q1", "text": "other", "token_ids": [1, 2, 3]}], False),
                               ("nothing compared", [{"round": 0, "arm": "auto", "id": "q1", "text": "x", "token_ids": [1]}], False)):
            pi, ps = tmp / "ink.json", tmp / "srv.json"
            pi.write_text(json.dumps({"runs": runs}))
            ps.write_text(json.dumps(srv))
            code, text = sh(lib, 'card_cross_check "$1" "$2"', str(pi), str(ps))
            if (code == 0) != ok:
                out.append(f"cross-check, {name}: exit {code}: {text.strip()}")
    return out


def failures(lib: Path) -> list[str]:
    out = job_failures(lib)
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
    print(f"lib-card.sh holds (card_inkrun_served: {len(CASES)} cases; the job-side helpers; self-test: {len(MUTANTS)} mutants, each caught)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
