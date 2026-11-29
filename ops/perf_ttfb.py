# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Time to first byte of a streamed /api/chat on the tiny server (scorecard items R3a and R3b).

    uv run ops/perf_ttfb.py [--server PATH] [--rounds 5] [--requests 15]

Starts `llvq-runtime`'s `tiny_server` example (built with `cargo build --release` unless `--server` names an
executable), then times `curl -w %{time_starttransfer}` on streamed `/api/chat` requests with `num_predict` 1:

- R3a, a short prompt: "one two" and a last word that alternates between "yes" and "no";
- R3b, a 3,000-word prompt ("the cat sat on the mat " 500 times) with the same alternating last word, so its prefix
  is in the server's cache after the first two requests: R3b is the first byte of a long prompt with a cached
  prefix, not of a cold long prefill.

Each round is the median of `--requests` requests; the result is the median and the range of the round medians, in
microseconds. The requests and their order are the 2026-11-28 scorecard's (`perfcard.py`, `m_ttfb`). The script
only talks to the server over HTTP, needs curl and the standard library, and removes the server's temporary store.
Every number is measured, on whatever machine ran it; the server is the tiny deterministic Qwen3 of the tests, so
the figure is the runtime's own overhead, never a model's.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_ROUNDS = 5


def load() -> str:
    try:
        return ",".join(f"{x:.2f}" for x in os.getloadavg())
    except OSError:
        return "unavailable"


def build_server() -> str:
    """`cargo build --release` of the example; the executable from cargo's own JSON messages."""
    cmd = ["cargo", "build", "--release", "--locked", "-p", "llvq-runtime", "--example", "tiny_server",
           "--message-format=json-render-diagnostics"]
    out = subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True).stdout
    for line in out.splitlines():
        msg = json.loads(line)
        if msg.get("reason") == "compiler-artifact" and msg.get("target", {}).get("name") == "tiny_server":
            if msg.get("executable"):
                return msg["executable"]
    sys.exit("perf_ttfb: cargo built no tiny_server executable")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", help="the tiny_server executable (default: build it with cargo --release)")
    ap.add_argument("--rounds", type=int, default=MIN_ROUNDS)
    ap.add_argument("--requests", type=int, default=15, help="requests a round, their median is the round's")
    a = ap.parse_args()
    if a.rounds < MIN_ROUNDS:
        ap.error(f"--rounds {a.rounds}: at least {MIN_ROUNDS}, for a median and a range that mean something")
    if a.requests < 1:
        ap.error("--requests: at least 1")
    curl = shutil.which("curl")
    if curl is None:
        sys.exit("perf_ttfb: needs curl on the PATH (its time_starttransfer is the measurement)")
    exe = a.server or build_server()

    tmp = tempfile.mkdtemp(prefix="perf_ttfb-")
    env = dict(os.environ, TMPDIR=tmp)
    p = subprocess.Popen([exe], cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    status = 0
    try:
        host = p.stdout.readline().strip()
        if not host:
            sys.exit("perf_ttfb: the server printed no address")
        body_file = os.path.join(tmp, "body.json")

        def body(stream: bool, last: str, text: str) -> str:
            b = {"model": "tiny:test", "stream": stream, "messages": [{"role": "user", "content": f"{text} {last}"}],
                 "options": {"temperature": 0, "num_predict": 1}}
            with open(body_file, "w") as fh:
                fh.write(json.dumps(b))
            return body_file

        def post(f: str, fmt: str | None) -> str:
            cmd = [curl, "-s", "-o", "/dev/null", "--fail"]
            if fmt:
                cmd += ["-w", fmt]
            cmd += [f"http://{host}/api/chat", "--data-binary", f"@{f}"]
            return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout

        def one(text: str, i: int) -> float:
            return float(post(body(True, "yes" if i % 2 == 0 else "no", text), "%{time_starttransfer}")) * 1e6

        print(f"perf_ttfb: {exe} at {host}, {a.rounds} rounds of {a.requests} streamed requests, num_predict 1")
        post(body(False, "two", "one"), None)  # loads the model
        long_text = "the cat sat on the mat " * 500
        for mid, text, label in (("R3a", "one two", "2-word"), ("R3b", long_text, "3000-word")):
            before = load()
            print(f"load_before {before}")
            rounds = []
            for r in range(a.rounds):
                v = [one(text, i) for i in range(a.requests)]
                rounds.append(statistics.median(v))
                print(f"ROUND ttfb {mid} round {r} us {rounds[-1]:.1f}", flush=True)
                time.sleep(0.02)
            after = load()
            print(f"load_after {after}")
            med, lo, hi = statistics.median(rounds), min(rounds), max(rounds)
            print(
                f"RESULT ttfb id {mid} prompt {label} requests {a.requests} rounds {a.rounds} unit us median {med:.1f} "
                f"min {lo:.1f} max {hi:.1f} range {hi - lo:.1f} label measured load_before {before} load_after {after}",
                flush=True,
            )
    except subprocess.CalledProcessError as e:
        print(f"perf_ttfb: {e}", file=sys.stderr)
        status = 1
    finally:
        p.terminate()
        p.wait()
        shutil.rmtree(tmp, ignore_errors=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
