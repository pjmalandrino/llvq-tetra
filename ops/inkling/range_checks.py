"""Requests and checks of ops/jobs/inkling-range-card.sh: one size of Inkling 2 Mini pulled and served on a card.

It travels inside the job's command and runs with the image's python3, standard library only.

  range_checks.py req paris|train <tag>          the /api/chat body, on stdout
  range_checks.py check <tag> <dir> <summary>    one line a check appended to <summary>, from the files of <dir>
  range_checks.py final <summary> <tag>...       the verdict a size; exit 1 when a correctness check failed or
                                                 a size has no line

A `correctness` line gates the size, a `reading` line does not.
"""

import json
import re
import sys

PROMPTS = {
    "paris": ("What is the capital of France? Answer with one word.", 256),
    "train": ("A train leaves at 9:40 and arrives at 13:05. How long is the trip? Answer in one short sentence.", 400),
}
TRAIN = re.compile(r"\b3\s*(h|hrs?|hours?)\b.{0,12}?\b25\s*(m|mins?|minutes?)\b", re.I | re.S)


def read(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError) as e:
        return {"_unreadable": str(e)}


def text(path):
    try:
        return open(path).read()
    except OSError:
        return ""


def seconds(path):
    """curl's -w '%{http_code} %{time_starttransfer} %{time_total}'."""
    try:
        code, _, total = open(path).read().split()
        return int(code), float(total)
    except (OSError, ValueError):
        return 0, None


def rate(r):
    n, d = r.get("eval_count"), r.get("eval_duration")
    return f"{n / (d / 1e9):.2f} tok/s over {n} tokens" if n and d else "no rate"


def check(tag, d, summary):
    lines = []

    def record(name, kind, ok, detail):
        lines.append(f"{'PASS' if ok else 'FAIL'} {tag} {name} [{kind}] {detail}")

    pull = text(f"{d}/pull.txt")
    m = re.search(r"^rc (\d+) seconds (\d+)", pull, re.M)
    record("pull", "correctness", bool(m) and m.group(1) == "0",
           f"exit {m.group(1)}, {m.group(2)} s" if m else f"no result line: {pull[-200:]!r}")

    r, (code, t) = read(f"{d}/load.json"), seconds(f"{d}/load.time")
    record("load", "correctness", code == 200 and r.get("done_reason") == "load",
           f"HTTP {code}, done_reason {r.get('done_reason')!r}, {t} s, {str(r.get('error') or r.get('_unreadable') or '')[:300]}")

    ps = read(f"{d}/ps-loaded.json")
    mine = [m for m in ps.get("models", []) if m.get("name") == f"inkling2:{tag}"]
    e = (mine[0].get("llvq") or {}) if mine else {}
    log = text(f"{d}/server.log")
    record("ps", "correctness", e.get("state") == "ready" and e.get("backend") == "cuda" and "panicked" not in log,
           f"state {e.get('state')!r}, backend {e.get('backend')!r}, size_vram {mine[0].get('size_vram') if mine else None}, "
           f"error {e.get('error')!r}, 'panicked' in the server log: {'panicked' in log}")

    r, (code, t) = read(f"{d}/paris.json"), seconds(f"{d}/paris.time")
    content = (r.get("message") or {}).get("content") or ""
    record("paris", "correctness", code == 200 and r.get("done_reason") == "stop" and "paris" in content.lower(),
           f"HTTP {code}, done_reason {r.get('done_reason')!r}, content {content[:80]!r}, {t} s, "
           f"{str(r.get('error') or r.get('_unreadable') or '')[:300]}")
    record("paris-rate", "reading", bool(r.get("eval_count")),
           f"{rate(r)}; prompt {r.get('prompt_eval_count')} tokens in {(r.get('prompt_eval_duration') or 0) / 1e9:.2f} s")

    tr = read(f"{d}/train.json")
    if "_unreadable" not in tr or text(f"{d}/train.time"):
        code, t = seconds(f"{d}/train.time")
        content = (tr.get("message") or {}).get("content") or ""
        record("train", "reading", code == 200 and bool(TRAIN.search(content)),
               f"HTTP {code}, done_reason {tr.get('done_reason')!r}, content {content[:120]!r}, {rate(tr)}, {t} s")

    for name in ("gpu-loaded", "gpu-after", "host-peak"):
        v = " ".join(text(f"{d}/{name}.txt").split())
        record(name, "reading", bool(v), v or "not read")

    with open(summary, "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def final(summary, tags):
    rows = [ln.split(" ", 3) for ln in text(summary).splitlines() if ln.strip()]
    bad = 0
    for tag in tags:
        mine = [r for r in rows if len(r) == 4 and r[1] == tag and r[3].startswith("[correctness]")]
        failed = [r[2] for r in mine if r[0] != "PASS"]
        ok = len(mine) == 4 and not failed
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {tag}: {len(mine)} correctness checks of 4, failed {failed}")
    print(f"sizes: {len(tags) - bad} PASS, {bad} FAIL")
    return 1 if bad else 0


def main():
    cmd = sys.argv[1]
    if cmd == "req":
        prompt, cap = PROMPTS[sys.argv[2]]
        print(json.dumps({"model": f"inkling2:{sys.argv[3]}", "stream": False, "keep_alive": -1,
                          "options": {"num_predict": cap, "temperature": 0},
                          "messages": [{"role": "user", "content": prompt}]}))
    elif cmd == "check":
        check(*sys.argv[2:5])
    elif cmd == "final":
        sys.exit(final(sys.argv[2], sys.argv[3:]))
    else:
        sys.exit(f"unknown command {cmd!r}")


if __name__ == "__main__":
    main()
