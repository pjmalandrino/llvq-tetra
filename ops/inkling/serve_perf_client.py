"""The client of ops/inkling/serve-perf-mac.sh, and its summary.

  serve_perf_client.py HOST MODEL PROMPTS ROUNDS SAMPLED OUT
      Each prompt of PROMPTS ({"prompts": [{id, kind, text, max_new}]}) posted to HOST/api/chat as the card jobs do
      (one user message, think on, not streamed), max_new capped at 600 for the edit kind. Greedy (temperature 0)
      round 0 then ROUNDS timed rounds; then, when SAMPLED is 1, the same at T 1.0, top_p 1.0, seed = round. OUT gets
      one record a request: set, round, id, kind, content, thinking, eval_count, eval_duration, done_reason, wall_s.
  serve_perf_client.py summary OUT
      Per set and kind: tok/s of a request = eval_count / eval_duration; a round's figure is the mean over the kind's
      prompts; the median over the timed rounds [min, max]. Greedy identity: each timed round's text against round 0.
"""
import json
import statistics
import sys
import time
import urllib.request

import os

# The edit's cap: 600, or EDIT_MAX from the environment (the uncapped run); ONLY keeps the prompts of one kind.
EDIT_MAX = int(os.environ.get("EDIT_MAX", "600"))
ONLY = os.environ.get("ONLY")


def chat(host, model, text, n, temp, seed):
    opts = {"temperature": temp, "num_predict": n}
    if temp > 0:
        opts["top_p"] = 1.0
        opts["seed"] = seed
    body = {"model": model, "messages": [{"role": "user", "content": text}], "think": True, "stream": False,
            "keep_alive": -1, "options": opts}
    rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(rq, timeout=1800) as r:
        a = json.load(r)
    a["wall_s"] = time.time() - t0
    return a


def run(host, model, prompts_path, rounds, sampled, out):
    prompts = json.load(open(prompts_path))["prompts"]
    prompts = [p for p in prompts if ONLY is None or p["kind"] == ONLY]
    sets = [("greedy", 0.0)] + ([("t1.0", 1.0)] if sampled else [])
    res = []
    for name, temp in sets:
        for r in range(rounds + 1):
            for p in prompts:
                n = min(p["max_new"], EDIT_MAX) if p["kind"] == "edit" else p["max_new"]
                a = chat(host, model, p["text"], n, temp, r)
                m = a.get("message") or {}
                rec = {"set": name, "round": r, "id": p["id"], "kind": p["kind"], "content": m.get("content", ""),
                       "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"),
                       "eval_duration": a.get("eval_duration"), "prompt_eval_count": a.get("prompt_eval_count"),
                       "done_reason": a.get("done_reason"), "wall_s": a["wall_s"]}
                res.append(rec)
                tps = rec["eval_count"] / (rec["eval_duration"] / 1e9) if rec["eval_duration"] else float("nan")
                print(f"{name} r{r} {p['id']}: {rec['eval_count']} tokens, {tps:.2f} tok/s", flush=True)
                json.dump({"answers": res}, open(out, "w"), indent=1)


def summary(out):
    res = json.load(open(out))["answers"]
    sets = sorted({a["set"] for a in res}, key=lambda s: s != "greedy")
    kinds = ["reasoning", "code", "chat", "edit"]
    table = {}
    for s in sets:
        rows = [a for a in res if a["set"] == s]
        timed = sorted({a["round"] for a in rows if a["round"] > 0})
        for k in kinds:
            per_round = []
            for r in timed:
                v = [a["eval_count"] / (a["eval_duration"] / 1e9) for a in rows if a["round"] == r and a["kind"] == k]
                if v:
                    per_round.append(statistics.mean(v))
            if per_round:
                table[(s, k)] = per_round
                print(f"{s:7s} {k:9s} {statistics.median(per_round):7.2f} tok/s [{min(per_round):.2f}, "
                      f"{max(per_round):.2f}]  rounds {', '.join(f'{x:.2f}' for x in per_round)}")
        if s == "greedy":
            r0 = {a["id"]: (a["thinking"], a["content"]) for a in rows if a["round"] == 0}
            same = sum(1 for a in rows if a["round"] > 0 and (a["thinking"], a["content"]) == r0[a["id"]])
            n = sum(1 for a in rows if a["round"] > 0)
            print(f"greedy identity: {same} of {n} timed answers equal to round 0")
    for k in kinds:
        if ("greedy", k) in table and ("t1.0", k) in table:
            g, t = table[("greedy", k)], table[("t1.0", k)]
            ratio = [b / a for a, b in zip(g, t)]
            print(f"t1.0/greedy {k:9s} x{statistics.median(ratio):.3f} [{min(ratio):.3f}, {max(ratio):.3f}] (round by round)")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5] == "1", sys.argv[6])
