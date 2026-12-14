"""Two turns of one conversation a prompt against `llvq serve`, greedy: the identity gate of a speculative loop.

  serve_turns_client.py HOST MODEL PROMPTS OUT
      For each prompt of PROMPTS ({"prompts": [{id, kind, text, max_new}]}): turn 1, the prompt alone; turn 2, the
      prompt, turn 1's answer and a second request, so the server reads its cache after a speculative answer. Think
      off, so the edit's first turn is the file itself (the copied stretches); temperature 0, not streamed. The edit
      gets 900 tokens a turn, every other prompt 200. OUT: one record a turn (id, kind, turn, content, thinking,
      eval_count, eval_duration, done_reason).
  serve_turns_client.py compare A B
      Every record of A against B by (id, turn): equal text or not. Exit 1 on any difference.
"""
import json
import sys
import urllib.request

EDIT_TURN = 900
SECOND = {
    "edit": "Now rename `evictToFit` back to `shrink`, with the same rules: the full file in one code block, nothing else.",
}
SECOND_DEFAULT = "Say that again in at most three sentences."


def chat(host, model, messages, n):
    body = {"model": model, "messages": messages, "think": False, "stream": False, "keep_alive": -1,
            "options": {"temperature": 0.0, "num_predict": n}}
    rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=1800) as r:
        return json.load(r)


def run(host, model, prompts_path, out):
    res = []
    for p in json.load(open(prompts_path))["prompts"]:
        n = EDIT_TURN if p["kind"] == "edit" else 200
        msgs = [{"role": "user", "content": p["text"]}]
        for turn in (1, 2):
            a = chat(host, model, msgs, n)
            m = a.get("message") or {}
            res.append({"id": p["id"], "kind": p["kind"], "turn": turn, "content": m.get("content", ""),
                        "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"),
                        "eval_duration": a.get("eval_duration"), "done_reason": a.get("done_reason")})
            print(f"{p['id']} turn {turn}: {a.get('eval_count')} tokens", flush=True)
            json.dump({"turns": res}, open(out, "w"), indent=1)
            msgs = msgs + [{"role": "assistant", "content": m.get("content", "")},
                           {"role": "user", "content": SECOND.get(p["kind"], SECOND_DEFAULT)}]


def compare(a_path, b_path):
    a = {(r["id"], r["turn"]): r for r in json.load(open(a_path))["turns"]}
    b = {(r["id"], r["turn"]): r for r in json.load(open(b_path))["turns"]}
    bad = 0
    for k in sorted(set(a) | set(b)):
        same = k in a and k in b and (a[k]["content"], a[k]["thinking"]) == (b[k]["content"], b[k]["thinking"])
        bad += not same
        print(f"{k[0]} turn {k[1]}: {'equal' if same else 'DIFFERENT'} "
              f"({a.get(k, {}).get('eval_count')} and {b.get(k, {}).get('eval_count')} tokens)")
    print(f"{len(set(a) | set(b)) - bad} of {len(set(a) | set(b))} turns equal")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
