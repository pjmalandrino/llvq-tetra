"""client.py HOST MODEL PROMPTS ROUNDS OUT: every prompt every round on /api/chat, then a second turn and a stream."""
import json, sys, time, urllib.request
host, model, prompts, rounds, out = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5]
def chat(messages, n, stream=False):
    body = {"model": model, "messages": messages, "think": True, "stream": stream, "keep_alive": -1,
            "options": {"temperature": 0, "num_predict": n}}
    rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(rq, timeout=900) as r:
        if not stream:
            a = json.load(r)
            a["wall_s"] = time.time() - t0
            return a
        chunks, content, thinking, last = 0, "", "", None
        for line in r:
            if not line.strip():
                continue
            x = json.loads(line)
            m = x.get("message") or {}
            if m.get("content") or m.get("thinking"):
                chunks += 1
            content += m.get("content") or ""
            thinking += m.get("thinking") or ""
            last = x
        last["message"] = {"role": "assistant", "content": content, "thinking": thinking}
        last["chunks"] = chunks
        last["wall_s"] = time.time() - t0
        return last
def rec(a, r, p, what):
    m = a.get("message") or {}
    return {"round": r, "id": p["id"], "kind": p["kind"], "what": what, "content": m.get("content", ""),
            "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"), "eval_duration": a.get("eval_duration"),
            "prompt_eval_count": a.get("prompt_eval_count"), "done_reason": a.get("done_reason"),
            "chunks": a.get("chunks"), "wall_s": a["wall_s"]}
res = []
for r in range(rounds + 1):
    for p in prompts:
        a = chat([{"role": "user", "content": p["text"]}], p["max_new"])
        res.append(rec(a, r, p, "first"))
        print(f"round {r} {p['id']}: {a.get('eval_count')} tokens in {a.get('eval_duration', 0) / 1e9:.3f} s, {a.get('done_reason')}", flush=True)
p = prompts[0]
first = next(x for x in res if x["round"] == 0 and x["id"] == p["id"])
two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": first["content"]}, {"role": "user", "content": "Say it again in fewer words."}]
res.append(rec(chat(two, 200), 0, p, "second turn"))
q = next(x for x in prompts if x["kind"] == "reasoning")
res.append(rec(chat([{"role": "user", "content": q["text"]}], q["max_new"], stream=True), 0, q, "stream"))
json.dump(res, open(out, "w"), indent=1)
