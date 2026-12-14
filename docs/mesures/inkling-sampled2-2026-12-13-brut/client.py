"""client.py HOST MODEL PROMPTS ROUNDS OUT SET: SET full (the shortened set of inkling-headq.sh), sets (full, then
the position-3 and position-5 sets) or check (the sampled timed set's round 0 at both settings). A request the server
refuses is kept with its error. Every request at a temperature above zero is listed in order in OUT's `sampled`
field: the server logs its lines for each, in the same order."""
import json, sys, time, urllib.error, urllib.request
host, model, prompts, rounds, out, which = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5], sys.argv[6]
TEMPS = [(1.0, 1.0), (0.7, 0.9)]
GREEDY_MAX, SAMPLED_MAX = 64, 128
def chat(messages, n, temp=0.0, top_p=None, seed=None, stream=False):
    opts = {"temperature": temp, "num_predict": n}
    if top_p is not None:
        opts["top_p"] = top_p
    if seed is not None:
        opts["seed"] = seed
    body = {"model": model, "messages": messages, "think": True, "stream": stream, "keep_alive": -1, "options": opts}
    rq = urllib.request.Request(host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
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
                if x.get("error"):
                    return {"error": x["error"], "wall_s": time.time() - t0}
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
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read()[:400]!r}", "wall_s": time.time() - t0}
res, sampled = [], []
def rec(a, r, p, what, temp=0.0, top_p=None, seed=None):
    m = a.get("message") or {}
    x = {"round": r, "id": p["id"], "kind": p["kind"], "what": what, "temp": temp, "top_p": top_p, "seed": seed,
         "content": m.get("content", ""), "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"),
         "eval_duration": a.get("eval_duration"), "prompt_eval_count": a.get("prompt_eval_count"),
         "done_reason": a.get("done_reason"), "chunks": a.get("chunks"), "wall_s": a["wall_s"], "error": a.get("error")}
    res.append(x)
    if temp > 0:
        sampled.append(len(res) - 1)
    return x
held = [p for p in prompts if p["kind"] != "edit"]
if which != "check":
    for r in range(rounds + 1):
        for p in held:
            x = rec(chat([{"role": "user", "content": p["text"]}], GREEDY_MAX), r, p, "greedy")
            print(f"greedy round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
            if r == 0:
                two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": x["content"]},
                       {"role": "user", "content": "Say it again in fewer words."}]
                rec(chat(two, GREEDY_MAX), 0, p, "greedy second turn")
for ti, (temp, top_p) in enumerate(TEMPS):
    for r in range(1 if which == "check" else rounds + 1):
        for pi, p in enumerate(prompts):
            seed = 1000 * ti + 100 * r + pi
            x = rec(chat([{"role": "user", "content": p["text"]}], SAMPLED_MAX, temp, top_p, seed), r, p, "sampled", temp, top_p, seed)
            print(f"T {temp} round {r} {p['id']}: {x['eval_count']} tokens in {(x['eval_duration'] or 0) / 1e9:.3f} s, {x['done_reason']} {x['error'] or ''}", flush=True)
if which != "check":
    p = held[0]
    first = next(x for x in res if x["what"] == "sampled" and x["temp"] == 1.0 and x["round"] == 0 and x["id"] == p["id"])
    two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": first["content"]}, {"role": "user", "content": "Say it again in fewer words."}]
    rec(chat(two, SAMPLED_MAX, 1.0, 1.0, 7), 0, p, "sampled second turn", 1.0, 1.0, 7)
    q = next(x for x in prompts if x["kind"] == "reasoning")
    rec(chat([{"role": "user", "content": q["text"]}], SAMPLED_MAX, 1.0, 1.0, 8, stream=True), 0, q, "sampled stream", 1.0, 1.0, 8)
    # The repeat set: round 1's sampled requests at T 1.0 again, same seeds, at the end: a seed gives one answer.
    for pi, p in enumerate(prompts):
        rec(chat([{"role": "user", "content": p["text"]}], SAMPLED_MAX, 1.0, 1.0, 100 + pi), 1, p, "sampled repeat", 1.0, 1.0, 100 + pi)
if which == "sets":
    d = next(x for x in prompts if x["id"] == "mtbench-084")
    for what, n, base in (("position 3", 3, 20_000), ("position 5", 5, 30_000)):
        for seed in range(1000):
            rec(chat([{"role": "user", "content": d["text"]}], n, 1.0, 1.0, base + seed), 0, d, what, 1.0, 1.0, base + seed)
        print(f"{what} set: 1000 answers", flush=True)
json.dump({"answers": res, "sampled": sampled}, open(out, "w"), indent=1)
