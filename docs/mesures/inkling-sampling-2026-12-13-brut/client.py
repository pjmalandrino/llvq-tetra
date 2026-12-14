"""client.py HOST MODEL PROMPTS ROUNDS OUT: the greedy identity set, the sampled timed set at two temperatures, a
sampled second turn and stream, the distribution set. Every request at a temperature above zero is listed in order in
OUT's `sampled` field: the server logs one line for each, in the same order."""
import json, sys, time, urllib.request
host, model, prompts, rounds, out = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))["prompts"], int(sys.argv[4]), sys.argv[5]
TEMPS = [(1.0, 1.0), (0.7, 0.9)]
SAMPLED_EDIT_MAX = 600
def chat(messages, n, temp=0.0, top_p=None, seed=None, stream=False):
    opts = {"temperature": temp, "num_predict": n}
    if top_p is not None:
        opts["top_p"] = top_p
    if seed is not None:
        opts["seed"] = seed
    body = {"model": model, "messages": messages, "think": True, "stream": stream, "keep_alive": -1, "options": opts}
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
res, sampled = [], []
def rec(a, r, p, what, temp=0.0, top_p=None, seed=None):
    m = a.get("message") or {}
    x = {"round": r, "id": p["id"], "kind": p["kind"], "what": what, "temp": temp, "top_p": top_p, "seed": seed,
         "content": m.get("content", ""), "thinking": m.get("thinking", ""), "eval_count": a.get("eval_count"),
         "eval_duration": a.get("eval_duration"), "prompt_eval_count": a.get("prompt_eval_count"),
         "done_reason": a.get("done_reason"), "chunks": a.get("chunks"), "wall_s": a["wall_s"]}
    res.append(x)
    if temp > 0:
        sampled.append(len(res) - 1)
    return x
held = [p for p in prompts if p["kind"] != "edit"]
# 1. The greedy identity set: 6 prompts x 4 rounds, and a second turn after each round 0 answer.
for r in range(rounds + 1):
    for p in held:
        x = rec(chat([{"role": "user", "content": p["text"]}], p["max_new"]), r, p, "greedy")
        print(f"greedy round {r} {p['id']}: {x['eval_count']} tokens, {x['done_reason']}", flush=True)
        if r == 0:
            two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": x["content"]},
                   {"role": "user", "content": "Say it again in fewer words."}]
            rec(chat(two, 200), 0, p, "greedy second turn")
# 2. The sampled timed set, a seed per request.
for ti, (temp, top_p) in enumerate(TEMPS):
    for r in range(rounds + 1):
        for pi, p in enumerate(prompts):
            n = SAMPLED_EDIT_MAX if p["kind"] == "edit" else p["max_new"]
            seed = 1000 * ti + 100 * r + pi
            x = rec(chat([{"role": "user", "content": p["text"]}], n, temp, top_p, seed), r, p, "sampled", temp, top_p, seed)
            print(f"T {temp} round {r} {p['id']}: {x['eval_count']} tokens in {(x['eval_duration'] or 0) / 1e9:.3f} s, {x['done_reason']}", flush=True)
p = held[0]
first = next(x for x in res if x["what"] == "sampled" and x["temp"] == 1.0 and x["round"] == 0 and x["id"] == p["id"])
two = [{"role": "user", "content": p["text"]}, {"role": "assistant", "content": first["content"]}, {"role": "user", "content": "Say it again in fewer words."}]
rec(chat(two, 200, 1.0, 1.0, 7), 0, p, "sampled second turn", 1.0, 1.0, 7)
q = next(x for x in prompts if x["kind"] == "reasoning")
rec(chat([{"role": "user", "content": q["text"]}], q["max_new"], 1.0, 1.0, 8, stream=True), 0, q, "sampled stream", 1.0, 1.0, 8)
# 3. The distribution set: one chat prompt, 5 tokens, 300 seeds.
d = next(x for x in prompts if x["id"] == "mtbench-084")
for seed in range(300):
    rec(chat([{"role": "user", "content": d["text"]}], 5, 1.0, 1.0, seed), 0, d, "distribution", 1.0, 1.0, seed)
print(f"distribution set: 300 answers", flush=True)
json.dump({"answers": res, "sampled": sampled}, open(out, "w"), indent=1)
