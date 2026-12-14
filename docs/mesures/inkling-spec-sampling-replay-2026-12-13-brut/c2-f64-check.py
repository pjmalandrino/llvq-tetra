import json, sys, numpy as np, torch
sys.path.insert(0, "/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-spec-sampling/ops/inkling")
import spec_sampling_replay as S
torch.set_num_threads(4)
W = "/Users/pjmalandrino/llvq-inkling-mini/mtp-ed40e7da/work/"
g = json.load(open(W + "gen.json"))
taps = np.memmap(W + "taps.f32", dtype=np.float32, mode="r").reshape(-1, 5, 2304)
table = torch.from_numpy(np.array(np.memmap(W + "unembed.f32", dtype=np.float32, mode="r")).reshape(-1, 2304))
res = {}
for T in (0.6, 0.8, 1.0):
    w32 = w64 = 0.0
    for gen in g["generations"]:
        r0, r1 = gen["tap_rows"]; seq = list(gen["prompt_ids"]) + list(gen["ids"]); p0 = len(gen["prompt_ids"])
        tp = torch.from_numpy(np.array(taps[r0:r1]))
        with torch.no_grad():
            zt = S.target_logprobs(table, tp, p0, len(seq))
            lp32 = torch.log_softmax(zt / T, -1)
            w32 = max(w32, float((torch.exp(lp32).sum(-1) - 1).abs().max()))
            lp64 = torch.log_softmax(zt.double() / T, -1)
            w64 = max(w64, float((torch.exp(torch.minimum(lp64, lp64)).sum(-1) - 1).abs().max()))
    res[str(T)] = {"f32_max_abs_dev": w32, "f64_max_abs_dev": w64}
    print(T, res[str(T)], flush=True)
json.dump({"rows": 6393, "what": "sum min(p, p) - 1 on every target row of the 18 generations, f32 as the replay, and f64 from the same f32 logits", "res": res}, open(sys.argv[1], "w"), indent=1)
