# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "numpy",
#   "safetensors",
#   "tokenizers",
#   "pyarrow",
#   "transformers @ git+https://github.com/huggingface/transformers@046bdb8cc2",
# ]
# ///
"""Step 0 of docs/plan-inkling-draft-head-pilot.md: are the drafter's rejected first drafts the native model's token?

    uv run draft_mismatch.py drafts  --gen gen.json --taps taps.f32 --mtp mtp.safetensors --config config.json \
        --head unembed.f32 --accept accept.json --out drafts.json      # the drafter's first draft at every anchor
    uv run draft_mismatch.py native  --gen gen.json --out native.json [--device mps] [--control gsm8k-test-0001]
    uv run draft_mismatch.py report  --gen gen.json --drafts drafts.json --native native.json \
        --heldout spec-prompts-heldout-2026-12-12.json --out report.json
    uv run draft_mismatch.py selftest

`drafts` runs `drafter_replay.Drafter` exactly as its `replay` does (anchors in batches of 64, f32 on the BF16
weights, the served int4 table decoded to f32) and keeps draft 1 only; it refuses to write unless every generation's
count of first drafts equal to the next token matches `first_draft_hits` of the 2026-12-11 `accept.json`.

`native` runs the native model (the NVFP4 checkpoint, experts dequantized to float32, `executor.Teacher`, the
harness `evalkl.py` uses: layer-major, no KV cache) teacher-forced over prompt + generation of every generation. The
18 sequences are right-padded to the longest with token 200010; the masks are causal, and `--control` reruns one
generation unpadded in the same process and reports argmax agreement and the largest logit difference.

`report`: at every anchor p (p0 <= p < len - 1), the draft d = drafts[p] predicts seq[p + 1], the served model's
greedy token. Rejected when d != seq[p + 1]. f = share of rejected drafts with d == native argmax at p (the native
logits at p predict p + 1). Pooled per kind, held-out / other, overall, with a percentile bootstrap over
generations (2,000 resamples, seed 0).
"""
import json
import os
import resource
import sys
import time

import numpy as np

PAD = 200010
D1_PLAN = {"reasoning": 0.857, "code": 0.765, "chat": 0.637}  # plan section 2, L4 trace of job 6b1c9f7c, depth 1


def args(argv):
    return dict(zip([s.lstrip("-") for s in argv[0::2]], argv[1::2]))


def seqs_of(gen):
    return [list(x["prompt_ids"]) + list(x["ids"]) for x in gen["generations"]]


# ---------------------------------------------------------------- drafts


def drafts(a):
    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import drafter_replay as R

    g = json.load(open(a["gen"]))
    acc = {r["id"]: r for r in json.load(open(a["accept"]))["rows"]}
    taps = np.memmap(a["taps"], dtype=np.float32, mode="r").reshape(-1, R.NTAP, R.H)
    dr = R.Drafter(a["mtp"], a["config"], a["head"], a.get("device", "mps"))
    out, bad, t0 = [], [], time.time()
    for gen, seq in zip(g["generations"], seqs_of(g)):
        r0, r1 = gen["tap_rows"]
        assert r1 - r0 == len(seq)
        p0 = len(gen["prompt_ids"])
        tp = torch.from_numpy(np.array(taps[r0:r1])).to(dr.dev)
        first = {}
        with torch.no_grad():
            ctx = dr.context(tp[:, :4])
            anchors = torch.arange(p0, len(seq), device=dr.dev)
            for c0 in range(0, len(anchors), 64):
                an = anchors[c0 : c0 + 64]
                hb = dr.blocks(ctx, an, tp[an, 4])
                f_rnn = dr.mix(tp[an - 1, :4], dr.nl, "markov_head.dflare_norm.weight")
                at = torch.tensor([seq[p] for p in an.tolist()], device=dr.dev)
                d = dr.drafts(hb, f_rnn, at, 1)[:, 0].cpu().tolist()
                first.update(zip(an.tolist(), d))
        d1 = [first[p] for p in range(p0, len(seq) - 1)]
        hits = sum(1 for p, d in zip(range(p0, len(seq) - 1), d1) if d == seq[p + 1])
        ref = acc[gen["id"]]
        ok = hits == ref["first_draft_hits"] and len(d1) == ref["first_draft_n"]
        if not ok:
            bad.append((gen["id"], hits, ref["first_draft_hits"]))
        out.append({"id": gen["id"], "kind": gen["kind"], "p0": p0, "first_drafts": d1, "hits": hits,
                    "hits_2026_12_11": ref["first_draft_hits"], "n": len(d1)})
        print(f"{gen['kind']} {gen['id']}: {hits}/{len(d1)} first drafts right (2026-12-11: "
              f"{ref['first_draft_hits']}/{ref['first_draft_n']}) {'OK' if ok else 'DIFFERS'}, "
              f"{time.time() - t0:.0f} s", flush=True)
    res = {"mode": "drafts", "rows": out, "differs_from_2026_12_11": bad, "sec": time.time() - t0,
           "maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    json.dump(res, open(a["out"], "w"))
    if bad:
        sys.exit(f"first-draft hits differ from accept.json: {bad}")


# ---------------------------------------------------------------- native


def native(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _threads  # noqa: F401

    from executor import Teacher, torch

    dev = a.get("device", "mps")
    cap = float(a.get("cap_gb", 40)) * 1e9
    g = json.load(open(a["gen"]))
    S = seqs_of(g)
    T = max(len(s) for s in S)
    ids = torch.full((len(S), T), PAD, dtype=torch.long)
    for i, s in enumerate(S):
        ids[i, : len(s)] = torch.tensor(s)
    names = [x["id"] for x in g["generations"]]
    ctl = a.get("control", "gsm8k-test-0001")
    ci = names.index(ctl)
    peak = {"mps_driver": 0, "mps_current": 0}

    def log(msg):
        if dev == "mps":
            peak["mps_driver"] = max(peak["mps_driver"], torch.mps.driver_allocated_memory())
            peak["mps_current"] = max(peak["mps_current"], torch.mps.current_allocated_memory())
            if peak["mps_driver"] > cap:
                raise SystemExit(f"MPS driver memory {peak['mps_driver'] / 1e9:.1f} GB above the cap")
        print(msg, f"| mps {peak['mps_driver'] / 1e9:.1f} GB", flush=True)

    t0 = time.time()
    t = Teacher(device=dev)
    t_load = time.time() - t0
    rows, keep = {}, {}

    def cb(i, logits):
        L = len(S[i])
        lg = logits[:L].float()
        top = torch.topk(lg, 2, dim=-1)
        pr = torch.softmax(lg, -1)
        nxt = torch.tensor(S[i][1:] + [PAD], device=lg.device)
        rows[i] = {"id": names[i], "argmax": lg.argmax(-1).cpu().tolist(),
                   "second": top.indices[:, 1].cpu().tolist(),
                   "p_top1": pr.gather(1, top.indices[:, :1])[:, 0].cpu().tolist(),
                   "p_next": pr.gather(1, nxt[:, None])[:, 0].cpu().tolist()}
        if i == ci:
            keep["lg"] = lg.cpu()

    t1 = time.time()
    t.run(ids, micro=1, on_logits=cb, log=log)
    t_main = time.time() - t1
    t2 = time.time()
    ctl_out = t.run(torch.tensor([S[ci]]), micro=1, log=log)[0].float()
    t_ctl = time.time() - t2
    a_pad, a_alone = keep["lg"].argmax(-1), ctl_out.argmax(-1)
    control = {"id": ctl, "positions": len(S[ci]), "argmax_equal": int((a_pad == a_alone).sum()),
               "max_abs_logit_diff": float((keep["lg"] - ctl_out).abs().max()),
               "logit_absmax": float(ctl_out.abs().max())}
    print("CONTROL", json.dumps(control), flush=True)
    res = {"mode": "native", "device": dev, "pad": PAD, "T": T, "positions_real": sum(len(s) for s in S),
           "positions_run": len(S) * T, "rows": [rows[i] for i in range(len(S))], "control": control,
           "sec_load": t_load, "sec_main": t_main, "sec_control": t_ctl, "sec_total": time.time() - t0,
           "peak_mps_driver_bytes": peak["mps_driver"], "peak_mps_current_bytes": peak["mps_current"],
           "maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    json.dump(res, open(a["out"], "w"))


# ---------------------------------------------------------------- report


def count(seq, p0, first, nat):
    """Over anchors p0..len-2: (rejected, rejected equal to native argmax, rejected where native != served,
    positions, positions where native == served)."""
    rej = rej_nat = rej_dis = agree = 0
    n = len(seq) - 1 - p0
    for k, p in enumerate(range(p0, len(seq) - 1)):
        d, s, m = first[k], seq[p + 1], nat[p]
        agree += m == s
        if d != s:
            rej += 1
            rej_nat += d == m
            rej_dis += m != s
    return rej, rej_nat, rej_dis, n, agree


def pooled(pairs, boot=2000, seed=0):
    num = np.array([p[0] for p in pairs], float)
    den = np.array([p[1] for p in pairs], float)
    if den.sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pairs), size=(boot, len(pairs)))
    b = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return [float(num.sum() / den.sum()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def band(f):
    return "stop" if f < 0.15 else ("continue" if f >= 0.25 else "operator decides")


def report(a):
    g = json.load(open(a["gen"]))
    S = seqs_of(g)
    dr = {r["id"]: r for r in json.load(open(a["drafts"]))["rows"]}
    nt = {r["id"]: r for r in json.load(open(a["native"]))["rows"]}
    held = {p["id"] for p in json.load(open(a["heldout"]))["prompts"]}
    per = []
    for gen, seq in zip(g["generations"], S):
        d = dr[gen["id"]]
        c = count(seq, d["p0"], d["first_drafts"], nt[gen["id"]]["argmax"])
        per.append({"id": gen["id"], "kind": gen["kind"], "heldout": gen["id"] in held,
                    "rejected": c[0], "rejected_eq_native": c[1], "rejected_native_ne_served": c[2],
                    "anchors": c[3], "native_eq_served": c[4]})

    def summ(rows):
        if not rows:
            return None
        f = pooled([(r["rejected_eq_native"], r["rejected"]) for r in rows])
        acc = pooled([(r["anchors"] - r["rejected"], r["anchors"]) for r in rows])
        return {"generations": len(rows), "anchors": sum(r["anchors"] for r in rows),
                "rejected": sum(r["rejected"] for r in rows),
                "rejected_eq_native": sum(r["rejected_eq_native"] for r in rows),
                "rejected_native_ne_served": sum(r["rejected_native_ne_served"] for r in rows),
                "f": f, "band": band(f[0]),
                "f_given_native_ne_served": pooled([(r["rejected_eq_native"], r["rejected_native_ne_served"])
                                                    for r in rows]),
                "first_draft_acceptance_mac": acc,
                "native_eq_served": pooled([(r["native_eq_served"], r["anchors"]) for r in rows]),
                "bound_mac": f[0] * (1 - acc[0])}

    kinds = list(dict.fromkeys(r["kind"] for r in per))
    out = {"per_generation": per, "overall": summ(per), "kinds": {},
           "heldout": summ([r for r in per if r["heldout"]]), "other": summ([r for r in per if not r["heldout"]])}
    for k in kinds:
        s = summ([r for r in per if r["kind"] == k])
        s["d1_plan"] = D1_PLAN.get(k)
        s["bound_plan"] = s["f"][0] * (1 - D1_PLAN[k]) if k in D1_PLAN else None
        s["heldout"] = summ([r for r in per if r["kind"] == k and r["heldout"]])
        s["other"] = summ([r for r in per if r["kind"] == k and not r["heldout"]])
        out["kinds"][k] = s
    json.dump(out, open(a["out"], "w"), indent=1)
    o = out["overall"]
    print(f"overall  f {o['f'][0]:.4f} [{o['f'][1]:.4f}, {o['f'][2]:.4f}]  {o['rejected_eq_native']}/{o['rejected']}"
          f"  band: {o['band']}")
    for k, s in out["kinds"].items():
        print(f"{k:10s} f {s['f'][0]:.4f} [{s['f'][1]:.4f}, {s['f'][2]:.4f}]  "
              f"{s['rejected_eq_native']}/{s['rejected']}  bound plan {s['bound_plan']:.4f}  "
              f"bound mac {s['bound_mac']:.4f}  band: {s['band']}")
    for n in ("heldout", "other"):
        s = out[n]
        print(f"{n:10s} f {s['f'][0]:.4f} [{s['f'][1]:.4f}, {s['f'][2]:.4f}]  {s['rejected_eq_native']}/{s['rejected']}")


def selftest():
    # seq = prompt [9] then 1 2 3 4; anchors p = 1..3 predict seq[2..4]
    seq = [9, 1, 2, 3, 4]
    nat = [0, 7, 3, 8, 0]  # native argmax at p: p=1 -> 7 (served 2), p=2 -> 3 (= served), p=3 -> 8 (served 4)
    first = [7, 5, 4]  # p=1 rejected and = native; p=2 rejected, native = served; p=3 accepted
    assert count(seq, 1, first, nat) == (2, 1, 1, 3, 1), count(seq, 1, first, nat)
    assert count(seq, 1, [2, 3, 4], nat) == (0, 0, 0, 3, 1)
    assert band(0.1499) == "stop" and band(0.15) == "operator decides" and band(0.2499) == "operator decides"
    assert band(0.25) == "continue"
    p = pooled([(1, 4), (3, 4)])
    assert abs(p[0] - 0.5) < 1e-12
    print("selftest ok")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        selftest()
    else:
        {"drafts": drafts, "native": native, "report": report}[mode](args(sys.argv[2:]))
