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
"""Offline replay of speculative SAMPLING for Inkling 2 Mini, head and DFlash2, on the served model's taps.

    uv run spec_sampling_replay.py replay --gen gen.json --taps taps.f32 --dflash <dir> --mask mask_emb.f32 \
        --mtp mtp.safetensors --config <native config.json> --head unembed.f32 --work <dir> [--threads 4]
    uv run spec_sampling_replay.py shuffled <same as replay> --ids a,b,c --out c3.json
    uv run spec_sampling_replay.py report --gen gen.json --work <dir> --out report.json [--brut <dir>]
    uv run spec_sampling_replay.py selftest

Prereg: proofs/preregistration-inkling-spec-sampling-replay-2026-12-13.md.

The dependency block is the one of `dflash2_replay.py`, so the same `uv` environment runs both; this script needs only
torch and numpy.

Estimator. For an anchor P (a generated position) and a depth s = 1..7 with P + s inside the generation, the
acceptance probability of speculative sampling is beta_s(P, T) = sum_x min(p_T(x), q_T(x)) (Leviathan et al.: accept
x ~ q with probability min(1, p/q); the chance of acceptance is the overlap). p_T is the target's distribution at row
P + s - 1: softmax(30 tanh(z / 30) / T), z the final normed state (taps, fourth slot) times the served output table,
as `Inkling::head_rows` softcaps it. q_T is the drafter's at depth s, conditioned on the greedy tokens up to P + s - 1
(teacher forcing). At T = 0 the limit is used: 1 if the drafter's argmax equals the recorded token, else 0.

Arms (q):
  head      softmax(30 tanh(z_s / 30) / T) over the full vocabulary, z_s the head's logits at depth s (proper q)
  head_pm   point mass on the head's argmax: beta = p_T(x) (lossless with the residual p minus x)
  df        DFlash2's selector: softmax(score / T) over its 16 candidates, score = 30 tanh((raw + bilinear) / 30)
            (`after_correction`), predecessor = the previous greedy token (proper q)
  df_pm     point mass on the selector's argmax
  df_rows   DFlash2's raw rows, softmax(30 tanh(z / 30) / T) over the full vocabulary, no selector

`report` turns the betas into tokens a pass by the chain model's forward recursion (`expected_walk`), which at
T = 0 is exactly `drafter_replay.walk`.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dflash2_replay as D2  # noqa: E402
import drafter_replay as DR  # noqa: E402

H = 2304
NTAP = 5
K = 7
CAP = 30.0
TEMPS = [0.0, 0.6, 0.8, 1.0]
ARMS = ["head", "head_pm", "df", "df_pm", "df_rows"]
USAGES = ["reasoning", "code", "chat"]


def args(argv):
    return dict(zip([s.lstrip("-") for s in argv[0::2]], argv[1::2]))


def cap(z):
    import torch

    return torch.tanh(z / CAP) * CAP


def overlap(lp, lq):
    """sum_x min(p, q) from log-probabilities over the last axis."""
    import torch

    return torch.exp(torch.minimum(lp, lq)).sum(-1)


# ---------------------------------------------------------------- the estimator


def expected_walk(beta, K):
    """Chain model of a K-draft walk over one generation. `beta [N, >=K]`: anchor i (position p0 + i), depth s
    acceptance probability at [i, s - 1]; depths past the end are ignored. Returns (expected tokens, expected passes).
    With beta in {0, 1} this is `drafter_replay.walk`: tokens = N, passes = the walk's."""
    N = beta.shape[0]
    pi = np.zeros(N + K + 2)
    pi[0] = 1.0
    tokens = passes = 0.0
    for i in range(N):
        w = pi[i]
        if w == 0.0:
            continue
        passes += w
        m = min(K, N - 1 - i)
        surv = 1.0
        for a in range(m + 1):
            pa = surv * (1.0 - beta[i, a]) if a < m else surv
            tokens += w * pa * (a + 1)
            pi[i + a + 1] += w * pa
            if a < m:
                surv *= beta[i, a]
    return tokens, passes


def depth_sums(beta, K=K):
    """Per depth s: (sum over anchors of prod_{j<s} beta_j, of prod_{j<=s} beta_j), anchors with depth s inside."""
    N = beta.shape[0]
    reach, acc = np.zeros(K), np.zeros(K)
    for s in range(K):
        idx = N - 1 - np.arange(N) >= s + 1
        if not idx.any():
            continue
        b = beta[idx, : s + 1]
        prev = np.prod(b[:, :s], axis=1) if s else np.ones(b.shape[0])
        reach[s] += prev.sum()
        acc[s] += (prev * b[:, s]).sum()
    return reach, acc


def anchor_mean(beta, K=K):
    """1 + sum_s prod_{j<=s} beta_j averaged over anchors (a full K drafts inside the generation)."""
    N = beta.shape[0]
    idx = N - 1 - np.arange(N) >= K
    b = beta[idx, :K]
    return float((1 + np.cumprod(b, axis=1).sum(1)).sum()), int(idx.sum())


# ---------------------------------------------------------------- the replay


def target_logprobs(table, tp, p0, n):
    """Capped target logits of rows p0..n-2 (row r predicts token r + 1): `[n - 1 - p0, V]`."""
    import torch

    out = []
    for c0 in range(p0, n - 1, 64):
        out.append(cap(tp[c0 : min(c0 + 64, n - 1), 3] @ table.T))
    return torch.cat(out)


def gen_betas(head, df, tp, seq, p0, table, ctx_perm=None, depth1_only=False, log=None):
    """Betas of every arm for one generation: dict arm -> [N, K, len(TEMPS)] (NaN past the end); plus C0, C2 facts."""
    import torch

    n = len(seq)
    N = n - p0
    seq_t = torch.tensor(seq)
    zt = target_logprobs(table, tp, p0, n)  # [n - 1 - p0, V]
    rec = seq_t[p0 + 1 : n]
    c0 = {"positions": int(zt.shape[0]), "argmax_equal": int((zt.argmax(-1) == rec).sum())}
    top2 = torch.topk(zt, 2, dim=-1)
    gap = top2.values[:, 0] - top2.values[:, 1]
    bad = (zt.argmax(-1) != rec).nonzero()[:, 0].tolist()
    c0["mismatch"] = [{"row": p0 + r, "top2_gap": float(gap[r]),
                       "recorded_minus_top": float(zt[r, rec[r]] - top2.values[r, 0])} for r in bad]
    lps = {T: torch.log_softmax(zt / T, dim=-1) for T in TEMPS if T > 0}
    c2 = {str(T): float((torch.exp(torch.minimum(lp, lp)).sum(-1) - 1).abs().max()) for T, lp in lps.items()}
    del zt
    taps_ctx = tp if ctx_perm is None else torch.cat([tp[ctx_perm, :4], tp[:, 4:]], dim=1)
    nd = 1 if depth1_only else K
    out = {a: np.full((N, K, len(TEMPS)), np.nan, np.float32) for a in ARMS}
    greedy = {"head": np.full((N, K), -1, np.int64), "df": np.full((N, K), -1, np.int64)}
    hctx = head.context(taps_ctx[:, :4])
    dctx = df.context(taps_ctx[:, :4])
    pred = df.w["candidate_selector.predecessor_codebook"]
    succ = df.w["candidate_selector.successor_codebook"]
    anchors = list(range(p0, n))
    CH = 16
    for c0i in range(0, N, CH):
        an_l = anchors[c0i : c0i + CH]
        an = torch.tensor(an_l)
        A = len(an_l)
        at = seq_t[an]
        # teacher-forced predecessor for depth s (1-based): seq[P + s - 1], clipped at the end
        prev_tf = torch.stack([seq_t[torch.clamp(an + s - 1, max=n - 1)] for s in range(1, K + 1)], dim=1)
        valid = torch.stack([an + s <= n - 1 for s in range(1, K + 1)], dim=1)  # [A, K]
        truth = torch.stack([seq_t[torch.clamp(an + s, max=n - 1)] for s in range(1, K + 1)], dim=1)
        rows = torch.stack([torch.clamp(an + s - 1 - p0, max=n - 2 - p0) for s in range(1, K + 1)], dim=1)
        # ---- head, teacher forced
        hb = head.blocks(hctx, an, tp[an, 4])
        f_rnn = head.mix(taps_ctx[an - 1, :4], head.nl, "markov_head.dflare_norm.weight")
        state = torch.zeros(A, head.rank)
        # ---- DFlash2 rows
        db = df.blocks(dctx, an, tp[an, 4])[:, 1:]
        hp = df.lin(db, "candidate_selector.hidden_projection.weight")
        for s in range(1, nd + 1):
            prev = prev_tf[:, s - 1]
            inp = torch.cat([state, head.w["markov_head.markov_w1.weight"][prev], hb[:, s], f_rnn], dim=-1)
            proj = head.lin(inp, "markov_head.rnn_proj.weight") + head.w["markov_head.rnn_proj.bias"]
            g, c, o = proj.split(head.rank, dim=-1)
            gate = torch.sigmoid(g)
            state = gate * state + (1 - gate) * torch.tanh(c)
            delta = head.lin(torch.tanh(o), "markov_head.hidden_out.weight") + head.w["markov_head.hidden_out.bias"]
            zh = cap((hb[:, s] + delta) @ table.T)  # [A, V]
            xh = zh.argmax(-1)
            raw = db[:, s - 1] @ table.T  # [A, V], before any softcap
            unary, cand = torch.topk(raw, df.topk, dim=-1)
            score = cap(unary + torch.einsum("ar,akr->ak", pred[prev] * hp[:, s - 1], succ[cand]))
            xd = cand.gather(-1, score.argmax(-1, keepdim=True))[:, 0]
            zr = cap(raw)
            v = valid[:, s - 1].numpy()
            tr = truth[:, s - 1]
            greedy["head"][c0i : c0i + A, s - 1] = np.where(v, xh.numpy(), -1)
            greedy["df"][c0i : c0i + A, s - 1] = np.where(v, xd.numpy(), -1)
            for ti, T in enumerate(TEMPS):
                if T == 0:
                    vals = {"head": (xh == tr), "head_pm": (xh == tr), "df": (xd == tr), "df_pm": (xd == tr),
                            "df_rows": (zr.argmax(-1) == tr)}
                    vals = {k: x.float() for k, x in vals.items()}
                else:
                    lp = lps[T][rows[:, s - 1]]  # [A, V]
                    lqd = torch.log_softmax(score / T, dim=-1)
                    vals = {
                        "head": overlap(lp, torch.log_softmax(zh / T, dim=-1)),
                        "head_pm": torch.exp(lp.gather(-1, xh[:, None])[:, 0]),
                        "df": torch.exp(torch.minimum(lp.gather(-1, cand), lqd)).sum(-1),
                        "df_pm": torch.exp(lp.gather(-1, xd[:, None])[:, 0]),
                        "df_rows": overlap(lp, torch.log_softmax(zr / T, dim=-1)),
                    }
                for k, x in vals.items():
                    out[k][c0i : c0i + A, s - 1, ti] = np.where(v, x.numpy(), np.nan)
        if log is not None and c0i % 128 == 0:
            print(f"    anchors {c0i + A}/{N}", flush=True)
    return out, greedy, c0, c2


def load(a):
    import torch

    torch.set_num_threads(int(a.get("threads", 4)))
    g = json.load(open(a["gen"]))
    taps = np.memmap(a["taps"], dtype=np.float32, mode="r").reshape(-1, NTAP, H)
    head = DR.Drafter(a["mtp"], a["config"], a["head"], "cpu")
    df = D2.DFlash2(a["dflash"], None, "cpu", a["mask"])
    df.head = head.head
    return g, taps, head, df


def replay(a):
    import torch

    g, taps, head, df = load(a)
    os.makedirs(a["work"], exist_ok=True)
    t0 = time.time()
    for gen in g["generations"]:
        path = os.path.join(a["work"], f"{gen['id']}.npz")
        if os.path.exists(path):
            print(f"{gen['id']}: done already", flush=True)
            continue
        r0, r1 = gen["tap_rows"]
        seq = list(gen["prompt_ids"]) + list(gen["ids"])
        assert r1 - r0 == len(seq)
        p0 = len(gen["prompt_ids"])
        tp = torch.from_numpy(np.array(taps[r0:r1]))
        t1 = time.time()
        with torch.no_grad():
            out, greedy, c0, c2 = gen_betas(head, df, tp, seq, p0, head.head, log=True)
        np.savez(path, **{k: v for k, v in out.items()}, greedy_head=greedy["head"], greedy_df=greedy["df"],
                 meta=np.frombuffer(json.dumps({"id": gen["id"], "kind": gen["kind"], "p0": p0, "n": len(seq),
                                                "c0": c0, "c2": c2}).encode(), dtype=np.uint8))
        b1 = {k: float(np.nanmean(v[:, 0, 3])) for k, v in out.items()}
        print(f"{gen['kind']} {gen['id']}: C0 {c0['argmax_equal']}/{c0['positions']}, beta1 at T=1 "
              + " ".join(f"{k} {x:.3f}" for k, x in b1.items())
              + f"; {time.time() - t1:.0f} s, total {time.time() - t0:.0f} s", flush=True)


def shuffled(a):
    """C3: depth-1 overlap at T = 1 with the context taps in a random order of positions (seed 0), against the
    correct wiring, on the generations `ids`."""
    import torch

    g, taps, head, df = load(a)
    res = {}
    for gid in a["ids"].split(","):
        gen = next(x for x in g["generations"] if x["id"] == gid)
        r0, r1 = gen["tap_rows"]
        seq = list(gen["prompt_ids"]) + list(gen["ids"])
        p0 = len(gen["prompt_ids"])
        tp = torch.from_numpy(np.array(taps[r0:r1]))
        perm = torch.from_numpy(np.random.default_rng(0).permutation(len(seq)))
        with torch.no_grad():
            arms = {}
            for name, pm in (("correct", None), ("shuffled", perm)):
                out, _, _, _ = gen_betas(head, df, tp, seq, p0, head.head, ctx_perm=pm, depth1_only=True)
                arms[name] = {k: float(np.nanmean(v[:, 0, 3])) for k, v in out.items()}
        res[gid] = arms
        print(gid, json.dumps(arms), flush=True)
    ok = all(r["shuffled"][k] <= 0.5 * r["correct"][k] for r in res.values() for k in ("head", "df"))
    json.dump({"pass": ok, "T": 1.0, "depth": 1, "rows": res}, open(a["out"], "w"), indent=1)
    print("C3", "PASS" if ok else "FAIL")


# ---------------------------------------------------------------- the report

GREEDY_L7 = {"head": {"reasoning": 3.616, "code": 3.140, "chat": 2.194},
             "df": {"reasoning": 4.779, "code": 4.329, "chat": 3.039}}
R_ROWS = {2: 1.43, 4: 1.74, 6: 2.05, 8: 2.35}


def r_rows(rows):
    if rows in R_ROWS:
        return R_ROWS[rows]
    return (R_ROWS[rows - 1] + R_ROWS[rows + 1]) / 2


def toks(L, Kd, d_ms):
    """The DFlash2 journal's formula, *estimated*: tok/s = 72 L / (R(K + 1 rows) + d / 13.9 ms)."""
    return 72 * L / (r_rows(Kd + 1) + d_ms / 13.9)


def d_head(Kd):
    return 2.5 + 0.615 * (Kd - 1)


def report(a):
    g = json.load(open(a["gen"]))
    boot = int(a.get("boot", 2000))
    rows = []
    for gen in g["generations"]:
        z = np.load(os.path.join(a["work"], f"{gen['id']}.npz"))
        meta = json.loads(bytes(z["meta"]).decode())
        rows.append({"meta": meta, **{k: z[k] for k in ARMS}})
    out = {"C0": {}, "C2": {}, "usage": {}}
    pos = sum(r["meta"]["c0"]["positions"] for r in rows)
    eq = sum(r["meta"]["c0"]["argmax_equal"] for r in rows)
    out["C0"] = {"positions": pos, "argmax_equal": eq, "share": eq / pos, "pass": eq / pos >= 0.99,
                 "mismatch": {r["meta"]["id"]: r["meta"]["c0"]["mismatch"] for r in rows if r["meta"]["c0"]["mismatch"]}}
    c2max = max(v for r in rows for v in r["meta"]["c2"].values())
    ones_ok = all(expected_walk(np.ones((r["meta"]["n"] - r["meta"]["p0"], K)), K)
                  == DR.walk({p: list(range(p + 1, p + 1 + K)) for p in range(r["meta"]["p0"], r["meta"]["n"])},
                             list(range(r["meta"]["n"])), r["meta"]["p0"], K) for r in rows)
    out["C2"] = {"max_abs_sum_min_p_p_minus_1": c2max, "ones_equal_perfect_walk": ones_ok,
                 "pass": c2max <= 1e-5 and ones_ok}
    # per generation: expected (tokens, passes) for every arm, T, K
    for r in rows:
        r["walk"] = {arm: {ti: {Kd: expected_walk(np.nan_to_num(r[arm][:, :, ti], nan=0.0), Kd)
                                for Kd in range(1, K + 1)} for ti in range(len(TEMPS))} for arm in ARMS}
    c1 = {}
    for u in USAGES:
        mine = [r for r in rows if r["meta"]["kind"] == u]
        s = {"generations": len(mine), "arms": {}}
        for arm in ARMS:
            sa = {}
            for ti, T in enumerate(TEMPS):
                L = {Kd: DR.pooled_ci([r["walk"][arm][ti][Kd] for r in mine], boot, 0) for Kd in range(1, K + 1)}
                reach = sum(depth_sums(np.nan_to_num(r[arm][:, :, ti]))[0] for r in mine)
                acc = sum(depth_sums(np.nan_to_num(r[arm][:, :, ti]))[1] for r in mine)
                am = [anchor_mean(np.nan_to_num(r[arm][:, :, ti])) for r in mine]
                # paired ratio to T = 0, bootstrap over generations
                num = np.array([r["walk"][arm][ti][K] for r in mine])
                den = np.array([r["walk"][arm][0][K] for r in mine])
                pt = (num[:, 0].sum() / num[:, 1].sum()) / (den[:, 0].sum() / den[:, 1].sum())
                idx = np.random.default_rng(0).integers(0, len(mine), size=(boot, len(mine)))
                b = (num[idx, 0].sum(1) / num[idx, 1].sum(1)) / (den[idx, 0].sum(1) / den[idx, 1].sum(1))
                sa[str(T)] = {"L": {str(Kd): list(v) for Kd, v in L.items()},
                              "first_token": float(acc[0] / reach[0]),
                              "depth_accept": (acc / np.maximum(reach, 1e-12)).tolist(),
                              "anchor_mean_L7": sum(x[0] for x in am) / sum(x[1] for x in am),
                              "ratio_to_T0": [float(pt), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]}
            s["arms"][arm] = sa
        # DFlash2 selector over head, paired, per T
        s["df_over_head"] = {}
        for ti, T in enumerate(TEMPS):
            hn = np.array([r["walk"]["head"][ti][K] for r in mine])
            dn = np.array([r["walk"]["df"][ti][K] for r in mine])
            pt = (dn[:, 0].sum() / dn[:, 1].sum()) / (hn[:, 0].sum() / hn[:, 1].sum())
            idx = np.random.default_rng(0).integers(0, len(mine), size=(boot, len(mine)))
            b = (dn[idx, 0].sum(1) / dn[idx, 1].sum(1)) / (hn[idx, 0].sum(1) / hn[idx, 1].sum(1))
            s["df_over_head"][str(T)] = [float(pt), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
        out["usage"][u] = s
        for drafter in ("head", "df"):
            got = s["arms"][drafter]["0.0"]["L"]["7"][0]
            c1[f"{drafter}/{u}"] = {"replay": got, "greedy_journal": GREEDY_L7[drafter][u],
                                    "pass": abs(got - GREEDY_L7[drafter][u]) <= 0.005}
    out["C1"] = {"pass": all(v["pass"] for v in c1.values()), "rows": c1}
    # decision
    best = max(out["usage"]["reasoning"]["arms"][arm]["1.0"]["L"]["7"][0] for arm in ("head", "df"))
    best_arm = max(("head", "df"), key=lambda arm: out["usage"]["reasoning"]["arms"][arm]["1.0"]["L"]["7"][0])
    lo = out["usage"]["reasoning"]["arms"][best_arm]["1.0"]["L"]["7"][1]
    controls = out["C0"]["pass"] and out["C1"]["pass"] and out["C2"]["pass"]
    out["decision"] = {"best_arm": best_arm, "L7_reasoning_T1": best, "ci_low": lo,
                       "verdict": ("BUILD" + (" (fragile)" if lo < 2.0 else "")) if best >= 2.0 else "NOT NOW",
                       "controls_C0_C1_C2": controls}
    # estimated tok/s, L40S, the DFlash2 journal's formula
    est = {}
    for u in USAGES:
        for ti, T in enumerate(TEMPS):
            for arm, d_fn in (("head", d_head), ("head_pm", d_head), ("df", lambda k: 3.8), ("df_pm", lambda k: 3.8)):
                Ls = {Kd: out["usage"][u]["arms"][arm][str(T)]["L"][str(Kd)][0] for Kd in range(1, K + 1)}
                k7 = toks(Ls[7], 7, d_fn(7))
                kb = max(range(1, K + 1), key=lambda k: toks(Ls[k], k, d_fn(k)))
                est[f"{u}/{T}/{arm}"] = {"K7": k7, "bestK": kb, "best": toks(Ls[kb], kb, d_fn(kb))}
                if arm == "df":
                    est[f"{u}/{T}/{arm}"]["K7_d6.19"] = toks(Ls[7], 7, 6.19)
    out["estimated_toks_L40S"] = est
    json.dump(out, open(a["out"], "w"), indent=1)
    lines = [f"C0 argmax equal {eq}/{pos} = {eq / pos:.4f} {'PASS' if out['C0']['pass'] else 'FAIL'}",
             f"C1 {'PASS' if out['C1']['pass'] else 'FAIL'} "
             + " ".join(f"{k} {v['replay']:.3f}/{v['greedy_journal']:.3f}" for k, v in c1.items()),
             f"C2 {'PASS' if out['C2']['pass'] else 'FAIL'} max|sum min(p,p) - 1| {c2max:.2e}, ones = perfect walk {ones_ok}",
             f"DECISION {json.dumps(out['decision'])}"]
    for u in USAGES:
        s = out["usage"][u]
        for arm in ARMS:
            for T in TEMPS:
                x = s["arms"][arm][str(T)]
                L7 = x["L"]["7"]
                lines.append(f"{u:9s} {arm:8s} T={T:.1f} L7 {L7[0]:.3f} [{L7[1]:.3f}, {L7[2]:.3f}]  /T0 "
                             f"{x['ratio_to_T0'][0]:.3f} [{x['ratio_to_T0'][1]:.3f}, {x['ratio_to_T0'][2]:.3f}]  "
                             f"first {x['first_token']:.3f}  depth " + " ".join(f"{d:.3f}" for d in x["depth_accept"])
                             + "  L1..7 " + " ".join(f"{x['L'][str(k)][0]:.3f}" for k in range(1, K + 1))
                             + f"  anchor-mean {x['anchor_mean_L7']:.3f}")
        lines.append(f"{u:9s} df/head " + " ".join(f"T={T}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
                                                   for T, v in s["df_over_head"].items()))
    for k, v in est.items():
        lines.append(f"est {k:24s} K7 {v['K7']:.1f}  best {v['best']:.1f} (K={v['bestK']})"
                     + (f"  K7 d=6.19 {v['K7_d6.19']:.1f}" if "K7_d6.19" in v else ""))
    open(a["out"].replace(".json", ".txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if "brut" in a:
        # the betas, float16, one file per arm (each well under 1 MiB)
        for arm in ARMS:
            np.savez_compressed(os.path.join(a["brut"], f"betas-{arm}.npz"),
                                **{r["meta"]["id"]: r[arm].astype(np.float16) for r in rows})


# ---------------------------------------------------------------- selftest


def selftest():
    import torch

    rng = np.random.default_rng(1)
    # 1. the recursion with 0/1 betas is drafter_replay.walk
    for trial in range(200):
        n, p0 = int(rng.integers(3, 40)), int(rng.integers(0, 3))
        seq = [int(x) for x in rng.integers(0, 3, n)]
        drafts = {P: [int(x) for x in rng.integers(0, 3, K)] for P in range(p0, n)}
        beta = np.zeros((n - p0, K))
        for i, P in enumerate(range(p0, n)):
            for s in range(K):
                if P + 1 + s < n:
                    beta[i, s] = float(drafts[P][s] == seq[P + 1 + s])
        for Kd in (1, 3, 7):
            assert expected_walk(beta, Kd) == DR.walk(drafts, seq, p0, Kd), (trial, Kd)
    # 2. the recursion matches a Monte Carlo of the chain with fractional betas
    beta = rng.uniform(0.3, 0.95, (30, K))
    tok, pas = expected_walk(beta, K)
    sims = []
    for _ in range(20000):
        i, t, p = 0, 0, 0
        while i < 30:
            m = min(K, 30 - 1 - i)
            a = 0
            while a < m and rng.random() < beta[i, a]:
                a += 1
            t += a + 1
            p += 1
            i += a + 1
        sims.append((t, p))
    mc = np.mean([s[1] for s in sims])
    assert abs(mc - pas) / pas < 0.01, (mc, pas)
    # 3. rejection sampling with q is lossless and accepts with probability sum min(p, q)
    V = 6
    p = torch.softmax(torch.randn(V), 0)
    q = torch.softmax(torch.randn(V), 0)
    g = torch.Generator().manual_seed(0)
    n_draw = 200000
    x = torch.multinomial(q, n_draw, replacement=True, generator=g)
    u = torch.rand(n_draw, generator=g)
    acc = u < torch.clamp(p[x] / q[x], max=1)
    res = torch.clamp(p - q, min=0)
    res = res / res.sum()
    y = torch.where(acc, x, torch.multinomial(res, n_draw, replacement=True, generator=g))
    freq = torch.bincount(y, minlength=V).double() / n_draw
    chi2 = float(((freq - p.double()) ** 2 / p.double()).sum() * n_draw)
    assert chi2 < 20.5, chi2  # 5 degrees of freedom, p = 0.001
    assert abs(acc.double().mean() - torch.minimum(p, q).sum()) < 0.005
    # 4. the point mass is lossless too: accept x with probability p(x), else draw from p without x
    xpm = 2
    acc = u < p[xpm]
    rest = p.clone()
    rest[xpm] = 0
    rest = rest / rest.sum()
    y = torch.where(acc, torch.full_like(x, xpm), torch.multinomial(rest, n_draw, replacement=True, generator=g))
    freq = torch.bincount(y, minlength=V).double() / n_draw
    chi2 = float(((freq - p.double()) ** 2 / p.double()).sum() * n_draw)
    assert chi2 < 20.5, chi2
    # 5. overlap from log-probabilities, and of a distribution with itself
    lp, lq = torch.log(p), torch.log(q)
    assert abs(float(overlap(lp, lq)) - float(torch.minimum(p, q).sum())) < 1e-6
    assert abs(float(overlap(lp, lp)) - 1) < 1e-6
    # 6. depth sums on a hand case: four anchors, three depths inside for the first
    b = np.array([[1.0, 0.5, 0.5] + [0] * 4, [0.5] + [0] * 6, [0] * 7, [0] * 7])
    reach, acc = depth_sums(b)
    assert reach[0] == 3 and acc[0] == 1.5 and reach[1] == 1.5 and acc[1] == 0.5 and reach[2] == 0.5, (reach, acc)
    print("selftest ok")


if __name__ == "__main__":
    mode = sys.argv[1]
    kv = args(sys.argv[2:])
    {"replay": lambda: replay(kv), "shuffled": lambda: shuffled(kv), "report": lambda: report(kv),
     "selftest": selftest}[mode]()
