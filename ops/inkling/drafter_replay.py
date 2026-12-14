"""Offline replay of Inkling 2 Mini's block drafter (`mtp.safetensors`) on the taps of the served model.

    python3 -I drafter_replay.py replay --gen gen.json --taps taps.f32 --mtp mtp.safetensors --config config.json \
        --head unembed.f32 --out accept.json [--device mps] [--boot 2000]
    python3 -I drafter_replay.py cost --mtp mtp.safetensors --config config.json --head unembed.f32 --out cost.json \
        [--ctx 500,4000] [--rounds 7]
    python3 -I drafter_replay.py selftest

The drafter, as `mtp_config` describes it (3 layers, a block of 8, a rank-256 recurrent head): for an anchor token at
position P (the token the target model just chose), it reads the four taps of every committed position 0..P-1 (the
inputs of layer visits 5, 23 and 41 and the final normed state), mixed per layer by softmax(fuse_weight) and
projected to a context key and value per layer. The block [embed(anchor), mask x 7] at positions P..P+7 runs through
the 3 layers, attending bidirectionally to the context and to itself. The recurrent head then walks s = 1..K: from
its state, the previous token's row of `markov_w1`, the block's row s and the mix of the last committed taps, it
adds a correction to row s, and the served output table's argmax is draft token s.

The structure follows the read of the checkpoint's tensors and of one public port (MIT,
`ShinMegamiBoson/lookatmyquant` `runtime_mlx/inkling/drafter.py` at ae0ca83e, read, never run). Arithmetic in f32 on
the BF16 weights; the anchor's embedding is the served model's own normed int4 row (taps file, fifth slot); the
head is the served int4 g64 output table decoded to f32 (`inkverify head`).

Acceptance is greedy and lossless: a draft token counts while it equals the token the served model generated at
that position. `walk` follows the passes a chain of K drafts would make (accept a, emit a + 1, the next anchor is
the token after); `anchors` averages over every generated position as an anchor.
"""
import json
import math
import struct
import sys
import time

import numpy as np

H = 2304
NTAP = 5


def load_safetensors(path, names=None):
    import torch

    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            if k == "__metadata__" or (names is not None and k not in names):
                continue
            assert v["dtype"] == "BF16", (k, v["dtype"])
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = np.frombuffer(f.read(b - a), dtype=np.uint16).astype(np.uint32) << 16
            out[k] = torch.from_numpy(raw.view(np.float32).reshape(v["shape"]).copy())
    return out


def rms(x, w, eps=1e-6):
    import torch

    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, pos, theta):
    """`x [..., T, heads, 128]` at positions `pos [T]`, the half-split rotation (mx.fast.rope traditional=False)."""
    import torch

    d = x.shape[-1]
    half = d // 2
    inv = torch.exp(-math.log(theta) * torch.arange(0, half, dtype=torch.float32, device=x.device) / half)
    fr = pos.to(torch.float32)[:, None] * inv[None, :]
    c, s = torch.cos(fr)[:, None, :], torch.sin(fr)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class Drafter:
    def __init__(self, mtp, config, head, device):
        import torch

        cfg = json.load(open(config))
        mc = cfg["mtp_config"]
        self.dev = torch.device(device)
        self.nl = mc["num_hidden_layers"]
        self.nh, self.nkv, self.hd = mc["num_attention_heads"], mc["num_key_value_heads"], mc["head_dim"]
        self.theta = mc["rope_theta"]
        self.local = set(mc["local_layer_ids"])
        self.window = mc["sliding_window_size"]
        self.block = mc["block_size"]
        self.rank = mc["markov_rank"]
        self.eps = mc["rms_norm_eps"]
        assert mc["target_layer_ids"] == [5, 23, 41, 48], mc["target_layer_ids"]
        w = {k: v.to(self.dev) for k, v in load_safetensors(mtp).items()}
        self.w = w
        self.alpha = torch.softmax(w["fuse_weight"], dim=-1)  # [4 mixes, 4 taps]
        self.head = None
        if head is not None:
            vocab = None
            raw = np.memmap(head, dtype=np.float32, mode="r")
            vocab = raw.size // H
            self.head = torch.from_numpy(np.array(raw).reshape(vocab, H)).to(self.dev)

    def lin(self, x, name):
        return x @ self.w[name].T

    def mix(self, taps, i, norm):
        """`taps [T, 4, H]` mixed by row `i` of the fuse weights, then the RMS norm `norm`."""
        m = (taps * self.alpha[i][None, :, None]).sum(1)
        return rms(m, self.w[norm], self.eps)

    def context(self, taps):
        """Per layer, the context keys `[T, kv, 128]` (normed, rotated at 0..T-1) and values."""
        import torch

        T = taps.shape[0]
        pos = torch.arange(T, device=self.dev)
        out = []
        for i in range(self.nl):
            p = f"layers.{i}."
            c = self.mix(taps, i, p + "dflare_norm.weight")
            k = self.lin(c, p + "self_attn.k_proj_ctx.weight").reshape(T, self.nkv, self.hd)
            v = self.lin(c, p + "self_attn.v_proj_ctx.weight").reshape(T, self.nkv, self.hd)
            k = rope(rms(k, self.w[p + "self_attn.k_norm_ctx.weight"], self.eps), pos, self.theta)
            out.append((k, v))
        return out

    def blocks(self, ctx, anchors, anchor_emb):
        """The 3 layers on the blocks of the anchors `anchors [A]` (positions), `anchor_emb [A, H]`; `[A, 8, H]`."""
        import torch

        A, B = anchors.shape[0], self.block
        h = torch.cat([anchor_emb[:, None, :], self.w["mask_embed"][None, None, :].expand(A, B - 1, H)], dim=1)
        qpos = anchors[:, None] + torch.arange(B, device=self.dev)[None, :]  # [A, B]
        rep = self.nh // self.nkv
        for i in range(self.nl):
            p = f"layers.{i}."
            k_ctx, v_ctx = ctx[i]
            T = k_ctx.shape[0]
            res = h
            xn = rms(h, self.w[p + "input_layernorm.weight"], self.eps)
            q = self.lin(xn, p + "self_attn.q_proj.weight").reshape(A, B, self.nh, self.hd)
            k = self.lin(xn, p + "self_attn.k_proj.weight").reshape(A, B, self.nkv, self.hd)
            v = self.lin(xn, p + "self_attn.v_proj.weight").reshape(A, B, self.nkv, self.hd)
            q = rms(q, self.w[p + "self_attn.q_norm.weight"], self.eps)
            k = rms(k, self.w[p + "self_attn.k_norm.weight"], self.eps)
            q = torch.stack([rope(q[a], qpos[a], self.theta) for a in range(A)])
            k = torch.stack([rope(k[a], qpos[a], self.theta) for a in range(A)])
            # scores against the context [A, heads, B, T] and the block [A, heads, B, B]
            qh = q.permute(0, 2, 1, 3)  # [A, nh, B, hd]
            kc = k_ctx.permute(1, 0, 2).repeat_interleave(rep, 0)  # [nh, T, hd]
            vc = v_ctx.permute(1, 0, 2).repeat_interleave(rep, 0)
            s_ctx = torch.einsum("ahbd,htd->ahbt", qh, kc)
            tpos = torch.arange(T, device=self.dev)
            lo = (anchors - self.window).clamp(min=0) if i in self.local else torch.zeros_like(anchors)
            visible = (tpos[None, :] < anchors[:, None]) & (tpos[None, :] >= lo[:, None])  # [A, T]
            s_ctx = s_ctx.masked_fill(~visible[:, None, None, :], float("-inf"))
            kb = k.permute(0, 2, 1, 3).repeat_interleave(rep, 1)  # [A, nh, B, hd]
            vb = v.permute(0, 2, 1, 3).repeat_interleave(rep, 1)
            s_blk = qh @ kb.transpose(-1, -2)
            s = torch.cat([s_ctx, s_blk], dim=-1) * self.hd ** -0.5
            pr = torch.softmax(s, dim=-1)
            o = torch.einsum("ahbt,htd->ahbd", pr[..., :T], vc) + pr[..., T:] @ vb
            o = o.permute(0, 2, 1, 3).reshape(A, B, self.nh * self.hd)
            h = res + self.lin(o, p + "self_attn.o_proj.weight")
            res = h
            mn = rms(h, self.w[p + "post_attention_layernorm.weight"], self.eps)
            g = self.lin(mn, p + "mlp.gate_proj.weight")
            u = self.lin(mn, p + "mlp.up_proj.weight")
            h = res + self.lin(torch.nn.functional.silu(g) * u, p + "mlp.down_proj.weight")
        return rms(h, self.w["norm.weight"], self.eps)

    def drafts(self, hb, f_rnn, anchor_tok, K):
        """The recurrent head over s = 1..K: `hb [A, 8, H]`, `f_rnn [A, H]`, `anchor_tok [A]`; tokens `[A, K]`."""
        import torch

        A = hb.shape[0]
        state = torch.zeros(A, self.rank, device=self.dev)
        prev = anchor_tok
        out = []
        for s in range(1, K + 1):
            inp = torch.cat([state, self.w["markov_head.markov_w1.weight"][prev], hb[:, s], f_rnn], dim=-1)
            proj = self.lin(inp, "markov_head.rnn_proj.weight") + self.w["markov_head.rnn_proj.bias"]
            g, c, o = proj.split(self.rank, dim=-1)
            gate = torch.sigmoid(g)
            state = gate * state + (1 - gate) * torch.tanh(c)
            delta = self.lin(torch.tanh(o), "markov_head.hidden_out.weight") + self.w["markov_head.hidden_out.bias"]
            tok = torch.argmax((hb[:, s] + delta) @ self.head.T, dim=-1)
            out.append(tok)
            prev = tok
        return torch.stack(out, dim=1)


def accepted(drafts, truth):
    """Leading draft tokens equal to the truth; `truth` may be shorter (end of the generation)."""
    a = 0
    for d, t in zip(drafts, truth):
        if d != t:
            break
        a += 1
    return a


def walk(drafts_by_pos, seq, p0, K):
    """Passes of a chain of K drafts from anchor p0 to the end of `seq`: (tokens emitted, passes)."""
    P, tokens, passes = p0, 0, 0
    while P < len(seq):
        a = accepted(drafts_by_pos[P][:K], seq[P + 1 : P + 1 + K])
        tokens += a + 1
        passes += 1
        P += a + 1
    return tokens, passes


def pooled_ci(pairs, boot, seed):
    """Pooled ratio sum(num) / sum(den) with a percentile bootstrap 95 % interval over the pairs."""
    num = np.array([p[0] for p in pairs], dtype=float)
    den = np.array([p[1] for p in pairs], dtype=float)
    point = num.sum() / den.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pairs), size=(boot, len(pairs)))
    b = num[idx].sum(1) / den[idx].sum(1)
    return float(point), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def replay(a):
    import torch

    g = json.load(open(a["gen"]))
    taps = np.memmap(a["taps"], dtype=np.float32, mode="r").reshape(-1, NTAP, H)
    dr = Drafter(a["mtp"], a["config"], a["head"], a.get("device", "mps"))
    KMAX = dr.block - 1
    rows = []
    t0 = time.time()
    for gi, gen in enumerate(g["generations"]):
        r0, r1 = gen["tap_rows"]
        seq = list(gen["prompt_ids"]) + list(gen["ids"])
        assert r1 - r0 == len(seq), (gen["id"], r1 - r0, len(seq))
        p0 = len(gen["prompt_ids"])
        tp = torch.from_numpy(np.array(taps[r0:r1])).to(dr.dev)
        with torch.no_grad():
            ctx = dr.context(tp[:, :4])
            anchors = torch.arange(p0, len(seq), device=dr.dev)
            drafts = {}
            for c0 in range(0, len(anchors), 64):
                an = anchors[c0 : c0 + 64]
                hb = dr.blocks(ctx, an, tp[an, 4])
                f_rnn = dr.mix(tp[an - 1, :4], dr.nl, "markov_head.dflare_norm.weight")
                at = torch.tensor([seq[p] for p in an.tolist()], device=dr.dev)
                d = dr.drafts(hb, f_rnn, at, KMAX).cpu().tolist()
                for p, dd in zip(an.tolist(), d):
                    drafts[p] = dd
        parts = [0] * p0 + list(gen["parts"])
        per_k = {}
        for K in range(1, KMAX + 1):
            tok, passes = walk(drafts, seq, p0, K)
            acc = [accepted(drafts[p][:K], seq[p + 1 : p + 1 + K]) for p in range(p0, len(seq) - K)]
            think = [accepted(drafts[p][:K], seq[p + 1 : p + 1 + K]) for p in range(p0, len(seq) - K) if parts[p] == 1]
            text = [accepted(drafts[p][:K], seq[p + 1 : p + 1 + K]) for p in range(p0, len(seq) - K) if parts[p] == 2]
            per_k[K] = {"walk_tokens": tok, "walk_passes": passes, "acc_sum": sum(acc), "acc_n": len(acc),
                        "think_sum": sum(think), "think_n": len(think), "text_sum": sum(text), "text_n": len(text)}
        first = sum(1 for p in range(p0, len(seq) - 1) if drafts[p][0] == seq[p + 1])
        rows.append({"kind": gen["kind"], "id": gen["id"], "generated": len(gen["ids"]), "per_k": per_k,
                     "first_draft_hits": first, "first_draft_n": len(seq) - 1 - p0})
        print(f"{gi} {gen['kind']} {gen['id']}: {len(gen['ids'])} generated, K=3 walk "
              f"{per_k[3]['walk_tokens'] / per_k[3]['walk_passes']:.3f} tok/pass, {time.time() - t0:.0f} s", flush=True)
    boot = int(a.get("boot", 2000))
    summary = {}
    for kind in dict.fromkeys(r["kind"] for r in rows):
        mine = [r for r in rows if r["kind"] == kind]
        s = {"generations": len(mine), "generated": sum(r["generated"] for r in mine),
             "first_draft_hit_rate": sum(r["first_draft_hits"] for r in mine) / sum(r["first_draft_n"] for r in mine)}
        for K in range(1, KMAX + 1):
            tpp = pooled_ci([(r["per_k"][K]["walk_tokens"], r["per_k"][K]["walk_passes"]) for r in mine], boot, K)
            acc = pooled_ci([(r["per_k"][K]["acc_sum"], r["per_k"][K]["acc_n"]) for r in mine], boot, 100 + K)
            th = [(r["per_k"][K]["think_sum"], r["per_k"][K]["think_n"]) for r in mine if r["per_k"][K]["think_n"]]
            tx = [(r["per_k"][K]["text_sum"], r["per_k"][K]["text_n"]) for r in mine if r["per_k"][K]["text_n"]]
            s[f"K{K}"] = {"tokens_per_pass_walk": tpp, "accepted_per_anchor": acc,
                          "accepted_per_anchor_thinking": pooled_ci(th, boot, 200 + K) if th else None,
                          "accepted_per_anchor_text": pooled_ci(tx, boot, 300 + K) if tx else None,
                          "anchors_thinking": sum(x[1] for x in th), "anchors_text": sum(x[1] for x in tx)}
        summary[kind] = s
    json.dump({"mode": "replay", "boot": boot, "summary": summary, "rows": rows}, open(a["out"], "w"), indent=1)


def cost(a):
    """The drafter's own pass on this Mac (torch, MPS): context of N positions held, one anchor, K drafts."""
    import torch

    dev = a.get("device", "mps")
    dr = Drafter(a["mtp"], a["config"], a["head"], dev)
    for k in list(dr.w):
        dr.w[k] = dr.w[k].to(torch.float16)
    dr.alpha = dr.alpha.to(torch.float16)
    dr.head = dr.head.to(torch.float16)
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
    res = {}
    for n in [int(x) for x in a.get("ctx", "500,4000").split(",")]:
        taps = torch.randn(n, 4, H, device=dr.dev, dtype=torch.float16)
        with torch.no_grad():
            ctx = dr.context(taps)
            an = torch.tensor([n], device=dr.dev)
            emb = torch.randn(1, H, device=dr.dev, dtype=torch.float16)
            f = dr.mix(taps[-1:], dr.nl, "markov_head.dflare_norm.weight")
            at = torch.tensor([1], device=dr.dev)
            for K in (3, 7):
                ts = []
                for r in range(int(a.get("rounds", 7)) + 1):
                    sync()
                    t = time.perf_counter()
                    hb = dr.blocks(ctx, an, emb)
                    d = dr.drafts(hb, f, at, K).cpu()
                    sync()
                    if r:
                        ts.append((time.perf_counter() - t) * 1e3)
                res[f"ctx{n}_K{K}"] = {"ms_median": float(np.median(ts)), "ms_min": min(ts), "ms_max": max(ts), "ms": ts}
                print(n, K, res[f"ctx{n}_K{K}"]["ms_median"], flush=True)
    json.dump({"mode": "cost", "dtype": "float16 weights, f16 head (dense)", "device": dev, "res": res},
              open(a["out"], "w"), indent=1)


def selftest():
    assert accepted([1, 2, 3], [1, 2, 4]) == 2
    assert accepted([1, 2, 3], [1, 2]) == 2
    assert accepted([5], [1]) == 0
    # A drafter that is always right emits K + 1 a pass; always wrong, 1 a pass.
    seq = list(range(20))
    right = {p: [p + 1 + i for i in range(3)] for p in range(20)}
    wrong = {p: [-1, -1, -1] for p in range(20)}
    assert walk(right, seq, 4, 3) == (16, 4), walk(right, seq, 4, 3)
    assert walk(wrong, seq, 4, 3) == (16, 16)
    p, lo, hi = pooled_ci([(3, 1), (6, 2)], 200, 0)
    assert abs(p - 3) < 1e-12 and abs(lo - 3) < 1e-12 and abs(hi - 3) < 1e-12
    import torch

    x = torch.randn(5, 2, 128)
    y = rope(x, torch.arange(5), 1e6)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)
    assert torch.allclose(rope(x, torch.zeros(5, dtype=torch.long), 1e6), x)
    # relative: <rope(q, m), rope(k, n)> depends on m - n only
    q, k = torch.randn(1, 1, 128), torch.randn(1, 1, 128)
    d1 = (rope(q, torch.tensor([7]), 1e4) * rope(k, torch.tensor([3]), 1e4)).sum()
    d2 = (rope(q, torch.tensor([14]), 1e4) * rope(k, torch.tensor([10]), 1e4)).sum()
    assert torch.allclose(d1, d2, atol=1e-4)
    print("selftest ok")


if __name__ == "__main__":
    mode = sys.argv[1]
    kv = dict(zip([s.lstrip("-") for s in sys.argv[2::2]], sys.argv[3::2]))
    {"replay": lambda: replay(kv), "cost": lambda: cost(kv), "selftest": selftest}[mode]()
