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
"""Offline replay of the public DFlash2 drafter for Inkling 2 Mini against the head, on the served model's taps.

    uv run dflash2_replay.py embcheck --gen gen.json --taps taps.f32 --model <served dir> --out mask_emb.f32 --log c3.json
    uv run dflash2_replay.py control  --dflash <dir> --head unembed.f32 --mask mask_emb.f32 --ref <z-lab clone> --out c2.json
    uv run dflash2_replay.py replay   --gen gen.json --taps taps.f32 --dflash <dir> --mask mask_emb.f32 --mtp mtp.safetensors \
        --config <native config.json> --head unembed.f32 --out drafts.json [--threads 4]
    uv run dflash2_replay.py wiring   --gen gen.json --taps taps.f32 --dflash <dir> --mask mask_emb.f32 --head unembed.f32 \
        --id gsm8k-test-0000 --out c4.json
    uv run dflash2_replay.py report   --gen gen.json --drafts drafts.json --accept accept.json \
        --heldout spec-prompts-heldout-2026-12-12.json --out report.json
    uv run dflash2_replay.py selftest

Prereg: proofs/preregistration-inkling-dflash2-replay-2026-12-13.md.

The drafter, as its config describes it (`incoai/Inkling-2-Mini-DFlash2` at 4f9088ea): 5 dense layers, hidden 2304,
32 query and 8 key heads of 128, MLP 6912, non-causal attention with a window of 2048, a block of 8. The four target
features of every committed position (layer visits 5, 23, 41 and the final normed state, the same taps the head reads)
are concatenated, projected by `fc` and normed by `hidden_norm`; each layer projects that context with its own k and v
(k normed, rotated at the context positions) and attends to it and to the block [embed(anchor), embed(mask) x 7] at
positions P..P+7. Each attention and MLP sublayer is wrapped by a grouped dynamic causal convolution of 2 taps over
the block (groups of 16 channels): its input is convolved before the sublayer and its output after, the kernels being
a base kernel plus a projection of the normed input. The final norm gives 8 rows; rows 1..7 go through the target's
output table, the top 16 candidates are kept per row, and a walk picks one path: at slot s, the score of candidate c is
its unary logit plus <A[prev] * W h_s, B[c]> (rank 256, A and B the predecessor and successor codebooks, prev the
anchor at s = 1, the chosen token after), softcapped at 30 after the correction (`selector_softcap_mode`
`after_correction`), and greedy decoding takes the argmax.

Provenance. The DFlash2 module below is my own code, adapted from the MIT reference `z-lab/dflash` `dflash/model.py`
(commit 1a3834c3, Copyright (c) 2026 Z Lab, MIT License): the layer order, the convolution (`_grouped_dynamic_convolve`)
and the selector walk (`CandidateSelector.select`). The `after_correction` softcap, the valid vocabulary of 200,058 and
the normed embedding of Inkling (`embed_norm(embed_tokens(ids))`) follow the publisher's `sglang_inkling_dflash2.py`
(Apache-2.0) and SGLang's `srt/models/dflash.py` and `srt/models/inkling2.py` (Apache-2.0), read and not run. The
reference module itself is imported only by `control`, from a clone outside the repository, to compare outputs.

The head is `drafter_replay.Drafter`, unchanged. Arithmetic in f32 on the BF16 weights, on the CPU.
"""
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drafter_replay as DR  # noqa: E402

H = 2304
NTAP = 5
MASK_ID = 200056
SOFTCAP = 30.0


def args(argv):
    return dict(zip([s.lstrip("-") for s in argv[0::2]], argv[1::2]))


def rms(x, w, eps=1e-6):
    return DR.rms(x, w, eps)


# ---------------------------------------------------------------- the served embedding row


def q4_rows(path, ids):
    """Rows `ids` of the int4 g64 table in `path` (the `write_raw` framing `model_full.read_llvqraw` documents),
    decoded as `RawTensor::to_f32` does: f16(scale) * q + f16(bias), the even element in the low nibble."""
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    pos = 0

    def rd(fmt):
        nonlocal pos
        v = struct.unpack_from(fmt, buf, pos)
        pos += struct.calcsize(fmt)
        return v[0]

    assert rd("<I") == 1, "not a quantized raw tensor"
    n_name = rd("<I")
    name = bytes(buf[pos : pos + n_name]).decode()
    pos += n_name
    dims = [rd("<Q") for _ in range(rd("<I"))]
    bits, group = rd("<I"), rd("<I")
    assert bits == 4 and group == 64 and dims[1] == H, (name, dims, bits, group)
    nb = rd("<Q")
    p_packed = pos
    pos += nb
    ng = rd("<Q")
    p_scales = pos
    p_biases = pos + 2 * ng
    assert p_biases + 2 * ng == buf.size, "trailing bytes"
    gpr = H // group
    out = np.empty((len(ids), H), np.float32)
    for i, r in enumerate(ids):
        packed = np.asarray(buf[p_packed + r * H // 2 : p_packed + (r + 1) * H // 2])
        q = np.empty(H, np.float32)
        q[0::2] = packed & 0xF
        q[1::2] = packed >> 4
        sc = np.frombuffer(buf, dtype="<f2", count=gpr, offset=p_scales + 2 * r * gpr).astype(np.float32)
        bi = np.frombuffer(buf, dtype="<f2", count=gpr, offset=p_biases + 2 * r * gpr).astype(np.float32)
        out[i] = (sc[:, None] * q.reshape(gpr, group) + bi[:, None]).reshape(-1)
    return name, dims, out


def bf16_tensor(path, name):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        v = hdr[name]
        assert v["dtype"] == "BF16"
        a, b = v["data_offsets"]
        f.seek(8 + n + a)
        raw = np.frombuffer(f.read(b - a), dtype=np.uint16).astype(np.uint32) << 16
    return raw.view(np.float32).reshape(v["shape"]).copy()


def normed_embed(model_dir, ids):
    """The served model's normed embedding of `ids` (`Inkling::embed_normed`): int4 g64 row, RMS norm, eps 1e-6."""
    _, _, rows = q4_rows(os.path.join(model_dir, "tables", "embed.q4g64.llvqraw"), ids)
    w = bf16_tensor(os.path.join(model_dir, "model.safetensors"), "model.llm.embed_norm.weight")
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    eps = cfg.get("text_config", cfg)["rms_norm_eps"]
    r = rows.astype(np.float64)
    r = r / np.sqrt((r * r).mean(-1, keepdims=True) + eps)
    return (r * w).astype(np.float32)


def embcheck(a):
    """C3: my normed int4 embedding of every token read equals the taps' fifth slot; then writes row 200056."""
    g = json.load(open(a["gen"]))
    taps = np.memmap(a["taps"], dtype=np.float32, mode="r").reshape(-1, NTAP, H)
    worst, n = 0.0, 0
    for gen in g["generations"]:
        r0, r1 = gen["tap_rows"]
        seq = list(gen["prompt_ids"]) + list(gen["ids"])
        uniq = sorted(set(seq))
        mine = dict(zip(uniq, normed_embed(a["model"], uniq)))
        for i, t in enumerate(seq):
            d = float(np.abs(mine[t] - taps[r0 + i, 4]).max())
            worst = max(worst, d)
            n += 1
    mask = normed_embed(a["model"], [MASK_ID])[0]
    mask.tofile(a["out"])
    res = {"positions": n, "max_abs_diff": worst, "pass": worst <= 1e-5, "mask_row_norm": float(np.linalg.norm(mask)),
           "mask_row_rms": float(np.sqrt((mask * mask).mean()))}
    json.dump(res, open(a["log"], "w"), indent=1)
    print(json.dumps(res))


# ---------------------------------------------------------------- the DFlash2 drafter


class DFlash2:
    def __init__(self, ddir, head, device="cpu", mask=None):
        import torch

        cfg = json.load(open(os.path.join(ddir, "config.json")))
        dc = cfg["dflash_config"]
        self.dev = torch.device(device)
        self.nl = cfg["num_hidden_layers"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.theta = cfg["rope_parameters"]["rope_theta"]
        self.window = cfg["sliding_window"]
        self.eps = cfg["rms_norm_eps"]
        assert cfg["is_causal"] is False and set(cfg["layer_types"]) == {"sliding_attention"}
        self.block = dc["block_size"]
        self.taps = dc["conv_kernel_size"]
        self.gs = dc["conv_group_size"]
        self.topk = dc["selector_top_k"]
        self.softcap = dc["final_logit_softcapping"]
        self.mode = dc["selector_softcap_mode"]
        assert dc["target_layer_ids"] == [5, 23, 41, 48] and dc["mask_token_id"] == MASK_ID
        self.w = {k: v.to(self.dev) for k, v in DR.load_safetensors(os.path.join(ddir, "model.safetensors")).items()}
        self.head = None
        if head is not None:
            raw = np.memmap(head, dtype=np.float32, mode="r")
            self.head = torch.from_numpy(np.array(raw).reshape(-1, H)).to(self.dev)
        self.mask = None if mask is None else torch.from_numpy(np.fromfile(mask, dtype=np.float32)).to(self.dev)

    def lin(self, x, name):
        return x @ self.w[name].T

    def context(self, taps):
        """`taps [T, 4, H]` -> per layer the context keys `[T, kv, hd]` (normed, rotated at 0..T-1) and values."""
        import torch

        T = taps.shape[0]
        th = rms(self.lin(taps.reshape(T, 4 * H), "fc.weight"), self.w["hidden_norm.weight"], self.eps)
        pos = torch.arange(T, device=self.dev)
        out = []
        for i in range(self.nl):
            p = f"layers.{i}.self_attn."
            k = self.lin(th, p + "k_proj.weight").reshape(T, self.nkv, self.hd)
            k = DR.rope(rms(k, self.w[p + "k_norm.weight"], self.eps), pos, self.theta)
            v = self.lin(th, p + "v_proj.weight").reshape(T, self.nkv, self.hd)
            out.append((k, v))
        return out

    def conv(self, x, dyn, base):
        """Grouped dynamic causal convolution over the block: `x [A, B, H]`, `dyn [A, B, taps, G]`, `base [taps, H]`."""
        import torch

        A, B, _ = x.shape
        G = H // self.gs
        blocks = x.reshape(A, B, G, self.gs)
        out = torch.zeros_like(blocks)
        for off in range(min(self.taps, B)):
            vals = blocks if off == 0 else torch.nn.functional.pad(blocks[:, :-off], (0, 0, 0, 0, off, 0))
            out = out + (base[off].reshape(1, 1, G, self.gs) + dyn[:, :, off, :, None]) * vals
        return out.reshape(A, B, H)

    def kernels(self, x, name):
        A, B, _ = x.shape
        return self.lin(x, name).reshape(A, B, 2, self.taps, H // self.gs)

    def blocks(self, ctx, anchors, anchor_emb, ctx_len=None):
        """The 5 layers on the blocks of `anchors [A]` (positions); `anchor_emb [A, H]`; returns `[A, 8, H]` normed.
        The context visible to anchor P is the positions 0..P-1 within the window."""
        import torch

        A, B = anchors.shape[0], self.block
        h = torch.cat([anchor_emb[:, None, :], self.mask[None, None, :].expand(A, B - 1, H)], dim=1)
        qpos = anchors[:, None] + torch.arange(B, device=self.dev)[None, :]
        rep = self.nh // self.nkv
        T = ctx[0][0].shape[0]
        tpos = torch.arange(T, device=self.dev)
        # [A, B, T]: committed (t < P) and inside the window seen from each block row
        vis = (tpos[None, None, :] < anchors[:, None, None]) & ((qpos[:, :, None] - tpos[None, None, :]) < self.window)
        for i in range(self.nl):
            p = f"layers.{i}."
            res = h
            x = rms(h, self.w[p + "input_layernorm.weight"], self.eps)
            ka = self.kernels(x, p + "attention_conv.kernel_projection.weight")
            base = self.w[p + "attention_conv.base_kernel"]
            x = self.conv(x, ka[:, :, 0], base[0])
            q = rms(self.lin(x, p + "self_attn.q_proj.weight").reshape(A, B, self.nh, self.hd),
                    self.w[p + "self_attn.q_norm.weight"], self.eps)
            k = rms(self.lin(x, p + "self_attn.k_proj.weight").reshape(A, B, self.nkv, self.hd),
                    self.w[p + "self_attn.k_norm.weight"], self.eps)
            v = self.lin(x, p + "self_attn.v_proj.weight").reshape(A, B, self.nkv, self.hd)
            q = torch.stack([DR.rope(q[a], qpos[a], self.theta) for a in range(A)])
            k = torch.stack([DR.rope(k[a], qpos[a], self.theta) for a in range(A)])
            k_ctx, v_ctx = ctx[i]
            qh = q.permute(0, 2, 1, 3)  # [A, nh, B, hd]
            kc = k_ctx.permute(1, 0, 2).repeat_interleave(rep, 0)  # [nh, T, hd]
            vc = v_ctx.permute(1, 0, 2).repeat_interleave(rep, 0)
            s_ctx = torch.einsum("ahbd,htd->ahbt", qh, kc).masked_fill(~vis[:, None], float("-inf"))
            kb = k.permute(0, 2, 1, 3).repeat_interleave(rep, 1)
            vb = v.permute(0, 2, 1, 3).repeat_interleave(rep, 1)
            s_blk = qh @ kb.transpose(-1, -2)  # the block sees itself whole: |i - j| < 8 < window
            pr = torch.softmax(torch.cat([s_ctx, s_blk], dim=-1) * self.hd ** -0.5, dim=-1)
            o = torch.einsum("ahbt,htd->ahbd", pr[..., :T], vc) + pr[..., T:] @ vb
            o = self.lin(o.permute(0, 2, 1, 3).reshape(A, B, self.nh * self.hd), p + "self_attn.o_proj.weight")
            h = res + self.conv(o, ka[:, :, 1], base[1])
            res = h
            x = rms(h, self.w[p + "post_attention_layernorm.weight"], self.eps)
            km = self.kernels(x, p + "mlp_conv.kernel_projection.weight")
            base = self.w[p + "mlp_conv.base_kernel"]
            x = self.conv(x, km[:, :, 0], base[0])
            m = self.lin(torch.nn.functional.silu(self.lin(x, p + "mlp.gate_proj.weight"))
                         * self.lin(x, p + "mlp.up_proj.weight"), p + "mlp.down_proj.weight")
            h = res + self.conv(m, km[:, :, 1], base[1])
        return rms(h, self.w["norm.weight"], self.eps)

    def drafts(self, hb, anchor_tok, mode=None):
        """The selector's greedy path over rows 1..7: `hb [A, 8, H]`, `anchor_tok [A]` -> tokens `[A, 7]`.
        `mode` `after_correction` (the config's): top 16 of the raw logits, softcap after the bilinear term.
        `before_correction` (the MIT reference's): softcap first."""
        import torch

        mode = mode or self.mode
        hid = hb[:, 1:]
        logits = hid @ self.head.T
        if mode == "before_correction":
            logits = torch.tanh(logits / self.softcap) * self.softcap
        unary, cand = torch.topk(logits, self.topk, dim=-1)
        hp = self.lin(hid, "candidate_selector.hidden_projection.weight")
        pred = self.w["candidate_selector.predecessor_codebook"]
        succ = self.w["candidate_selector.successor_codebook"]
        prev = anchor_tok
        out = []
        for s in range(hid.shape[1]):
            scores = unary[:, s] + torch.einsum("ar,akr->ak", pred[prev] * hp[:, s], succ[cand[:, s]])
            if mode == "after_correction":
                scores = torch.tanh(scores / self.softcap) * self.softcap
            idx = torch.argmax(scores, dim=-1)
            prev = cand[:, s].gather(-1, idx[:, None])[:, 0]
            out.append(prev)
        return torch.stack(out, dim=1)


# ---------------------------------------------------------------- C2: the MIT reference on fake inputs


def control(a):
    import torch

    torch.set_num_threads(int(a.get("threads", 4)))
    sys.path.insert(0, a["ref"])
    from dflash.model import DFlash2DraftModel  # the MIT reference, from a clone outside the repository
    from transformers import Qwen3Config

    cfgd = json.load(open(os.path.join(a["dflash"], "config.json")))
    mine = DFlash2(a["dflash"], a["head"], "cpu", a["mask"])
    cfg = Qwen3Config(**{k: v for k, v in cfgd.items() if k not in ("architectures", "transformers_version")})
    cfg.dflash_config = cfgd["dflash_config"]
    ref = DFlash2DraftModel(cfg).float().eval()
    sd = {}
    for k, v in mine.w.items():
        if k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            k = k + ".weight"
        sd[k] = v
    missing, unexpected = ref.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.endswith("inv_freq")]
    assert not missing and not unexpected, (missing, unexpected)
    head = torch.nn.Linear(H, mine.head.shape[0], bias=False)
    head.weight.data = mine.head
    rows = []
    for seed, T in [(0, 37), (1, 120), (2, 300), (3, 64)]:
        g = torch.Generator().manual_seed(seed)
        taps = torch.randn(T, 4, H, generator=g) * torch.tensor([3.0, 6.0, 10.0, 1.0])[None, :, None]
        anchor = torch.randn(H, generator=g)
        anchor = anchor / anchor.pow(2).mean().sqrt()
        anchor_tok = int(torch.randint(0, 200000, (1,), generator=g))
        with torch.no_grad():
            noise = torch.cat([anchor[None], mine.mask[None].expand(7, H)])[None]
            ref_h = ref(position_ids=torch.arange(T + 8)[None], noise_embedding=noise,
                        target_hidden=taps.reshape(1, T, 4 * H))
            ref_path, _, _ = ref.propose(ref_h[:, 1:], torch.tensor([anchor_tok]), head, 0.0)
            ctx = mine.context(taps)
            my_h = mine.blocks(ctx, torch.tensor([T]), anchor[None])
            my_path = mine.drafts(my_h, torch.tensor([anchor_tok]), "before_correction")
            my_after = mine.drafts(my_h, torch.tensor([anchor_tok]), "after_correction")
        rel = float((ref_h[0] - my_h[0]).abs().max() / ref_h.abs().max())
        rows.append({"seed": seed, "context": T, "max_rel_diff": rel, "ref_path": ref_path[0].tolist(),
                     "my_path_before": my_path[0].tolist(), "my_path_after": my_after[0].tolist(),
                     "path_equal": ref_path[0].tolist() == my_path[0].tolist()})
        print(json.dumps(rows[-1]), flush=True)
    ok = all(r["max_rel_diff"] <= 1e-3 and r["path_equal"] for r in rows)
    json.dump({"pass": ok, "rows": rows}, open(a["out"], "w"), indent=1)
    print("C2", "PASS" if ok else "FAIL")


# ---------------------------------------------------------------- the replay


def run_dflash(df, tp, seq, anchors_list, chunk=32, ctx_fn=None, before=None):
    """Drafts of the config's selector mode at every anchor; `before`, if a dict, also gets the
    `before_correction` path (the MIT reference's softcap place), a secondary read outside the decision."""
    import torch

    ctx = df.context(tp[:, :4] if ctx_fn is None else ctx_fn(tp[:, :4]))
    out = {}
    for c0 in range(0, len(anchors_list), chunk):
        an = torch.tensor(anchors_list[c0 : c0 + chunk], device=df.dev)
        hb = df.blocks(ctx, an, tp[an, 4])
        at = torch.tensor([seq[p] for p in an.tolist()], device=df.dev)
        for p, d in zip(an.tolist(), df.drafts(hb, at).cpu().tolist()):
            out[p] = d
        if before is not None:
            for p, d in zip(an.tolist(), df.drafts(hb, at, "before_correction").cpu().tolist()):
                before[p] = d
    return out


def run_head(hd, tp, seq, anchors_list, chunk=64):
    import torch

    ctx = hd.context(tp[:, :4])
    out = {}
    for c0 in range(0, len(anchors_list), chunk):
        an = torch.tensor(anchors_list[c0 : c0 + chunk], device=hd.dev)
        hb = hd.blocks(ctx, an, tp[an, 4])
        f_rnn = hd.mix(tp[an - 1, :4], hd.nl, "markov_head.dflare_norm.weight")
        at = torch.tensor([seq[p] for p in an.tolist()], device=hd.dev)
        for p, d in zip(an.tolist(), hd.drafts(hb, f_rnn, at, hd.block - 1).cpu().tolist()):
            out[p] = d
    return out


def replay(a):
    import torch

    torch.set_num_threads(int(a.get("threads", 4)))
    g = json.load(open(a["gen"]))
    taps = np.memmap(a["taps"], dtype=np.float32, mode="r").reshape(-1, NTAP, H)
    head = DR.Drafter(a["mtp"], a["config"], a["head"], "cpu")
    df = DFlash2(a["dflash"], None, "cpu", a["mask"])
    df.head = head.head  # one copy of the served output table
    rows = []
    t0 = time.time()
    for gen in g["generations"]:
        r0, r1 = gen["tap_rows"]
        seq = list(gen["prompt_ids"]) + list(gen["ids"])
        p0 = len(gen["prompt_ids"])
        tp = torch.from_numpy(np.array(taps[r0:r1]))
        anchors = list(range(p0, len(seq)))
        with torch.no_grad():
            t1 = time.time()
            dh = run_head(head, tp, seq, anchors)
            t2 = time.time()
            db = {}
            dd = run_dflash(df, tp, seq, anchors, before=db)
            t3 = time.time()
        rows.append({"kind": gen["kind"], "id": gen["id"], "p0": p0, "seq": seq, "parts": list(gen["parts"]),
                     "head": [dh[p] for p in anchors], "dflash2": [dd[p] for p in anchors],
                     "dflash2_before": [db[p] for p in anchors],
                     "head_s": t2 - t1, "dflash2_s": t3 - t2})
        h1 = sum(dh[p][0] == seq[p + 1] for p in anchors[:-1])
        d1 = sum(dd[p][0] == seq[p + 1] for p in anchors[:-1])
        print(f"{gen['kind']} {gen['id']}: first drafts head {h1}, dflash2 {d1} of {len(anchors) - 1}; "
              f"head {t2 - t1:.0f} s, dflash2 {t3 - t2:.0f} s, total {time.time() - t0:.0f} s", flush=True)
    json.dump({"mode": "replay", "rows": rows}, open(a["out"], "w"))


def wiring(a):
    """C4: the same drafter fed features shifted by one position, or in the reverse tap order, on one generation."""
    import torch

    torch.set_num_threads(int(a.get("threads", 4)))
    g = json.load(open(a["gen"]))
    taps = np.memmap(a["taps"], dtype=np.float32, mode="r").reshape(-1, NTAP, H)
    df = DFlash2(a["dflash"], a["head"], "cpu", a["mask"])
    gen = next(x for x in g["generations"] if x["id"] == a["id"])
    r0, r1 = gen["tap_rows"]
    seq = list(gen["prompt_ids"]) + list(gen["ids"])
    p0 = len(gen["prompt_ids"])
    tp = torch.from_numpy(np.array(taps[r0:r1]))
    anchors = list(range(p0, len(seq) - 1))
    arms = {"correct": None,
            "shifted_by_one": lambda t: torch.cat([t[:1], t[:-1]]),
            "reversed_tap_order": lambda t: t.flip(1)}
    res = {}
    with torch.no_grad():
        for name, fn in arms.items():
            d = run_dflash(df, tp, seq, anchors, ctx_fn=fn)
            res[name] = sum(d[p][0] == seq[p + 1] for p in anchors) / len(anchors)
            print(name, res[name], flush=True)
    json.dump({"id": a["id"], "first_token_acceptance": res}, open(a["out"], "w"), indent=1)


# ---------------------------------------------------------------- the report


def walk_rows(drafts, seq, p0, K):
    by = {p0 + i: d for i, d in enumerate(drafts)}
    return DR.walk(by, seq, p0, K)


def depth_counts(drafts, seq, p0, K=7):
    """Per depth s: (anchors whose drafts 1..s-1 were right and a token exists at s, of which draft s right)."""
    tried, right = [0] * K, [0] * K
    for i, d in enumerate(drafts):
        p = p0 + i
        for s in range(K):
            if p + 1 + s >= len(seq):
                break
            tried[s] += 1
            if d[s] != seq[p + 1 + s]:
                break
            right[s] += 1
    return tried, right


def report(a):
    d = json.load(open(a["drafts"]))
    acc = json.load(open(a["accept"]))
    held = {p["id"] for p in json.load(open(a["heldout"]))["prompts"]}
    boot = int(a.get("boot", 2000))
    rows = d["rows"]
    # C1: first-draft hits of the head against 2026-12-11
    old = {r["id"]: r for r in acc["rows"]}
    c1 = []
    for r in rows:
        seq, p0 = r["seq"], r["p0"]
        hits = sum(r["head"][i][0] == seq[p0 + i + 1] for i in range(len(seq) - 1 - p0))
        c1.append({"id": r["id"], "hits": hits, "hits_2026_12_11": old[r["id"]]["first_draft_hits"],
                   "walk7_tokens": walk_rows(r["head"], seq, p0, 7)[0],
                   "walk7_passes": walk_rows(r["head"], seq, p0, 7)[1],
                   "walk7_passes_2026_12_11": old[r["id"]]["per_k"]["7"]["walk_passes"]})
    for r in rows:
        seq, p0 = r["seq"], r["p0"]
        for name in ("head", "dflash2"):
            r[name + "_walk"] = {K: walk_rows(r[name], seq, p0, K) for K in range(1, 8)}
            r[name + "_depth"] = depth_counts(r[name], seq, p0)
    out = {"C1": c1, "usage": {}}
    rng_seed = 0

    def ratio_ci(mine):
        hn = np.array([r["head_walk"][7][0] for r in mine], float)
        hd = np.array([r["head_walk"][7][1] for r in mine], float)
        dn = np.array([r["dflash2_walk"][7][0] for r in mine], float)
        ddn = np.array([r["dflash2_walk"][7][1] for r in mine], float)
        pt = (dn.sum() / ddn.sum()) / (hn.sum() / hd.sum())
        idx = np.random.default_rng(rng_seed).integers(0, len(mine), size=(boot, len(mine)))
        b = (dn[idx].sum(1) / ddn[idx].sum(1)) / (hn[idx].sum(1) / hd[idx].sum(1))
        return [float(pt), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]

    groups = {}
    for kind in dict.fromkeys(r["kind"] for r in rows):
        groups[kind] = [r for r in rows if r["kind"] == kind]
        groups[kind + "/heldout"] = [r for r in rows if r["kind"] == kind and r["id"] in held]
        groups[kind + "/other"] = [r for r in rows if r["kind"] == kind and r["id"] not in held]
    groups["all"] = rows
    for gname, mine in groups.items():
        if not mine:
            continue
        s = {"generations": len(mine), "ratio_L7": ratio_ci(mine)}
        for name in ("head", "dflash2"):
            s[name] = {f"L{K}": DR.pooled_ci([r[name + "_walk"][K] for r in mine], boot, K) for K in range(1, 8)}
            tried = np.sum([r[name + "_depth"][0] for r in mine], axis=0)
            right = np.sum([r[name + "_depth"][1] for r in mine], axis=0)
            s[name]["depth_accept"] = (right / np.maximum(tried, 1)).tolist()
            s[name]["depth_tried"] = tried.tolist()
            # accepted drafts per anchor at K = 7, every generated position an anchor
            accs = []
            for r in mine:
                seq, p0 = r["seq"], r["p0"]
                n = len(seq) - 7 - p0
                accs.append((sum(DR.accepted(r[name][i], seq[p0 + i + 1 : p0 + i + 8]) for i in range(max(n, 0))),
                             max(n, 0)))
            s[name]["accepted_per_anchor_K7"] = DR.pooled_ci(accs, boot, 900)
        out["usage"][gname] = s
    # thinking / text parts (parts: 1 thinking, 2 text, indexed on generated tokens)
    for name in ("head", "dflash2"):
        for part, code in (("thinking", 1), ("text", 2)):
            for kind in dict.fromkeys(r["kind"] for r in rows):
                n = a_sum = 0
                for r in rows:
                    if r["kind"] != kind:
                        continue
                    seq, p0 = r["seq"], r["p0"]
                    for i in range(len(seq) - 7 - p0):
                        if r["parts"][i] == code:
                            a_sum += DR.accepted(r[name][i], seq[p0 + i + 1 : p0 + i + 8])
                            n += 1
                out.setdefault("parts", {}).setdefault(name, {})[f"{kind}/{part}"] = [a_sum / n if n else None, n]
    out["seconds"] = {"head": sum(r["head_s"] for r in rows), "dflash2": sum(r["dflash2_s"] for r in rows)}
    json.dump(out, open(a["out"], "w"), indent=1)
    lines = []
    for c in c1:
        lines.append(f"C1 {c['id']}: hits {c['hits']} vs {c['hits_2026_12_11']}, K7 passes {c['walk7_passes']} vs "
                     f"{c['walk7_passes_2026_12_11']}")
    for gname, s in out["usage"].items():
        lines.append(f"{gname:20s} n={s['generations']:2d} head L7 {s['head']['L7'][0]:.3f} "
                     f"[{s['head']['L7'][1]:.3f}, {s['head']['L7'][2]:.3f}]  dflash2 L7 {s['dflash2']['L7'][0]:.3f} "
                     f"[{s['dflash2']['L7'][1]:.3f}, {s['dflash2']['L7'][2]:.3f}]  ratio {s['ratio_L7'][0]:.3f} "
                     f"[{s['ratio_L7'][1]:.3f}, {s['ratio_L7'][2]:.3f}]")
        for name in ("head", "dflash2"):
            lines.append(f"    {name:8s} depth " + " ".join(f"{x:.3f}" for x in s[name]["depth_accept"])
                         + "  L1..7 " + " ".join(f"{s[name][f'L{K}'][0]:.3f}" for K in range(1, 8)))
    open(a["out"].replace(".json", ".txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def selftest():
    import torch

    # depth counts: a chain right twice then wrong
    seq = [0, 1, 2, 3, 9, 5, 6, 7, 8, 9, 10]
    tried, right = depth_counts([[1, 2, 3, 4, 5, 6, 7]], seq, 0)
    assert tried[:4] == [1, 1, 1, 1] and right[:4] == [1, 1, 1, 0] and tried[4] == 0, (tried, right)
    # convolution: zero dynamic part and base [1, 0] is the identity; base [0, 1] shifts by one row
    class Fake:
        taps, gs = 2, 16
    f = Fake()
    x = torch.randn(2, 8, H)
    dyn = torch.zeros(2, 8, 2, H // 16)
    ident = torch.stack([torch.ones(H), torch.zeros(H)])
    shift = torch.stack([torch.zeros(H), torch.ones(H)])
    assert torch.allclose(DFlash2.conv(f, x, dyn, ident), x)
    y = DFlash2.conv(f, x, dyn, shift)
    assert torch.allclose(y[:, 1:], x[:, :-1]) and torch.all(y[:, 0] == 0)
    # softcap after the correction never changes the greedy pick; before it, it may
    s = torch.randn(5, 16) * 50
    assert torch.equal(torch.argmax(torch.tanh(s / 30) * 30, -1), torch.argmax(s, -1))
    print("selftest ok")


if __name__ == "__main__":
    mode = sys.argv[1]
    kv = args(sys.argv[2:])
    {"embcheck": lambda: embcheck(kv), "control": lambda: control(kv), "replay": lambda: replay(kv),
     "wiring": lambda: wiring(kv), "report": lambda: report(kv), "selftest": selftest}[mode]()
