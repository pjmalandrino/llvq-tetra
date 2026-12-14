# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "numpy",
#   "safetensors",
# ]
# ///
"""The fixture of the Rust DFlash2 (`llvq-llm/src/inkling/dflash2.rs`): a tiny DFlash2 of random weights run through the
replay's own module (`dflash2_replay.DFlash2`, the specification), its inputs and its outputs written for the Rust test.

    uv run ops/inkling/dflash2_fixture.py llvq-llm/tests/fixtures/dflash2-tiny

Writes into the directory: `config.json` (the tiny drafter's, in the shape of the public one), `model.safetensors`
(its BF16 weights, the public names), `inputs.safetensors` (f32: the taps of 30 positions, the target's normed
embedding table, the target's output table of a valid vocabulary narrower than the codebooks, the final normed rows of
every anchor's block) and `expected.json` (per anchor: its position and token, the 7-token path in the config's
softcap place and in the other, the probability of each draft, the smallest score margin of the path).

The probability of a draft is the softmax of the 16 capped scores of its slot at the pick, what the Rust drafter hands
the auto rule. A seed whose paths hold a near tie (margin under 1e-3) is refused, so the fixture does not hinge on the
last bits; a seed where the two softcap places agree on most anchors is refused, so the place is tested.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dflash2_replay as R  # noqa: E402

H, LAYERS, HEADS, KV, HD, INTER = 64, 2, 4, 2, 16, 96
WINDOW, BLOCK, TAPS, GROUP, TOPK, RANK = 12, 8, 2, 16, 16, 8
VOCAB_ROWS, VALID, MASK = 300, 290, 287
T = 30
ANCHORS = [1, 3, 7, 11, 12, 13, 18, 22, 29, 30]


def config():
    return {
        "architectures": ["DFlash2DraftModel"], "attention_bias": False, "dflash_config": {
            "block_size": BLOCK, "conv_group_size": GROUP, "conv_kernel_size": TAPS, "final_logit_softcapping": 30.0,
            "mask_token_id": MASK, "selector_rank": RANK, "selector_softcap_mode": "after_correction",
            "selector_top_k": TOPK, "target_layer_ids": [5, 23, 41, 48]},
        "head_dim": HD, "hidden_act": "silu", "hidden_size": H, "intermediate_size": INTER, "is_causal": False,
        "layer_types": ["sliding_attention"] * LAYERS, "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
        "num_key_value_heads": KV, "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": WINDOW, "vocab_size": VOCAB_ROWS, "model_type": "qwen3"}


def weights(rng):
    import torch

    def n(*shape, s=1.0, c=0.0):
        return torch.from_numpy((c + s * rng.standard_normal(shape)).astype(np.float32))

    g = H // GROUP
    w = {"fc.weight": n(H, 4 * H, s=(4 * H) ** -0.5), "hidden_norm.weight": n(H, s=0.1, c=1.0),
         "norm.weight": n(H, s=0.1, c=1.0),
         "candidate_selector.hidden_projection.weight": n(RANK, H, s=0.3),
         "candidate_selector.predecessor_codebook": n(VOCAB_ROWS, RANK, s=1.5),
         "candidate_selector.successor_codebook": n(VOCAB_ROWS, RANK, s=1.5)}
    for i in range(LAYERS):
        p = f"layers.{i}."
        for k in ("input_layernorm", "post_attention_layernorm"):
            w[p + k + ".weight"] = n(H, s=0.1, c=1.0)
        for k in ("attention_conv", "mlp_conv"):
            base = n(2, TAPS, H, s=0.3)
            base[:, 0] += 1.0
            w[p + k + ".base_kernel"] = base
            w[p + k + ".kernel_projection.weight"] = n(2 * TAPS * g, H, s=0.1 * H ** -0.5)
        w[p + "self_attn.q_proj.weight"] = n(HEADS * HD, H, s=H ** -0.5)
        w[p + "self_attn.k_proj.weight"] = n(KV * HD, H, s=H ** -0.5)
        w[p + "self_attn.v_proj.weight"] = n(KV * HD, H, s=H ** -0.5)
        w[p + "self_attn.o_proj.weight"] = n(H, HEADS * HD, s=(HEADS * HD) ** -0.5)
        w[p + "self_attn.q_norm.weight"] = n(HD, s=0.1, c=1.0)
        w[p + "self_attn.k_norm.weight"] = n(HD, s=0.1, c=1.0)
        w[p + "mlp.gate_proj.weight"] = n(INTER, H, s=H ** -0.5)
        w[p + "mlp.up_proj.weight"] = n(INTER, H, s=H ** -0.5)
        w[p + "mlp.down_proj.weight"] = n(H, INTER, s=INTER ** -0.5)
    return {k: v.to(torch.bfloat16).contiguous() for k, v in w.items()}


def walk(df, hb, anchor_tok, mode):
    """`DFlash2.drafts` for one anchor, with each draft's probability and the path's smallest margin."""
    import torch

    hid = hb[None, 1:]
    logits = hid @ df.head.T
    if mode == "before_correction":
        logits = torch.tanh(logits / df.softcap) * df.softcap
    unary, cand = torch.topk(logits, df.topk, dim=-1)
    hp = df.lin(hid, "candidate_selector.hidden_projection.weight")
    pred = df.w["candidate_selector.predecessor_codebook"]
    succ = df.w["candidate_selector.successor_codebook"]
    prev = torch.tensor([anchor_tok])
    toks, probs, margin = [], [], float("inf")
    for s in range(hid.shape[1]):
        scores = unary[:, s] + torch.einsum("ar,akr->ak", pred[prev] * hp[:, s], succ[cand[:, s]])
        if mode == "after_correction":
            scores = torch.tanh(scores / df.softcap) * df.softcap
        idx = torch.argmax(scores, dim=-1)
        top2 = torch.topk(scores[0], 2).values
        margin = min(margin, float(top2[0] - top2[1]))
        probs.append(float(torch.softmax(scores[0], -1)[idx[0]]))
        prev = cand[:, s].gather(-1, idx[:, None])[:, 0]
        toks.append(int(prev[0]))
    return toks, probs, margin


def make(out, seed):
    import torch
    from safetensors.torch import save_file

    rng = np.random.default_rng(seed)
    w = weights(rng)
    os.makedirs(out, exist_ok=True)
    json.dump(config(), open(os.path.join(out, "config.json"), "w"), indent=1)
    save_file(w, os.path.join(out, "model.safetensors"))
    taps = torch.from_numpy((rng.standard_normal((T, 4, H)) * np.array([3.0, 6.0, 10.0, 1.0])[None, :, None]).astype(np.float32))
    embed = torch.from_numpy(rng.standard_normal((VOCAB_ROWS, H)).astype(np.float32))
    embed = embed / embed.pow(2).mean(-1, keepdim=True).sqrt()
    head = torch.from_numpy((2.5 * rng.standard_normal((VALID, H))).astype(np.float32))
    seq = [int(x) for x in rng.integers(0, VALID, T + 1)]
    # The replay's module, at the tiny shape: its globals are read at call time.
    R.H, R.MASK_ID = H, MASK
    head_path, mask_path = os.path.join(out, ".head.f32"), os.path.join(out, ".mask.f32")
    head.numpy().tofile(head_path)
    embed[MASK].numpy().tofile(mask_path)
    try:
        df = R.DFlash2(out, head_path, "cpu", mask_path)
    finally:
        os.remove(head_path)
        os.remove(mask_path)
    rows, rec, differ, worst = [], [], 0, float("inf")
    with torch.no_grad():
        ctx = df.context(taps)
        for p in ANCHORS:
            hb = df.blocks(ctx, torch.tensor([p]), embed[seq[p]][None])
            spec = df.drafts(hb, torch.tensor([seq[p]]))[0].tolist()
            after, probs, margin = walk(df, hb[0], seq[p], "after_correction")
            before, _, mb = walk(df, hb[0], seq[p], "before_correction")
            assert after == spec, (p, after, spec)
            worst = min(worst, margin, mb)
            differ += after != before
            rows.append(hb[0])
            rec.append({"pos": p, "token": seq[p], "path": after, "probs": probs, "path_before": before, "margin": margin})
    if worst < 1e-3 or differ < len(ANCHORS) // 3:
        return False, worst, differ
    save_file({"taps": taps.contiguous(), "embed": embed.contiguous(), "head": head.contiguous(),
               "rows": torch.stack(rows).contiguous()}, os.path.join(out, "inputs.safetensors"))
    json.dump({"seed": seed, "window": WINDOW, "valid_vocab": VALID, "anchors": rec, "smallest_margin": worst,
               "anchors_whose_paths_differ_by_softcap_place": differ, "spec": "ops/inkling/dflash2_replay.py DFlash2"},
              open(os.path.join(out, "expected.json"), "w"), indent=1)
    return True, worst, differ


if __name__ == "__main__":
    out = sys.argv[1]
    for seed in range(50):
        ok, worst, differ = make(out, seed)
        print(f"seed {seed}: smallest margin {worst:.4g}, {differ} of {len(ANCHORS)} anchors differ by the softcap place, "
              f"{'kept' if ok else 'refused'}")
        if ok:
            break
    else:
        sys.exit("no seed kept")
