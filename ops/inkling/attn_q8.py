# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "numpy",
#   "safetensors",
#   "tokenizers",
#   "pyarrow",
#   "transformers @ git+https://github.com/huggingface/transformers@046bdb8cc2",
#   "gguf @ git+https://github.com/ggml-org/llama.cpp@690b87d881#subdirectory=gguf-py",
# ]
# ///
"""Lever L1 of `docs/mesures/inkling-150-etude-2026-12-11.txt`, part a: the attention matrices in int8 g64.

    uv run attn_q8.py build             # light: D/attn-q8g64/<param>.f32 and manifest.json, from the native file
    uv run attn_q8.py run ARM           # heavy: one arm on the curve's 8 windows (D/curve/arms/ARM/w{i}.json)
    uv run attn_q8.py report            # light: the arms, paired by window

Prereg: proofs/preregistration-inkling-attn-int8-mac-2026-12-11.md.

The matrices are every row the CUDA kernels `ad_products` and `ad_out` read: wq, wr, the sink, gate_attn, wk, wv, wo,
and the key and value `weight_proj` of the four dynamic layers. Each is the BF16 value of the native file narrowed
to binary16, then `llvq-llm/src/embedquant.rs` `quantize_affine` at 8 bits, groups of 64 along the input (the group's
minimum rounded to f16 as bias, its range over 255 rounded to f16 as scale, the code chosen against the rounded
pair, round half away from zero, clamped to [0, 255]), decoded as `RawTensor::to_f32` decodes: f16(scale) * q +
f16(bias) in float32, two roundings. `inkrun --attn-q8 on` does the same in Rust; the SHA-256 of the decoded values,
in its order, must be the same in both (`manifest.json` here, the `attn_q8.digest` of an inkrun report there).

Arms, everything else as the curve's rows (`curve.py`, harness of 2026-11-22):
  k00_attnq8    the served file (k00: lattice experts, int4 g64 tables) with the attention in int8 g64
  attnq8_only   the attention in int8 g64 alone, every other tensor native: beside attn_int4_only of 2026-11-22
"""

import _threads  # noqa: F401

import glob
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np

from _threads import DATA, NATIVE_FILE

Q8 = os.path.join(DATA, "attn-q8g64")
CURVE_ARMS = os.path.join(DATA, "curve", "arms")
OLD_ARMS = os.path.join(DATA, "evalfull", "arms")
# inkrun's order (`Inkling::round_attention_q8`): native name -> transformers suffix after `model.layers.{L}.`
ORDER = (
    ("attn.wq_du.weight", "self_attn.q_proj.linear.weight"),
    ("attn.wr_du.weight", "self_attn.relative_position_bias.linear.weight"),
    ("attn.attn_sink_proj.weight", "self_attn.sink_proj.weight"),
    ("attn.gate_attn.weight", "self_attn.o_proj.gate_proj.weight"),
    ("attn.wk_dv.weight", "self_attn.k_proj.linear.weight"),
    ("attn.wv_dv.weight", "self_attn.v_proj.linear.weight"),
    ("attn.wo_ud.weight", "self_attn.o_proj.linear.weight"),
    ("attn.k_sconv.weight_proj", "self_attn.k_proj.sconv.weight_proj.weight"),
    ("attn.v_sconv.weight_proj", "self_attn.v_proj.sconv.weight_proj.weight"),
)
GROUP, QMAX = 64, 255.0


def _header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def _bf16(path, h, base, name):
    e = h[name]
    assert e["dtype"] == "BF16", (name, e["dtype"])
    a, b = e["data_offsets"]
    raw = np.fromfile(path, dtype="<u2", count=(b - a) // 2, offset=base + a)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(e["shape"])


def round_q8(w):
    """(decoded f32, number of values binary16 does not hold exactly, relative Frobenius error)."""
    h16 = w.astype(np.float16)
    if not np.isfinite(h16).all():
        sys.exit("a value overflows binary16")
    inexact = int((h16.astype(np.float32) != w).sum())
    v = h16.astype(np.float32)
    rows, cols = v.shape
    assert cols % GROUP == 0, v.shape
    g = v.reshape(rows, cols // GROUP, GROUP)
    mn, mx = g.min(-1, keepdims=True), g.max(-1, keepdims=True)
    s = ((mx - mn) / np.float32(QMAX)).astype(np.float16).astype(np.float32)
    graded = s > 0
    s = np.where(graded, s, np.float32(1.0)).astype(np.float32)
    b = mn.astype(np.float16).astype(np.float32)
    x = (g - b) / s
    q = np.clip(np.where(x >= 0, np.floor(x + np.float32(0.5)), np.ceil(x - np.float32(0.5))), 0, QMAX)
    q = np.where(graded, q, 0).astype(np.float32)
    hat = (s * q + b).astype(np.float32).reshape(rows, cols)
    rel = float(np.linalg.norm((hat - w).astype(np.float64)) / np.linalg.norm(w.astype(np.float64)))
    return hat, inexact, rel


def cmd_build():
    h, base = _header(NATIVE_FILE)
    os.makedirs(Q8, exist_ok=True)
    dig = hashlib.sha256()
    rows, mats, weights, inexact = [], 0, 0, 0
    t0 = time.time()
    for L in range(24):
        for nat, suffix in ORDER:
            name = f"model.llm.layers.{L}.{nat}"
            if name not in h:
                assert "weight_proj" in nat, name
                continue
            w = _bf16(NATIVE_FILE, h, base, name)
            hat, ix, rel = round_q8(w)
            dig.update(hat.astype("<f4").tobytes())
            hat.tofile(os.path.join(Q8, f"model.layers.{L}.{suffix}.f32"))
            rows.append({"layer": L, "native": nat, "param": suffix, "shape": list(w.shape), "bf16_inexact_in_f16": ix,
                         "rel_fro_err": rel})
            mats += 1
            weights += w.size
            inexact += ix
    man = {"digest": dig.hexdigest(), "matrices": mats, "weights": weights, "bf16_inexact_in_f16": inexact,
           "source": NATIVE_FILE, "group": GROUP, "bits": 8, "per_matrix": rows}
    json.dump(man, open(os.path.join(Q8, "manifest.json"), "w"), indent=1)
    rel = [r["rel_fro_err"] for r in rows]
    print(f"built {mats} matrices, {weights} weights, {inexact} BF16 values inexact in binary16, rel fro err "
          f"{min(rel):.5f} to {max(rel):.5f}, sha256 {man['digest']}, {time.time() - t0:.0f}s", flush=True)


def _q8_part():
    if not os.path.exists(os.path.join(Q8, "manifest.json")):
        sys.exit(f"{Q8}/manifest.json missing: run `build` first")
    return ";".join(f"model.layers.*.{suffix}=dir:{Q8}" for _, suffix in ORDER)


def arms():
    import curve

    lad = curve.ladder()
    return {"k00_attnq8": f"{lad['k00'][0]};{_q8_part()}", "attnq8_only": _q8_part()}


def cmd_run(name, device="mps"):
    import curve
    import evalkl

    ids, fp8, V = curve._ids12()
    curve.run_arm(name, arms()[name], range(8), CURVE_ARMS, ids, fp8, V, evalkl.TDIR, device)


def _rows(d):
    R = [json.load(open(p)) for p in glob.glob(os.path.join(d, "w*.json"))]
    return sorted(R, key=lambda r: r["window"])


def _pair(a, b, key):
    """Mean of b - a over the 8 windows, and its bootstrap interval (evalkl.boot, 10,000 resamples, seed 0)."""
    from evalkl import boot

    d = [rb[key] - ra[key] for ra, rb in zip(a, b)]
    return float(np.mean(d)), boot(d, 10000)


def cmd_report():
    import evalfull

    out = {}
    pairs = (("k00_attnq8", os.path.join(CURVE_ARMS, "k00"), os.path.join(CURVE_ARMS, "k00_attnq8")),
             ("attnq8_only", None, os.path.join(CURVE_ARMS, "attnq8_only")),
             ("attn_int4_only", None, os.path.join(OLD_ARMS, "attn_int4_only")),
             ("k00", None, os.path.join(CURVE_ARMS, "k00")))
    for name, base, d in pairs:
        R = _rows(d)
        if len(R) != 8:
            print(f"{name}: {len(R)}/8 windows")
            continue
        s = evalfull.aggregate(R, 10000)
        s["kl_per_window"] = [r["kl_mean"] for r in R]
        s["top1_per_window"] = [r["top1_agree"] for r in R]
        if base:
            B = _rows(base)
            assert [r["window"] for r in B] == [r["window"] for r in R]
            assert all(rb["nll_teacher"] == ra["nll_teacher"] for ra, rb in zip(B, R)), "teacher rows differ"
            s["paired_with"] = base
            for k in ("kl_mean", "top1_agree", "nll_arm"):
                s[f"paired_{k}"] = _pair(B, R, k)
            s["ppl_ratio_against_base"] = float(np.exp(np.mean([r["nll_arm"] for r in R])
                                                       - np.mean([r["nll_arm"] for r in B])))
        out[name] = s
        line = (f"{name:15s} KL {s['kl_mean']:.5f} [{s['kl_ci95'][0]:.5f}, {s['kl_ci95'][1]:.5f}]  "
                f"top1 {100 * s['top1_agree']:.2f}%  ppl x{s['ppl_ratio']:.5f} against native")
        if base:
            (dk, ck), (dt, ct), (dn, cn) = (s["paired_kl_mean"], s["paired_top1_agree"], s["paired_nll_arm"])
            line += (f"\n{'':15s} paired with k00: dKL {dk:+.5f} [{ck[0]:+.5f}, {ck[1]:+.5f}]  "
                     f"dtop1 {100 * dt:+.3f} pp [{100 * ct[0]:+.3f}, {100 * ct[1]:+.3f}]  "
                     f"dNLL {dn:+.6f} [{cn[0]:+.6f}, {cn[1]:+.6f}]  ppl x{s['ppl_ratio_against_base']:.6f}")
        print(line)
    json.dump(out, open(os.path.join(Q8, "report.json"), "w"), indent=1)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("build", "run", "report"):
        sys.exit(__doc__)
    if sys.argv[1] == "build":
        cmd_build()
    elif sys.argv[1] == "run":
        if len(sys.argv) != 3 or sys.argv[2] not in ("k00_attnq8", "attnq8_only"):
            sys.exit("run k00_attnq8|attnq8_only")
        cmd_run(sys.argv[2])
    else:
        cmd_report()


if __name__ == "__main__":
    main()
