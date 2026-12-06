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
"""The size ladder of Inkling 2 Mini: top-1 agreement with the native model against file size, ours and unsloth's.

    uv run curve.py teacher            # heavy: teacher logits of windows 0-7 again (checked) and of windows 8-11
    uv run curve.py int4               # heavy: layers 20-23, native FP8 experts written again as int4 g128
    uv run curve.py explore            # heavy: the coded experts of one layer alone, 28 arms, windows 8-11
    uv run curve.py order              # light: freezes the order of the steps from `explore`
    uv run curve.py ladder [NAMES...]  # heavy: our rungs on windows 0-7, one process
    uv run curve.py rival RUNG         # heavy: one unsloth file whole on windows 0-7 (RUNG as in the file name)
    uv run curve.py report             # light: the table, the pairs and the CSV

Prereg: proofs/preregistration-inkling-curve-2026-12-05.md. Everything is the harness of 2026-11-22
(`evalfull.py`, `evalfull_arms.py`): same text, same 8 windows, same teacher, same per-window measure. This file only
adds the arms of a ladder and a second set of windows for the choice of the layers.

A rung of ours keeps the lattice experts on some layers and the native experts, as shipped, on the others. The
native file stores layers 0 to 19 in NVFP4 (4.5 bits a weight, 0.573 GB a layer) and layers 20 to 23 in FP8 (8.25
bits, 1.051 GB a layer), so those four layers have a third form, int4 g128 (4.25 bits, 0.541 GB), by the rule of
`llvq-llm/src/embedquant.rs` `quantize_affine`. A step moves one layer up one form. The steps are taken by
decreasing KL bought a GB, where the KL of a form is read with that layer alone coded in the model, on windows 8 to
11, which the curve never uses: the choice and the curve do not share a token.
Below the served file the rungs take the attention records of 2026-11-22: all six matrices (`whole`), the four int4
ones (`attn_int4`) or the two lattice ones (`attn_lattice`).

Rows go to D/curve/: `explore/L{L}.json`, `order.json`, `arms/<name>/w{i}.json` (the row format of
`evalfull_arms.py`, a window already there with the same spec is skipped, one with another spec is refused).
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

CURVE = os.path.join(DATA, "curve")
LAYERS = os.path.join(DATA, "layers")
ATTN = os.path.join(DATA, "lot1-b", "attn")
TABLES = os.path.join(DATA, "lot1-b", "tables")
GGUF_DIR = os.path.join(DATA, "gguf")
OLD_ARMS = os.path.join(DATA, "evalfull", "arms")
INT4 = os.path.join(CURVE, "int4")
INT4_LAYERS = (20, 21, 22, 23)
INT4_BITS = 4.25
TDIR_X = os.path.join(CURVE, "teacher_explore")
EXPLORE_WINDOWS = (8, 9)
CTX = 2048

# unsloth/Inkling-2-Mini-GGUF, file sizes read on the Hub API on 2026-12-05 (bytes / 1e9). Text model only: the
# vision tower is a separate `mmproj` file there, and it is absent from our file too.
RIVALS = {
    "UD-IQ1_S": 7.764, "UD-IQ1_M": 8.024, "UD-IQ2_XXS": 8.486, "UD-Q2_K_XL": 9.139, "UD-IQ3_XXS": 11.663,
    "UD-Q3_K_XL": 13.632, "UD-IQ4_XS": 15.734, "UD-Q4_K_M": 16.611, "UD-Q4_K_XL": 17.630, "UD-Q8_K_XL": 22.867,
}
# Deviation 2: the operator asked for the shortest run, so these two are not read. UD-Q4_K_M sits between two
# neighbours 1 GB apart, and UD-Q8_K_XL is larger than the native model.
RIVALS_SKIPPED = ("UD-Q4_K_M", "UD-Q8_K_XL")
# The two rival files read on 2026-11-22 keep their rows of that day.
RIVAL_OLD = {"UD-IQ2_XXS": "rival_iq2xxs", "UD-Q2_K_XL": "rival_q2kxl"}

# Our sizes, in GB (1e9 bytes). The served pair of files weighs 8.143 GB on disk (*measured*, 2026-11-22). A rung is
# that figure plus or minus what its tensors weigh in the other form (*computed*): the native bytes come from the
# header of the native file, the coded bytes from the journal of 2026-11-22.
SERVED_GB = 8.143
TEXT_PARAMS = 26_070_385_152
EXPERT_WEIGHTS_A_LAYER = 128 * (2304 * 2304 + 2304 * 1152)
LATTICE_BITS = 2.037                      # the experts' rate in the kernel accounting
ATTN_LATTICE_GB = (0.453, 0.057)          # wq_du and wk_dv: 16 bits as shipped, lattice code
ATTN_INT4_GB = (0.835, 0.222)             # wv_dv, wo_ud, gate_attn, wr_du: 16 bits as shipped, int4 g128


def native_layer_gb():
    """{layer: GB of its experts in the native file, scales included}, from the header. Layers 0 to 19 are NVFP4,
    layers 20 to 23 are FP8."""
    with open(NATIVE_FILE, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    per = {}
    for k, v in h.items():
        if ".mlp.experts." in k:
            L = int(k.split(".layers.")[1].split(".")[0])
            per[L] = per.get(L, 0) + v["data_offsets"][1] - v["data_offsets"][0]
    assert len(per) == 24, per
    return {L: b / 1e9 for L, b in per.items()}


def text_native_gb():
    with open(NATIVE_FILE, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in h.items() if not k.startswith("model.visual.")) / 1e9


def form_gb():
    """{layer: {form: GB}} for the forms a layer's experts can take."""
    nat = native_layer_gb()
    out = {}
    for L in range(24):
        out[L] = {"lattice": EXPERT_WEIGHTS_A_LAYER * LATTICE_BITS / 8 / 1e9, "native": nat[L]}
        if L in INT4_LAYERS:
            out[L]["int4"] = EXPERT_WEIGHTS_A_LAYER * INT4_BITS / 8 / 1e9
    return out


def state_after(steps):
    """{layer: form} once `steps` ([form, layer] pairs, in order) are taken from the served file."""
    st = {L: "lattice" for L in range(24)}
    for form, L in steps:
        st[L] = form
    return st


def state_gb(st):
    g = form_gb()
    return SERVED_GB + sum(g[L][f] - g[L]["lattice"] for L, f in st.items())


TABLES_GB = (1.853, 0.521)               # embed and unembed: BF16 as shipped, int4 g64


def state_spec(st, tables=True):
    parts = []
    for form, d in (("lattice", LAYERS), ("int4", INT4)):
        Ls = [L for L, f in st.items() if f == form]
        if Ls:
            parts.append(f"experts:{_layers_key(Ls)}=dir:{d}")
    return ";".join(parts + ([_tables()] if tables else []))


def _layers_key(layers):
    return "+".join(str(L) for L in sorted(layers))


def _tables():
    return (f"model.embed_tokens.weight=table:{os.path.join(TABLES, 'embed.q4g64.llvqraw')};"
            f"lm_head.weight=table:{os.path.join(TABLES, 'unembed.q4g64.llvqraw')}")


def _attn_part(which):
    import evalfull_arms

    return evalfull_arms.spec_of({"lattice": "attn_lattice_only", "int4": "attn_int4_only"}[which], ATTN, TABLES)


def ladder():
    """{name: (spec, size in GB, what it is)} of our rungs, in size order. Needs `order.json` for the k rungs."""
    steps = json.load(open(os.path.join(CURVE, "order.json")))["steps"]
    e_all = f"experts:all=dir:{LAYERS}"
    t = _tables()
    out = {
        "whole": (f"{e_all};attention:all=attn:{ATTN};{t}", SERVED_GB - (ATTN_LATTICE_GB[0] - ATTN_LATTICE_GB[1])
                  - (ATTN_INT4_GB[0] - ATTN_INT4_GB[1]), "lattice experts, coded attention, int4 tables"),
        "attn_int4": (f"{e_all};{_attn_part('int4')};{t}", SERVED_GB - (ATTN_INT4_GB[0] - ATTN_INT4_GB[1]),
                      "lattice experts, the four int4 attention matrices, int4 tables"),
        "attn_lattice": (f"{e_all};{_attn_part('lattice')};{t}", SERVED_GB - (ATTN_LATTICE_GB[0] - ATTN_LATTICE_GB[1]),
                         "lattice experts, the two lattice attention matrices, int4 tables"),
        "k00": (f"{e_all};{t}", SERVED_GB, "the served file"),
    }
    def rung(st):
        n = {f: sum(v == f for v in st.values()) for f in ("lattice", "int4", "native")}
        return (state_spec(st), state_gb(st),
                f"experts: lattice on {n['lattice']} layers, int4 g128 on {n['int4']}, native on {n['native']}; int4 tables")

    for k in range(1, len(steps) + 1):
        out[f"k{k:02d}"] = rung(state_after(steps[:k]))
    # deviation 4: a second order of the same steps, by groups of layers; from step 24 on it is the same state as k
    pb = os.path.join(CURVE, "order_b.json")
    if os.path.exists(pb):
        steps_b = json.load(open(pb))["steps"]
        for k in range(1, 24):
            out[f"b{k:02d}"] = rung(state_after(steps_b[:k]))
        # deviation 5: two rungs that give the tables back to BF16 instead of more expert layers
        for name, st in (("t18", state_after(steps_b[:18])), ("t24", state_after(steps[:24]))):
            n = {f: sum(v == f for v in st.values()) for f in ("lattice", "int4", "native")}
            out[name] = (state_spec(st, tables=False), state_gb(st) + TABLES_GB[0] - TABLES_GB[1],
                         f"experts: lattice on {n['lattice']} layers, int4 g128 on {n['int4']}, native on {n['native']}; BF16 tables")
    return out


B_BOUNDARIES = ("b06", "b18")     # the late group done, then the loop done


def cmd_order_b():
    """Deviation 4. The same 28 steps in another order: the late layers first (19, 18 to native, 20 to 23 to int4),
    then the loop (6 to 17), then the first layers (0 to 5), then 20 to 23 to native. Groups in the order of their
    KL a GB as groups (journal of 2026-11-22); inside a group, by today's KL a GB alone."""
    det = json.load(open(os.path.join(CURVE, "order.json")))["detail"]
    r = {(d["form"], d["layer"]): d["kl_a_gb"] for d in det}
    late = [("native", 19), ("native", 18)] + [("int4", L) for L in INT4_LAYERS]
    groups = [late, [("native", L) for L in range(6, 18)], [("native", L) for L in range(0, 6)],
              [("native", L) for L in INT4_LAYERS]]
    steps = [s for g in groups for s in sorted(g, key=lambda s: -r[s])]
    assert sorted(steps) == sorted((d["form"], d["layer"]) for d in det)
    p = os.path.join(CURVE, "order_b.json")
    if os.path.exists(p):
        sys.exit(f"{p} exists; the order is frozen")
    json.dump({"steps": [list(s) for s in steps],
               "rule": "groups late, loop, first, then FP8; inside a group by KL a GB alone on windows 8 and 9"},
              open(p, "w"), indent=1)
    print(steps)


def facing(everything=False):
    """Our rungs that are read (deviation 2): the served file, the three below it, and the rung that faces each
    unsloth file read (our largest that is not larger). With `everything`, every other rung after them."""
    lad = ladder()
    first = ["k00", "whole", "attn_int4", "attn_lattice"]
    for letter in "kb":
        mine = {n: v for n, v in lad.items() if not n.startswith("b" if letter == "k" else "k") or n == "k00"}
        if letter == "b":
            mine.update({n: v for n, v in lad.items() if n.startswith("k") and int(n[1:]) >= 24})
        for gb in sorted(v for k, v in RIVALS.items() if k not in RIVALS_SKIPPED):
            fit = [n for n, v in mine.items() if v[1] <= gb]
            if fit:
                best = max(fit, key=lambda n: mine[n][1])
                if best not in first:
                    first.append(best)
    first += [n for n in B_BOUNDARIES if n in lad and n not in first]
    return first + ([n for n in lad if n not in first] if everything else [])


def cmd_int4():
    """Layers 20 to 23: the native experts, FP8, written again as int4 g128 by `quantize_affine`'s rule (the value
    rounded to f16, the group's minimum as bias and its range over 15 as scale, both rounded to f16, the code chosen
    against the rounded pair), groups of 128 along the input dimension. Writes the decoded values as raw f32."""
    import nvfp4
    from executor import torch

    for L in INT4_LAYERS:
        d = os.path.join(INT4, f"L{L:02d}")
        if os.path.exists(os.path.join(d, "DONE")):
            continue
        os.makedirs(d, exist_ok=True)
        rep = {}
        for name, w in zip(("w13_hat", "w2_hat"), nvfp4.native_experts(L)):
            v = w.to(torch.float16).to(torch.float32)
            g = v.reshape(*v.shape[:-1], v.shape[-1] // 128, 128)
            mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
            s = ((mx - mn) / 15.0).to(torch.float16).to(torch.float32)
            graded = s > 0
            s = torch.where(graded, s, torch.ones_like(s))
            b = mn.to(torch.float16).to(torch.float32)
            q = torch.floor((g - b) / s + 0.5).clamp(0, 15)
            q = torch.where(graded, q, torch.zeros_like(q))
            hat = (s * q + b).reshape(v.shape)
            rep[name] = {"rel_fro_err": float((hat - w).norm() / w.norm()), "levels_used": int(q.unique().numel())}
            hat.numpy().tofile(os.path.join(d, name + ".f32"))
            del v, g, q, hat
        json.dump(rep, open(os.path.join(d, "DONE"), "w"))
        print(f"int4 L{L:02d} {rep}", flush=True)


# ---------------------------------------------------------------- measuring


def _score(logits, tdir, i, ids_row, V):
    """`evalfull.score_window` with the teacher directory as an argument."""
    from executor import torch

    la = torch.log_softmax(logits.float().cpu()[:-1], -1)
    lt = torch.log_softmax(torch.from_numpy(np.fromfile(os.path.join(tdir, f"w{i}.f32"), dtype=np.float32)
                                            .reshape(CTX, V))[:-1], -1)
    kl = (lt.exp() * (lt - la)).sum(-1)
    tgt = ids_row[1:, None]
    return {"window": i, "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
            "top1_agree": float((la.argmax(-1) == lt.argmax(-1)).float().mean()),
            "nll_teacher": float(-lt.gather(1, tgt).mean()), "nll_arm": float(-la.gather(1, tgt).mean())}


def _ids12():
    import evalkl

    ids, _, _ = evalkl.windows(CTX, 12)
    fp8 = hashlib.sha256(np.asarray(ids[:8].tolist(), dtype=np.uint32).tobytes()).hexdigest()[:16]
    meta = json.load(open(os.path.join(evalkl.TDIR, "teacher.json")))
    if fp8 != meta["tokens_fingerprint"]:
        sys.exit(f"the first 8 windows read {fp8}, the teacher cache says {meta['tokens_fingerprint']}")
    return ids, fp8, meta["vocab"]


def run_arm(name, spec, wins, out_dir, ids, fp8, V, tdir, device="mps", model=None):
    """One arm on the windows `wins` not yet done. Returns the model, with its tensors put back."""
    import model_full
    from executor import Teacher

    h = hashlib.sha256(spec.encode()).hexdigest()[:16]
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    todo = []
    for i in wins:
        p = os.path.join(d, f"w{i}.json")
        if os.path.exists(p):
            if json.load(open(p))["spec_sha"] != h:
                sys.exit(f"{p} was made with another spec; move it away first")
            continue
        todo.append(i)
    if not todo:
        print(f"{name}: windows {list(wins)} already done", flush=True)
        return model
    t0 = time.time()
    student = model_full.parse_student(spec)
    arm = model_full.expert_arm(student)
    teacher = Teacher(device=device, arm=arm, model=model)
    teacher.model.requires_grad_(False)
    teacher.provider = model_full.FastProvider(arm, device)
    plan = model_full.tensor_plan(student, model_full.tensor_names(teacher.model))
    snap = model_full.snapshot(teacher.model, plan)
    subst = model_full.apply_tensor_plan(teacher.model, plan, log=None)
    rows = {}
    try:
        teacher.run(ids[todo], on_logits=lambda j, lg: rows.__setitem__(todo[j], _score(lg, tdir, todo[j], ids[todo[j]], V)),
                    log=None)
    finally:
        model_full.restore(teacher.model, snap)
    for i in todo:
        r = dict(rows[i], spec=spec, spec_sha=h, tokens_fingerprint_of_8=fp8, device=device,
                 n_substituted=len(subst), sec_job=time.time() - t0)
        tmp = os.path.join(d, f"w{i}.json.tmp")
        json.dump(r, open(tmp, "w"), indent=1)
        os.replace(tmp, os.path.join(d, f"w{i}.json"))
    kl = float(np.mean([rows[i]["kl_mean"] for i in todo]))
    t1 = float(np.mean([rows[i]["top1_agree"] for i in todo]))
    print(f"{time.strftime('%T')} {name}: windows {todo} KL {kl:.5f} top1 {100 * t1:.2f}% in {time.time() - t0:.0f}s, "
          f"{len(subst)} non-expert tensors substituted", flush=True)
    return teacher.model


def cmd_teacher(device="mps"):
    """Windows 0-7 again, into the cache the harness reads, and checked against the NLLs recorded on 2026-11-21.
    Then windows 8-11 into D/curve/teacher_explore/."""
    import evalkl
    from executor import Teacher, torch

    meta = json.load(open(os.path.join(evalkl.TDIR, "teacher.json")))
    ids, fp8, V = _ids12()
    t = Teacher(device=device)
    os.makedirs(TDIR_X, exist_ok=True)
    nll = {}

    def keep(i, logits):
        lg = logits.float().cpu()
        lg.numpy().tofile(os.path.join(evalkl.TDIR if i < 8 else TDIR_X, f"w{i}.f32"))
        nll[i] = evalkl.nll_of(torch.log_softmax(lg, -1), ids[i])

    need = [i for i in list(range(8)) + list(EXPLORE_WINDOWS) if not os.path.exists(os.path.join(evalkl.TDIR if i < 8 else TDIR_X, f"w{i}.f32"))]
    if need:
        t.run(ids[need], on_logits=lambda j, lg: keep(need[j], lg), log=None)
    bad = [i for i in need if i < 8 and nll[i] != meta["nll_per_window"][i]]
    out = {"recomputed": need, "nll": {str(i): nll[i] for i in need},
           "recorded_nll_0_7": meta["nll_per_window"], "windows_0_7_differ_from_record": bad,
           "tokens_fingerprint_of_8": fp8, "explore_windows": list(EXPLORE_WINDOWS), "device": device}
    json.dump(out, open(os.path.join(CURVE, "teacher_check.json"), "w"), indent=1)
    print(json.dumps(out))
    if bad:
        sys.exit(f"CONTROL C1 FAILED: windows {bad} do not reproduce the recorded teacher NLL")
    print("CONTROL C1 PASS: the 8 recorded teacher NLLs are reproduced exactly" if need else "teacher cache already there")


def cmd_explore(device="mps"):
    ids, fp8, V = _ids12()
    out = os.path.join(CURVE, "explore")
    model = run_arm("native", "native", EXPLORE_WINDOWS[:1], out, ids, fp8, V, TDIR_X, device)
    r = json.load(open(os.path.join(out, "native", f"w{EXPLORE_WINDOWS[0]}.json")))
    if r["kl_mean"] != 0.0 or r["top1_agree"] != 1.0:
        sys.exit(f"CONTROL C3 FAILED: the native arm reads KL {r['kl_mean']} top-1 {r['top1_agree']} on window 8")
    print("CONTROL C3 PASS: the native arm reads KL 0 and top-1 100 % on window 8", flush=True)
    for L in range(24):
        model = run_arm(f"L{L:02d}", f"experts:{L}=dir:{LAYERS}", EXPLORE_WINDOWS, out, ids, fp8, V, TDIR_X, device, model)
    for L in INT4_LAYERS:
        model = run_arm(f"I{L:02d}", f"experts:{L}=dir:{INT4}", EXPLORE_WINDOWS, out, ids, fp8, V, TDIR_X, device, model)


def cmd_order():
    out = os.path.join(CURVE, "explore")

    def kl_of(name):
        rows = [json.load(open(os.path.join(out, name, f"w{i}.json"))) for i in EXPLORE_WINDOWS]
        return float(np.mean([r["kl_mean"] for r in rows]))

    g = form_gb()
    kl_lat = {L: kl_of(f"L{L:02d}") for L in range(24)}
    kl_i4 = {L: kl_of(f"I{L:02d}") for L in INT4_LAYERS}
    if min(kl_lat.values()) <= 0 or min(kl_i4.values()) <= 0:
        sys.exit("a coded layer reads KL 0 on windows 8 to 11: the measure is blind")
    cand = []
    for L in range(24):
        if L in INT4_LAYERS:
            cand.append(("int4", L, kl_lat[L] - kl_i4[L], g[L]["int4"] - g[L]["lattice"]))
            cand.append(("native", L, kl_i4[L], g[L]["native"] - g[L]["int4"]))
        else:
            cand.append(("native", L, kl_lat[L], g[L]["native"] - g[L]["lattice"]))
    cand.sort(key=lambda c: -c[2] / c[3])
    # a layer reaches native through int4: its second step never comes before its first
    for L in INT4_LAYERS:
        i = next(k for k, c in enumerate(cand) if c[:2] == ("int4", L))
        j = next(k for k, c in enumerate(cand) if c[:2] == ("native", L))
        if j < i:
            cand.insert(i, cand.pop(j))
    p = os.path.join(CURVE, "order.json")
    if os.path.exists(p):
        sys.exit(f"{p} exists; the order is frozen")
    json.dump({"steps": [[c[0], c[1]] for c in cand],
               "detail": [{"form": c[0], "layer": c[1], "kl_bought": c[2], "gb": c[3], "kl_a_gb": c[2] / c[3]} for c in cand],
               "kl_lattice_alone_windows_8_11": {str(L): kl_lat[L] for L in range(24)},
               "kl_int4_alone_windows_8_11": {str(L): kl_i4[L] for L in INT4_LAYERS},
               "rule": "steps by decreasing KL bought a GB, each read with that layer alone coded, windows 8 to 11"},
              open(p, "w"), indent=1)
    for c in cand:
        print(f"L{c[1]:02d} to {c[0]:6s}  KL bought {c[2]:.5f}  for {c[3]:.3f} GB  {c[2] / c[3]:.4f} a GB")


def cmd_ladder(names, device="mps"):
    ids, fp8, V = _ids12()
    import evalkl

    lad = ladder()
    names = names or facing()
    model = None
    for n in names:
        model = run_arm(n, lad[n][0], range(8), os.path.join(CURVE, "arms"), ids, fp8, V, evalkl.TDIR, device, model)
        if n == "k00":
            # control C2: the served file's rows of 2026-11-22, window by window
            for i in range(8):
                a = json.load(open(os.path.join(CURVE, "arms", "k00", f"w{i}.json")))
                b = json.load(open(os.path.join(OLD_ARMS, "experts24_tables", f"w{i}.json")))
                if (a["kl_mean"], a["top1_agree"], a["nll_arm"]) != (b["kl_mean"], b["top1_agree"], b["nll_arm"]):
                    sys.exit(f"CONTROL C2 FAILED on window {i}: {a['kl_mean']} {a['top1_agree']} against "
                             f"{b['kl_mean']} {b['top1_agree']} on 2026-11-22")
            print("CONTROL C2 PASS: the served file reproduces its 8 rows of 2026-11-22 exactly", flush=True)


def cmd_rival(rung, device="mps"):
    import evalkl

    path = os.path.join(GGUF_DIR, f"Inkling-2-Mini-{rung}.gguf")
    stem = os.path.splitext(os.path.basename(path))[0]
    m = os.path.join(DATA, "evalfull", f"ggufmap_{stem}.json")
    if not os.path.exists(path):
        sys.exit(f"{path} is missing")
    if not os.path.exists(m) or set(json.load(open(m))["counts"]) != {"verified"}:
        sys.exit(f"{m}: missing or not fully verified (ggufmap.py verify)")
    ids, fp8, V = _ids12()
    spec = f"experts:all=gguf:{path};nonexperts=gguf:{path}"
    run_arm(f"rival_{rung}", spec, range(8), os.path.join(CURVE, "arms"), ids, fp8, V, evalkl.TDIR, device)


# ---------------------------------------------------------------- reading


def _rows(d):
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "w*.json")))]
    rows.sort(key=lambda r: r["window"])
    return rows if [r["window"] for r in rows] == list(range(8)) else None


def _ladder_of(n):
    """Which ladder a rung of ours is on: A (the frozen order), B (deviation 4), or both."""
    if n.startswith("b"):
        return "B"
    if n.startswith("t"):
        return "T"
    if n.startswith("k") and 1 <= int(n[1:]) <= 23:
        return "A"
    return "both"


def points():
    """Every finished point: {name: dict(who, ladder, size_gb, rows, what)}."""
    out = {}
    if os.path.exists(os.path.join(CURVE, "order.json")):
        for n, (_, gb, what) in ladder().items():
            rows = _rows(os.path.join(CURVE, "arms", n))
            if rows:
                out[n] = {"who": "ours", "ladder": _ladder_of(n), "size_gb": gb, "rows": rows, "what": what}
    for rung, gb in RIVALS.items():
        rows = _rows(os.path.join(CURVE, "arms", f"rival_{rung}"))
        if rows:
            out[f"unsloth {rung}"] = {"who": "unsloth", "ladder": "", "size_gb": gb, "rows": rows,
                                      "what": f"unsloth {rung}, the whole file, Hub head of 2026-12-05"}
        if rung in RIVAL_OLD:
            rows = _rows(os.path.join(OLD_ARMS, RIVAL_OLD[rung]))
            if rows:
                out[f"unsloth {rung} (2026-11-22)"] = {
                    "who": "unsloth-2026-11-22", "ladder": "", "size_gb": gb, "rows": rows,
                    "what": f"unsloth {rung}, the file of revision ae9327c5, read on 2026-11-22"}
    return out


def cmd_report(csv_path=None):
    import evalfull
    from evalkl import boot

    pts = points()
    lines = ["name,who,ladder,size_gb,bits_per_param,kl,kl_lo,kl_hi,top1_pct,ppl_ratio,label,what"]
    agg = {}
    for n, p in sorted(pts.items(), key=lambda kv: kv[1]["size_gb"]):
        a = evalfull.aggregate(p["rows"], 10000)
        agg[n] = a
        label = "measured" if (p["who"] != "ours" or n == "k00") else "measured; size computed"
        lines.append(f"{n},{p['who']},{p['ladder']},{p['size_gb']:.3f},{p['size_gb'] * 8e9 / TEXT_PARAMS:.3f},"
                     f"{a['kl_mean']:.5f},{a['kl_ci95'][0]:.5f},{a['kl_ci95'][1]:.5f},{100 * a['top1_agree']:.2f},"
                     f"{a['ppl_ratio']:.4f},{label},{p['what'].replace(',', ';')}")
        print(f"{n:32s} {p['ladder']:4s} {p['size_gb']:7.3f} GB  {p['size_gb'] * 8e9 / TEXT_PARAMS:5.3f} b/param  "
              f"KL {a['kl_mean']:.4f} [{a['kl_ci95'][0]:.4f}, {a['kl_ci95'][1]:.4f}]  top-1 {100 * a['top1_agree']:.2f} %  "
              f"ppl x{a['ppl_ratio']:.4f}")
    print(f"native text model: {text_native_gb():.3f} GB, top-1 100 % by definition")
    pairs = []
    for lad in ("A", "B", "best"):
        if lad == "best":
            print("\nPAIRS, best: each unsloth file against our rung of lowest KL among those that are not larger "
                  "(every rung read, deviation 5 included; chosen on the curve's own windows)")
        else:
            print(f"\nPAIRS, ladder {lad}: each unsloth file against our largest rung that is not larger (ours minus theirs, by window)")
        ours = sorted(((p["size_gb"], n) for n, p in pts.items()
                       if p["who"] == "ours" and (lad == "best" or p["ladder"] in (lad, "both"))))
        for n, p in sorted(pts.items(), key=lambda kv: kv[1]["size_gb"]):
            if p["who"] != "unsloth":
                continue
            fit = [(gb, m) for gb, m in ours if gb <= p["size_gb"]]
            if not fit:
                print(f"{n:20s} {p['size_gb']:7.3f} GB  no rung of ours is that small")
                continue
            gb, m = min(fit, key=lambda f: agg[f[1]]["kl_mean"]) if lad == "best" else fit[-1]
            dk = [a["kl_mean"] - b["kl_mean"] for a, b in zip(pts[m]["rows"], p["rows"])]
            dt = [100 * (a["top1_agree"] - b["top1_agree"]) for a, b in zip(pts[m]["rows"], p["rows"])]
            ck, ct = boot(dk, 10000), boot(dt, 10000)
            pairs.append({"ladder": lad, "rival": n, "rival_gb": p["size_gb"], "ours": m, "ours_gb": gb,
                          "dkl": float(np.mean(dk)), "dkl_ci95": ck, "dtop1_pts": float(np.mean(dt)), "dtop1_ci95": ct,
                          "ours_lower_kl_windows": int(sum(x < 0 for x in dk))})
            print(f"{n:20s} {p['size_gb']:7.3f} GB  against {m:13s} {gb:7.3f} GB  dKL {np.mean(dk):+.4f} "
                  f"[{ck[0]:+.4f}, {ck[1]:+.4f}]  dtop-1 {np.mean(dt):+.2f} pts [{ct[0]:+.2f}, {ct[1]:+.2f}]  "
                  f"ours lower KL on {sum(x < 0 for x in dk)} of 8")
    json.dump({"points": {n: {"who": p["who"], "ladder": p["ladder"], "size_gb": p["size_gb"], "what": p["what"], **agg[n]}
                          for n, p in pts.items()},
               "pairs": pairs, "text_native_gb": text_native_gb(), "form_gb": form_gb()},
              open(os.path.join(CURVE, "summary.json"), "w"), indent=1)
    if csv_path:
        open(csv_path, "w").write("\n".join(lines) + "\n")
        print(f"wrote {csv_path}")


def main():
    os.makedirs(CURVE, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "teacher":
        cmd_teacher()
    elif mode == "int4":
        cmd_int4()
    elif mode == "explore":
        cmd_explore()
    elif mode == "order":
        cmd_order()
    elif mode == "order_b":
        cmd_order_b()
    elif mode == "ladder":
        cmd_ladder(sys.argv[2:])
    elif mode == "rival":
        cmd_rival(sys.argv[2])
    elif mode == "report":
        cmd_report(sys.argv[2] if len(sys.argv) > 2 else None)
    elif mode == "facing":
        print(" ".join(facing(len(sys.argv) > 2 and sys.argv[2] == "all")))
    elif mode == "sizes":
        g = form_gb()
        print({L: {f: round(v, 4) for f, v in d.items()} for L, d in g.items() if L in (0, 20)})
        top = state_gb({L: "native" for L in range(24)})
        print(f"all experts native, int4 tables: {top:.3f} GB; native text {text_native_gb():.3f} GB")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
