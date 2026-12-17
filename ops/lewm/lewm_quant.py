"""Quantize the two trunks of LeWM under one arm of prereg LEWM-G, by
sequential GPTQ capture and the Rust `matquant` binary.

    lewm_quant.py --arm <f32 | any arm matquant accepts> \
                  --seed <s> --windows 8192 --out <dir>

What it does, in order (prereg §2, §4):

1. Loads the f32 checkpoint (pinned sha256), eval mode asserted.
2. Draws `--windows` windows of 4 frames from the `calib` episodes of
   split.json only (`lewm_data.PushTFile.windows`, fixed seed), and hashes
   the (episode, start) list.
3. Quantizes the 72 encoder-trunk and 24 predictor-trunk linears of
   model-inventory.txt, nothing else. Stages in forward order: per encoder
   layer (query+key+value share one input), attention.output.dense,
   intermediate.dense, output.dense; then per predictor layer to_qkv,
   to_out.0, mlp.net.1, mlp.net.4. Each stage's inputs are captured with
   every earlier stage already replaced by its reconstruction; `H = AᵀA/N`
   in float64 on the CPU, N = input rows (tokens). Encoder: 4 frames x 257
   tokens per window. Predictor: the quantized encoder's embeddings
   (after `projector`) of frames 0..2 and their action embeddings, teacher
   forced as `lejepa_forward`: 3 rows per window.
4. Per stage: writes the (W, H) pairs to safetensors, runs `matquant --arm
   --seed`, reads the reconstructions back, substitutes them. Every sidecar
   is kept and merged into `<out>/rates.json`.
5. Asserts that every tensor of the state dict other than the 96 trunk
   weights is bit-identical to the checkpoint, then writes
   `<out>/state_dict.pt` and `<out>/manifest.json`.

`--arm f32` is a passthrough (no capture, no matquant). `--arm identity`
goes through matquant's identity arm; every reconstruction must match the
f32 weight to < 1e-6 relative (Frobenius), else the run exits non-zero
after writing its outputs.

Encoder capture runs layer by layer from a cache of the hidden states that
enter the current layer (6.5 GB at 8,192 windows); the cache is checked
against the full model on a subset of windows, at f32 before any stage and
with the quantized encoder at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

ENC_LAYERS, PRED_LAYERS = 12, 6
CHECK_WINDOWS = 32  # windows on which the layer cache is checked against the full model


# ---------------------------------------------------------------- capture core


class StageDone(Exception):
    """Raised by a capture hook once every target of the stage has been seen
    in the current forward: the rest of the forward is not needed."""


class HessianAccumulator:
    """H = AᵀA/N over the input rows of one linear, float64 on the CPU."""

    def __init__(self, d_in: int):
        import torch

        self.d_in = d_in
        self.sum = torch.zeros(d_in, d_in, dtype=torch.float64)
        self.n = 0

    def add(self, x) -> None:
        # to the CPU first, then to f64: a single .to("cpu", float64) from MPS returns zeros (torch 2.14.1)
        a = x.detach().reshape(-1, self.d_in).to("cpu").to(self.sum.dtype)
        self.sum += a.T @ a
        self.n += a.shape[0]

    def hessian(self):
        assert self.n > 0, "no row captured"
        h = self.sum / self.n
        return (h + h.T) / 2  # exact symmetry; AᵀA is symmetric up to rounding


def _set_weight(model, name: str, w) -> None:
    mod = model.get_submodule(name)
    import torch

    with torch.no_grad():
        mod.weight.copy_(w.to(device=mod.weight.device, dtype=mod.weight.dtype))


def sequential_quantize(model, stages, run_stage, quantize, stop_early: bool = False, log=print):
    """Quantize `stages` in order, each captured after every earlier one is
    substituted.

    stages: list of (stage name, [linear names]) in forward order.
    run_stage(i): runs the forward passes that reach stage i's linears (and
        catches StageDone when stop_early).
    quantize(stage name, {name: (W f32 cpu, H f64 cpu, N)}) -> {name: Ŵ}.
    Returns {stage name: {name: (H, N)}} for inspection.
    """
    seen_h = {}
    for si, (sname, names) in enumerate(stages):
        accs = {n: HessianAccumulator(model.get_submodule(n).in_features) for n in names}
        hit = set()

        def make_hook(n):
            def hook(_mod, inputs):
                accs[n].add(inputs[0])
                hit.add(n)
                if stop_early and len(hit) == len(names):
                    hit.clear()
                    raise StageDone()

            return hook

        handles = [model.get_submodule(n).register_forward_pre_hook(make_hook(n)) for n in names]
        try:
            run_stage(si)
        finally:
            for h in handles:
                h.remove()
        pairs = {}
        for n in names:
            w = model.get_submodule(n).weight.detach().to("cpu").float().clone()
            pairs[n] = (w, accs[n].hessian(), accs[n].n)
            log(f"  capture {n}: N {accs[n].n}, d_in {accs[n].d_in}, N/d_in {accs[n].n / accs[n].d_in:.1f}")
        recon = quantize(sname, pairs)
        for n in names:
            _set_weight(model, n, recon[n])
        seen_h[sname] = {n: (pairs[n][1], pairs[n][2]) for n in names}
    return seen_h


def assert_held_out_identical(orig_sd: dict, sd: dict, trunk_weight_keys) -> int:
    """Every key of `orig_sd` outside `trunk_weight_keys` is present in `sd`
    with the same dtype, shape and bits. Returns how many were checked."""
    import torch

    assert set(orig_sd) == set(sd), "state dict keys differ"
    trunk = set(trunk_weight_keys)
    n = 0
    for k, v in orig_sd.items():
        if k in trunk:
            continue
        w = sd[k]
        if w.dtype != v.dtype or w.shape != v.shape or not torch.equal(w.cpu(), v.cpu()):
            raise AssertionError(f"held-out tensor {k} differs from the checkpoint")
        n += 1
    return n


# ---------------------------------------------------------------- LeWM stages


def lewm_stages():
    st = []
    for L in range(ENC_LAYERS):
        p = f"encoder.encoder.layer.{L}"
        st.append((f"enc{L:02d}.qkv", [f"{p}.attention.attention.{x}" for x in ("query", "key", "value")]))
        st.append((f"enc{L:02d}.attn_out", [f"{p}.attention.output.dense"]))
        st.append((f"enc{L:02d}.fc1", [f"{p}.intermediate.dense"]))
        st.append((f"enc{L:02d}.fc2", [f"{p}.output.dense"]))
    for L in range(PRED_LAYERS):
        p = f"predictor.transformer.layers.{L}"
        st.append((f"pred{L}.to_qkv", [f"{p}.attn.to_qkv"]))
        st.append((f"pred{L}.to_out", [f"{p}.attn.to_out.0"]))
        st.append((f"pred{L}.fc1", [f"{p}.mlp.net.1"]))
        st.append((f"pred{L}.fc2", [f"{p}.mlp.net.4"]))
    return st


class LeWMRunner:
    """The forward passes of each stage, from the calibration windows."""

    def __init__(self, model, frames_u8, actions, transform, device, batch, log=print):
        import torch

        self.torch = torch
        self.model = model
        self.device = device
        self.batch = batch
        self.log = log
        self.n_win = frames_u8.shape[0]
        self.n_frames = frames_u8.shape[1]
        self.actions = torch.from_numpy(actions)  # (n, 4, 10)
        enc = model.encoder
        # hidden states entering encoder layer `self.layer`, (n*4, 257, 192) f32 cpu
        t0 = time.perf_counter()
        hs = []
        with torch.no_grad():
            flat = frames_u8.reshape(-1, *frames_u8.shape[2:])
            for i in range(0, len(flat), batch):
                from lewm_data import preprocess

                px = preprocess(flat[i : i + batch], transform).to(device)
                hs.append(enc.embeddings(px, interpolate_pos_encoding=True).cpu())
        self.cache = torch.cat(hs)
        del hs
        self.layer = 0
        self.emb = None  # (n, 4, 192) after projector, once the encoder is done
        log(f"embeddings of {len(self.cache)} frames, cache {tuple(self.cache.shape)} "
            f"{self.cache.numel() * 4 / 2**30:.2f} GiB, {time.perf_counter() - t0:.1f} s")

    def _layer_forward(self, L, catch):
        torch = self.torch
        layer = self.model.encoder.encoder.layer[L]
        out = None if catch else torch.empty_like(self.cache)
        with torch.no_grad():
            for i in range(0, len(self.cache), self.batch):
                x = self.cache[i : i + self.batch].to(self.device)
                try:
                    y = layer(x)
                except StageDone:
                    continue
                y = y[0] if isinstance(y, tuple) else y
                if out is not None:
                    out[i : i + self.batch] = y.cpu()
        return out

    def advance_to(self, L):
        while self.layer < L:
            t0 = time.perf_counter()
            self.cache = self._layer_forward(self.layer, catch=False)
            self.layer += 1
            self.log(f"  encoder cache advanced to layer {self.layer} ({time.perf_counter() - t0:.1f} s)")

    def finish_encoder(self):
        """Embeddings (after projector) of every window frame, from the cache."""
        torch = self.torch
        self.advance_to(ENC_LAYERS)
        enc = self.model.encoder
        embs = []
        with torch.no_grad():
            for i in range(0, len(self.cache), self.batch):
                x = self.cache[i : i + self.batch].to(self.device)
                cls = enc.layernorm(x)[:, 0]
                embs.append(self.model.projector(cls).cpu())
        self.emb = torch.cat(embs).reshape(self.n_win, self.n_frames, -1)
        self.cache = None  # 6.5 GB freed

    def run_stage(self, si, stages):
        sname = stages[si][0]
        if sname.startswith("enc"):
            L = int(sname[3:5])
            self.advance_to(L)
            self._layer_forward(L, catch=True)
        else:
            if self.emb is None:
                self.finish_encoder()
            self.predictor_forward(catch=True)

    def predictor_forward(self, catch):
        """Teacher forcing as lejepa_forward: frames 0..2 and their actions."""
        torch = self.torch
        outs = []
        with torch.no_grad():
            for i in range(0, self.n_win, self.batch):
                e = self.emb[i : i + self.batch, :3].to(self.device)
                a = self.actions[i : i + self.batch, :3].to(self.device)
                act_emb = self.model.action_encoder(a)
                try:
                    outs.append(self.model.predict(e, act_emb).cpu())
                except StageDone:
                    if not catch:
                        raise
        return torch.cat(outs) if outs else None


# ---------------------------------------------------------------- matquant


def matquant_binary() -> Path:
    return REPO / "target" / "release" / "matquant"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class MatquantQuantizer:
    def __init__(self, binary: Path, arm: str, seed: int, stage_dir: Path, log=print):
        self.binary, self.arm, self.seed, self.dir, self.log = binary, arm, seed, stage_dir, log
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sidecars = []
        self.timings = {}
        self.index = 0

    def __call__(self, sname, pairs):
        import torch
        from safetensors.torch import load_file, save_file

        tag = f"{self.index:03d}-{sname}"
        self.index += 1
        pin = self.dir / f"{tag}.pairs.safetensors"
        pout = self.dir / f"{tag}.recon.safetensors"
        tensors = {}
        for n, (w, h, nrows) in pairs.items():
            tensors[f"{n}.weight"] = w.contiguous()
            tensors[f"{n}.hessian"] = h.to(torch.float64).contiguous()
            tensors[f"{n}.nsamples"] = torch.tensor([float(nrows)], dtype=torch.float64)
        save_file(tensors, str(pin))
        env = dict(os.environ)
        env.setdefault("LLVQ_THREADS", "8")
        t0 = time.perf_counter()
        r = subprocess.run(
            [str(self.binary), "--arm", self.arm, "--in", str(pin), "--out", str(pout), "--seed", str(self.seed)],
            env=env, capture_output=True, text=True,
        )
        dt = time.perf_counter() - t0
        if r.returncode != 0:
            raise SystemExit(f"matquant failed on {tag}:\n{r.stdout}\n{r.stderr}")
        for line in r.stdout.splitlines():
            self.log("  " + line)
        side = json.loads(Path(str(pout) + ".json").read_text())
        side["stage"] = sname
        side["seconds"] = dt
        self.sidecars.append(side)
        self.timings[sname] = dt
        rec = load_file(str(pout))
        out = {}
        for n, (w, _h, _n) in pairs.items():
            q = rec[f"{n}.weight"]
            assert q.shape == w.shape and q.dtype == torch.float32, n
            out[n] = q
        return out


def merge_rates(sidecars, n_params_total: int, n_rows: dict, arm: str) -> dict:
    mats = []
    for s in sidecars:
        for m in s["matrices"]:
            m = dict(m)
            m["stage"] = s["stage"]
            m["rows_N"] = n_rows.get(m["name"])
            m["N_over_d_in"] = m["rows_N"] / m["d_in"] if m["rows_N"] else None
            mats.append(m)
    trunk_w = sum(m["d_out"] * m["d_in"] for m in mats)
    trunk_bits = sum(m["bits"]["total"] for m in mats)
    coded_bits = sum(m["bits"]["code"] + m["bits"]["row_scales_f16"] + m["bits"]["centroids_f16"] for m in mats)
    coded_w = sum(m["d_out"] * m["coded_cols"] for m in mats)
    held = n_params_total - trunk_w
    proxies = sorted(m["proxy_rel"] for m in mats)
    med = proxies[len(proxies) // 2] if len(proxies) % 2 else 0.5 * (proxies[len(proxies) // 2 - 1] + proxies[len(proxies) // 2])
    by_trunk = {}
    for trunk in ("encoder", "predictor"):
        ms = [m for m in mats if m["name"].startswith(trunk + ".")]
        w = sum(m["d_out"] * m["d_in"] for m in ms)
        b = sum(m["bits"]["total"] for m in ms)
        by_trunk[trunk] = {"matrices": len(ms), "weights": w, "bits": b, "bpw": b / w if w else None}
    return {
        "arm": arm,
        "convention": (
            "trunk: matquant's RATE_CONVENTION per matrix (sidecar rate_convention). whole model: "
            "(trunk bits + 32 x every other parameter) / total parameters; parameters = "
            f"model.parameters(), {n_params_total:,}; BatchNorm buffers (running stats, counters) not counted; "
            "biases of trunk linears are held-out parameters at 32 bits"
        ),
        "rate_convention_matquant": sidecars[0]["rate_convention"] if sidecars else None,
        "matrices": mats,
        "totals": {
            "trunk_matrices": len(mats),
            "trunk_weights": trunk_w,
            "trunk_bits": trunk_bits,
            "trunk_bpw": trunk_bits / trunk_w,
            "trunk_bpw_coded": coded_bits / coded_w,
            "by_trunk": by_trunk,
            "held_out_params": held,
            "total_params": n_params_total,
            "whole_model_bits": trunk_bits + 32 * held,
            "whole_model_bpp": (trunk_bits + 32 * held) / n_params_total,
            "median_proxy_rel": med,
            "min_N_over_d_in": min((m["N_over_d_in"] for m in mats if m["N_over_d_in"]), default=None),
        },
    }


# ---------------------------------------------------------------- main


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "?"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True,
                    help="f32 (passthrough), or any arm name matquant accepts, passed through unchanged")
    ap.add_argument("--seed", type=int, required=True, help="matquant base rotation seed")
    ap.add_argument("--windows", type=int, default=8192)
    ap.add_argument("--window-seed", type=int, default=0, help="calibration window draw (fixed across arms)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary", type=Path, default=None, help="matquant binary (default <repo>/target/release/matquant)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=256, help="frames (encoder) or windows (predictor) per forward")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    import numpy as np
    import torch

    import lewm_data as D

    torch.set_num_threads(args.threads)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "a")

    def log(s):
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    t_start = time.perf_counter()
    timings = {}
    model, _ = D.load_lewm(None, args.device)
    assert not any(m.training for m in model.modules())
    orig_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    n_params = sum(p.numel() for p in model.parameters())

    cats = D.trunk_linears()
    trunk = cats["encoder_trunk"] + cats["predictor_trunk"]
    assert len(cats["encoder_trunk"]) == 72 and len(cats["predictor_trunk"]) == 24, {k: len(v) for k, v in cats.items()}
    stages = lewm_stages()
    staged = [n for _, names in stages for n in names]
    assert sorted(staged) == sorted(trunk) and len(set(staged)) == 96, "stage list differs from the inventory's trunks"
    trunk_keys = [f"{n}.weight" for n in trunk]

    manifest = {
        "arm": args.arm,
        "seed": args.seed,
        "windows": args.windows,
        "window_seed": args.window_seed,
        "checkpoint": str(D.CKPT_DIR),
        "checkpoint_sha256": D.CKPT_SHA256,
        "split_sha256": sha256_file(D.SPLIT_PATH),
        "inventory_sha256": sha256_file(D.INVENTORY_PATH),
        "git_head": git_head(),
        "device": args.device,
        "threads": args.threads,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "total_params": n_params,
    }

    if args.arm == "f32":
        rates = {
            "arm": "f32",
            "convention": "passthrough: every parameter at 32 bits",
            "totals": {"trunk_bpw": 32.0, "whole_model_bpp": 32.0, "total_params": n_params},
        }
        recon_report = {}
    else:
        src_binary = (args.binary or matquant_binary()).resolve()
        if not src_binary.exists():
            raise SystemExit(f"{src_binary}: no matquant binary; build it first (see ops/lewm/README.md)")
        # pin: run a private copy, so a rebuild of the source path mid-run cannot change what runs
        binary = out / "matquant"
        shutil.copy2(src_binary, binary)
        manifest["binary_source"] = str(src_binary)
        manifest["binary"] = str(binary)
        manifest["binary_sha256"] = sha256_file(binary)
        manifest["rotation_seed_rule"] = "per matrix: base seed ^ fnv1a64(matrix name), independent of the arm (matquant)"
        manifest["tail_policy"] = ("tail columns (d_in % 24: 16 at attn.to_out, 8 at mlp.net.4) rounded to f16 by "
                                   "matquant and charged 16 bits, as its sidecar's rate_convention states")

        pf = D.PushTFile()
        pf.check_episode_ids()
        split = D.load_split()
        t0 = time.perf_counter()
        win = pf.windows(split["calib"], num_steps=4, n=args.windows, seed=args.window_seed)
        assert set(np.unique(win[:, 0]).tolist()) <= set(split["calib"])
        manifest["window_hash"] = D.window_hash(win)
        manifest["window_episodes"] = int(len(np.unique(win[:, 0])))
        np.save(out / "windows.npy", win)
        frames = pf.window_frames(win, num_steps=4)
        actions = pf.window_actions(win, num_steps=4)
        timings["load_windows"] = time.perf_counter() - t0
        log(f"{len(win)} windows from {manifest['window_episodes']} calib episodes, hash {manifest['window_hash'][:16]}, "
            f"frames {frames.shape} ({timings['load_windows']:.1f} s)")

        transform = D.planner_transform()
        t0 = time.perf_counter()
        runner = LeWMRunner(model, frames, actions, transform, args.device, args.batch, log=log)
        timings["embeddings"] = time.perf_counter() - t0
        check_px = D.preprocess(frames[:CHECK_WINDOWS], transform)  # (c, 4, 3, 224, 224)
        del frames

        def full_emb():
            with torch.no_grad():
                info = model.encode({"pixels": check_px.to(args.device)})
            return info["emb"].cpu()

        ref_f32 = full_emb()

        # the layer cache reproduces the full model at f32, before any stage
        def cache_emb_check(label, reference):
            torch_cache = runner.cache[: CHECK_WINDOWS * 4]
            L0 = runner.layer
            assert L0 == 0
            h = torch_cache.to(args.device)
            with torch.no_grad():
                for L in range(ENC_LAYERS):
                    y = model.encoder.encoder.layer[L](h)
                    h = y[0] if isinstance(y, tuple) else y
                e = model.projector(model.encoder.layernorm(h)[:, 0]).cpu().reshape(CHECK_WINDOWS, 4, -1)
            rel = float((e - reference).norm() / reference.norm())
            log(f"{label}: layer path vs full model, rel {rel:.2e}")
            assert rel < 1e-5, f"{label}: layer path differs from the full model, rel {rel}"
            return rel

        manifest["cache_check_f32_rel"] = cache_emb_check("f32 cache check", ref_f32)

        quant = MatquantQuantizer(binary, args.arm, args.seed, out / "stages", log=log)
        n_rows = {}
        stage_t = {}

        def run_stage(si):
            t = time.perf_counter()
            runner.run_stage(si, stages)
            stage_t[stages[si][0]] = {"capture_s": time.perf_counter() - t}

        def quantize(sname, pairs):
            for n, (_w, _h, N) in pairs.items():
                n_rows[n] = N
            r = quant(sname, pairs)
            stage_t[sname]["matquant_s"] = quant.timings[sname]
            return r

        t0 = time.perf_counter()
        sequential_quantize(model, stages, run_stage, quantize, stop_early=True, log=log)
        timings["sequential"] = time.perf_counter() - t0
        timings["stages"] = stage_t

        # the predictor saw the quantized encoder: recompute both ways on the check windows
        q_full = full_emb()
        q_cache = runner.emb[:CHECK_WINDOWS]
        rel = float((q_full - q_cache).norm() / q_full.norm())
        log(f"quantized encoder: cached embeddings vs full model, rel {rel:.2e}")
        assert rel < 1e-5, f"the predictor's calibration inputs are not the quantized encoder's, rel {rel}"
        manifest["cache_check_quantized_rel"] = rel
        manifest["quantized_vs_f32_emb_rel"] = float((q_full - ref_f32).norm() / ref_f32.norm())

        assert sha256_file(binary) == manifest["binary_sha256"], "the pinned matquant changed during the run"
        rates = merge_rates(quant.sidecars, n_params, n_rows, args.arm)
        recon_report = {}
        for n in trunk:
            w0 = orig_sd[f"{n}.weight"].double()
            w1 = model.get_submodule(n).weight.detach().cpu().double()
            recon_report[n] = float((w1 - w0).norm() / w0.norm())
        rates["recon_rel_fro_python"] = recon_report
        (out / "sidecars.json").write_text(json.dumps(quant.sidecars, indent=1) + "\n")

    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    manifest["held_out_checked"] = assert_held_out_identical(orig_sd, sd, trunk_keys)
    changed = [k for k in trunk_keys if not torch.equal(sd[k], orig_sd[k])]
    manifest["trunk_weights_changed"] = len(changed)
    torch.save(sd, out / "state_dict.pt")
    manifest["state_dict_sha256"] = sha256_file(out / "state_dict.pt")
    (out / "rates.json").write_text(json.dumps(rates, indent=1) + "\n")
    timings["total"] = time.perf_counter() - t_start
    manifest["timings_s"] = timings

    fail = None
    if args.arm == "identity":
        # A matrix whose d_in is not a multiple of 24 has tail columns, which matquant rounds to f16: its
        # round trip is exact to f16 on those columns only, so it gets the bound of the Rust test
        # `identity_round_trips` (2e-4) and the others keep 1e-6.
        tailed = {n for n in recon_report if orig_sd[f"{n}.weight"].shape[1] % 24 != 0}
        worst = max((r for n, r in recon_report.items() if n not in tailed), default=0.0)
        worst_tailed = max((recon_report[n] for n in tailed), default=0.0)
        manifest["identity_max_rel_fro"] = worst
        manifest["identity_max_rel_fro_tailed"] = worst_tailed
        ok = worst < 1e-6 and worst_tailed < 2e-4
        manifest["identity_control"] = "pass" if ok else "FAIL"
        if not ok:
            fail = (f"identity control failed: max rel Frobenius error {worst:.3e} (bound 1e-6), "
                    f"{worst_tailed:.3e} on the {len(tailed)} matrices with f16 tails (bound 2e-4)")
    elif args.arm != "f32":
        same = [n for n, r in recon_report.items() if r == 0.0]
        manifest["trunk_matrices_equal_to_source"] = same
        if same:
            fail = f"{len(same)} quantized matrices equal their source (prereg control 3)"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    t = rates["totals"]
    log(f"done: arm {args.arm} seed {args.seed}, trunk bpw {t['trunk_bpw']:.4f}, whole model {t['whole_model_bpp']:.4f} b/param, "
        f"{timings['total']:.0f} s; wrote {out}/state_dict.pt, rates.json, manifest.json")
    if fail:
        raise SystemExit(fail)


if __name__ == "__main__":
    main()
