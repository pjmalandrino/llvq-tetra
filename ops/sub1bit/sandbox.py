#!/usr/bin/env python3
"""End-to-end sandbox below 2 bits a weight: compress the projections of a small Qwen3 with
pluggable per-matrix compressors, block by block, and read WikiText-2 perplexity. CPU by default.

    sandbox.py --spec "*=lr:1.0:mq:tetra,o=mq:tetra" --out <dir> [--fp-ppl]

A spec is `type=compressor` pairs, types q,k,v,o,gate,up,down, `*` the default:

    fp                       the original weights, 16 bits a weight
    mq:<arm>                 the real code, through target/release/matquant
    mq:<arm>:pad             the same with the input padded to a multiple of 24, so that no column is an
                             f16 tail (on 1024 inputs the tail costs 0.25 bits a weight)
    nq:<d>[:<bits>]          noise model of the direct code: relative block error d, <bits> a block of 24
    lr:<bpw>:<fq>            What = A B^T under the input Hessian; <fq> is
        fp                   continuous factors (the truncation floor): the rank of a 2-bit code at
                             this budget, charged at the 16 bits an entry it really takes
        nq:<d>[:<bits>]      noise-model factors
        mq:<arm>[:<bits>]    factors through matquant; <bits> a block, needed to set the rank when
                             the arm is not a 48-bit one
    bin:<bpw>:<admm|gptq>    binary factors with three scale vectors

`nq` without <bits> reads them from factor_duel.DIRECT. Every nq arm is a MODEL of a code: its bits
are the ones the caller claims. matquant is copied into <out> at the start and that copy is run, so
a rebuild cannot change it mid-run. The first run needs `--fetch` once; every other run is offline.

Capture, as ops/lewm/lewm_quant.py: H = X^T X / tokens on the hidden states of the COMPRESSED
prefix (student stream), stages {q,k,v}, {o}, {gate,up}, {down}. `--intra seq` captures each stage
after the earlier ones of the block are replaced, `--intra par` captures all four with the original
block. The teacher stream (original model) is kept beside it: `Sandbox.block_data()` and the
callables of `Sandbox.hooks` give (student input, teacher input, teacher output) of a block.

`--train` compensates inside each block, against the teacher: loss = mean((block(Xs) - Yt)^2) /
mean(Yt^2), Yt the original block on the teacher input. A coded matrix is frozen as
diag(s1) What diag(s2) with s1, s2 trainable (one s2 for q,k,v and one for gate,up).
    scales   after each coded stage, train the scales of the coded matrices and the two norms
    comp     train every float weight of the block first (`--steps0`), then after each coded stage
             the matrices not yet coded, the scales and the norms (`--steps`)
`--firsts M` adds M sequences of ONE token, random ids of the train split, as a second pair of
streams. The state of position 0 depends on the first token alone, so they are exact position-0
states, and the windows hold only one each. Every step then minimises
    token loss of the window on positions 1.. (whatever --loss says)
    + --firsts-weight * |block(xs) - yt|^2 / |yt|^2 over a minibatch of --firsts-batch of them.
Their last 10 % are held out. The Hessians do not see them.
`--spec-blocks "0-2:*=mq:tetra:pad;27:o=fp"` overrides --spec on block ranges, bounds included; a type
the override does not name keeps its --spec compressor.
The last `--holdout` calibration windows never enter a gradient; every phase logs both losses.

`--device mps` or `cuda` puts the model, the streams and the training on the GPU in float32. Hessian sums, fits,
coding and perplexity sums stay on the CPU in float64. `_compress` takes and returns CPU data on every device.
The original model's perplexity is cached under a name of its own, so that no GPU figure enters a CPU run.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
MATQUANT = REPO / "target" / "release" / "matquant"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--spec", default="*=fp")
    p.add_argument("--spec-blocks", help='overrides by block, "0-2:<spec>;27:<spec>"')
    p.add_argument("--out")
    p.add_argument("--cache", help="token ids and FP perplexities; default <out>/../cache")
    p.add_argument("--calib", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--intra", choices=("seq", "par"), default="seq")
    p.add_argument("--blocks", type=int, help="compress only the first N blocks")
    p.add_argument("--eval-ctx", type=int, default=2048)
    p.add_argument("--eval-windows", default="40", help="a count, or all")
    p.add_argument("--eval-split", choices=("test", "validation"), default="test",
                   help="WikiText-2 split read for perplexity; validation is for choosing between variants")
    p.add_argument("--fp-ppl", action="store_true", help="also the original model's perplexity (cached)")
    p.add_argument("--save-recon", action="store_true", help="write <out>/recon/block_NN.safetensors")
    p.add_argument("--load-recon", metavar="DIR", help="evaluate these stored projections, compress nothing")
    p.add_argument("--train", choices=("none", "scales", "comp"), default="none")
    p.add_argument("--steps0", type=int, default=16, help="comp: steps before anything is coded")
    p.add_argument("--steps", type=int, default=24, help="steps after each coded stage")
    p.add_argument("--lr-w", type=float, default=1e-4, help="float weights")
    p.add_argument("--lr-s", type=float, default=1e-3, help="scales and norms")
    p.add_argument("--loss", choices=("mean", "token", "both"), default="mean", help="mean: total error over "
                   "total energy; token: each position divided by its own energy first; both: their sum. In "
                   "Qwen3-0.6B the first position holds 80 to 99 %% of the energy of blocks 2 to 16: mean fits "
                   "little else, token loses it")
    p.add_argument("--firsts", type=int, default=0, help="one-token sequences trained beside the windows")
    p.add_argument("--firsts-batch", type=int, default=64)
    p.add_argument("--firsts-vocab", action="store_true", help="the one-token sequences are every distinct token "
                   "of the train split, once each, instead of --firsts tokens drawn by frequency: position 0 "
                   "depends on its token alone, so the set to cover is the vocabulary")
    p.add_argument("--firsts-weight", type=float, default=1.0)
    p.add_argument("--holdout", type=int, default=4, help="calibration windows kept out of training")
    p.add_argument("--loss-windows", type=int, help="training windows on which the logged training "
                   "loss is measured; default: as many as --holdout")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu", help="where the model runs and trains")
    p.add_argument("--revision", help="commit sha of --model; default: what the cache calls main")
    p.add_argument("--fetch", action="store_true", help="download the model and the corpus, then exit")
    p.add_argument("--selftest", action="store_true", help="unit checks on block 0; needs --out")
    a = p.parse_args(argv)
    if not (a.fetch or a.out):
        p.error("--out is required")
    if a.selftest and a.device != "cpu":
        p.error("--selftest runs on the CPU")
    return a


if __name__ == "__main__":
    # Both must be in the environment before numpy, torch and huggingface_hub are imported.
    ARGS = parse_args()
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(ARGS.threads)
    if not ARGS.fetch:
        os.environ["HF_HUB_OFFLINE"] = "1"

import factor_duel as fd  # noqa: E402  (first: it sets the OpenBLAS timeout before numpy loads)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import collect_hessians as ch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

TYPES = fd.TYPES
STAGES = (("q", "k", "v"), ("o",), ("gate", "up"), ("down",))
BITS_OF = {d: b for d, b in fd.DIRECT}
F16 = 16


# ---------------------------------------------------------------- device

def device_of(model):
    return model.embed_tokens.weight.device


def tag(device):
    """Suffix of the cached files a device computed: none on the CPU."""
    return "" if torch.device(device).type == "cpu" else f"_{torch.device(device).type}"


def backend(device):
    """torch.mps or torch.cuda, which share synchronize() and empty_cache(); None on the CPU."""
    kind = torch.device(device).type
    return None if kind == "cpu" else getattr(torch, kind)


def memory(device):
    """Peak RSS, and what the GPU holds, which RSS does not count: now for mps, now and at its peak for cuda."""
    kind, gpu = torch.device(device).type, ""
    if kind == "mps":
        gpu = f", GPU {torch.mps.driver_allocated_memory() / 1e9:.2f} GB"
    elif kind == "cuda":
        gpu = f", GPU {torch.cuda.memory_reserved() / 1e9:.2f} GB, peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB"
    return f"peak RSS {fd.rss_gb():.2f} GB{gpu}"


# ---------------------------------------------------------------- data

def _split_ids(model_id, revision, split):
    import pyarrow.parquet as pq
    import transformers
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
                           repo_type="dataset")
    text = "\n\n".join(pq.read_table(path, columns=["text"])["text"].to_pylist())
    tok = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    return np.asarray(tok(text, add_special_tokens=False)["input_ids"], dtype=np.int64)


def split_ids(model_id, revision, split, cache):
    """Token ids of a whole split, tokenized once in a child process (it leaves 2 GB of heap)."""
    path = cache / f"ids_{revision[:12]}_{split}.npy"
    if not path.exists():
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            ids = pool.submit(_split_ids, model_id, revision, split).result()
        tmp = path.with_suffix(f".{os.getpid()}.npy")
        np.save(tmp, ids)
        os.replace(tmp, path)
    return np.load(path)


def grid(ids, ctx):
    n = len(ids) // ctx
    return ids[: n * ctx].reshape(n, ctx)


def local_revision(model_id, revision=None):
    from huggingface_hub import snapshot_download

    return os.path.basename(snapshot_download(model_id, revision=revision, allow_patterns=["*.safetensors", "*.json"]))


def fetch(model_id, revision=None):
    from huggingface_hub import hf_hub_download

    print("model revision", local_revision(model_id, revision))
    for split in ("train", "validation", "test"):
        print(hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
                              repo_type="dataset"))


# ---------------------------------------------------------------- compressors

def bits_dict(code, coded_weights, row_scales=0, centroids=0, tail=0, scales=0):
    """code: everything the block or sign code costs, padding included. The rest is overhead."""
    return {"code": code, "coded_weights": coded_weights, "row_scales": row_scales,
            "centroids": centroids, "tail": tail, "scales": scales,
            "total": code + row_scales + centroids + tail + scales}


def e_fit(W, What, H):
    """tr(D H D^T) / tr(W H W^T) on the undamped H, D = W - What."""
    W = np.asarray(W, dtype=np.float64)
    D = W - What
    return float(np.sum((D @ H) * D) / np.sum((W @ H) * W))


class KeepMat(fd.Mat):
    """fd.Mat whose arms leave their dense reconstruction behind: every factor_duel arm closes by
    calling `errors(What)`, and only the error figures are returned to it."""

    What = None

    def errors(self, What):
        self.What = What
        return super().errors(What)


class Stage:
    """The matrices that share one input: names, weights (f32 numpy), H (f64), and the numpy
    context (damped H, its factor), built only if a compressor asks for it."""

    def __init__(self, items, H, key, tmp, threads, seed):
        self.items, self.H, self.key, self.tmp, self.threads, self.seed = items, H, key, tmp, threads, seed
        self._ctx = None

    @property
    def ctx(self):
        if self._ctx is None:
            # H stands for the held-out matrix too: E_eval is not used here.
            self._ctx = fd.GroupCtx(self.H, self.H, self.key)
        return self._ctx

    def mat(self, name):
        return KeepMat(self.items[name], self.ctx, (name,))

    def matquant(self, arm, pairs):
        """{name: (W, H)} through the Rust binary; {name: (What f32, sidecar entry)}."""
        stem = self.tmp / f"mq_{os.getpid()}"
        pin, pout = f"{stem}.in.safetensors", f"{stem}.out.safetensors"
        t = {}
        for n, (w, h) in pairs.items():
            t[f"{n}.weight"] = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
            t[f"{n}.hessian"] = torch.from_numpy(np.array(h, dtype=np.float64))  # a copy: shared tensors are refused
        save_file(t, pin)
        del t
        r = subprocess.run([str(self.tmp / "matquant"), "--arm", arm, "--in", pin, "--out", pout, "--seed", str(self.seed)],
                           env=dict(os.environ, LLVQ_THREADS=str(self.threads)), capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"matquant failed on {list(pairs)}:\n{r.stdout}\n{r.stderr}")
        rec = load_file(pout)
        with open(pout + ".json") as f:
            side = {m["name"]: m for m in json.load(f)["matrices"]}
        for p in (pin, pout, pout + ".json"):
            os.unlink(p)
        return {n: (rec[f"{n}.weight"].numpy(), side[n]) for n in pairs}


def pin_matquant(tmp):
    """A private copy of the binary; its sha256."""
    tmp.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MATQUANT, tmp / "matquant")
    return hashlib.sha256((tmp / "matquant").read_bytes()).hexdigest()


def mq_bits(side):
    b = side["bits"]
    return bits_dict(b["code"], side["d_out"] * side["coded_cols"], b["row_scales_f16"],
                     b["centroids_f16"], b["tail_f16"])


def refit_rows(WH, What, Hd):
    """The row scales that minimise the error on Hd. They fold into the stored row scale."""
    return fd.row_rescale(np.einsum("ij,ij->i", WH, What), np.einsum("ij,ij->i", What @ Hd, What))


def budget_rank(bpw, e, n, m, step):
    r = int(bpw * n * m / (n + m) / e / step + 1e-9) * step
    if not 0 < r <= min(n, m):
        raise SystemExit(f"budget {bpw} at {e} bits an entry gives rank {r} on {n}x{m}")
    return r


def pad_input(BT, H, block=fd.BLOCK):
    """B^T and H with zero input columns up to a multiple of `block`. The padded inputs do not
    exist, so whatever the code writes there is dropped. The tiny diagonal keeps H definite."""
    r, m = BT.shape
    pad = -m % block
    if not pad:
        return BT, H
    Hp = np.zeros((m + pad, m + pad))
    Hp[:m, :m] = H
    Hp[range(m, m + pad), range(m, m + pad)] = 1e-9 * np.mean(np.diag(H))
    return np.hstack([BT, np.zeros((r, pad))]), Hp


def c_fp(stage, names):
    return {n: (stage.items[n].copy(), bits_dict(F16 * stage.items[n].size, stage.items[n].size), {})
            for n in names}


def c_mq(arm, pad=False):
    def run(stage, names):
        out = {}
        pairs = {n: (stage.items[n], stage.H) for n in names}
        if pad:
            pairs = {n: pad_input(*p) for n, p in pairs.items()}
        for n, (What, side) in stage.matquant(arm, pairs).items():
            What = What[:, : stage.items[n].shape[1]]
            W = np.asarray(stage.items[n], dtype=np.float64)
            s = refit_rows(W @ stage.H, What, stage.H)   # reported only, the output is the code's own
            bits = mq_bits(side)
            if pad:
                bits["coded_weights"] = What.size
            out[n] = (What, bits, {"matquant_proxy_rel": side["proxy_rel"],
                                            "E_fit_if_rows_refit": e_fit(W, s[:, None] * What, stage.H)})
        return out
    return run


def c_nq(d, bits):
    def run(stage, names):
        out = {}
        for n in names:
            mat = stage.mat(n)
            fd.arm_direct(mat, d, fd.rng_for(stage.seed, n, "nq", d))
            size = mat.n * mat.m
            out[n] = (mat.What, bits_dict(bits * size / fd.BLOCK, size, F16 * mat.n), {})
        return out
    return run


def c_lr_fp(bpw):
    def run(stage, names):
        out = {}
        for n in names:
            mat = stage.mat(n)
            r = budget_rank(bpw, 2, mat.n, mat.m, fd.BLOCK)
            A0, BT = mat.balanced(r)
            out[n] = (A0 @ BT, bits_dict(F16 * r * (mat.n + mat.m), mat.n * mat.m), {"rank": r})
        return out
    return run


def c_lr_nq(bpw, d, bits):
    e = bits / fd.BLOCK

    def run(stage, names):
        out = {}
        for n in names:
            mat = stage.mat(n)
            r = budget_rank(bpw, e, mat.n, mat.m, fd.BLOCK)
            next(fd.arm_noise(mat, r, d, fd.rng_for(stage.seed, n, "lr", bpw, d)))   # one round
            out[n] = (mat.What, bits_dict(e * r * (mat.n + mat.m), mat.n * mat.m, F16 * (mat.n + r)),
                      {"rank": r})
        return out
    return run


def c_lr_mq(bpw, arm, bits):
    def run(stage, names):
        # factor_duel.factor_pipeline, one round, with matquant in place of (rotation, GPTQ, quantizer):
        # the binary rotates and damps by itself, so it is handed the undamped, unrotated matrices.
        Hd, mats, todo = stage.ctx.Hd, {}, {}
        for n in names:
            mat = mats[n] = stage.mat(n)
            r = budget_rank(bpw, bits / fd.BLOCK, mat.n, mat.m, fd.BLOCK)
            _, BT = mat.balanced(r)
            BT = fd.random_orthogonal(r, fd.rng_for(stage.seed, n, "lr", bpw, arm)).T @ BT
            todo[f"{n}.B"] = pad_input(BT, stage.H)
        gotB = stage.matquant(arm, todo)
        todo, side = {}, {}
        for n in names:
            mat = mats[n]
            Bq, sB = gotB.pop(f"{n}.B")
            Bq = Bq[:, : mat.m].astype(np.float64)
            HB = Hd @ Bq.T
            Gz = Bq @ HB
            Gz, C = (Gz + Gz.T) / 2, mat.WH @ Bq.T
            todo[f"{n}.A"] = (fd.spd_solve(Gz, C.T).T, Gz)
            side[n] = (Bq, sB, C)
        gotA = stage.matquant(arm, todo)
        out = {}
        for n in names:
            mat, (Bq, sB, C), (Aq, sA) = mats[n], side[n], gotA[f"{n}.A"]
            Aq = Aq.astype(np.float64)
            before = e_fit(mat.W, Aq @ Bq, stage.H)
            s = refit_rows(C, Aq, todo[f"{n}.A"][1])
            b = [mq_bits(x) for x in (sA, sB)]
            both = {k: b[0][k] + b[1][k] for k in b[0]}
            both["coded_weights"] = mat.n * mat.m
            out[n] = ((s[:, None] * Aq) @ Bq, both,
                      {"rank": Bq.shape[0], "padded_cols": -mat.m % fd.BLOCK, "E_fit_before_row_refit": before,
                       "proxy_rel_B": sB["proxy_rel"], "proxy_rel_A": sA["proxy_rel"]})
        return out
    return run


def c_bin(bpw, how):
    def run(stage, names):
        out = {}
        for n in names:
            mat = stage.mat(n)
            r = budget_rank(bpw, 1, mat.n, mat.m, 1)
            rng = fd.rng_for(stage.seed, n, "bin", bpw, how)
            if how == "admm":
                info = {"schedule": fd.arm_bin_admm(mat, r, rng)["schedule"]}
            else:
                info = {"E_fit_rounds": [o["E_fit"] for _, o in fd.arm_bin_gptq(mat, r, rng)]}
            _, SA, SB, s1, l, s2 = mat.best_bin
            What = ((SA * s1[:, None]) * l) @ (SB * s2[:, None]).T
            out[n] = (What, bits_dict(r * (mat.n + mat.m), mat.n * mat.m, scales=F16 * (mat.n + r + mat.m)),
                      dict(info, rank=r))
        return out
    return run


def parse_compressor(s):
    f = s.split(":")

    def noise(v):
        d = float(v[0])
        if len(v) == 2:
            return d, float(v[1])
        if len(v) == 1 and d in BITS_OF:
            return d, BITS_OF[d]
        raise SystemExit(f"{s!r}: give nq:<d>:<bits a block of 24>")

    try:
        if f == ["fp"]:
            return c_fp
        if f[0] == "mq" and len(f) == 2:
            return c_mq(f[1])
        if f[0] == "mq" and f[2:] == ["pad"]:
            return c_mq(f[1], pad=True)
        if f[0] == "nq":
            return c_nq(*noise(f[1:]))
        if f[0] == "lr" and f[2:] == ["fp"]:
            return c_lr_fp(float(f[1]))
        if f[0] == "lr" and f[2] == "nq":
            return c_lr_nq(float(f[1]), *noise(f[3:]))
        if f[0] == "lr" and f[2] == "mq" and len(f) in (4, 5):
            if len(f) == 4 and f[3] not in ("tetra", "leech1c12"):
                raise SystemExit(f"{s!r}: give lr:<bpw>:mq:<arm>:<bits a block>, the rank depends on it")
            return c_lr_mq(float(f[1]), f[3], float(f[4]) if len(f) == 5 else 48)
        if f[0] == "lr2":   # order, rank feedback and widths of the two factors: see product2.py
            import product2
            return product2.parse(sys.modules[__name__], s)
        if f[0] == "bin" and len(f) == 3 and f[2] in ("admm", "gptq"):
            return c_bin(float(f[1]), f[2])
    except (ValueError, IndexError):
        pass
    raise SystemExit(f"unknown compressor {s!r}")


def parse_spec(spec, base=None):
    """{type: compressor string}; every type must be covered, by the spec or by `base`."""
    given = {}
    for part in spec.split(","):
        k, eq, v = part.partition("=")
        if not eq or k not in TYPES + ["*"] or k in given:
            raise SystemExit(f"bad or repeated spec entry {part!r}")
        parse_compressor(v)
        given[k] = v
    out = {t: given.get(t, given.get("*", base and base[t])) for t in TYPES}
    if None in out.values():
        raise SystemExit(f"spec {spec!r} leaves {[t for t in out if out[t] is None]} without a compressor")
    return out


def parse_spec_blocks(text, spec, n_blocks):
    """{block: {type: compressor string}} for the overridden blocks."""
    out, base = {}, parse_spec(spec)
    for part in text.split(";") if text else []:
        blocks, colon, sub = part.partition(":")
        lo, _, hi = blocks.partition("-")
        try:
            lo, hi = int(lo), int(hi or lo)
        except ValueError:
            colon = ""
        if not colon or not 0 <= lo <= hi < n_blocks or any(L in out for L in range(lo, hi + 1)):
            raise SystemExit(f"--spec-blocks {part!r}: want <first>-<last>:<spec>, blocks 0 to {n_blocks - 1}, once each")
        out.update({L: parse_spec(sub, base) for L in range(lo, hi + 1)})
    return out


# ---------------------------------------------------------------- the sandbox

class StageDone(Exception):
    """Raised by the capture hook: the rest of the attention forward is not needed."""


class ScaledLinear(torch.nn.Module):
    """y = diag(s1) What diag(s2) x, What frozen. Scaling the activations instead of the matrix
    keeps the backward pass free of a gradient the size of What."""

    def __init__(self, What, s2):
        super().__init__()
        self.What, self.s2 = What, s2
        self.s1 = torch.ones(What.shape[0], device=What.device, requires_grad=True)

    def forward(self, x):
        return F.linear(x * self.s2, self.What) * self.s1

    def fold(self):
        return self.s1[:, None] * self.What * self.s2


TRAIN_BITS = ("s1: 0 where the compressor already charges a row scale or stores 16-bit entries, else 16 bits an "
              "output row; s2 of o: 16 bits an input column, 0 under bin, which charges it, and where the entries "
              "are 16-bit; s2 of q,k,v and of gate,up: 0, folded into the norm weight; s2 of down: 0, folded into "
              "the rows of up; norms: 16 bits, already in the whole-model count")


def charge_scales(row):
    """Add to a matrix's bits what the trained scales cost under TRAIN_BITS."""
    b, comp = row["bits"], row["compressor"]
    if comp == "fp" or comp.startswith("lr") and comp.endswith(":fp"):
        extra = 0
    else:
        extra = F16 * row["n"] * (not b["row_scales"] and not b["scales"])
        extra += F16 * row["m"] * (row["type"] == "o" and not b["scales"])
    b["scales"] += extra
    b["total"] += extra
    row["bpw_total"] = b["total"] / (row["n"] * row["m"])


class Clock(dict):
    gpu = None         # torch.mps or torch.cuda: wait for the GPU before reading the time

    def add(self, k, t0):
        if self.gpu:
            self.gpu.synchronize()
        dt = time.perf_counter() - t0
        self[k] = self.get(k, 0.0) + dt
        return dt


class Sandbox:
    def __init__(self, model, spec, out, seed=0, intra="seq", threads=4, log=print, save_recon=False,
                 train=None, spec_blocks=None):
        self.model, self.spec, self.out, self.log = model, parse_spec(spec), Path(out), log
        self.seed, self.intra, self.threads, self.save_recon = seed, intra, threads, save_recon
        self.by_block = parse_spec_blocks(spec_blocks, spec, len(model.layers))
        self.fn = {s: parse_compressor(s) for d in (self.spec, *self.by_block.values()) for s in d.values()}
        self.tmp = self.out / "tmp"
        self.matquant_sha256 = pin_matquant(self.tmp)
        self.clock, self.rows, self.device = Clock(), [], device_of(model)
        self.clock.gpu = backend(self.device)
        self.train = train        # None, or the parsed arguments (train, steps0, steps, lr_w, lr_s, ...)
        self.phases = []          # one list a block, filled by `step_train`
        self.hooks = []           # f(sandbox, L, block, student_in, teacher_in, teacher_out), after compression
        self.firsts = None        # student, teacher and teacher output of the one-token sequences
        self.L = 0
        self.student = self.teacher = self.teacher_out = None

    # ---- streams

    def start(self, windows):
        """windows: (N, seq_len) token ids. Both streams are (N, seq_len, hidden)."""
        with torch.no_grad():
            self.student = self.model.embed_tokens(torch.from_numpy(windows).to(self.device))
            pos = torch.arange(windows.shape[1], device=self.device)[None]
            self.pe = self.model.rotary_emb(self.student[:1], pos)
        self.teacher = self.student

    def start_firsts(self, ids):
        """ids: (M,) token ids, each a sequence of its own."""
        with torch.no_grad():
            x = self.model.embed_tokens(torch.from_numpy(ids).to(self.device)[:, None])
            self.pe1 = self.model.rotary_emb(x[:1], torch.zeros(1, 1, dtype=torch.long, device=self.device))
        n = len(ids) - max(1, len(ids) // 10)
        self.firsts = {"xs": x, "xt": x, "yt": None, "fit": n}

    def block_firsts(self, block, x):
        return block(x, attention_mask=None, position_embeddings=self.pe1)

    def _loss_firsts(self, block):
        """Relative error of the first-position states, [train, held out]."""
        f = self.firsts
        e, y = (self.block_firsts(block, f["xs"]) - f["yt"]).square(), f["yt"].square()
        return [round(float(e[c].sum() / y[c].sum()), 6) for c in (slice(None, f["fit"]), slice(f["fit"], None))]

    def forward_block(self, block, x):
        """The whole block on every window. No mask: torch's sdpa then runs causal."""
        return torch.cat([block(x[i:i + 1], attention_mask=None, position_embeddings=self.pe)
                          for i in range(len(x))])

    def block_data(self):
        """(student input, teacher input, teacher output) of the current block `self.L`."""
        if self.teacher_out is None:
            raise RuntimeError("the teacher output exists only while a block is being processed")
        return self.student, self.teacher, self.teacher_out

    # ---- one block

    def _hessian(self, chunks):
        """X^T X / tokens. Each window's product is float32, on the device of the
        window; the sum is float64, on the CPU (collect_hessians.py)."""
        h, n = None, 0
        for x in chunks:
            x = x.reshape(-1, x.shape[-1])
            if h is None:
                h = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64)
            h += (x.T @ x).cpu()
            n += len(x)
        h /= n
        return ((h + h.T) / 2).numpy()

    def _compress(self, L, mods, stage_types, H):
        key = (self.seed, f"L{L}", stage_types[0])
        items = {f"L{L}.{t}": mods[t].weight.detach().cpu().numpy().copy() for t in stage_types}
        stage = Stage(items, H, key, self.tmp, self.threads, self.seed)
        recon, line, spec = {}, [], self.by_block.get(L, self.spec)
        for comp in dict.fromkeys(spec[t] for t in stage_types):
            names = [f"L{L}.{t}" for t in stage_types if spec[t] == comp]
            t0 = time.perf_counter()
            got = self.fn[comp](stage, names)
            dt = self.clock.add(f"compress {comp}", t0)
            for n in names:
                What, bits, info = got[n]
                What = np.ascontiguousarray(What, dtype=np.float32)
                assert What.shape == items[n].shape and np.isfinite(What).all(), n
                E = e_fit(items[n], What, H)
                t = n.split(".")[1]
                self.rows.append({"block": L, "type": t, "compressor": comp, "n": What.shape[0],
                                  "m": What.shape[1], "E_fit": E, "bits": bits,
                                  "bpw_total": bits["total"] / What.size,
                                  "bpw_code": bits["code"] / bits["coded_weights"], **info})
                recon[t] = torch.from_numpy(What)
                line.append(f"{t} {comp} E {E:.4f} b/w {bits['total'] / What.size:.3f}")
            line.append(f"{dt:.1f} s")
        self.log(f"block {L} {'+'.join(stage_types)}: " + " | ".join(line))
        return recon

    @torch.no_grad()
    def step(self):
        """Compress block `self.L`, run the hooks, advance both streams."""
        L, block = self.L, self.model.layers[self.L]
        mods = {t: block.get_submodule(p) for t, p in ch.PATHS.items()}
        N = len(self.student)
        t0 = time.perf_counter()
        self.teacher_out = self.forward_block(block, self.teacher)   # before any weight changes
        self.clock.add("teacher", t0)
        late, recons = {}, {}

        def stage(types, H, t0):
            self.clock.add("capture", t0)
            if self.intra == "par":
                late[types] = H
                return
            put(types, H)

        def put(types, H):
            for t, w in self._compress(L, mods, types, H).items():
                mods[t].weight.copy_(w)
                recons[t] = w

        t0 = time.perf_counter()
        win = lambda x: (x[i:i + 1] for i in range(N))
        stage(STAGES[0], self._hessian(block.input_layernorm(x) for x in win(self.student)), t0)

        t0 = time.perf_counter()
        seen = []

        def grab(_m, args):
            seen.append(args[0].clone())
            raise StageDone

        handle = mods["o"].register_forward_pre_hook(grab)
        for x in win(self.student):
            try:
                block.self_attn(hidden_states=block.input_layernorm(x), attention_mask=None,
                                position_embeddings=self.pe)
            except StageDone:
                pass
        handle.remove()
        stage(STAGES[1], self._hessian(seen), t0)

        t0 = time.perf_counter()
        h = torch.cat([x + mods["o"](y) for x, y in zip(win(self.student), seen)])
        del seen
        z = [block.post_attention_layernorm(x) for x in win(h)]
        stage(STAGES[2], self._hessian(z), t0)

        t0 = time.perf_counter()
        z = [block.mlp.act_fn(mods["gate"](x)) * mods["up"](x) for x in z]
        stage(STAGES[3], self._hessian(z), t0)

        for types, H in late.items():
            put(types, H)
        for f in self.hooks:
            f(self, L, block, *self.block_data())
        t0 = time.perf_counter()
        if self.intra == "par" or self.hooks:
            del h, z
            nxt = self.forward_block(block, self.student)
        else:
            nxt = torch.cat([x + mods["down"](y) for x, y in zip(win(h), z)])
            ref = self.forward_block(block, self.student[:1])
            rel = float((nxt[:1] - ref).norm() / ref.norm())
            assert rel < 1e-4, f"block {L}: staged forward differs from the block, rel {rel}"
        self.clock.add("capture", t0)
        drift = float((nxt - self.teacher_out).cpu().double().square().sum() / self.teacher_out.cpu().double().square().sum())
        if self.save_recon:
            d = self.out / "recon"
            d.mkdir(exist_ok=True)
            save_file({f"layers.{L}.{ch.PATHS[t]}.weight": mods[t].weight.detach().contiguous().cpu() for t in TYPES},
                      str(d / f"block_{L:02d}.safetensors"))
        self.student, self.teacher, self.teacher_out = nxt, self.teacher_out, None
        self.L += 1
        self.log(f"block {L} done: |student - teacher|^2 / |teacher|^2 {drift:.4f}, "
                 f"clock {json.dumps({k: round(v, 1) for k, v in self.clock.items()})}, "
                 f"{memory(self.device)}")
        if self.clock.gpu:
            self.clock.gpu.empty_cache()
        return drift


    # ---- one block, trained against the teacher

    def _inputs_of(self, block, mod):
        """The inputs of `mod` on the student stream, through the block as it stands now."""
        def grab(_m, args):
            self._seen = args[0]
            raise StageDone

        handle = mod.register_forward_pre_hook(grab)
        try:
            for i in range(len(self.student)):
                try:
                    block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)
                except StageDone:
                    pass
                yield self._seen
        finally:
            handle.remove()
            self._seen = None

    def _loss(self, block, idx):
        """Relative squared error on these windows, then the same without the first position, whose
        activations are orders of magnitude larger than the others."""
        num, den = np.zeros(2), np.zeros(2)
        for i in idx:
            y = self.teacher_out[i]
            e = (block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)[0] - y).square().sum(1)
            y = y.square().sum(1)
            num += float(e.sum()), float(e[1:].sum())
            den += float(y.sum()), float(y[1:].sum())
        return [round(float(v), 6) for v in num / den]

    def _train(self, block, name, weights, scales, steps, order, held, shown):
        """One phase: Adam, one window a step, cosine decay to zero."""
        a, row = self.train, {"phase": name, "steps": steps, "float_matrices": len(weights)}
        t0 = time.perf_counter()
        row["train_before"], row["held_before"] = self._loss(block, shown), self._loss(block, held) if held else None
        if self.firsts:
            row["firsts_before"] = self._loss_firsts(block)
        self.clock.add("losses", t0)
        t0 = time.perf_counter()
        params = weights + scales
        for p in params:
            p.requires_grad_(True)
        groups = [{"params": g, "lr": lr} for g, lr in ((weights, a.lr_w), (scales, a.lr_s)) if g]
        opt = torch.optim.Adam(groups)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + np.cos(np.pi * t / max(steps, 1))))
        for _ in range(steps):
            i = next(order)
            with torch.enable_grad():
                y = block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)
                want = self.teacher_out[i:i + 1]
                if self.firsts:
                    f, pick = self.firsts, next(self.firsts["order"])
                    loss = ((y - want).square().mean(-1) / want.square().mean(-1))[:, 1:].mean()
                    loss = loss + a.firsts_weight * F.mse_loss(self.block_firsts(block, f["xs"][pick]), f["yt"][pick]) \
                        / f["yt"][pick].square().mean()
                else:
                    loss = 0
                    if a.loss != "token":
                        loss = F.mse_loss(y, want) / self.y2
                    if a.loss != "mean":
                        loss = loss + ((y - want).square().mean(-1) / want.square().mean(-1)).mean()
                loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        for p in params:
            p.requires_grad_(False)
        row["seconds_per_step"] = round(self.clock.add("train", t0) / max(steps, 1), 3)
        t0 = time.perf_counter()
        row["train_after"], row["held_after"] = self._loss(block, shown), self._loss(block, held) if held else None
        if self.firsts:
            row["firsts_after"] = self._loss_firsts(block)
        self.clock.add("losses", t0)
        self.phases[-1].append(row)
        pair = lambda k: "-" if row[f"{k}_before"] is None else \
            " / ".join(f"{x:.5f} -> {y:.5f}" for x, y in zip(row[f"{k}_before"], row[f"{k}_after"]))
        self.log(f"block {self.L} phase {name}: train {pair('train')}, held out {pair('held')} "
                 f"(all positions / without the first), {row['seconds_per_step']:.2f} s a step" +
                 (f"; firsts train {row['firsts_before'][0]} -> {row['firsts_after'][0]}, held out "
                  f"{row['firsts_before'][1]} -> {row['firsts_after'][1]}" if self.firsts else ""))

    @torch.no_grad()
    def step_train(self):
        """`step` with training: code a stage, let what is still free in the block compensate."""
        a, L, block = self.train, self.L, self.model.layers[self.L]
        mods = {t: block.get_submodule(p) for t, p in ch.PATHS.items()}
        parents = {t: (block.self_attn if t in "qkvo" else block.mlp) for t in TYPES}
        norms = [block.input_layernorm.weight, block.post_attention_layernorm.weight]
        for p in block.parameters():
            p.requires_grad_(False)
        N, t0 = len(self.student), time.perf_counter()
        held = list(range(N - a.holdout, N))
        fit = list(range(N - a.holdout))
        shown = fit[: a.loss_windows or a.holdout or len(fit)]
        rng = fd.rng_for(self.seed, L, "train")

        def cycle():
            while True:
                yield from (int(i) for i in rng.permutation(fit))

        order = cycle()
        self.teacher_out = self.forward_block(block, self.teacher)   # before any weight changes
        if self.firsts:
            f = self.firsts
            f["yt"] = self.block_firsts(block, f["xt"])
            f["entering"] = float((f["xs"] - f["xt"])[f["fit"]:].square().sum() / f["xt"][f["fit"]:].square().sum())
            pick = fd.rng_for(self.seed, L, "firsts")
            size = min(a.firsts_batch, f["fit"])

            def batches():
                while True:
                    p = torch.from_numpy(pick.permutation(f["fit"])).to(self.device)
                    yield from (p[b:b + size] for b in range(0, f["fit"] - size + 1, size))

            f["order"] = batches()
        self.y2 = float(np.mean([float(y.square().mean()) for y in self.teacher_out]))
        self.clock.add("teacher", t0)
        self.phases.append([])
        coded, scales, first_row = {}, [], len(self.rows)
        weights = lambda: [mods[t].weight for t in TYPES if t not in coded] if a.train == "comp" else []
        if a.train == "comp" and self.student is not self.teacher:   # equal streams: nothing to absorb yet
            self._train(block, "0 float", weights(), norms, a.steps0, order, held, shown)
        for types in STAGES:
            t0 = time.perf_counter()
            H = self._hessian(self._inputs_of(block, mods[types[0]]))
            self.clock.add("capture", t0)
            recon = self._compress(L, mods, types, H)
            s2 = torch.ones(H.shape[0], device=self.device)
            for t in types:
                coded[t] = ScaledLinear(recon[t].to(self.device), s2)
                scales.append(coded[t].s1)
                setattr(parents[t], f"{t}_proj", coded[t])
            scales.append(s2)
            self._train(block, "+".join(types), weights(), scales + norms, a.steps, order, held, shown)
        for t, m in coded.items():
            mods[t].weight.copy_(m.fold())
            setattr(parents[t], f"{t}_proj", mods[t])
        for row in self.rows[first_row:]:
            charge_scales(row)
        for f in self.hooks:
            f(self, L, block, *self.block_data())
        t0 = time.perf_counter()
        if self.student is self.teacher:
            self.student = self.student.clone()
        for i in range(N):      # in place: at 32 windows a stream is 270 MB
            self.student[i:i + 1] = block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)
        if self.firsts:
            f = self.firsts
            f["xs"], f["xt"], f["yt"] = self.block_firsts(block, f["xs"]), f["yt"], None
            leaving = float((f["xs"] - f["xt"])[f["fit"]:].square().sum() / f["xt"][f["fit"]:].square().sum())
            self.phases[-1].append({"phase": "firsts stream, held out", "entering": f["entering"], "leaving": leaving})
            self.log(f"block {L} first-position stream, held out: entering {f['entering']:.5f}, leaving {leaving:.5f}")
        self.clock.add("capture", t0)
        nxt = self.student
        drift = sum(float((x - y).square().sum()) for x, y in zip(nxt, self.teacher_out)) / (self.y2 * nxt.numel())
        if self.save_recon:
            d = self.out / "recon"
            d.mkdir(exist_ok=True)
            save_file({f"layers.{L}.{k}": p.detach().contiguous().cpu() for k, p in block.named_parameters()},
                      str(d / f"block_{L:02d}.safetensors"))
        self.teacher, self.teacher_out = self.teacher_out, None
        self.L += 1
        self.log(f"block {L} done: |student - teacher|^2 / |teacher|^2 {drift:.4f}, "
                 f"clock {json.dumps({k: round(v, 1) for k, v in self.clock.items()})}, "
                 f"{memory(self.device)}")
        if self.clock.gpu:
            self.clock.gpu.empty_cache()
        return drift


def load_recon(model, d):
    """Put stored projections (and norms, after training) back into a model; returns how many."""
    params, n = dict(model.named_parameters()), 0
    files = sorted(Path(d).glob("block_*.safetensors"))
    if not files:
        raise SystemExit(f"{d}: no block_*.safetensors")
    with torch.no_grad():
        for f in files:
            for k, w in load_file(str(f)).items():
                params[k].copy_(w)
                n += 1
    return n


@torch.no_grad()
def perplexity(model, windows, log, label):
    """exp(total NLL / total predicted tokens), every window on its own, tied head."""
    head, nll, count, t0 = model.embed_tokens.weight, 0.0, 0, time.perf_counter()
    for i, w in enumerate(windows):
        ids = torch.from_numpy(w).to(head.device)
        h = model(input_ids=ids[None], use_cache=False).last_hidden_state[0, :-1]
        for a in range(0, len(h), 256):
            nll += float(F.cross_entropy(h[a:a + 256] @ head.T, ids[1:][a:a + 256], reduction="none").cpu().double().sum())
        count += len(h)
        if (i + 1) % 4 == 0 or i + 1 == len(windows):
            log(f"{label} window {i + 1}/{len(windows)}: running ppl {np.exp(nll / count):.4f}, "
                f"{(time.perf_counter() - t0) / (i + 1):.1f} s a window")
    return {"ppl": float(np.exp(nll / count)), "windows": len(windows), "tokens": int(windows.size),
            "predicted_tokens": count, "seconds": round(time.perf_counter() - t0, 1)}


def summary(rows, model, compressed_blocks):
    """Rates over all projections (untouched blocks at 16 bits) and over the compressed ones."""
    proj = sum(p.numel() for n, p in model.named_parameters() if "_proj." in n)
    emb = model.embed_tokens.weight.numel()
    total = sum(p.numel() for p in model.parameters())
    done = sum(r["n"] * r["m"] for r in rows)
    bits = sum(r["bits"]["total"] for r in rows)
    code, coded = sum(r["bits"]["code"] for r in rows), sum(r["bits"]["coded_weights"] for r in rows)
    rest = (proj - done) * F16
    whole = lambda e: (bits + rest + emb * e + (total - proj - emb) * F16) / total
    by_type = {t: {"E_fit": float(np.mean([r["E_fit"] for r in rows if r["type"] == t])),
                   "bpw_total": float(np.mean([r["bpw_total"] for r in rows if r["type"] == t]))}
               for t in TYPES if any(r["type"] == t for r in rows)}
    return {"compressed_blocks": compressed_blocks, "matrices": len(rows),
            "bpw_compressed": bits / done if done else None,
            "bpw_compressed_code_only": code / coded if coded else None,
            "bpw_all_projections": (bits + rest) / proj,
            "bpw_all_projections_code_only": (code + rest) / (coded + proj - done),
            "whole_model_bpp_embed16": whole(16), "whole_model_bpp_embed4.5": whole(4.5),
            "projection_weights": proj, "embedding_weights": emb, "total_params": total, "by_type": by_type}


def run(a):
    t_start = time.perf_counter()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache) if a.cache else out.parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "a")

    def log(s):
        for f in (sys.stdout, log_f):
            print(f"[{time.perf_counter() - t_start:7.1f}] {s}", file=f, flush=True)

    parse_spec(a.spec)  # before anything slow
    if a.train != "none" and not 0 <= a.holdout < a.calib:
        raise SystemExit(f"--holdout {a.holdout} leaves no training window of {a.calib}")
    if a.firsts and (a.train == "none" or a.firsts < 10 or a.firsts_batch < 1):
        raise SystemExit("--firsts needs --train scales or comp, at least 10 sequences and a batch of at least 1")
    if a.train != "none" and a.intra != "seq":
        raise SystemExit("--train codes the stages of a block in sequence: --intra par does not apply")
    rev = local_revision(a.model, a.revision)
    calib = grid(split_ids(a.model, rev, "train", cache), a.seq_len)
    test = grid(split_ids(a.model, rev, a.eval_split, cache), a.eval_ctx)
    log(f"spec {a.spec}, model {a.model} at {rev}; {a.eval_split} split: {len(test)} windows of {a.eval_ctx}")
    if a.eval_windows != "all":
        test = test[: int(a.eval_windows)]
    log(f"evaluation on {len(test)} windows, {test.size} tokens")
    idx = np.random.default_rng(a.seed).permutation(len(calib))[: a.calib]
    if not 0 < len(idx) == a.calib:
        raise SystemExit(f"--calib {a.calib}: {len(calib)} windows available")

    model = ch.load_model(a.model, rev).to(a.device)
    n_blocks = len(model.layers)
    shapes = {t: list(m.weight.shape) for (_, t), m in ch.projections(model, a.model, [0]).items()}
    log(f"loaded, {n_blocks} blocks, shapes (out, in) {shapes}, peak RSS {fd.rss_gb():.2f} GB")
    res = {"spec": a.spec, "spec_blocks": a.spec_blocks, "model": a.model, "revision": rev, "args": vars(a),
           "calib_window_indices": idx.tolist()}

    if a.fp_ppl:
        path = cache / f"fp_{rev[:12]}_wt2{a.eval_split}_ctx{a.eval_ctx}_n{len(test)}{tag(a.device)}.json"
        if path.exists():
            res["fp"] = dict(json.loads(path.read_text()), cached=True)
        else:
            res["fp"] = perplexity(model, test, log, "FP")
            path.write_text(json.dumps(res["fp"]) + "\n")
        log(f"FP perplexity {res['fp']['ppl']:.6f}")

    box = Sandbox(model, a.spec, out, a.seed, a.intra, a.threads, log, a.save_recon,
                  a if a.train != "none" else None, a.spec_blocks)
    res["matquant_sha256"] = box.matquant_sha256
    todo = n_blocks if a.blocks is None else min(a.blocks, n_blocks)
    drift = []
    if a.load_recon:
        res["loaded_matrices"] = load_recon(model, a.load_recon)
        log(f"loaded {res['loaded_matrices']} matrices from {a.load_recon}; no rate is reported")
    else:
        box.start(calib[idx])
        if a.firsts:
            ids = split_ids(a.model, rev, "train", cache)
            rng_f = np.random.default_rng([a.seed, 2])
            box.start_firsts(rng_f.permutation(np.unique(ids)) if a.firsts_vocab else rng_f.choice(ids, a.firsts))
        for _ in range(todo):
            drift.append(box.step_train() if box.train else box.step())
        box.student = box.teacher = None
        res.update(summary(box.rows, model, todo), drift=drift)
        if box.train:
            res.update(train_phases=box.phases, train_bits_convention=TRAIN_BITS)
        # Written before the evaluation, so an interrupted run keeps its compression figures.
        (out / "result.json").write_text(json.dumps(dict(res, matrices_detail=box.rows), indent=1) + "\n")

    ev = perplexity(model, test, log, "compressed")
    box.clock["evaluation"] = ev["seconds"]
    res["compressed"] = ev
    res["seconds"] = {k: round(v, 1) for k, v in box.clock.items()}
    res["seconds"]["total"] = round(time.perf_counter() - t_start, 1)
    res["peak_rss_gb"] = round(fd.rss_gb(), 2)
    res["matrices_detail"] = box.rows
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"perplexity {ev['ppl']:.6f} on {ev['windows']} windows" +
        (f" (FP {res['fp']['ppl']:.6f})" if a.fp_ppl else ""))
    if not a.load_recon:
        log("rates " + json.dumps({k: round(v, 4) for k, v in res.items() if "bpw_" in k or "bpp" in k if v}))
        log("E_fit " + json.dumps({t: round(v["E_fit"], 5) for t, v in res["by_type"].items()}))
    log(f"seconds {json.dumps(res['seconds'])}, peak RSS {res['peak_rss_gb']} GB")


# ---------------------------------------------------------------- unit checks

def selftest(a):
    """On block 0: the layer path, the truncation floor, the padding, the bits by hand."""
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache) if a.cache else out.parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    rev = local_revision(a.model, a.revision)
    windows = grid(split_ids(a.model, rev, "train", cache), a.seq_len)[:2]
    model = ch.load_model(a.model, rev)

    # 1. The layer path of the streams equals the full model, before and after compression.
    box = Sandbox(model, "*=nq:0.0854", out, threads=a.threads)   # the fast compressor
    box.start(windows)
    keep = {}
    handles = [model.layers[i].register_forward_hook(lambda _m, _a, o, i=i: keep.__setitem__(i, o.clone()))
               for i in (0, 1)]
    with torch.no_grad():
        model(input_ids=torch.from_numpy(windows[:1]), use_cache=False)
        ref = dict(keep)
        W0 = {t: model.layers[0].get_submodule(p).weight.numpy().copy() for t, p in ch.PATHS.items()}
        Hq = box._hessian(model.layers[0].input_layernorm(x[None]) for x in box.student)
        Ho = []
        h = model.layers[0].self_attn.o_proj.register_forward_pre_hook(lambda _m, x: Ho.append(x[0].clone()))
        box.forward_block(model.layers[0], box.student)
        h.remove()
        Ho = box._hessian(Ho)
    checked = []
    box.hooks.append(lambda s, L, blk, si, ti, to: checked.append((L, si.shape, ti.shape, to.shape)))
    for i in (0, 1):
        box.step()
        rel = float((box.teacher[:1] - ref[i]).norm() / ref[i].norm())
        print(f"block {i}: teacher stream vs full original model, rel {rel:.1e}")
        assert rel < 1e-5
    with torch.no_grad():
        model(input_ids=torch.from_numpy(windows[:1]), use_cache=False)
    rel = float((box.student[:1] - keep[1]).norm() / keep[1].norm())
    print(f"block 1: student stream vs full compressed model, rel {rel:.1e}; hook saw {checked}")
    assert rel < 1e-5 and len(checked) == 2
    for x in handles:
        x.remove()
    del model, box, keep, ref

    tmp = out / "tmp"
    st = {"q": Stage({"q": W0["q"]}, Hq, (0, "L0", "q"), tmp, a.threads, 0),
          "o": Stage({"o": W0["o"]}, Ho, (0, "L0", "o"), tmp, a.threads, 0)}

    # 2. lr:<bpw>:fp is factor_duel's floor_rt.
    for t, bpw in (("q", 1.0), ("o", 0.75)):
        mat = st[t].mat(t)
        r = fd.ranks(bpw, mat.n, mat.m)[0]
        P = mat.spectrum()[0][:, :r]
        want = fd.Mat.errors(mat, P @ (P.T @ mat.W))["E_fit"]
        What, b, info = c_lr_fp(bpw)(st[t], [t])[t]
        got = e_fit(W0[t], What, st[t].H)
        print(f"{t} {mat.n}x{mat.m} lr:{bpw}:fp rank {info['rank']} E {got:.10f}, floor_rt rank {r} E {want:.10f}")
        assert info["rank"] == r and abs(got - want) < 1e-9 * max(want, 1e-3)

    # 3. Padding: B^T has the right shape, and the padded columns cannot reach the output.
    mat = st["q"].mat("q")
    BT = mat.balanced(336)[1]
    P, Hp = pad_input(BT, Hq)
    rec = st["q"].matquant("tetra", {"b": (P, Hp)})["b"]
    cut = rec[0][:, : mat.m]
    x = np.random.default_rng(0).standard_normal((mat.m, 5))
    full = rec[0].astype(np.float64) @ np.vstack([x, np.zeros((P.shape[1] - mat.m, 5))])
    gap = np.abs(full - cut.astype(np.float64) @ x).max() / np.abs(full).max()
    eB, eBp = e_fit(BT, cut, Hq), rec[1]["proxy_rel"]
    print(f"padding {BT.shape} -> {P.shape} -> {cut.shape}: product gap {gap:.1e}, tail bits "
          f"{rec[1]['bits']['tail_f16']}, norm in the dropped columns "
          f"{np.linalg.norm(rec[0][:, mat.m:]) / np.linalg.norm(cut):.3f} of the kept, "
          f"E of B^T kept {eB:.6f}, matquant's on the padded pair {eBp:.6f}")
    assert cut.shape == BT.shape and gap < 1e-13 and rec[1]["bits"]["tail_f16"] == 0
    assert abs(eB - eBp) < 1e-5

    # 4. Bits of q (2048 x 1024) by hand, and the reconstruction each compressor returns.
    n, m = W0["q"].shape
    assert (n, m) == (2048, 1024)
    hand = {
        "fp": 16 * n * m,
        # 42 blocks of 48 bits and 16 tail columns a row, a scale a row, 2 centroids
        "mq:tetra": 48 * 42 * n + 16 * 16 * n + 16 * n + 32,
        "mq:tetra:pad": 48 * 43 * n + 16 * n + 32,
        "nq:0.4557:18": 18 * n * m / 24 + 16 * n,
        "lr:1.0:fp": 16 * 336 * (n + m),
        "lr:1.0:nq:0.0854:48": 2 * 336 * (n + m) + 16 * (n + 336),
        # B^T is padded to 1032 columns: 43 blocks a row; A has 336 = 14 x 24 columns
        "lr:1.0:mq:tetra": 336 * 43 * 48 + 16 * 336 + 32 + n * 14 * 48 + 16 * n + 32,
        "bin:1.0:gptq": 682 * (n + m) + 16 * (n + 682 + m),
        "bin:1.0:admm": 682 * (n + m) + 16 * (n + 682 + m),
    }
    for s, want in hand.items():
        t0 = time.perf_counter()
        What, b, info = parse_compressor(s)(st["q"], ["q"])["q"]
        parts = sum(v for k, v in b.items() if k not in ("total", "coded_weights"))
        print(f"q {s}: bits {b['total']:.0f} by hand {want:.0f} ({want / n / m:.4f} b/w), "
              f"E_fit {e_fit(W0['q'], What, Hq):.5f}, {time.perf_counter() - t0:.1f} s, {info}")
        assert b["total"] == want == parts and What.shape == (n, m)
    print("selftest passed")


if __name__ == "__main__":
    if ARGS.fetch:
        fetch(ARGS.model, ARGS.revision)
    elif ARGS.selftest:
        selftest(ARGS)
    else:
        run(ARGS)
