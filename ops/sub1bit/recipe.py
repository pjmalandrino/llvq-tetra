#!/usr/bin/env python3
"""The block stage of the whole recipe, in one command.

    recipe.py --model Qwen/Qwen3-0.6B-Base --revision <sha> --out <dir> --save-recon [--device mps] [--seed 0]

What it does, in order:
  1. Find S. S is the first block from which, in that block and in every later one, one constant vector gives the first
     position's key and value with less error than the coded key and value matrices do. Both errors are read on the
     original model, untrained, with the same coder and the same bits as the run. If no block passes, nothing is stored.
  2. Spend the budget (--bpw, bits per projection weight, every stored value included). The attention matrices q, k, v, o
     are products A.B^T whose rank is the one --bpw buys, to the nearest 24. The first-position vectors are paid next. All that is left goes to
     the MLP: the same number of whole hidden neurons in every block, the largest number that fits. --bpw can be any rate:
     from 2.0 on the attention matrices are coded dense, and from about 2.03 every neuron is kept too, which is the plain
     dense code of the seven matrices.
  3. Code and train the model block by block against the original (sandbox.py). From block S on, the first position's
     key and value are the stored constants, and that position no longer enters any statistic or loss.
  4. Read perplexity on WikiText-2 validation. The test split is refused here.
Next command: the global stage. With the stored state (default) it is sink_global.py, which loads the stored vectors;
with --no-sink it is global_tune.py.

Switches that remove one ingredient: --no-sink (nothing stored), --no-neurons (products in the MLP too).
--bpw-legacy RATE replaces --bpw by the earlier rule of sandbox.py and neurons.py, where RATE sizes the codes alone and
the other values come on top (1.0 gives 0.98341 b/w on Qwen3-0.6B), so that earlier runs can be reproduced.
Products and neurons use the same 48-bit code word, so one decoder reads the whole format: a matrix written in words, times
a vector. --product-word 44 codes the products with the 44-bit word of the earlier runs; the ranks follow from --bpw.
--plan-only stops after step 2 and prints the account.

Any option of sandbox.py can follow; DEFAULTS below are the ones of the recipe. The pieces live in metric.py (metric of q, k, v),
metric_ls.py (closed-form down), neurons.py (choice and coding of the neurons) and sink.py (stored first position).
"""
import argparse
import math
import os
import shutil
import sys
from pathlib import Path

DEFAULTS = ["--train", "comp", "--calib", "128", "--holdout", "4", "--steps0", "128", "--steps", "192", "--loss-windows", "2",
            "--firsts", "2048", "--firsts-batch", "64", "--firsts-weight", "1.0", "--eval-split", "validation", "--eval-windows", "20"]
SINK_DIR = os.environ.get("LLVQ_SINK_DIR", os.path.expanduser("~/llvq-sub1bit-runs/ideas/sink"))    # where sink.py is

PRODUCT_CODES = {44: ("tetrak10", 32), 48: ("tetra", 64)}   # bits a word: name in matquant, bits of the constants of two factors


def parse_own(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True, help="commit sha, already in the local Hugging Face cache")
    p.add_argument("--bpw", type=float, default=0.973, help="total bits a projection weight, everything included")
    p.add_argument("--bpw-legacy", type=float, metavar="RATE", help="the earlier accounting, instead of --bpw")
    p.add_argument("--product-word", type=int, choices=sorted(PRODUCT_CODES),
                   help="bits a code word of the products: 48 (default), the word of the neurons, or 44 (default of --bpw-legacy)")
    p.add_argument("--no-sink", action="store_true", help="do not store the first position's state")
    p.add_argument("--no-neurons", action="store_true", help="products in the MLP too")
    p.add_argument("--plan-only", action="store_true", help="find S, print the account, stop")
    for name, what in (("metric", "derived metric for q, k, v"), ("ls-down", "closed-form down"),
                       ("dose", "strength of the closed form chosen by held-out KL")):
        p.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=True, help=what)
    own, rest = p.parse_known_args(argv)
    if own.product_word is None:
        own.product_word = 48 if own.bpw_legacy is None else 44
    if own.bpw_legacy is not None and own.product_word != 44:
        p.error("--bpw-legacy reproduces earlier runs, whose products use the 44-bit word")
    if own.dose and not own.ls_down:
        p.error("--dose wants --ls-down")
    if not own.no_sink and not (own.metric and own.ls_down and own.dose):
        p.error("sink.py is written on top of --metric --ls-down --dose: keep them, or pass --no-sink")
    return own, rest


if __name__ == "__main__":
    OWN, REST = parse_own(sys.argv[1:])
    os.environ["HF_HUB_OFFLINE"] = "1"
    _p = argparse.ArgumentParser(add_help=False)      # thread counts must be set before numpy and torch are imported
    _p.add_argument("--threads", type=int, default=4)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(_p.parse_known_args(REST)[0].threads)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neurons  # noqa: E402  (first: it imports sandbox.py, which must come before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402
sys.path.append(SINK_DIR)
import sink  # noqa: E402

sb, ml = neurons.sb, neurons.ml
F16 = 16                        # every value that is not a code is stored on 16 bits
GROUP = sb.fd.BLOCK             # 24 entries a code word
DENSE_WORD = 48                 # bits a code word of a matrix coded as it is, and of the whole neurons
DENSE_CONSTANTS = 32            # two 16-bit constants of that code a matrix
DENSE = 0                       # the rank that means: not a product, the matrix itself
LEGACY_INDEX = 12               # what neurons.py bills for the index of a kept neuron, whatever the width
RULE_WINDOWS = 16               # calibration windows on which step 1 codes k and v
MLP = ("gate", "up", "down")


# ---------------------------------------------------------------- the account

def words(entries):
    return -(-entries // GROUP)


def matrix_line(t, n, m, rank, word):
    """One matrix coded as it is (rank DENSE), or as a product. The input scales of o are one more trained vector."""
    if rank != DENSE:
        return product_line(t, n, m, rank, word)
    return {"codes": n * words(m) * DENSE_WORD, "scales": F16 * (n + m * (t == "o")), "constants": DENSE_CONSTANTS,
            "indices": 0, "first position": 0}


def product_line(t, n, m, rank, word):
    """An n x m matrix stored as (n x rank) times (rank x m), one scale a row of each factor; o also has one an input column."""
    return {"codes": (rank * words(m) + n * words(rank)) * word, "scales": F16 * (rank + n + m * (t == "o")),
            "constants": PRODUCT_CODES[word][1], "indices": 0, "first position": 0}


def neuron_line(t, n, m, kept, index_bits):
    """gate and up keep `kept` rows; down keeps `kept` columns, and carries the indices of the neurons for the three."""
    if kept == (m if t == "down" else n):
        index_bits = 0                          # every neuron is kept: the plain dense matrix, nothing to index
    rows, columns = (n, kept) if t == "down" else (kept, m)
    return {"codes": rows * words(columns) * DENSE_WORD, "scales": F16 * rows, "constants": DENSE_CONSTANTS,
            "indices": index_bits * kept * (t == "down"), "first position": 0}


def first_position_line(L, start, blocks, hidden, key_size):
    """Key and value from block `start` on, plus the state leaving the last block, which the head reads."""
    values = 2 * key_size * (L >= start) + hidden * (start <= blocks and L == blocks - 1)
    return {"codes": 0, "scales": 0, "constants": 0, "indices": 0, "first position": F16 * values}


def total(lines):
    return sum(sum(line.values()) for line in lines)


def largest(fits, step, limit):
    """The largest multiple of `step` up to `limit` that fits."""
    n = 0
    while n + step <= limit and fits(n + step):
        n += step
    return n


def attention_ranks(shapes, own):
    """The multiple of 24 nearest to the rank whose codes cost --bpw a weight; the earlier rule rounded down.
    From the rate of the dense code on (2 bits), a product would cost more than the matrix itself: the matrix is coded."""
    if own.bpw_legacy is not None:
        return {t: sb.budget_rank(own.bpw_legacy, own.product_word / GROUP, *shapes[t], GROUP) for t in "qkvo"}
    if own.bpw >= DENSE_WORD / GROUP:
        return dict.fromkeys("qkvo", DENSE)
    asked = {t: own.bpw * n * m / (n + m) / (own.product_word / GROUP) for t, (n, m) in shapes.items() if t in "qkvo"}
    return {t: max(1, round(r / GROUP)) * GROUP for t, r in asked.items()}


def make_account(shapes, blocks, start, own):
    """{(block, matrix): {what: bits}} for the whole model, and the size of the MLP container (kept neurons, or rank).

    `start` is S, or blocks + 1 when nothing is stored. Every block gets the same ranks and the same number of neurons."""
    hidden, width, key_size = shapes["up"][1], shapes["up"][0], shapes["k"][0]
    legacy, ranks = own.bpw_legacy is not None, attention_ranks(shapes, own)
    word, index_bits = own.product_word, LEGACY_INDEX if legacy else math.ceil(math.log2(width))
    attention = {t: matrix_line(t, *shapes[t], ranks[t], word) for t in "qkvo"}
    first = [first_position_line(L, start, blocks, hidden, key_size) for L in range(blocks)]
    if own.no_neurons:
        mlp = lambda size: {t: matrix_line(t, *shapes[t], size, word) for t in MLP}
    else:
        mlp = lambda size: {t: neuron_line(t, *shapes[t], size, index_bits) for t in MLP}
    if legacy:
        size = sb.budget_rank(own.bpw_legacy, word / GROUP, *shapes["up"], GROUP) if own.no_neurons else \
            neurons.count(own.bpw_legacy, 0, width, hidden, DENSE_WORD)
    else:
        left = own.bpw * blocks * sum(n * m for n, m in shapes.values()) - total(first) - blocks * total(attention.values())
        fits = lambda s: blocks * total(mlp(s).values()) <= left
        everything = DENSE if own.no_neurons else width
        size = everything if fits(everything) else largest(fits, GROUP if own.no_neurons else 1, hidden if own.no_neurons else width)
        if size == 0 and not fits(everything):
            raise SystemExit(f"--bpw {own.bpw}: nothing is left for the MLP")
    account = {}
    for L in range(blocks):
        account |= {(L, t): line for t, line in (attention | mlp(size)).items()} | {(L, "first"): first[L]}
    return account, size


def check_budget(account, weights, bpw):
    got = total(account.values())
    if got > bpw * weights:
        raise SystemExit(f"the account is over its budget: {got} bits, {got / weights:.6f} b/w for {bpw}")


def check_coded(account, rows):
    """Each line of the account against the bits counted on what was really coded or stored."""
    for r in rows:
        b, line = r["bits"], account[r["block"], r["type"]]
        got = {"codes": b["code"], "scales": b["row_scales"] + b["scales"], "constants": b["centroids"], "indices": b["tail"],
               "first position": r.get("first_position_bits", 0)}
        if got != line or sum(got.values()) != b["total"]:
            raise SystemExit(f"block {r['block']} {r['type']}: the account says {line}, the coded matrix costs {got}")


def print_account(account, weights, log):
    columns = list(next(iter(account.values())))
    log("account, whole model, in bits   " + "".join(f"{c:>16s}" for c in columns) + "           total      b/w")
    for t in (*sb.TYPES, "first"):
        lines = [line for (_, k), line in account.items() if k == t]
        log(f"    {t:27s} " + "".join(f"{sum(x[c] for x in lines):16d}" for c in columns) +
            f"{total(lines):16d}  {total(lines) / weights:.6f}")
    every = account.values()
    log(f"    {'sum':27s} " + "".join(f"{sum(x[c] for x in every):16d}" for c in columns) +
        f"{total(every):16d}  {total(every) / weights:.6f}")


# ---------------------------------------------------------------- the two containers, sized by the budget and not by the spec

class Products:
    """Every matrix as a product of two coded factors, at the rank `ranks` gives it, or coded as it is where that is DENSE."""
    ranks, word = None, None

    def __call__(self, stage, names):
        out = {}
        for name in names:
            if self.ranks[name.split(".")[1]] == DENSE:
                out |= sb.c_mq("tetra", pad=True)(stage, [name])
                continue
            n, m = stage.items[name].shape
            rate = self.ranks[name.split(".")[1]] * self.word / GROUP * (n + m) / (n * m)      # sandbox.py wants a rate
            out |= sb.c_lr_mq(rate, PRODUCT_CODES[self.word][0], self.word)(stage, [name])
        return out


class WholeNeurons:
    """`kept` hidden neurons coded whole, the others dropped. The choice of the neurons and the coding are those of neurons.py."""
    rank, kept, index_bits = 0, None, None      # neurons.Pick reads `rank` and `count`

    def count(self, *_shape):
        return self.kept

    def __call__(self, stage, names):
        got = neurons.c_lrn(None, 0, "tetra", DENSE_WORD)(stage, names)
        for name, (_, bits, _) in got.items():
            if name.endswith(".down"):          # neurons.py bills LEGACY_INDEX bits an index
                extra = (self.index_bits * (self.kept < got[name][0].shape[1]) - LEGACY_INDEX) * self.kept
                bits["tail"] += extra
                bits["total"] += extra
        return got


_parse = sb.parse_compressor
sb.parse_compressor = lambda s: {"whole-neurons": WholeNeurons, "products": Products}[s]() \
    if s in ("whole-neurons", "products") else _parse(s)


def make_spec(own):
    """The container of each matrix, in the notation of sandbox.py."""
    if own.bpw_legacy is None:
        attention, mlp = "products", "whole-neurons"
    else:
        attention, mlp = f"lr:{own.bpw_legacy}:mq:tetrak10:44", f"lrn:{own.bpw_legacy}:0"
    return ",".join([f"*={attention}"] + ([] if own.no_neurons else [f"{t}={mlp}" for t in MLP]))


# ---------------------------------------------------------------- the block stage

class Recipe:
    """Mixin over neurons.Pick and either sink.SinkBox (first position stored) or metric_ls.py's class (nothing stored)."""
    own = None
    account = None
    start_block = None

    def __init__(self, model, *args, **kw):
        if not hasattr(model.layers[0].self_attn, "q_norm"):
            raise SystemExit("metric.py and sink.py are written for Qwen3 blocks (normalised queries and keys)")
        super().__init__(model, *args, **kw)
        self.shapes = {t: tuple(model.layers[0].get_submodule(p).weight.shape) for t, p in sb.ch.PATHS.items()}
        for f in self.fn.values():
            if isinstance(f, Products):
                f.ranks, f.word = attention_ranks(self.shapes, self.own), self.own.product_word

    def _settle(self):
        """Everything the budget decides, once S is known."""
        shapes, blocks = self.shapes, len(self.model.layers)
        start = blocks + 1 if self.start_block is None else self.start_block
        self.weights = blocks * sum(n * m for n, m in shapes.values())
        self.account, size = make_account(shapes, blocks, start, self.own)
        for f in self.fn.values():
            if isinstance(f, Products):
                f.ranks |= dict.fromkeys(MLP, size)
            elif isinstance(f, WholeNeurons):
                f.kept, f.index_bits = size, math.ceil(math.log2(shapes["up"][0]))
        self.log(f"each MLP: products of rank {size or 'dense'}" if self.own.no_neurons else
                 f"each MLP: {size} neurons of {shapes['up'][0]} kept")
        self.log("attention ranks " + ", ".join(f"{t} {r or 'dense'}" for t, r in attention_ranks(shapes, self.own).items()) +
                 f", products in {self.own.product_word}-bit words")
        print_account(self.account, self.weights, self.log)
        if self.own.bpw_legacy is None:
            check_budget(self.account, self.weights, self.own.bpw)
        if self.own.plan_only:
            raise SystemExit(0)

    def step_train(self):
        if self.account is None:
            self._settle()
        L, before = self.L, len(self.rows)
        drift = super().step_train()
        stored = getattr(self.model.layers[L], "sink", None)
        if stored is not None:
            last = L == len(self.model.layers) - 1
            bits = F16 * sum(x.numel() for x in (stored.k, stored.v, stored.h if last else None) if x is not None)
            self.rows.append({"block": L, "type": "first", "compressor": "stored vectors", "n": 0, "m": 0,
                              "first_position_bits": bits, "bits": dict(sb.bits_dict(0, 0), total=bits)})
        check_coded(self.account, self.rows[before:])
        return drift

    def _compress(self, L, mods, stage_types, H):
        """Where the first position's output is stored, it must not weigh in the choice of the neurons."""
        a, keep = self.train, self.train.firsts_weight
        if self.start_block is not None and L >= self.start_block - 1:
            a.firsts_weight = 0.0
        try:
            return super()._compress(L, mods, stage_types, H)
        finally:
            a.firsts_weight = keep

    @torch.no_grad()
    def rule(self, ids):
        """S (step 1 above), or the number of blocks plus one when no block passes. sink.py calls it with the one-token
        sequences; the constants, self.consts, were computed on the first 90 % of them and both errors are read on the rest."""
        kept = {k: getattr(self, k) for k in ("student", "teacher_out", "rows", "log", "out", "clock", "L")}
        self.rows, self.log, self.out, self.clock = [], lambda *_: None, self.tmp / "rule", sb.Clock()
        self.out.mkdir()
        for p in self.model.parameters():
            p.requires_grad_(False)
        windows, first, code = self.teacher[:RULE_WINDOWS], self.firsts["xs"], []
        for self.L, block in enumerate(self.model.layers):
            mods = {t: block.get_submodule(p) for t, p in sb.ch.PATHS.items()}
            self.student, self.teacher_out = windows, self.forward_block(block, windows)
            o = mods["o"].weight.clone()
            H = self._hessian(self._inputs_of(block, mods["q"]))
            coded = ml.MetricLSBox._compress(self, self.L, mods, sb.STAGES[0], H)
            mods["o"].weight.copy_(o)           # coding v moves a change of basis into o: put the original back
            M = torch.from_numpy(np.load(self.out / "gauge" / f"gauge_{self.L:02d}.npz")["M"])
            v = coded["v"].double().view(len(M), M.shape[1], -1)
            coded["v"] = torch.linalg.solve(M, v).reshape(coded["v"].shape).float()
            x = block.input_layernorm(first)[self.firsts["fit"]:, 0]
            true = {t: mods[t](x) for t in "kv"}
            code.append([float(((x @ coded[t].to(x.device).T - y).square().sum(1) / y.square().sum(1)).mean())
                         for t, y in true.items()])
            windows, first = self.teacher_out, self.block_firsts(block, first)
        shutil.rmtree(self.out)
        for k, x in kept.items():
            setattr(self, k, x)
        passes, start = [], len(code) + 1
        for L, by_code in enumerate(code):
            by_constant = self.consts[L][3][:2]
            passes.append(all(c < e for c, e in zip(by_constant, by_code)))
            self.log(f"first position, block {L}: error of one constant k {by_constant[0]:.5f} v {by_constant[1]:.5f}, "
                     f"error of the code k {by_code[0]:.5f} v {by_code[1]:.5f}{', constant better' if passes[-1] else ''}")
        for L in reversed(range(1, len(code))):  # block 0 reads the token itself: never stored
            if not passes[L]:
                break
            start = L
        self.log(f"S = {start}" if start < len(code) else "no block passes: nothing is stored")
        return start


def box_class(own):
    if own.no_sink:
        base = ml.pick(own.metric, own.ls_down, own.dose)
    else:
        base = sink.SinkBox
        base.train_sink = base.dose = True      # one factor an entry of the stored vectors is trained; it folds into them
    return type("RecipeBox", (Recipe, neurons.Pick, base), {"own": own})


def main(own, rest):
    from huggingface_hub import snapshot_download

    a = sb.parse_args([*DEFAULTS, *rest, "--model", own.model, "--spec", make_spec(own)])
    if {"--spec", "--spec-blocks"} & {x.split("=")[0] for x in rest} or a.load_recon or a.fetch or a.selftest or a.train != "comp":
        raise SystemExit("recipe.py sets the containers and the training itself: use sandbox.py for anything else")
    if a.eval_split != "validation":
        raise SystemExit("recipe.py reads validation only")
    if not own.no_sink and not a.firsts:
        raise SystemExit("the stored state is computed on one-token sequences: keep --firsts, or pass --no-sink")
    sb.local_revision = lambda model: Path(
        snapshot_download(model, revision=own.revision, allow_patterns=["*.safetensors", "*.json"])).name
    sb.Sandbox = box_class(own)
    sb.run(a)


if __name__ == "__main__":
    main(OWN, REST)
