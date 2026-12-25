#!/usr/bin/env python3
"""recipe.py with one more option: how the kept neurons of the MLP are written. The control of "delete, do not degrade".

    recipe_floor.py --mlp-arm <arm> <any option of recipe.py>

The budget is recipe.py's (--bpw, every stored value included) and so is all the rest: attention, stored first position, choice
of the neurons, training. An arm sets the coder of gate, up and down, and how many neurons are kept:
    REF    the 48-bit Tetra word, 2 bits a number, as many neurons as fit: recipe.py itself, through the code below
    ALL1   every neuron, in the widest lattice word that fits (tetrak<k>, 14 + 3k bits a block of 24)
    MID    the 35-bit word tetrak7, 1.458 bits a number, as many neurons as fit
    S2     a 2-bit scalar on as many neurons as REF; the few bits it spares stay unused
    S3     a 3-bit scalar, as many neurons as fit
The scalar is the one of ideas2/floor/floor.py: uniform levels, one f16 scale a row, rotated basis, error feedback under the
damped second moment, step chosen for each row, scale refit by least squares.
Only the 48-bit word has a decoder in the served kernels: the other arms are measurements, not formats.
Next command: the global stage, unchanged (sink_global.py).
"""
import argparse
import math
import os
import sys
from pathlib import Path

ARMS = ("REF", "ALL1", "MID", "S2", "S3")
FLOOR_DIR = os.environ.get("LLVQ_FLOOR_DIR", os.path.expanduser("~/llvq-sub1bit-runs/ideas2/floor"))    # where floor.py is


def parse_arm(argv):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--mlp-arm", choices=ARMS, required=True)
    own, rest = p.parse_known_args(argv)
    return own.mlp_arm, rest


if __name__ == "__main__":
    ARM, REST = parse_arm(sys.argv[1:])
    os.environ["HF_HUB_OFFLINE"] = "1"
    _p = argparse.ArgumentParser(add_help=False)      # as recipe.py: thread counts come before numpy and torch
    _p.add_argument("--threads", type=int, default=4)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(_p.parse_known_args(REST)[0].threads)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe  # noqa: E402  (first: it imports sandbox.py, which must come before numpy)
import numpy as np  # noqa: E402

sb, neurons = recipe.sb, recipe.neurons


# ---------------------------------------------------------------- the coders

class Lattice:
    """A lattice word of matquant, `word` bits a block of 24, `constants` bits a matrix."""

    def __init__(self, name, word, constants):
        self.name, self.constants = name, constants
        self.row_bits = lambda entries: recipe.words(entries) * word
        self.code = neurons.c_lrn(None, 0, name, word)


class Scalar:
    """2^bits uniform levels, packed row by row."""
    constants = 0

    def __init__(self, bits):
        sys.path.append(FLOOR_DIR)
        import floor
        self.name, self.levels, self.scalar = f"scalar of {bits} bits", 2 ** bits, floor.scalar
        self.row_bits = lambda entries: entries * bits

    def code(self, stage, names):
        """neurons.c_lrn at rank 0, with the scalar in place of the lattice word."""
        out = {}
        for name in names:
            W, kept, dropped = np.asarray(stage.items[name], dtype=np.float64), neurons.SET["I"], neurons.SET["J"]
            down, What = name.endswith(".down"), np.zeros_like(W)
            key = f"{stage.seed}.{name}"
            if down:        # the kept columns absorb what the dropped ones wrote
                Hd = stage.ctx.Hd
                X = W[:, kept] + W[:, dropped] @ np.linalg.solve(Hd[np.ix_(kept, kept)], Hd[np.ix_(kept, dropped)]).T
                What[:, kept] = self.scalar(X, stage.H[np.ix_(kept, kept)], self.levels, key)[0]
            else:
                X = W[kept]
                What[kept] = self.scalar(X, stage.H, self.levels, key)[0]
            bits = sb.bits_dict(len(X) * self.row_bits(X.shape[1]), W.size, row_scales=recipe.F16 * len(X),
                                tail=recipe.LEGACY_INDEX * len(kept) * down)       # WholeNeurons corrects the index, as for neurons.py
            out[name] = (What, bits, {"rank": 0, "kept_neurons": len(kept)})
        return out


TETRA = ("tetra", recipe.DENSE_WORD, recipe.DENSE_CONSTANTS)
narrow = lambda k: (f"tetrak{k}", 14 + 3 * k, 16)


# ---------------------------------------------------------------- the account

_make_account, _neuron_line, _WholeNeurons = recipe.make_account, recipe.neuron_line, recipe.WholeNeurons
CODER = None        # the coder of the arm, read by the two pieces below


def neuron_line(t, n, m, kept, index_bits):
    """recipe.neuron_line for the coder of the arm: only the codes and the constants change."""
    rows, columns = (n, kept) if t == "down" else (kept, m)
    return _neuron_line(t, n, m, kept, index_bits) | {"codes": rows * CODER.row_bits(columns), "constants": CODER.constants}


def make_account(arm):
    def account(shapes, blocks, start, own):
        global CODER
        width = shapes["up"][0]
        if arm == "ALL1":
            for k in reversed(range(11)):
                CODER = Lattice(*narrow(k))
                lines, size = _make_account(shapes, blocks, start, own)
                if size == width:
                    return lines, size
            raise SystemExit(f"--bpw {own.bpw}: no lattice word is narrow enough to keep every neuron")
        if arm == "S2":
            CODER = Lattice(*TETRA)
            _, size = _make_account(shapes, blocks, start, own)
            CODER = Scalar(2)
            index_bits = math.ceil(math.log2(width))
            lines, _ = _make_account(shapes, blocks, start, own)
            return {(L, t): neuron_line(t, *shapes[t], size, index_bits) if t in recipe.MLP else line
                    for (L, t), line in lines.items()}, size
        CODER = {"REF": lambda: Lattice(*TETRA), "MID": lambda: Lattice(*narrow(7)), "S3": lambda: Scalar(3)}[arm]()
        return _make_account(shapes, blocks, start, own)
    return account


# ---------------------------------------------------------------- the block stage

class WholeNeurons(_WholeNeurons):
    def __call__(self, stage, names):
        tetra, neurons.c_lrn = neurons.c_lrn, lambda *_: CODER.code      # recipe.py asks for the Tetra coder here
        try:
            return super().__call__(stage, names)
        finally:
            neurons.c_lrn = tetra


def use_arm(arm, own):
    if own.bpw_legacy is not None or own.no_neurons:
        raise SystemExit("--mlp-arm codes whole neurons under the accounting of --bpw: drop --bpw-legacy and --no-neurons")
    recipe.neuron_line, recipe.make_account, recipe.WholeNeurons = neuron_line, make_account(arm), WholeNeurons
    box_class = recipe.box_class

    def with_note(own):
        box = box_class(own)

        def _settle(self):
            try:
                box._settle(self)
            finally:            # --plan-only leaves by an exception
                self.log(f"MLP arm {arm}: {CODER.name}, {CODER.row_bits(sb.fd.BLOCK) / sb.fd.BLOCK:.3f} bits a number")
        return type("FloorBox", (box,), {"_settle": _settle})

    recipe.box_class = with_note


if __name__ == "__main__":
    OWN, REST = recipe.parse_own(REST)
    use_arm(ARM, OWN)
    recipe.main(OWN, REST)
