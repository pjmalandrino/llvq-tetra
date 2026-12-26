#!/usr/bin/env python3
"""Value channels: a container for the attention matrices v and o, trainable in the block stage. Exploratory.

A value channel is one row of v, inside one value head, with the columns of o that read it: one column for each query head
the value head serves. Dropping a channel shortens both matrices at once. What is stored is a smaller dense v and a smaller
dense o, in the served 48-bit word, so a decoder needs nothing new. q and k are left to their own container.

The basis of a value head is free: v -> T v with o -> o T^-1 leaves the function of the block unchanged. So, when q, k and v
are about to be coded, and once for the block:
  1. each value head is turned to its principal output channels: T = R^T G^(1/2), G being the output metric of v that
     metric.py derives, and R the left singular vectors of G^(1/2) v under the input metric of v (`rotation`);
  2. every channel gets the energy it writes at the block output, weighted as the loss the block trains. It is the rule
     neurons.py applies to the hidden neurons, read on the input of o (`Channels.channel_energy`);
  3. the `count` channels of largest energy stay, whatever head they are in. The others leave v when v is coded, and o when
     o is coded. The set never changes afterwards.
Just before o is coded, its kept columns are solved in closed form against the original state after attention; the solve can
decline, on held-out windows (metric.py, `_refit`). Zero rows and columns stay zero: the matrices are frozen once coded,
and only scales train. This is checked at the end of each block.

`ValueChannels` codes one matrix, `Channels` is the mixin that takes the decisions. recipe_ch.py puts them in the recipe.
For each block, <out>/channels/channels_NN.npz keeps the rows of v that stay and T; neither is read by a decoder, which
gets one mask bit a channel.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metric_ls as ml  # noqa: E402  (first: it imports sandbox.py, which must come before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402

sb, fd = ml.sb, ml.sb.fd
F16 = 16                                # bits of every value that is not a code
CODE, WORD, CONSTANTS = "tetra", 48, 32     # the served word: name in matquant, bits a word, bits of its constants a matrix


# ---------------------------------------------------------------- the account

def lines(count, channels, hidden, rep):
    """Bits of v (count x hidden) and o (hidden x rep count), in the columns of recipe.py's account."""
    words = lambda entries: -(-entries // fd.BLOCK)
    mask = channels * (count < channels)    # one bit a channel; nothing to say when all are kept
    return {"v": {"codes": count * words(hidden) * WORD, "scales": F16 * count, "constants": CONSTANTS,
                  "indices": mask, "first position": 0},
            "o": {"codes": hidden * words(rep * count) * WORD, "scales": F16 * (hidden + rep * count), "constants": CONSTANTS,
                  "indices": 0, "first position": 0}}


def largest_count(bpw, channels, hidden, rep):
    """The most channels whose v and o cost at most `bpw` a weight of the full v and o, everything included.
    The step makes the columns of o fill whole words."""
    budget = bpw * (channels * hidden + hidden * rep * channels)
    fits = lambda count: sum(sum(line.values()) for line in lines(count, channels, hidden, rep).values()) <= budget
    if fits(channels):
        return channels
    step = fd.BLOCK // math.gcd(fd.BLOCK, rep)
    count = max((c for c in range(step, channels, step) if fits(c)), default=0)
    if not count:
        raise SystemExit(f"{bpw} b/w buys no value channel")
    return count


# ---------------------------------------------------------------- the container

class ValueChannels:
    """Codes the kept rows of v, or the kept columns of o, as one dense matrix in the served word. The rest is zero."""
    count = None        # channels a block, set from the budget
    rows = None         # rows of v that stay, sorted; set for each block by `Channels.cut`
    columns = None      # columns of o that read them, sorted

    def keep(self, rows, head_size, rep):
        head, channel = np.divmod(np.sort(rows), head_size)
        self.rows = np.sort(rows)
        self.columns = np.sort(np.concatenate([(head * rep + r) * head_size + channel for r in range(rep)]))

    def __call__(self, stage, names):
        out = {}
        for name in names:
            W, H, t = np.asarray(stage.items[name], dtype=np.float64), stage.H, name.split(".")[1]
            if t == "v":
                X, where = W[self.rows], np.ix_(self.rows, range(W.shape[1]))
            elif t == "o":      # the inputs of the other columns are exactly zero: v is already coded
                X, where = W[:, self.columns], np.ix_(range(len(W)), self.columns)
                H = H[np.ix_(self.columns, self.columns)]
            else:
                raise SystemExit(f"value channels are for v and o, not {t}")
            got, side = stage.matquant(CODE, {name: sb.pad_input(X, H)})[name]
            What = np.zeros_like(W)
            What[where] = got[:, : X.shape[1]]
            bits = sb.mq_bits(side)
            bits["coded_weights"] = W.size
            if t == "v":
                bits["tail"] += len(W) * (len(self.rows) < len(W))      # the mask
            else:
                bits["scales"] += F16 * len(self.columns)               # one trained scale a kept input column
            bits["total"] = sum(v for k, v in bits.items() if k not in ("total", "coded_weights"))
            out[name] = (What, bits, {"kept_channels": len(self.rows)})
        return out


_parse = sb.parse_compressor
sb.parse_compressor = lambda s: ValueChannels() if s == "value-channels" else _parse(s)


# ---------------------------------------------------------------- the rotation

def rotation(v, o, G, A):
    """T, one square matrix a value head: T v has its output channels in principal order, o T^-1 undoes it.

    v (heads, head size, hidden), o (hidden, heads, rep, head size), G (heads, head size, head size) the output metric of v,
    A (hidden, hidden) its input metric. One number for the block keeps the norm of o, which still trains at a fixed rate."""
    root, T = np.linalg.cholesky(fd.damped(A, fd.DAMP)), np.empty_like(G)
    for g, metric in enumerate(G):
        ev, U = np.linalg.eigh(metric)
        assert ev[0] > 0, "the output metric of v is not positive"
        half = (U * np.sqrt(ev)) @ U.T
        T[g] = np.linalg.svd(half @ v[g] @ root, full_matrices=False)[0].T @ half
    return T * (np.linalg.norm(turn_o(o, T)) / np.linalg.norm(o))


def turn_o(o, T):
    return np.einsum("aghi,gij->aghj", o, np.linalg.inv(T))


def turn_block(block, T):
    """v <- T v, o <- o T^-1, in place, and the stored value of the first position with v. The block computes the same."""
    heads, size = T.shape[:2]
    v, o = block.self_attn.v_proj.weight, block.self_attn.o_proj.weight
    V, O = (w.detach().cpu().double().numpy() for w in (v, o))
    put = lambda w, x: w.copy_(torch.from_numpy(x.reshape(w.shape)).float())
    put(v, np.einsum("gij,gjb->gib", T, V.reshape(heads, size, -1)))
    put(o, turn_o(O.reshape(len(O), heads, -1, size), T))
    stored = stored_value(block)
    if stored is not None:
        put(stored, np.einsum("gij,gj->gi", T, stored.cpu().double().numpy().reshape(heads, size)))


def stored_value(block):
    """The value vector sink.py stores for the first position of this block, or None."""
    return getattr(getattr(block, "sink", None), "v", None)


# ---------------------------------------------------------------- the block stage

class Channels:
    """Mixin over neurons.Pick and a MetricBox (metric.py), sink.SinkBox included. `container.count` is set by the caller."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        users = {t for t in sb.TYPES if isinstance(self.fn[self.spec[t]], ValueChannels)}
        if users != {"v", "o"} or self.by_block:
            raise SystemExit("value channels are cut from v and o together, in every block")
        self.container = self.fn[self.spec["v"]]

    # ---- the cut, taken when metric.py asks for the metric of q, k, v: nothing of the block is coded yet

    def metrics(self, block):
        """The metric of v, once the block has turned, is the identity: v is then coded as it is, and o is left alone."""
        A, d, G, note = super().metrics(block)
        cut = self.cut(block, G.numpy(), A["v"])
        return A, d, torch.eye(G.shape[1], dtype=G.dtype).repeat(len(G), 1, 1), f"{note}; {cut}"

    def cut(self, block, G, A):
        """Turn the value heads, choose the channels, drop the others from the stored first value. Returns a line for the log."""
        v, o = (m.weight.detach().cpu().double().numpy() for m in (block.self_attn.v_proj, block.self_attn.o_proj))
        heads, size = G.shape[:2]
        rep = o.shape[1] // len(v)
        T = rotation(v.reshape(heads, size, -1), o.reshape(len(o), heads, rep, size), G, A)
        turn_block(block, T)
        energy = self.channel_energy(block).reshape(heads, rep, size).sum(1).ravel()
        self.container.keep(np.argsort(-energy, kind="stable")[: self.container.count], size, rep)
        self.turn, rows = T, self.container.rows
        stored = stored_value(block)
        if stored is not None:      # else the first position would write through columns that will not exist
            stored[self.others(rows, stored)] = 0
        (self.out / "channels").mkdir(exist_ok=True)
        np.savez(self.out / "channels" / f"channels_{self.L:02d}.npz", rows=rows, T=T)
        return (f"{len(rows)} value channels of {len(v)} kept, {energy[rows].sum() / energy.sum():.3f} of the output energy, "
                f"by head {np.bincount(rows // size, minlength=heads).tolist()}")

    def channel_energy(self, block):
        """|column of o|^2 times the weighted mean square of its input: neurons.Pick's rule for the columns of down."""
        o, e = block.self_attn.o_proj, 0.0
        for i, z in enumerate(self._inputs_of(block, o)):
            e = e + (z[0, 1:].square() / self.teacher_out[i, 1:].square().sum(-1, keepdim=True)).mean(0) / len(self.student)
        f = self.firsts
        if f and f["yt"] is not None and self.train.firsts_weight:      # the stage's loss has this second term
            z = self._pairs(block, o, f["xs"], self.pe1, f["yt"])[0][: f["fit"], 0]
            e = e + self.train.firsts_weight * z.square().sum(0) / f["yt"][: f["fit"]].square().sum()
        return (e * o.weight.detach().square().sum(0)).cpu().double().numpy()

    # ---- the closed form of o, against the original state after attention

    @torch.no_grad()
    def step_train(self):
        block = self.model.layers[self.L]
        after = lambda x, pe: x + block.self_attn(hidden_states=block.input_layernorm(x), attention_mask=None,
                                                  position_embeddings=pe)[0]
        self.mid = torch.cat([after(x[None], self.pe) for x in self.teacher])       # before any weight changes
        self.mid1 = after(self.firsts["xt"], self.pe1) if self.firsts else None
        drift = super().step_train()
        self.check_cut(block)
        return drift

    def _compress(self, L, mods, stage_types, H):
        if tuple(stage_types) == ("o",):
            o = mods["o"].weight
            o[:, self.others(self.container.columns, o[0])] = 0
            self._refit(L, "o", mods["o"])
            self.mid = self.mid1 = None
        return super()._compress(L, mods, stage_types, H)

    # ---- the promise the format rests on

    @staticmethod
    def others(kept, vector):
        """Indices of the entries of `vector` that are not in `kept`, on its device."""
        return torch.from_numpy(np.setdiff1d(np.arange(len(vector)), kept)).to(vector.device)

    def check_cut(self, block):
        """After training: what was dropped is exactly zero, what was kept is not."""
        v, o, stored = block.self_attn.v_proj.weight, block.self_attn.o_proj.weight, stored_value(block)
        used = {"v": (v.abs().sum(1), self.container.rows), "o": (o.abs().sum(0), self.container.columns)}
        for t, (size, kept) in used.items():
            if not np.array_equal(torch.nonzero(size)[:, 0].cpu().numpy(), kept):
                raise SystemExit(f"block {self.L - 1}: the nonzero channels of {t} are not the ones chosen")
        if stored is not None and stored[self.others(self.container.rows, stored)].any():
            raise SystemExit(f"block {self.L - 1}: the stored first value uses a dropped channel")
