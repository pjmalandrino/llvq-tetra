"""Cut-bits codes on the Leech lattice: exact constrained search over three octad sections.

A code is a set of Leech points in trio order whose three sections have their level (sum of rho(rho+1)/2 over
the section's rank vector) bounded. Tetra bounds each section on its own. A cut-bits code also lets a few bits
of level information cross each of the two cuts: the left and right sections are binned into S level bins
(log2 S bits a cut) and the middle section's cap depends on the bins of both sides. The search is exact over
the set (`enc.c`), at seven trial scales, and the bits of a set are counted exactly from the level counts.

Exploratory code of 2026-12-22, moved here unchanged from the session that produced the Gaussian figures, so
that `proofs/preregistration-cutbits-s0-2026-12-22.md` names frozen code.
"""

import ctypes as C
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sections"))
import sectionbench as sb  # noqa: E402

SO = os.path.join(HERE, "enc.so")
if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(os.path.join(HERE, "enc.c")):
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", SO, os.path.join(HERE, "enc.c")],
                   check=True)
L = C.CDLL(SO)


def P(a):
    return a.ctypes.data_as(C.c_void_p)


NL = 25
TS = 128 * 2 * NL
FAC = (0.86, 0.93, 1.00, 1.07, 1.14, 1.21, 1.28)
order = np.array(sb.trio_order())
bits = sb.golay_words()[:, order].astype(int)
by = [(bits[:, 8 * s:8 * s + 8] @ (1 << np.arange(8))) for s in range(3)]
pat = np.stack([np.unique(b) for b in by]).astype(np.uint8)
assert pat.shape == (3, 128)
ix = [np.searchsorted(pat[s], by[s]) for s in range(3)]


def states(k, rest):
    """Left (or right) state of a prefix (suffix) pattern: its set of continuations."""
    d = {}
    out = np.zeros(128, int)
    for w in range(128):
        key = min(map(tuple, rest[ix[k] == w]))
        out[w] = d.setdefault(key, len(d))
    assert len(d) == 64
    return out


ls = states(0, np.stack([ix[1], ix[2]], 1))
rs = states(2, np.stack([ix[0], ix[1]], 1))
ed = np.unique(np.stack([ls[ix[0]], rs[ix[2]], ix[1]], 1), axis=0)
assert len(ed) == 1024


def i32(a):
    return np.ascontiguousarray(a, dtype=np.int32)


_a = [i32(sb.VALUES[:, :7]), i32(sb.CLS[:7]), np.ascontiguousarray(pat), i32(ed[:, 0]), i32(ed[:, 1]),
      i32(ed[:, 2]), i32(ls), i32(rs)]
L.setup(*[P(a) for a in _a])
c8 = sb._suffix_counts(8, 24)[0]
N = np.array([sum(c) for c in c8], dtype=float)  # rank vectors at each exact level, both classes


def scaled(x, fac):
    n = np.linalg.norm(x, axis=1)
    s = sb.ALPHA * n[:, None] / math.sqrt(24) * np.array(fac)[None]
    return np.ascontiguousarray(x[:, None, order] / s[:, :, None]), s


def tval(key, z, s):
    """Best projection <x, y/|y|> over the trial scales, from the packed (err, |y|^2) keys."""
    n = (key & 16383).astype(float)
    e = (key >> 14) / 1048576.0
    dot = ((z ** 2).sum(2) + n - e) / 2
    with np.errstate(all="ignore"):
        return np.where(n > 0, s * dot / np.sqrt(n), -np.inf).max(1)


def tables(z):
    nb, nf = z.shape[:2]
    T = np.empty((nb, nf, 2, 3, TS), np.int64)
    L.tables(P(z), nb, nf, P(T))
    return T


class Set:
    """A: left caps by bin, C: right caps by bin, tr: (left bin, right bin, middle cap) triples."""

    def __init__(self, A, Cc, tr):
        self.A, self.C, self.tr = list(A), list(Cc), [t for t in tr if t[2] >= 0]

    def grid(self):
        g = np.zeros((NL,) * 3, bool)
        for i, j, b in self.tr:
            g[:self.A[i] + 1, :b + 1, :self.C[j] + 1] = True
        return g

    def bits(self):
        return 12 + math.log2(np.einsum("ijk,i,j,k->", self.grid(), N, N, N))

    def top(self):
        return max(max(self.A[i], b, self.C[j]) for i, j, b in self.tr)

    def eval(self, T, z, sc):
        nb, nf = z.shape[:2]
        o = np.empty((nb, nf), np.int64)
        A, Cc = i32(self.A), i32(self.C)
        t = i32(np.array(self.tr).T)
        L.evalset(P(T), nb, nf, len(A), P(A), len(Cc), P(Cc), t.shape[1], P(t[0]), P(t[1]), P(t[2]), P(o))
        return tval(o, z, sc)


def joint(B):
    """One shared level budget B over the three sections, no per-section cap below 24."""
    tr = [(i, j, min(B - i - j, 24)) for i in range(min(B, 24) + 1) for j in range(min(B, 24) + 1)
          if B - i - j >= 0]
    return Set(range(min(B, 24) + 1), range(min(B, 24) + 1), tr)


def build(edges, cap, bud):
    """Cut-bits code: side sections binned at `edges` (len = S bins), middle cap min(cap, bud - low_L - low_R)."""
    lo = [0] + [e + 1 for e in edges[:-1]]
    S = len(edges)
    tr = [(i, j, min(cap, bud - lo[i] - lo[j])) for i in range(S) for j in range(S)]
    return Set(edges, edges, tr)
