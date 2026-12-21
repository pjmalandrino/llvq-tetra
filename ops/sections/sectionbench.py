"""Exact nearest-point search in sectioned sub-codebooks of the Leech lattice.

The common bench of the sectioning study. A codebook is the Leech lattice cut
into sections of coordinates, each section holding a bounded set of rank
vectors. Tetra is the member with three sections of eight; this module takes
any partition of the 24 coordinates and any bound per section.

A lattice point is `y_j = p + 2 c_j + 4 k_j`: `p` the block parity, `c` a word
of the extended Golay code, and the parity of `sum(k)` equal to `p`. Inside a
section, coordinate `j` is stored as a rank: the `rho_j`-th member of
`o_j + 4Z` listed outward from zero, `o_j = p + 2 c_j`. A section's rank vector
has a level `sum(rho (rho + 1) / 2)` and a class, the parity of its `k`. Both
follow `llvq-search/src/tetra/rank.rs`, whose `cost` is `8 * level + d`.

The search is exact at a given scale. Per section and parity it runs a dynamic
programme over (level, class) from the last coordinate to the first, then adds
the vectors that sit exactly on the bound, up to its lexicographic cut. The
sections are joined over the 4,096 Golay words under `xor(classes) = p`.

The reconstruction is shape-gain, as served: `gain * y / |y|`. The search
therefore returns `t = <x, y> / |y|` and never materialises `y`.
"""

from __future__ import annotations

import math
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

DIM = 24
GEN_POLY = 0xC75
# Three disjoint octads of the code: `llvq_search::tetra::TRIO`.
TRIO = (0x0000_149F, 0x000F_6840, 0x00F0_8320)
# `Encoder::ALPHA`: the lower adaptive scale is `ALPHA * |x| / sqrt(24)`.
ALPHA = 0.3218
RANKS = 8


def _progressions() -> np.ndarray:
    """`VALUES[o][rho]`: `o + 4Z` outward from zero, the positive member first."""
    t = np.zeros((4, RANKS), dtype=np.int64)
    for o in range(4):
        n, m = 0, 0
        while n < RANKS:
            if m % 4 == o:
                t[o, n] = m
                n += 1
            if m > 0 and n < RANKS and (-m) % 4 == o:
                t[o, n] = -m
                n += 1
            m += 1
    return t


VALUES = _progressions()
LEVEL = np.array([r * (r + 1) // 2 for r in range(RANKS)])
# Parity of k under o = 0; rank.rs shows it is the block's own over a section.
CLS = np.array([(int(VALUES[0, r]) // 4) % 2 for r in range(RANKS)])


def golay_words() -> np.ndarray:
    """The 4,096 words as `[4096, 24]` bits, coordinate `i` in column `i`."""
    words = []
    for m in range(4096):
        a, b, c = m, GEN_POLY, 0
        while b:
            if b & 1:
                c ^= a
            a <<= 1
            b >>= 1
        assert c < 1 << 23
        words.append(c | (bin(c).count("1") & 1) << 23)
    words.sort(key=lambda w: (bin(w).count("1"), w))
    w = np.array(words, dtype=np.uint32)
    return ((w[:, None] >> np.arange(DIM)) & 1).astype(np.uint8)


def trio_order() -> list[int]:
    """Natural coordinate at each trio position: each octad ascending."""
    return [i for mask in TRIO for i in range(DIM) if mask >> i & 1]


@dataclass(frozen=True)
class Bound:
    """Rank vectors of level below `level`, plus those at `level` up to `cut`.

    `cut` is compared lexicographically, coordinate 0 most significant. With
    `cut = None` every vector at `level` is kept.
    """

    level: int
    cut: tuple[int, ...] | None = None

    @staticmethod
    def from_cost(cost: int, cut: tuple[int, ...]) -> "Bound":
        """From the `(cost, cut)` pair of `rank.rs`."""
        d = len(cut)
        assert (cost - d) % 8 == 0
        return Bound((cost - d) // 8, tuple(cut))


@dataclass(frozen=True)
class Section:
    """Coordinates in natural numbering, and one bound per class (or None)."""

    coords: tuple[int, ...]
    bounds: tuple[Bound | None, Bound | None]


def _suffix_counts(d: int, top: int) -> list:
    """`cnt[j][l][c]`: vectors on coordinates `j..d` of exact level `l`, class `c`."""
    cnt = [[[0, 0] for _ in range(top + 1)] for _ in range(d + 1)]
    cnt[d][0][0] = 1
    for j in range(d - 1, -1, -1):
        for rho in range(RANKS):
            tl, cl = int(LEVEL[rho]), int(CLS[rho])
            for l in range(tl, top + 1):
                for c in (0, 1):
                    cnt[j][l][c] += cnt[j + 1][l - tl][c ^ cl]
    return cnt


def count_rows(d: int, bound: Bound | None, q: int) -> int:
    """Rank vectors of length `d` and class `q` inside `bound`."""
    if bound is None:
        return 0
    top = bound.level
    cnt = _suffix_counts(d, top)
    if bound.cut is None:
        return sum(cnt[0][l][q] for l in range(top + 1))
    n = sum(cnt[0][l][q] for l in range(top))
    used, pc = 0, 0
    for j in range(d):
        for rho in range(bound.cut[j]):
            rem = top - used - int(LEVEL[rho])
            if rem >= 0:
                n += cnt[j + 1][rem][q ^ pc ^ int(CLS[rho])]
        used += int(LEVEL[bound.cut[j]])
        pc ^= int(CLS[bound.cut[j]])
    if used == top and pc == q:
        n += 1
    return n


def bound_for_rows(d: int, n: int, q: int | None) -> Bound:
    """The bound that keeps the `n` cheapest vectors of class `q`.

    The order is `(level, rho)`, as in `rank.rs`. `q = None` ranks both
    classes together, which is Tetra's middle section.
    """
    classes = (0, 1) if q is None else (q,)
    top = 0
    while True:
        cnt = _suffix_counts(d, top)
        below = sum(cnt[0][l][c] for l in range(top) for c in classes)
        if below + sum(cnt[0][top][c] for c in classes) >= n:
            break
        top += 1
    idx = n - below
    assert idx >= 1
    cut, used, pc = [], 0, 0
    for j in range(d):
        for rho in range(RANKS):
            rem = top - used - int(LEVEL[rho])
            here = 0 if rem < 0 else sum(cnt[j + 1][rem][c ^ pc ^ int(CLS[rho])] for c in classes)
            if idx <= here:
                cut.append(rho)
                used += int(LEVEL[rho])
                pc ^= int(CLS[rho])
                break
            idx -= here
        else:
            raise AssertionError("unranking ran past the level")
    return Bound(top, tuple(cut))


def tetra_sections() -> list[Section]:
    """The served Tetra codebook: `CLASS_BOUNDS` and `MIXED_BOUND` of rank.rs."""
    order = trio_order()
    end = (Bound.from_cost(88, (1, 1, 0, 3, 0, 0, 1, 1)), Bound.from_cost(96, (0, 0, 2, 2, 2, 0, 1, 1)))
    mid = Bound.from_cost(72, (3, 0, 0, 0, 1, 0, 1, 0))
    return [
        Section(tuple(order[0:8]), end),
        Section(tuple(order[8:16]), (mid, mid)),
        Section(tuple(order[16:24]), end),
    ]


def sextet_order() -> list[int]:
    """The 24 coordinates as six tetrads of a sextet that refines the trio.

    The union of any two tetrads of a sextet is an octad. The first sextet
    found, tetrads of octad 0 in lexicographic order, whose tetrads pair into
    the three octads of [`TRIO`]. Tetrads follow their octad, then their
    smallest coordinate; coordinates ascend inside a tetrad. Cut every 4, 8 or
    12 positions, the order gives the tetrads, the trio and two halves of
    three tetrads.
    """
    import itertools

    bits = golay_words()
    packed = [int(r.astype(np.int64) @ (1 << np.arange(DIM))) for r in bits]
    octads = [w for w in packed if bin(w).count("1") == 8]
    first = [i for i in range(DIM) if TRIO[0] >> i & 1]
    for quad in itertools.combinations(first, 4):
        t = sum(1 << i for i in quad)
        tetrads = [t] + [w ^ t for w in octads if w & t == t]
        assert len(tetrads) == 6
        if all(sum(1 for m in tetrads if m & o == m) == 2 for o in TRIO):
            tetrads.sort(key=lambda m: ([m & o == m for o in TRIO].index(True), m & -m))
            return [i for m in tetrads for i in range(DIM) if m >> i & 1]
    raise AssertionError("no sextet refines the trio")


def split_sections(d: int, rows: list[int], order: list[int] | None = None) -> list[Section]:
    """Sections of `d` coordinates cut from `order`, `rows[s]` vectors a class in section `s`."""
    order = sextet_order() if order is None else order
    assert DIM % d == 0 and len(rows) == DIM // d
    out = []
    for s, n in enumerate(rows):
        b = (bound_for_rows(d, n, 0), bound_for_rows(d, n, 1))
        out.append(Section(tuple(order[s * d : (s + 1) * d]), b))
    return out


def rows_around(d: int, target: float = 47.0) -> tuple[list[int], list[int]]:
    """The two row budgets of an equal split that sit on either side of `target` bits.

    With `k = 24 / d` sections of `n` rows a class the point costs
    `12 + k + k log2(n)` bits. `n` is rarely an integer at 47 bits, so the
    first `m` sections take the ceiling and the others the floor; the two
    values of `m` nearest the target from below and from above are returned.
    Equal lists mean the split lands on the target.
    """
    k = DIM // d
    n = 2 ** ((target - 12 - k) / k)
    lo, hi = math.floor(n + 1e-9), math.ceil(n - 1e-9)

    def bits(m):
        return 12 + k + (k - m) * math.log2(lo) + m * math.log2(hi)

    if lo == hi:
        return [lo] * k, [lo] * k
    below = max(m for m in range(k + 1) if bits(m) <= target + 1e-9)
    above = min(below + 1, k)
    return [hi] * below + [lo] * (k - below), [hi] * above + [lo] * (k - above)


class _Plan:
    """What the search needs to know about one section, built once."""

    def __init__(self, sec: Section, bits: np.ndarray):
        self.sec = sec
        self.coords = np.array(sec.coords)
        d = self.d = len(sec.coords)
        self.top = max(b.level for b in sec.bounds if b is not None)
        self.keep_all = any(b is not None and b.cut is not None for b in sec.bounds)
        sb = bits[:, self.coords].astype(np.int64)
        ids, reps = [], []
        for j in range(d + 1):
            key = sb[:, j:] @ (1 << np.arange(d - j)) if j < d else np.zeros(len(sb), dtype=np.int64)
            _, rep, inv = np.unique(key, return_index=True, return_inverse=True)
            ids.append(inv)
            reps.append(rep)
        self.pid = ids[0]
        self.n_patterns = len(reps[0])
        # Suffix `j`: its own bit and the suffix `j + 1` it continues into.
        self.bit = [sb[reps[j], j] for j in range(d)]
        self.child = [ids[j + 1][reps[j]] for j in range(d)]
        # Full pattern: its bit at `j` and its suffix at `j`.
        self.fbit = [sb[reps[0], j] for j in range(d)]
        self.fsuf = [ids[j][reps[0]] for j in range(d + 1)]


class Codebook:
    """A sectioned sub-codebook of the Leech lattice, and its exact search."""

    def __init__(self, sections: list[Section], dtype=np.float32):
        seen = sorted(c for s in sections for c in s.coords)
        assert seen == list(range(DIM)), "the sections must partition the 24 coordinates"
        self.sections = sections
        self.dtype = dtype
        self.bitsmat = golay_words()
        self.plans = [_Plan(s, self.bitsmat) for s in sections]

    def size(self) -> int:
        """Exact number of points."""
        rows = [[count_rows(len(s.coords), s.bounds[q], q) for q in (0, 1)] for s in self.sections]
        total = 0
        for p in (0, 1):
            ways = [1, 0]
            for r in rows:
                ways = [ways[0] * r[0] + ways[1] * r[1], ways[0] * r[1] + ways[1] * r[0]]
            total += ways[p]
        return 4096 * total

    def bits(self) -> float:
        """Bits a block for the point alone, the gain bit not counted."""
        return math.log2(self.size())

    def _section(self, plan: _Plan, z: np.ndarray, p: int):
        """`[B, patterns, 2]`: least squared error and its `|y|^2`, per class."""
        dt = self.dtype
        b, d, top = len(z), plan.d, plan.top
        nr = int(np.searchsorted(LEVEL, top, side="right"))
        vals = VALUES[[p, p + 2], :nr].astype(dt)
        err = (z[:, :, None, None] - vals[None, None]) ** 2
        nrm = vals**2

        e = np.full((b, 1, top + 1, 2), np.inf, dtype=dt)
        e[:, 0, 0, 0] = 0
        n = np.zeros((b, 1, top + 1, 2), dtype=dt)
        suf = [None] * (d + 1)
        suf[d] = (e, n)
        for j in range(d - 1, -1, -1):
            bt, ch = plan.bit[j], plan.child[j]
            pe, pn = suf[j + 1][0][:, ch], suf[j + 1][1][:, ch]
            oe = np.full((b, len(bt), top + 1, 2), np.inf, dtype=dt)
            on = np.zeros((b, len(bt), top + 1, 2), dtype=dt)
            for rho in range(nr):
                tl = int(LEVEL[rho])
                ce = pe[:, :, : top + 1 - tl, :] + err[:, j, bt, rho][:, :, None, None]
                cn = pn[:, :, : top + 1 - tl, :] + nrm[bt, rho][None, :, None, None]
                if CLS[rho]:
                    ce, cn = ce[..., ::-1], cn[..., ::-1]
                better = ce < oe[:, :, tl:, :]
                np.copyto(oe[:, :, tl:, :], ce, where=better)
                np.copyto(on[:, :, tl:, :], cn, where=better)
            suf[j] = (oe, on)
            if not plan.keep_all:
                suf[j + 1] = None

        pcount = plan.n_patterns
        out_e = np.full((b, pcount, 2), np.inf, dtype=dt)
        out_n = np.zeros((b, pcount, 2), dtype=dt)
        fe, fn = suf[0]
        for q in (0, 1):
            bound = plan.sec.bounds[q]
            if bound is None:
                continue
            free = bound.level + 1 if bound.cut is None else bound.level
            if free > 0:
                idx = np.argmin(fe[:, :, :free, q], axis=2)[:, :, None]
                out_e[:, :, q] = np.take_along_axis(fe[:, :, :free, q], idx, axis=2)[:, :, 0]
                out_n[:, :, q] = np.take_along_axis(fn[:, :, :free, q], idx, axis=2)[:, :, 0]
            if bound.cut is None:
                continue

            def offer(ce, cn):
                better = ce < out_e[:, :, q]
                np.copyto(out_e[:, :, q], ce, where=better)
                np.copyto(out_n[:, :, q], np.broadcast_to(cn, ce.shape), where=better)

            # Vectors exactly on the bound: equal to the cut before `j`, below it at `j`.
            pe = np.zeros((b, pcount), dtype=dt)
            pn = np.zeros(pcount, dtype=dt)
            used, pc = 0, 0
            for j in range(d):
                bt = plan.fbit[j]
                for rho in range(bound.cut[j]):
                    rem = bound.level - used - int(LEVEL[rho])
                    if rem < 0:
                        continue
                    need = q ^ pc ^ int(CLS[rho])
                    se, sn = suf[j + 1]
                    fs = plan.fsuf[j + 1]
                    offer(pe + err[:, j, bt, rho] + se[:, fs, rem, need], pn + nrm[bt, rho] + sn[:, fs, rem, need])
                rho = bound.cut[j]
                pe = pe + err[:, j, bt, rho]
                pn = pn + nrm[bt, rho]
                used += int(LEVEL[rho])
                pc ^= int(CLS[rho])
            if used == bound.level and pc == q:
                offer(pe, pn)
        return out_e, out_n

    def search(self, z: np.ndarray):
        """Nearest codebook point to each row of `z`, given in lattice units.

        Returns the squared distance and the squared norm of that point.
        """
        z = np.asarray(z, dtype=self.dtype)
        b = len(z)
        best_e = np.full(b, np.inf, dtype=self.dtype)
        best_n = np.zeros(b, dtype=self.dtype)
        for p in (0, 1):
            te = tn = None
            for plan in self.plans:
                se, sn = self._section(plan, z[:, plan.coords], p)
                ge, gn = se[:, plan.pid], sn[:, plan.pid]
                if te is None:
                    te, tn = ge, gn
                    continue
                ne, nn = np.empty_like(te), np.empty_like(tn)
                for c in (0, 1):
                    a = te[..., 0] + ge[..., c]
                    o = te[..., 1] + ge[..., 1 - c]
                    use = o < a
                    ne[..., c] = np.where(use, o, a)
                    nn[..., c] = np.where(use, tn[..., 1] + gn[..., 1 - c], tn[..., 0] + gn[..., c])
                te, tn = ne, nn
            w = np.argmin(te[..., p], axis=1)
            rows = np.arange(b)
            e, n = te[rows, w, p], tn[rows, w, p]
            better = e < best_e
            best_e = np.where(better, e, best_e)
            best_n = np.where(better, n, best_n)
        return best_e, best_n

    def encode(self, x: np.ndarray, factors, chunk: int = 256) -> np.ndarray:
        """`t = <x, y> / |y|` of the nearest point at each scale, `[blocks, factors]`.

        Scale `k` is `ALPHA * |x| / sqrt(24) * factors[k]`. The encoder keeps
        the largest `t` of a row. The origin reads minus infinity and never wins.
        """
        x = np.asarray(x, dtype=np.float64)
        out = np.full((len(x), len(factors)), -np.inf)
        for lo in range(0, len(x), chunk):
            xs = x[lo : lo + chunk]
            norm = np.linalg.norm(xs, axis=1)
            for k, f in enumerate(factors):
                s = ALPHA * norm / math.sqrt(DIM) * f
                z = xs / s[:, None]
                e, n = self.search(z)
                e, n = e.astype(np.float64), n.astype(np.float64)
                dot = ((z**2).sum(axis=1) + n - e) / 2
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[lo : lo + chunk, k] = np.where(n > 0, s * dot / np.sqrt(n), -np.inf)
        return out


def fit_gain_centroids(norms: np.ndarray, k: int = 2, iters: int = 50) -> np.ndarray:
    """Lloyd on block norms, started at the quantiles `fit_gain_centroids` uses in Rust."""
    g = np.sort(norms)
    c = np.array([g[(2 * j + 1) * len(g) // (2 * k)] for j in range(k)])
    for _ in range(iters):
        pick = np.argmin(np.abs(g[:, None] - c[None]), axis=1)
        c = np.sort(np.array([g[pick == j].mean() if (pick == j).any() else c[j] for j in range(k)]))
    return c


def block_sq_error(x: np.ndarray, t: np.ndarray, centroids: np.ndarray, rule: str = "norm") -> np.ndarray:
    """Squared error a block of `gain * y / |y|`, the gain picked by `rule`.

    `norm` is the served rule, the centroid nearest `|x|`. `projection` takes
    the centroid nearest `t`. `ideal` uses `t` itself, no gain bit.
    """
    n2 = (np.asarray(x, dtype=np.float64) ** 2).sum(axis=1)
    if rule == "ideal":
        return n2 - t**2
    ref = np.sqrt(n2) if rule == "norm" else t
    g = centroids[np.argmin(np.abs(ref[:, None] - centroids[None]), axis=1)]
    return n2 - 2 * g * t + g**2


def run_header(experiment: str, seed, threads: int) -> str:
    """The header every raw output starts with."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    rows = [
        ("experiment", experiment),
        ("date_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
        ("commit", commit or "unknown"),
        ("command", " ".join(sys.argv)),
        ("machine", f"{platform.processor() or platform.machine()}, {platform.system()} {platform.release()}"),
        ("python", f"{platform.python_version()}, numpy {np.__version__}"),
        ("threads", threads),
        ("seed", seed),
    ]
    return "\n".join(f"{k:<12} {v}" for k, v in rows)


class Clock:
    """Wall time for the `wall_s` line that closes a raw output."""

    def __init__(self):
        self.t0 = time.time()

    def line(self) -> str:
        return f"{'wall_s':<12} {time.time() - self.t0:.0f}"
