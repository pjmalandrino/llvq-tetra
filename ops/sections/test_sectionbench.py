"""Gates of the common bench. Run: `python ops/sections/test_sectionbench.py`.

Each test compares the bench with something that does not share its code:
pinned constants of `rank.rs`, an exhaustive enumeration, or points decoded
by the Rust `Tetra::decode` (`--rust-points <file>`, see README).
"""

from __future__ import annotations

import functools
import itertools
import sys

import numpy as np

import sectionbench as sb


def test_golay_weights():
    w = sb.golay_words().sum(axis=1)
    got = {int(k): int((w == k).sum()) for k in np.unique(w)}
    assert got == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, got


def test_trio_is_three_octads():
    bits = sb.golay_words()
    packed = {int(r @ (1 << np.arange(24))) for r in bits}
    assert all(m in packed for m in sb.TRIO)
    assert sorted(sb.trio_order()) == list(range(24))


def test_pinned_bounds_are_rederived():
    """The three bounds of rank.rs come out of the counting, not out of a copy."""
    assert sb.bound_for_rows(8, 2048, 0) == sb.Bound.from_cost(88, (1, 1, 0, 3, 0, 0, 1, 1))
    assert sb.bound_for_rows(8, 2048, 1) == sb.Bound.from_cost(96, (0, 0, 2, 2, 2, 0, 1, 1))
    mixed = sb.bound_for_rows(8, 2048, None)
    assert mixed == sb.Bound.from_cost(72, (3, 0, 0, 0, 1, 0, 1, 0))
    assert sb.count_rows(8, mixed, 0) == 1240  # N0_MIXED
    assert sb.count_rows(8, mixed, 1) == 808


def test_tetra_has_2_pow_47_points():
    assert sb.Codebook(sb.tetra_sections()).size() == 1 << 47


@functools.lru_cache(maxsize=None)
def _rows(d: int, bound: sb.Bound | None, q: int) -> np.ndarray:
    """Every rank vector of class `q` inside `bound`, by plain enumeration."""
    if bound is None:
        return np.zeros((0, d), dtype=np.int64)
    out = []
    top_rank = int(np.searchsorted(sb.LEVEL, bound.level, side="right"))
    for rho in itertools.product(range(top_rank), repeat=d):
        lv = int(sb.LEVEL[list(rho)].sum())
        if int(sb.CLS[list(rho)].sum()) % 2 != q:
            continue
        if lv < bound.level or (lv == bound.level and (bound.cut is None or rho <= bound.cut)):
            out.append(rho)
    return np.array(out, dtype=np.int64).reshape(-1, d)


def test_count_matches_enumeration():
    for d, bound in [(4, sb.Bound(5, (1, 2, 0, 1))), (4, sb.Bound(4)), (5, sb.Bound(6, (0, 3, 0, 0, 0)))]:
        for q in (0, 1):
            assert sb.count_rows(d, bound, q) == len(_rows(d, bound, q)), (d, bound, q)


def _brute(book: sb.Codebook, z: np.ndarray):
    """Nearest point by enumeration of rows, patterns, words and classes."""
    best = (np.inf, 0.0)
    for p in (0, 1):
        tables = []
        for sec in book.sections:
            d = len(sec.coords)
            zs = z[list(sec.coords)]
            pats = np.unique(book.bitsmat[:, list(sec.coords)], axis=0)
            tab = {}
            for pat in pats:
                o = p + 2 * pat.astype(int)
                for q in (0, 1):
                    rows = _rows(d, sec.bounds[q], q)
                    if len(rows) == 0:
                        tab[(pat.tobytes(), q)] = (np.inf, 0.0)
                        continue
                    y = sb.VALUES[o[None, :], rows]
                    e = ((zs[None] - y) ** 2).sum(axis=1)
                    k = int(np.argmin(e))
                    tab[(pat.tobytes(), q)] = (float(e[k]), float((y[k] ** 2).sum()))
            tables.append(tab)
        for word in book.bitsmat:
            for cls in itertools.product((0, 1), repeat=len(book.sections)):
                if sum(cls) % 2 != p:
                    continue
                e = n = 0.0
                for sec, tab, q in zip(book.sections, tables, cls):
                    de, dn = tab[(word[list(sec.coords)].tobytes(), q)]
                    e, n = e + de, n + dn
                if e < best[0]:
                    best = (e, n)
    return best


def test_search_matches_brute_force_on_tetra():
    book = sb.Codebook(sb.tetra_sections(), dtype=np.float64)
    rng = np.random.default_rng(7)
    z = rng.standard_normal((3, 24)) * 3.1
    e, n = book.search(z)
    for i in range(len(z)):
        be, bn = _brute(book, z[i])
        assert abs(e[i] - be) < 1e-9 and n[i] == bn, (i, e[i], be, n[i], bn)


def test_search_matches_brute_force_on_an_uneven_split():
    """Sections of 4, 12 and 8 in natural order, one class forbidden, one open bound."""
    secs = [
        sb.Section(tuple(range(0, 4)), (sb.Bound(3, (1, 0, 2, 0)), sb.Bound(4))),
        sb.Section(tuple(range(4, 16)), (sb.Bound(3), sb.Bound(4, (0, 1) + (0,) * 9 + (2,)))),
        sb.Section(tuple(range(16, 24)), (sb.Bound(5), None)),
    ]
    book = sb.Codebook(secs, dtype=np.float64)
    rng = np.random.default_rng(11)
    z = rng.standard_normal((2, 24)) * 2.0
    e, n = book.search(z)
    for i in range(len(z)):
        be, bn = _brute(book, z[i])
        assert abs(e[i] - be) < 1e-9 and n[i] == bn, (i, e[i], be, n[i], bn)


def test_a_codebook_point_is_found_at_distance_zero():
    book = sb.Codebook(sb.tetra_sections(), dtype=np.float64)
    order = sb.trio_order()
    y = np.zeros(24)
    y[order[0]], y[order[1]] = 4, -4  # a minimal vector: two ranks, level 2, class 0
    e, n = book.search(y[None])
    assert e[0] == 0 and n[0] == 32


def test_sextet_refines_the_trio():
    order = sb.sextet_order()
    assert sorted(order) == list(range(24))
    words = {int(r.astype(np.int64) @ (1 << np.arange(24))) for r in sb.golay_words()}
    tets = [sum(1 << i for i in order[4 * t : 4 * t + 4]) for t in range(6)]
    for a in range(6):
        for b in range(a + 1, 6):
            assert (tets[a] | tets[b]) in words, (a, b)
    for o in range(3):
        assert tets[2 * o] | tets[2 * o + 1] == sb.TRIO[o]


def test_row_budgets_bracket_47_bits():
    for d in (2, 3, 4, 6, 8, 12):
        lo, hi = sb.rows_around(d)
        b_lo = sb.Codebook(sb.split_sections(d, lo)).bits()
        b_hi = sb.Codebook(sb.split_sections(d, hi)).bits()
        assert b_lo <= 47 + 1e-9 <= b_hi + 2e-9, (d, b_lo, b_hi)
        assert b_hi - b_lo < 0.5, (d, b_lo, b_hi)


def test_a_split_of_four_matches_brute_force():
    lo, _ = sb.rows_around(4)
    book = sb.Codebook(sb.split_sections(4, lo), dtype=np.float64)
    z = np.random.default_rng(5).standard_normal((2, 24)) * 3.0
    e, n = book.search(z)
    for i in range(len(z)):
        be, bn = _brute(book, z[i])
        assert abs(e[i] - be) < 1e-9 and n[i] == bn, (i, e[i], be)


def check_rust_points(path: str):
    """Every point decoded by the Rust `Tetra::decode` is a member here."""
    pts = np.loadtxt(path, dtype=np.int64)
    bits = sb.golay_words()
    words = {r.tobytes() for r in bits}
    secs = sb.tetra_sections()
    for y in pts:
        p = int(y[0] % 2)
        assert (y % 2 == p).all()
        c = ((y - p) // 2 % 2).astype(np.uint8)
        assert c.tobytes() in words
        o = p + 2 * c.astype(int)
        cls = 0
        for sec in secs:
            idx = list(sec.coords)
            rho = tuple(int(np.nonzero(sb.VALUES[o[j]] == y[j])[0][0]) for j in idx)
            q = int(sb.CLS[list(rho)].sum()) % 2
            b = sec.bounds[q]
            lv = int(sb.LEVEL[list(rho)].sum())
            assert lv < b.level or (lv == b.level and rho <= b.cut), (y, rho, b)
            cls ^= q
        assert cls == p
    print(f"rust points: {len(pts)} of {len(pts)} are members")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--rust-points":
        check_rust_points(sys.argv[2])
        sys.exit(0)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"test result: {len(tests)} passed")
