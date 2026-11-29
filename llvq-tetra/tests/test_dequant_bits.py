"""The in-place `unrotate_rows` and `wht_rows` against the array form they replaced.

`checkdense` holds the reader to the Rust dense digest bit for bit, so the
rewrite that removed the temporaries must leave every byte where it was. The
reference below is the committed code before that rewrite, kept verbatim; each
case compares the outputs, and the input left behind, byte for byte.

The callers pass numpy float64 (`dequantize_lattice` builds `w` in f64, the
tests pass f64 to `wht_rows`); float32 is checked too, so the dtype promotion of
the product is pinned as well.
"""

import numpy as np
import pytest

from llvq_tetra.dequant import unrotate_rows, wht_rows


def wht_rows_reference(v: np.ndarray) -> None:
    n = v.shape[-1]
    if n & (n - 1):
        raise ValueError(f"the Walsh-Hadamard transform needs a power of two, got {n}")
    length = 1
    while length < n:
        x = v.reshape(*v.shape[:-1], n // (2 * length), 2, length)
        a = x[..., 0, :].copy()
        b = x[..., 1, :].copy()
        x[..., 0, :] = a + b
        x[..., 1, :] = a - b
        length <<= 1
    v *= 1.0 / np.sqrt(float(n))


def unrotate_rows_reference(w: np.ndarray, signs: np.ndarray, small: np.ndarray) -> np.ndarray:
    n = w.shape[1]
    if signs.shape != (n,):
        raise ValueError(f"{signs.shape[0]} signs for {n} columns")
    m = n & (-n)
    k = n // m
    if small.shape != (k, k):
        raise ValueError(f"the mix is {small.shape}, want {k} by {k}")
    if k > 1:
        v = w.reshape(w.shape[0], k, m)
        acc = np.zeros_like(v)
        for g in range(k):
            for t in range(k):
                acc[:, g, :] += small[t, g] * v[:, t, :]
        w = acc.reshape(w.shape[0], n)
    else:
        w = np.ascontiguousarray(w)
    view = w.reshape(w.shape[0], k, m)
    wht_rows_reference(view)
    w = view.reshape(w.shape[0], n)
    w *= signs
    return w


# (rows, n): a pure power of two, odd factors 3, 5, 9, 19 (the 4B's 9,728 =
# 19 x 512) and 1 alone, row counts below, at and across the row block, and
# no rows at all.
SHAPES = [
    (1, 1), (4, 1), (1, 8), (5, 40), (33, 40), (64, 24), (65, 72), (70, 96),
    (31, 160), (100, 2560), (3, 9728), (0, 40),
]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("rows,n", SHAPES)
def test_unrotate_rows_is_byte_identical(rows, n, dtype):
    rng = np.random.default_rng(rows * 100_003 + n)
    k = n // (n & -n)
    w = rng.standard_normal((rows, n)).astype(dtype)
    signs = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    small = rng.standard_normal((k, k))
    w_ref, w_new = w.copy(), w.copy()
    want = unrotate_rows_reference(w_ref, signs, small)
    got = unrotate_rows(w_new, signs, small)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert got.tobytes() == want.tobytes(), (rows, n, dtype)
    # What the call leaves in its argument is part of the contract too: k = 1
    # transforms a contiguous input in place, k > 1 leaves it alone.
    assert w_new.tobytes() == w_ref.tobytes(), (rows, n, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("shape", [(1,), (8,), (3, 64), (2, 3, 8), (19, 512), (4, 2, 1)])
def test_wht_rows_is_byte_identical(shape, dtype):
    v = np.random.default_rng(sum(shape)).standard_normal(shape).astype(dtype)
    want, got = v.copy(), v.copy()
    wht_rows_reference(want)
    wht_rows(got)
    assert got.tobytes() == want.tobytes(), (shape, dtype)
