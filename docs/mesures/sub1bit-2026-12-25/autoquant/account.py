"""Served bytes, the accounting of llvq-bench rtbits: 48 bits a block of 24, f16 tail, one f32 row scale (Tetra);
packed nibbles + f16 scale + f16 bias a group of 128 (int4); embedding int4 g64 at 4.5 b, norms f16. Integers only."""
from harness import SHAPE, MATS, M, OPTS
import numpy as np
def tetra(o, i): return (o * (i // 24) * 48 + o * (i % 24) * 16 + o * 32) // 8
def int4(o, i): g = -(-i // 128); return (o * i) // 2 + o * g * 4
def f16(o, i): return 2 * o * i
BYTES = np.array([[tetra(*SHAPE[t]), int4(*SHAPE[t])] for _, t in MATS], np.int64)
EMB, NORMS = 155582464, 65536; NPAR = int(sum(np.prod(SHAPE[t]) for _, t in MATS)) + EMB + NORMS
FIXED = EMB * 9 // 16 + 2 * NORMS
def total(x): return int(BYTES[np.arange(M), np.asarray(x)].sum()) + FIXED
def bparam(b): return 8 * b / NPAR
# documented constraint of the 4E loader (persist4e_cuda.rs:888-918 on main): v int4; o and down Tetra or int4 a layer; q, k, gate, up Tetra
def allowed(cat):
    a = np.ones((M, 2), bool)
    if cat == "prod":
        for i, (_, t) in enumerate(MATS): a[i] = dict(v=(0, 1), o=(1, 1), down=(1, 1)).get(t, (1, 0))
    return a
