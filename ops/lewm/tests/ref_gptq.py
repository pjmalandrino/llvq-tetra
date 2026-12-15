"""Reference GPTQ for one matrix: `fasterquant` of IST-DASLab/gptq (gptq.py), transcribed to numpy f64.

The configuration the field runs and matquant's `gptq2g*` arms claim: sym=False, mse=False, act_order=False,
static_groups=False, per-row (`perchannel`) group parameters fitted by `find_params(W[:, i:i+groupsize])` on the
global W when the column loop reaches the group's first column. Upstream's lazy blocks of `blocksize` columns are
kept as written, including the fact that `find_params` reads the global W, which lacks the updates made inside the
current block.

Usage:
    python3 ref_gptq.py W.f64 H.f64 d_out d_in bits group blocksize damping OUT.f64

W is row-major [d_out, d_in] and H row-major [d_in, d_in], raw little-endian f64. OUT receives Q, same layout.
No rotation here: the caller compares in whatever basis it hands over.
"""

import sys

import numpy as np


def find_params(x, maxq):
    """Quantizer.find_params(x, weight=True), perchannel, sym=False, mse=False. x: [rows, cols]."""
    tmp = np.zeros(x.shape[0])
    xmin = np.minimum(x.min(axis=1), tmp)
    xmax = np.maximum(x.max(axis=1), tmp)
    dead = (xmin == 0) & (xmax == 0)
    xmin[dead] = -1.0
    xmax[dead] = +1.0
    scale = (xmax - xmin) / maxq
    zero = np.round(-xmin / scale)  # torch.round: half to even, as np.round
    return scale, zero


def quantize(x, scale, zero, maxq):
    q = np.clip(np.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


def fasterquant(W, H, bits, groupsize, blocksize=128, percdamp=0.01):
    W = W.astype(np.float64).copy()
    H = H.astype(np.float64).copy()
    columns = W.shape[1]
    maxq = 2**bits - 1
    dead = np.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    Q = np.zeros_like(W)
    damp = percdamp * np.mean(np.diag(H))
    H[np.arange(columns), np.arange(columns)] += damp
    L = np.linalg.cholesky(H)
    Linv = np.linalg.inv(L)
    Hinv = Linv.T @ Linv  # torch.cholesky_inverse
    Hinv = np.linalg.cholesky(Hinv).T  # torch.linalg.cholesky(upper=True)
    scale = zero = None
    for i1 in range(0, columns, blocksize):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1
        W1 = W[:, i1:i2].copy()
        Q1 = np.zeros_like(W1)
        Err1 = np.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            if (i1 + i) % groupsize == 0:
                scale, zero = find_params(W[:, (i1 + i):(i1 + i + groupsize)], maxq)
            q = quantize(w, scale, zero, maxq)
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= np.outer(err1, Hinv1[i, i:])
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


def main():
    wp, hp, d_out, d_in, bits, group, blocksize, damping, outp = sys.argv[1:10]
    d_out, d_in, bits, group, blocksize = int(d_out), int(d_in), int(bits), int(group), int(blocksize)
    W = np.fromfile(wp, dtype="<f8").reshape(d_out, d_in)
    H = np.fromfile(hp, dtype="<f8").reshape(d_in, d_in)
    Q = fasterquant(W, H, bits, group, blocksize, float(damping))
    Q.astype("<f8").tofile(outp)


if __name__ == "__main__":
    main()
