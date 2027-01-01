#!/usr/bin/env python3
"""Exploratory duel below 1 bit a weight: which approximation of W has the lowest
activation-weighted error E = tr((W-What) H (W-What)^T) / tr(W H W^T) at equal bits?

  (a) tetra_rt     A B^T, 2-bit entries (Tetra modelled by noise), rank r_t
  (b) bin_*_rb     A B^T, 1-bit entries (a real sign quantizer), rank 2 r_t
  (c) direct_d0.4557   the direct code at 18 bits per block of 24, modelled by noise

Every lattice arm is a NOISE MODEL, not an encoder. Scale vectors are not counted in the
rate of any arm, and a short last block is charged pro rata. Optimization sees
Hd = H_fit + 1 % mean diagonal; E_fit is on the undamped H_fit, E_eval on H_eval (held out).
"""
import argparse
import json
import os
import resource
import sys
import time
import zlib

# numpy and scipy each bundle an OpenBLAS with its own spinning threads; let idle ones sleep,
# or the two pools fight over the cores. Must precede the numpy import.
os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")

import numpy as np
from scipy.fft import dct, idct
from scipy.linalg import cho_factor, cho_solve, cholesky, eigh, lapack, solve_triangular

BLOCK = 24
DAMP = 0.01
EPS = 1e-8  # relative ridge of the plain least-squares solves
D_TETRA, D_LAT1, D_SIGN = 0.0854, 0.3085, 0.3634
DIRECT = [(0.0854, 48), (0.1512, 37), (0.2352, 29), (0.3085, 25), (0.4557, 18)]
TYPES = ["q", "k", "v", "o", "gate", "up", "down"]
GROUPS = {"q": "attn_in", "k": "attn_in", "v": "attn_in", "o": "o_in",
          "gate": "mlp_in", "up": "mlp_in", "down": "down_in"}
SHAPES = {"q": (2048, 2048), "k": (1024, 2048), "v": (1024, 2048), "o": (2048, 2048),
          "gate": (6144, 2048), "up": (6144, 2048), "down": (2048, 6144)}
# ADMM: (rho start, rho end), relative to mean(diag(V^T V)) at init, linear over K steps.
ADMM_SCHEDULES = [(0.1, 3.0), (0.3, 3.0), (0.5, 2.0)]
ADMM_ITERS = int(os.environ.get("SUB1BIT_ADMM_ITERS", "100"))  # NanoQuant runs 400
ADMM_LAM = 1e-3  # relative to the same mean


def rng_for(*key):
    return np.random.default_rng([zlib.crc32(str(k).encode()) for k in key])


def rss_gb():
    # ru_maxrss is in kilobytes on Linux and in bytes on macOS.
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 2**30


# ---------------------------------------------------------------- linear algebra

def damped(H, frac):
    out = np.array(H, dtype=np.float64)
    out[np.diag_indices_from(out)] += frac * np.mean(np.diag(H))
    return out


def inv_chol_upper(H):
    """Upper U with U^T U = H^-1. H = R R^T with R upper (flipped Cholesky), U = R^-1:
    the same factor as cholesky(inv(H)), without forming the inverse."""
    L = cholesky(H[::-1, ::-1], lower=True, check_finite=False)
    U, info = lapack.dtrtri(np.asfortranarray(L[::-1, ::-1]), lower=0, overwrite_c=1)
    assert info == 0, info
    return np.ascontiguousarray(U)


def spd_solve(G, B, ridge=EPS):
    """(G + ridge * mean diag * I)^-1 B."""
    c = cho_factor(damped(G, ridge), lower=True, overwrite_a=True, check_finite=False)
    return cho_solve(c, B, check_finite=False)


def random_orthogonal(r, rng):
    q, t = np.linalg.qr(rng.standard_normal((r, r)))
    return q * np.sign(np.diag(t))


def polar(M):
    """Orthogonal polar factor of a square M (the Procrustes solution)."""
    w, V = eigh(M.T @ M, driver="evd", check_finite=False)
    R = M @ ((V / np.sqrt(np.maximum(w, w[-1] * 1e-12))) @ V.T)
    for _ in range(3):  # Newton-Schulz, restores orthogonality lost to squaring
        R = 1.5 * R - 0.5 * R @ (R.T @ R)
    if np.abs(R.T @ R - np.eye(len(R), dtype=R.dtype)).max() > 1e-3:
        u, _, vt = np.linalg.svd(M)
        R = u @ vt
    return R


class Rotation:
    """Implicit orthogonal T on the input axis: two rounds of signs then orthonormal DCT-II."""

    def __init__(self, m, rng):
        self.s = [rng.choice([-1.0, 1.0], m) for _ in range(2)]

    def fwd(self, X):  # X T
        for s in self.s:
            X = dct(X * s, axis=1, norm="ortho", workers=4)
        return X

    def back(self, Y):  # Y T^T
        for s in reversed(self.s):
            Y = idct(Y, axis=1, norm="ortho", workers=4) * s
        return Y

    def conj(self, H):  # T^T H T
        return self.fwd(self.fwd(H).T)


# ---------------------------------------------------------------- quantizers and GPTQ

def nq(x, d, rng):
    """Noise-model quantizer: relative squared error exactly d on every row of the block."""
    if x.shape[1] == 1:  # no direction orthogonal to a scalar
        return x * (1 + np.sqrt(d) * rng.choice([-1.0, 1.0], x.shape))
    n2 = np.einsum("ij,ij->i", x, x)[:, None]
    u = rng.standard_normal(x.shape)
    u -= np.einsum("ij,ij->i", u, x)[:, None] / np.where(n2 > 0, n2, 1) * x
    u /= np.sqrt(np.einsum("ij,ij->i", u, u))[:, None]
    return (1 - d) * x + np.sqrt(d * (1 - d) * n2) * u


def noise_factory(d, rng):
    return lambda _target: (lambda x, b, c: nq(x, d, rng))


def svid(X, iters=6, b=None):
    """a, b >= 0 with |X| ~ a b^T in least squares (rank-1 power iteration)."""
    M = np.abs(X)
    if b is None:
        b = M.mean(0)
    for _ in range(iters):
        a = M @ b / max(b @ b, 1e-300 if X.dtype == np.float64 else 1e-30)
        b = a @ M / max(a @ a, 1e-300 if X.dtype == np.float64 else 1e-30)
    return a, b


def sgn(X):
    return np.where(X >= 0, X.dtype.type(1), X.dtype.type(-1))


def sign_factory(target):
    a, bvec = svid(target)
    f = lambda x, b, c: sgn(x) * a[:, None] * bvec[None, b:c]
    f.scales = (a, bvec)
    return f


def gptq(X, U, f, bs=BLOCK, sup=240):
    """Block GPTQ, U^T U = H^-1. For each block: Q = f(current X), Err = (X - Q) U_bb^-1,
    X[:, rest] -= Err U[b, rest]. The updates are applied lazily (left-looking), which is
    the same arithmetic in fewer, larger products. No feedback inside a block."""
    p, m = X.shape
    Q, E = np.empty((p, m)), np.empty((p, m))
    for s in range(0, m, sup):
        e = min(m, s + sup)
        cur = X[:, s:e] - E[:, :s] @ U[:s, s:e] if s else X[:, s:e].copy()
        for b in range(s, e, bs):
            c = min(e, b + bs)
            xb = cur[:, b - s:c - s]
            if b > s:
                xb = xb - E[:, s:b] @ U[s:b, b:c]
            qb = f(xb, b, c)
            Q[:, b:c] = qb
            if c - b == 1:
                E[:, b:c] = (xb - qb) / U[b, b]
            else:
                E[:, b:c] = solve_triangular(U[b:c, b:c], (xb - qb).T, trans="T",
                                             check_finite=False).T
    return Q


# ---------------------------------------------------------------- per-matrix state

class GroupCtx:
    """What depends only on the input activations; shared by q,k,v and by gate,up."""

    def __init__(self, H_fit, H_eval, key):
        self.key = key
        self.damp = DAMP * np.mean(np.diag(H_fit))
        self.diag_fit = np.diag(H_fit).copy()
        self.Hd = damped(H_fit, DAMP)
        self.H_eval = H_eval
        self.rot = Rotation(len(H_fit), rng_for(*key, "rotation"))
        self._U = {}

    def U(self, rotated):
        # One factor in memory at a time: the arms run rotated first, then natural.
        if rotated not in self._U:
            self._U.clear()
            self._U[rotated] = inv_chol_upper(self.rot.conj(self.Hd) if rotated else self.Hd)
        return self._U[rotated]


class Mat:
    def __init__(self, W, ctx, key, cache=None):
        self.W = np.asarray(W, dtype=np.float64)
        self.ctx, self.key, self.cache = ctx, key, cache
        self.n, self.m = self.W.shape
        self.WH = self.W @ ctx.Hd
        self.wd = np.einsum("ij,ij->i", self.WH, self.W)   # per-row energy on Hd
        self.w2 = np.sum(self.W ** 2)
        self.we = np.sum((self.W @ ctx.H_eval) * self.W)
        # The cache file name carries the data, so another dataset cannot reuse it.
        self.tag = f"{zlib.crc32(ctx.Hd.sum(0).tobytes(), zlib.crc32(np.ascontiguousarray(W))):08x}"
        self._mem = {}
        self.best_bin = None  # best binary state so far: E_fit, SA, SB, s1, l, s2

    def errors(self, What):
        """E on Hd, on the undamped H_fit, on H_eval; What in the natural basis."""
        D = self.W - What
        d2 = np.sum(D * D)
        nd = np.sum((D @ self.ctx.Hd) * D)
        ne = np.sum((D @ self.ctx.H_eval) * D)
        wd = self.wd.sum()
        return {"E_hd": nd / wd, "E_fit": (nd - self.ctx.damp * d2) / (wd - self.ctx.damp * self.w2),
                "E_eval": ne / self.we}

    def _cached(self, name, make):
        if name in self._mem:
            return self._mem[name]
        path = self.cache and os.path.join(self.cache, "_".join(map(str, self.key)) + f"_{name}_{self.tag}.npz")
        if path and os.path.exists(path):
            z = np.load(path)
            out = (z["P"], z["s"])
        else:
            out = make()
            if path:
                tmp = path + ".tmp.npz"
                np.savez(tmp, P=out[0], s=out[1])
                os.replace(tmp, path)
        self._mem[name] = out
        return out

    def spectrum(self):
        """P, sigma: left singular vectors and values of W Hd^(1/2), descending."""
        def make():
            if self.n <= self.m:
                C = self.WH @ self.W.T
                w, P = eigh((C + C.T) / 2, driver="evd", check_finite=False)
                w, P = w[::-1], P[:, ::-1]
                return P, np.sqrt(np.maximum(w, 0))
            L = cholesky(self.ctx.Hd, lower=True, check_finite=False)
            return left_svd_tall(self.W @ L)
        return self._cached("trunc", make)

    def balanced(self, r):
        """A0, B0^T with A0 B0^T = P_r P_r^T W and A0^T A0 = B0^T Hd B0 = diag(sigma_r)."""
        P, s = self.spectrum()
        q = np.sqrt(s[:r])
        return P[:, :r] * q, (P[:, :r].T @ self.W) / q[:, None]


def left_svd_tall(M):
    w, V = eigh(M.T @ M, driver="evd", check_finite=False)
    s = np.sqrt(np.maximum(w[::-1], 0))
    V = V[:, ::-1]
    return (M @ V) / np.maximum(s, s[0] * 1e-12), s


def row_rescale(wh_dot, hat_h_hat):
    """RS: s_i = <w_i, what_i> / <what_i, what_i> on Hd."""
    return np.where(hat_h_hat > 0, wh_dot / np.where(hat_h_hat > 0, hat_h_hat, 1), 1.0)


# ---------------------------------------------------------------- the factor pipeline

def factor_pipeline(mat, r, factory, rotated, gauge, bs, finish, rounds=2):
    """FP of the brief. Yields (round, finish(Aq, Bq^T, HB, Gz, scales...)) for each round.
    `finish` receives everything needed to close the arm in its own way."""
    ctx = mat.ctx
    W = ctx.rot.fwd(mat.W) if rotated else mat.W
    WH = ctx.rot.fwd(mat.WH) if rotated else mat.WH      # (W Hd) T = W_r H_r
    U = ctx.U(rotated)
    A0, BT = mat.balanced(r)
    R = gauge(A0, BT)
    BT = R.T @ (ctx.rot.fwd(BT) if rotated else BT)
    del A0
    for rnd in range(1, rounds + 1):
        fB = factory(BT)
        Bq = gptq(BT, U, fB, bs)
        # Hd in the basis of B, applied through the rotation so H_r is never stored.
        HB = ctx.rot.fwd((ctx.Hd @ ctx.rot.back(Bq).T).T).T if rotated else ctx.Hd @ Bq.T
        Gz = Bq @ HB
        Gz = (Gz + Gz.T) / 2
        C = WH @ Bq.T
        Astar = spd_solve(Gz, C.T).T
        fA = factory(Astar)
        Aq = gptq(Astar, inv_chol_upper(damped(Gz, DAMP)), fA, bs)
        yield rnd, finish(Aq, Bq, Gz, C, fA, fB)
        if rnd < rounds:
            BT = spd_solve(Aq.T @ Aq, Aq.T @ W)


def arm_noise(mat, r, d, rng):
    ctx = mat.ctx

    def finish(Aq, Bq, Gz, C, fA, fB):
        s = row_rescale(np.einsum("ij,ij->i", Aq, C), np.einsum("ij,ij->i", Aq @ Gz, Aq))
        return mat.errors(s[:, None] * (Aq @ ctx.rot.back(Bq)))

    yield from factor_pipeline(mat, r, noise_factory(d, rng), True,
                               lambda A, B: random_orthogonal(r, rng), BLOCK, finish)


def arm_direct(mat, d, rng):
    ctx = mat.ctx
    Q = ctx.rot.back(gptq(ctx.rot.fwd(mat.W), ctx.U(True), noise_factory(d, rng)(None)))
    s = row_rescale(np.einsum("ij,ij->i", mat.WH, Q), np.einsum("ij,ij->i", Q @ ctx.Hd, Q))
    return mat.errors(s[:, None] * Q)


# ---------------------------------------------------------------- binary arms

def itq_gauge(A0, BT, rng, iters=15):
    """Random orthogonal gauge, then Procrustes steps toward sign-friendly entries."""
    Z = np.vstack([A0, BT.T]).astype(np.float32)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-30)
    R = random_orthogonal(Z.shape[1], rng).astype(np.float32)
    for _ in range(iters):
        R = polar(Z.T @ sgn(Z @ R))
    # Exact orthogonality in float64, so that A0 R R^T B0^T is A0 B0^T.
    return polar(R.astype(np.float64))


def refit_scales(mat, SA, SB, s1, l, s2, sweeps=3):
    """What = diag(s1) SA diag(l) SB^T diag(s2): exact block coordinate steps on Hd.
    The ridge pulls toward the current value, so a step cannot increase E."""
    Hd, WH, wn = mat.ctx.Hd, mat.WH, mat.wd.sum()
    trace = []

    def note(num):
        e = num / wn
        assert not trace or e <= trace[-1] * (1 + 1e-9) + 1e-13, (trace, e)
        trace.append(e)

    def quad(G, rhs, x):
        x = x + spd_solve(G, rhs - G @ x, 1e-9)
        note(wn - 2 * x @ rhs + x @ G @ x)
        return x

    for _ in range(sweeps):
        Bt = SB * s2[:, None]
        M = Bt.T @ (Hd @ Bt)
        C = WH @ Bt
        Al = SA * l
        num, den = np.einsum("ij,ij->i", Al, C), np.einsum("ij,ij->i", Al @ M, Al)
        if not trace:
            note(wn - 2 * s1 @ num + s1 ** 2 @ den)
        s1 = row_rescale(num, den)
        note(wn - 2 * s1 @ num + s1 ** 2 @ den)
        A1 = SA * s1[:, None]
        l = quad((A1.T @ A1) * M, np.einsum("ij,ij->j", A1, C), l)
        T = (A1 * l) @ SB.T
        G = T.T @ T
        G *= Hd
        s2 = quad(G, np.einsum("ij,ij->j", T, WH), s2)
        del T, G
    return s1, l, s2, trace


def close_binary(mat, SA, SB, s1, l, s2, sweeps=3):
    before = mat.errors(((SA * s1[:, None]) * l) @ (SB * s2[:, None]).T)
    s1, l, s2, trace = refit_scales(mat, SA, SB, s1, l, s2, sweeps)
    out = mat.errors(((SA * s1[:, None]) * l) @ (SB * s2[:, None]).T)
    assert abs(out["E_hd"] - trace[-1]) < 1e-6, (out, trace)
    out["E_fit_before_refit"], out["E_eval_before_refit"] = before["E_fit"], before["E_eval"]
    if mat.best_bin is None or out["E_fit"] < mat.best_bin[0]:
        mat.best_bin = (out["E_fit"], SA, SB, s1, l, s2)
    return out


def flip_A(mat, SA, SB, s1, l, s2):
    """One sweep of exact sign descent on A: column by column, every row flips its entry
    when that alone lowers E (rows are independent given B)."""
    Bt = SB * (s2[:, None] * l)
    G, A = Bt.T @ (mat.ctx.Hd @ Bt), SA * s1[:, None]
    g = mat.WH @ Bt - A @ G                      # minus half the gradient in A
    for k in range(A.shape[1]):
        f = np.flatnonzero(A[:, k] * g[:, k] + A[:, k] ** 2 * G[k, k] < 0)
        if len(f):
            d = -2 * A[f, k]
            A[f, k] += d
            SA[f, k] *= -1
            g[f] -= np.outer(d, G[k])


def flip_B(mat, SA, SB, s1, l, s2, top=512):
    """One sweep of sign descent on B. Entries of a column are coupled by H, so the entries
    whose single flip helps are sorted by gain and the best prefix, cross terms included, is
    flipped. E never increases, up to float32 rounding (the products here are float32, twice
    as fast; the reported errors are recomputed in float64)."""
    f4 = lambda x: x.astype(np.float32)
    Hd = f4(mat.ctx.Hd)
    A = SA * (s1[:, None] * l)
    G, B, C = f4(A.T @ A), f4(SB * s2[:, None]), f4(mat.WH.T @ A)
    HB, h = Hd @ B, np.diag(Hd)
    for k in range(B.shape[1]):
        for _ in range(3):
            g = C[:, k] - HB @ G[k]              # minus half the gradient in B[:, k]
            gain = 4 * (B[:, k] * g + B[:, k] ** 2 * h * G[k, k])
            f = np.flatnonzero(gain < 0)
            if not len(f):
                break
            f = f[np.argsort(gain[f])[:top]]
            d = -2 * B[f, k]
            low = np.tril(np.outer(d, d) * Hd[np.ix_(f, f)], -1).sum(1) * 2 * G[k, k]
            delta = np.cumsum(gain[f] + low)
            p = int(np.argmin(delta)) + 1
            if delta[p - 1] >= 0:
                break
            f, d = f[:p], d[:p]
            B[f, k] += d
            SB[f, k] *= -1
            HB[:, k] += d @ Hd[f]


def arm_bin_polish(mat, loops=4):
    """Not in NanoQuant: joint sign descent on the activation-weighted error, from the better of
    the two binary arms. An extra advantage for the binary side, with no lattice counterpart."""
    start, SA, SB, *sc = mat.best_bin
    SA, SB = SA.copy(), SB.copy()
    trace = [start]
    for _ in range(loops):
        flip_A(mat, SA, SB, *sc)
        flip_B(mat, SA, SB, *sc)
        *sc, _t = refit_scales(mat, SA, SB, *sc, sweeps=1)
        s1, l, s2 = sc
        out = mat.errors(((SA * s1[:, None]) * l) @ (SB * s2[:, None]).T)
        trace.append(out["E_fit"])
    return dict(out, E_fit_start=start, trace=trace)


def arm_bin_gptq(mat, r, rng, bs=1):
    def finish(Aq, Bq, Gz, C, fA, fB):
        (a1, a2), (b1, b2) = fA.scales, fB.scales
        return close_binary(mat, sgn(Aq), sgn(Bq).T, a1, a2 * b1, b2)

    yield from factor_pipeline(mat, r, sign_factory, False,
                               lambda A, B: itq_gauge(A, B, rng), bs, finish)


def admm(Wt, U0, V0, rho0, rho1, iters):
    """LB-ADMM (NanoQuant): min 1/2 ||Wt - U V^T||^2 + lam/2 (|U|^2+|V|^2), U and V in the
    SVID family. float32 throughout. Returns the SVID pieces of Z_U and Z_V."""
    f = np.float32
    V = V0
    ZU, ZV = None, None
    base = float(np.mean(np.einsum("ij,ij->j", V0, V0)))
    aU, bU = svid(U0)
    aV, bV = svid(V0)
    ZU, ZV = sgn(U0) * aU[:, None] * bU, sgn(V0) * aV[:, None] * bV
    LU, LV = np.zeros_like(U0), np.zeros_like(V0)

    def step(WX, X, Z, L, rho):
        G = X.T @ X
        G[np.diag_indices_from(G)] += f(rho + ADMM_LAM * base)
        c = cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
        return cho_solve(c, (WX + f(rho) * (Z - L)).T, overwrite_b=True, check_finite=False).T

    for k in range(iters):
        rho = base * (rho0 + (rho1 - rho0) * k / max(iters - 1, 1))
        U = step(Wt @ V, V, ZU, LU, rho)
        Y = U + LU
        aU, bU = svid(Y, 2, bU)
        ZU = sgn(Y) * aU[:, None] * bU
        LU = Y - ZU
        V = step(Wt.T @ U, U, ZV, LV, rho)
        Y = V + LV
        aV, bV = svid(Y, 2, bV)
        ZV = sgn(Y) * aV[:, None] * bV
        LV = Y - ZV
    return sgn(ZU), aU, bU, sgn(ZV), aV, bV


def arm_bin_admm(mat, r, rng, schedules=None, iters=ADMM_ITERS):
    g, h = 0.2, mat.ctx.diag_fit
    din = np.sqrt((1 - g) * h + g * h.mean())
    Wt = mat.W * din
    scale = np.sqrt(np.mean(Wt ** 2))
    Wt = (Wt / scale).astype(np.float32)

    def make():
        if mat.n <= mat.m:
            w, P = eigh((Wt @ Wt.T).astype(np.float64), driver="evd", check_finite=False)
            return P[:, ::-1], np.sqrt(np.maximum(w[::-1], 0))
        return left_svd_tall(Wt.astype(np.float64))
    P, s = mat._cached("admm", make)
    q = np.sqrt(s[:r])
    R = random_orthogonal(r, rng)
    U0 = ((P[:, :r] * q) @ R).astype(np.float32)
    V0 = ((Wt.T @ P[:, :r] / q) @ R).astype(np.float32)
    best, tried = None, []
    for rho0, rho1 in schedules or ADMM_SCHEDULES:
        t = time.time()
        SA, aU, bU, SB, aV, bV = (x.astype(np.float64) for x in admm(Wt, U0, V0, rho0, rho1, iters))
        st = (SA, SB, aU, bU * bV * scale, aV / din)
        out = close_binary(mat, *st, sweeps=1)   # enough to rank the schedules
        tried.append({"rho": [rho0, rho1], "E_fit": out["E_fit"], "E_eval": out["E_eval"],
                      "seconds": round(time.time() - t, 2)})
        if best is None or out["E_fit"] < best["E_fit"]:
            best, keep = dict(out, schedule=[rho0, rho1]), st
    best.update(close_binary(mat, *keep))        # the full refit, for the winner
    return dict(best, admm_iters=iters, tried=tried)


# ---------------------------------------------------------------- the run

def ranks(beta, n, m):
    K = n * m / (n + m)
    rt = int(beta * K / 2 / 24 + 1e-9) * 24
    return rt, 2 * rt, int(2 * rt * 24 / 25 / 24 + 1e-9) * 24


def run_matrix(mat, beta, seed, done, emit, admm_iters=ADMM_ITERS):
    """Every arm still missing for this matrix at this budget."""
    n, m = mat.n, mat.m
    rt, rb, rl = ranks(beta, n, m)
    if rt < 24 or rl < 24:  # cannot happen on the real shapes at the default budgets
        print(f"skipped {mat.key} at budget {beta}: rank {rt} on {n}x{m}", file=sys.stderr)
        return
    rate = lambda bits, r: bits * r * (n + m) / (n * m)
    rng = lambda arm: rng_for(seed, *mat.key, beta, arm)

    def send(arm, budget, rank, bpw, t0, out, rnd=None):
        if (budget, arm, rnd) not in done:
            emit(dict(budget=budget, arm=arm, **({"round": rnd} if rnd else {}), rank=rank,
                      bits_per_weight=bpw, E_fit=out.pop("E_fit"), E_eval=out.pop("E_eval"),
                      seconds=round(time.time() - t0, 2), rss_gb=round(rss_gb(), 2), **out))

    def missing(arm, budget=beta, rounds=(None,)):
        return any((budget, arm, k) not in done for k in rounds)

    for arm, r in (("floor_rt", rt), ("floor_rb", rb)):
        if missing(arm):
            t = time.time()
            P = mat.spectrum()[0][:, :r]
            send(arm, beta, r, None, t, mat.errors(P @ (P.T @ mat.W)))
    for arm, r, d, bits in (("tetra_rt", rt, D_TETRA, 2), ("lat1_rl", rl, D_LAT1, 25 / 24),
                            ("noise363_rb", rb, D_SIGN, 1)):
        if missing(arm, rounds=(1, 2)):
            t = time.time()
            for rnd, out in arm_noise(mat, r, d, rng(arm)):
                send(arm, beta, r, rate(bits, r), t, out, rnd)
                t = time.time()
    for d, bits in DIRECT:
        if missing(f"direct_d{d}", None):
            t = time.time()
            out = arm_direct(mat, d, rng_for(seed, *mat.key, "direct", d))
            send(f"direct_d{d}", None, None, bits / 24, t, out)
    # The polish starts from the state of the other two, so a resume recomputes all three.
    if missing("bin_gptq_rb", rounds=(1, 2)) or missing("bin_admm_rb") or missing("bin_polish_rb"):
        mat.best_bin = None
        t = time.time()
        for rnd, out in arm_bin_gptq(mat, rb, rng("bin_gptq_rb")):
            send("bin_gptq_rb", beta, rb, rate(1, rb), t, out, rnd)
            t = time.time()
        send("bin_admm_rb", beta, rb, rate(1, rb), t, arm_bin_admm(mat, rb, rng("bin_admm_rb"), iters=admm_iters))
        t = time.time()
        send("bin_polish_rb", beta, rb, rate(1, rb), t, arm_bin_polish(mat))


def read_lines(path):
    out = []
    if os.path.exists(path):
        with open(path) as fh:
            for ln in fh:
                try:
                    out.append(json.loads(ln))
                except json.JSONDecodeError:
                    print(f"ignored a truncated line in {path}", file=sys.stderr)
    return out


def run(args):
    with open(os.path.join(args.data, "meta.json")) as fh:
        meta = json.load(fh)
    groups = next((v for v in meta.values() if isinstance(v, dict) and v and set(v) <= set(TYPES)
                   and set(v.values()) <= set(GROUPS.values())), GROUPS)
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    names = [(L, t) for L in meta["layers"] for t in TYPES
             if t in groups and (not only or f"L{L}_{t}" in only)]
    assert names, "no matrix selected"
    if os.path.exists(args.out) and os.path.getsize(args.out):
        with open(args.out, "rb+") as fh:  # a killed run can leave a line without its newline
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                fh.write(b"\n")
    done = {}
    for x in read_lines(args.out):
        done.setdefault((x["layer"], x["type"]), set()).add((x["budget"], x["arm"], x.get("round")))
    ctx = None
    with open(args.out, "a") as fh:
        for beta in [float(b) for b in args.budgets.split(",")]:
            for L, typ in names:
                have = done.setdefault((L, typ), set())
                want = {(beta, a, None) for a in ("floor_rt", "floor_rb", "bin_admm_rb", "bin_polish_rb")}
                want |= {(beta, a, k) for a in ("tetra_rt", "lat1_rl", "noise363_rb", "bin_gptq_rb")
                         for k in (1, 2)}
                want |= {(None, f"direct_d{d}", None) for d, _ in DIRECT}
                if want <= have:
                    continue
                key = (args.seed, L, groups[typ])
                if ctx is None or ctx.key != key:
                    ctx = None  # free the previous group before loading the next
                    ctx = GroupCtx(*(np.load(os.path.join(args.data, f"H_{k}_L{L}_{groups[typ]}.npy"))
                                     for k in ("fit", "eval")), key)
                W = np.load(os.path.join(args.data, f"W_L{L}_{typ}.npy"))
                mat = Mat(W, ctx, (f"L{L}", typ), args.cache)

                def emit(row):
                    row = {"layer": L, "type": typ, "n": mat.n, "m": mat.m, **row, "seed": args.seed}
                    fh.write(json.dumps(row, default=float) + "\n")
                    fh.flush()
                    have.add((row["budget"], row["arm"], row.get("round")))
                    print(f"b={beta} L{L}_{typ} {row['arm']} {row.get('round', '')} r={row['rank']} "
                          f"fit={row['E_fit']:.4f} eval={row['E_eval']:.4f} {row['seconds']}s "
                          f"rss={row['rss_gb']}", file=sys.stderr, flush=True)
                run_matrix(mat, beta, args.seed, have, emit, args.admm_iters)
                del mat


# ---------------------------------------------------------------- summary

def summarize(path):
    rows = read_lines(path)
    data = {}
    for x in rows:
        data.setdefault((x["layer"], x["type"]), {}).setdefault((x["budget"], x["arm"]), []).append(x)
    layers = sorted({x["layer"] for x in rows})
    db = lambda v: 10 * np.log10(v)
    print("E_eval on held-out activations. Lattice arms are noise models. Scale vectors are not counted.\n"
          "tetra, lat1, noise363: the round with the lower E_fit. best_bin: the lowest E_eval of all\n"
          "binary results, a choice on the held-out set that favours the binary arm. Mean rows:\n"
          "arithmetic mean of E over layers, geometric mean of the ratios. Below 1 (negative dB): tetra wins.")

    def cell(mat, beta):
        fit = lambda arm: min(mat[(beta, arm)], key=lambda x: x["E_fit"])["E_eval"]
        try:
            b = min(sum((mat[(beta, f"bin_{a}_rb")] for a in ("gptq", "admm", "polish")), []),
                    key=lambda x: x["E_eval"])
            v = [fit("floor_rt"), fit("floor_rb"), fit("tetra_rt"), b["E_eval"], fit("lat1_rl"),
                 fit("noise363_rb"), mat[(None, "direct_d0.4557")][0]["E_eval"]]
        except KeyError:
            return None
        return v, b["arm"][4:-3], mat[(beta, "tetra_rt")][0]["bits_per_weight"]

    def line(name, layer, v, who, bpw, r1, r2):
        print(f"{name:5} {layer:>5} {bpw:6.3f} " + " ".join(f"{x:9.4f}" for x in v) +
              f"  {who:6} {r1:7.3f} {db(r1):+6.2f} {r2:8.3f} {db(r2):+6.2f}")

    for beta in sorted({x["budget"] for x in rows if x["budget"] is not None}):
        print(f"\n## budget {beta} b/weight (direct18 is always 0.75)")
        print(f"{'type':5} {'layer':>5} {'rate':>6} " + " ".join(f"{h:>9}" for h in (
            "floor_rt", "floor_rb", "tetra", "best_bin", "lat1", "noise363", "direct18")) +
            f"  {'which':6} {'tet/bin':>7} {'dB':>6} {'tet/d18':>8} {'dB':>6}")
        for t in TYPES:
            got = [(L, cell(data[(L, t)], beta)) for L in layers if (L, t) in data]
            got = [(L, c) for L, c in got if c]
            if not got:
                continue
            V = np.array([c[0] for _, c in got])
            gm = lambda x: float(np.exp(np.mean(np.log(x))))
            who = {c[1] for _, c in got}
            line(t, f"avg{len(got)}", V.mean(0), who.pop() if len(who) == 1 else "mixed", got[0][1][2],
                 gm(V[:, 2] / V[:, 3]), gm(V[:, 2] / V[:, 6]))
            for L, (v, w, bpw) in got:
                line("", f"L{L}", v, w, bpw, v[2] / v[3], v[2] / v[6])
    print("\n## direct anchors, E_eval (bits per weight)")
    print(f"{'type':5} {'layer':>5} " + " ".join(f"{b / 24:9.2f}" for _, b in DIRECT))
    for t in TYPES:
        got = []
        for L in layers:
            try:
                got.append((L, [data[(L, t)][(None, f"direct_d{d}")][0]["E_eval"] for d, _ in DIRECT]))
            except KeyError:
                pass
        if got:
            for name, L, v in [(t, f"avg{len(got)}", np.mean([v for _, v in got], 0))] + \
                    [("", f"L{L}", v) for L, v in got]:
                print(f"{name:5} {L:>5} " + " ".join(f"{x:9.4f}" for x in v))


# ---------------------------------------------------------------- synthetic data and tests

def synth_H(m, rng, basis, spec, chan, tokens):
    H = np.zeros((m, m))
    for i in range(0, tokens, 4096):
        k = min(4096, tokens - i)
        X = (basis.fwd(rng.standard_normal((k, m)) * spec) * chan + 0.3 * chan).astype(np.float32)
        H += X.T @ X
    return H / tokens


def synth_group(m, rng, tokens=None):
    """Fit and eval moments of one correlated, decaying activation law, separate draws."""
    basis, spec = Rotation(m, rng), (1 + np.arange(m) / (m / 32)) ** -0.8
    chan = np.exp(0.5 * rng.standard_normal(m))
    return [synth_H(m, rng, basis, spec, chan, tokens or 6 * m) for _ in range(2)]


def synth_W(n, m, rng):
    k = min(n, m)
    s = (1 + np.arange(k) / (k / 16)) ** -1.0
    W = (rng.standard_normal((n, k)) * s) @ rng.standard_normal((k, m)) / np.sqrt(np.sum(s ** 2))
    return (W + 0.5 * rng.standard_normal((n, m))) * np.exp(0.3 * rng.standard_normal((n, 1)))


def make_synthetic(path, scale, types, seed):
    os.makedirs(path, exist_ok=True)
    rng = rng_for(seed, "synthetic", scale)
    types = types.split(",") if types else TYPES
    for g in sorted({GROUPS[t] for t in types}):
        m = next(SHAPES[t][1] for t in types if GROUPS[t] == g) // scale
        for k, H in zip(("fit", "eval"), synth_group(m, rng)):
            np.save(os.path.join(path, f"H_{k}_L0_{g}.npy"), H)
    for t in types:
        n, m = SHAPES[t]
        np.save(os.path.join(path, f"W_L0_{t}.npy"), synth_W(n // scale, m // scale, rng).astype(np.float32))
    with open(os.path.join(path, "meta.json"), "w") as fh:
        json.dump({"layers": [0], "groups": {t: GROUPS[t] for t in types}}, fh)


def selftest():
    rng = np.random.default_rng(1)

    def check(name, ok, info=""):
        print(f"{'ok  ' if ok else 'FAIL'} {name} {info}", flush=True)
        if not ok:
            sys.exit(1)

    for d in (0.0854, 0.3634, 0.4557):
        x = rng.standard_normal((50, 24)) * 3
        e = np.sum((nq(x, d, rng) - x) ** 2, 1) / np.sum(x ** 2, 1)
        check(f"nq relative error is {d}", np.allclose(e, d, atol=1e-12))

    m, n = 120, 60
    H_fit, H_eval = synth_group(m, rng)
    ctx = GroupCtx(H_fit, H_eval, (0, "test"))
    Hd, T = ctx.Hd, ctx.rot
    W = synth_W(n, m, rng)
    mat = Mat(W, ctx, ("t",))
    Wr, Hr = T.fwd(W), T.conj(Hd)
    TT = T.fwd(np.eye(m))
    check("rotation is orthogonal", np.allclose(TT @ TT.T, np.eye(m), atol=1e-12)
          and np.allclose(T.back(Wr), W) and np.allclose(Wr, W @ TT) and np.allclose(Hr, TT.T @ Hd @ TT))
    check("rotation keeps W H W^T", np.allclose(Wr @ Hr @ Wr.T, W @ Hd @ W.T))
    U = inv_chol_upper(Hr)
    ref = cholesky(np.linalg.inv(Hr))
    check("U is the upper Cholesky factor of the inverse",
          np.allclose(U, ref, rtol=1e-8, atol=1e-8 * np.abs(ref).max()))

    # Classic column recursion, on the inverse Hessian itself (OBS), never using U.
    step = np.abs(Wr).mean()
    rnd = lambda x, b=0, c=0: np.round(x / step) * step
    X, Q, Hi = Wr.copy(), np.zeros_like(Wr), np.linalg.inv(Hr)
    for j in range(m):
        Q[:, j] = rnd(X[:, j])
        X[:, j:] -= np.outer((X[:, j] - Q[:, j]) / Hi[j, j], Hi[j, j:])
        Hi = Hi - np.outer(Hi[:, j], Hi[j]) / Hi[j, j]
    check("block GPTQ at block 1 is the classic recursion", np.allclose(gptq(Wr, U, rnd, 1), Q, atol=1e-9))
    # Block 24 against the brief's right-looking formula.
    X, Q = Wr.copy(), np.zeros_like(Wr)
    for b in range(0, m, 24):
        c = b + 24
        Q[:, b:c] = rnd(X[:, b:c])
        X[:, c:] -= (X[:, b:c] - Q[:, b:c]) @ np.linalg.inv(U[b:c, b:c]) @ U[b:c, c:]
    check("lazy updates equal the right-looking block formula", np.allclose(gptq(Wr, U, rnd, 24, 48), Q, atol=1e-9))
    E = lambda Q: np.sum(((Wr - Q) @ Hr) * (Wr - Q)) / np.sum((Wr @ Hr) * Wr)
    fb, no = E(gptq(Wr, U, rnd)), E(rnd(Wr))
    check("feedback lowers E (rounding)", fb < no, f"{fb:.4f} < {no:.4f}")
    q = nq(Wr[:, :24], .3, rng)
    fb = E(gptq(Wr, U, lambda x, b, c: nq(x, .3, rng)))
    no = E(np.hstack([nq(Wr[:, b:b + 24], .3, rng) for b in range(0, m, 24)]))
    check("feedback lowers E (noise)", fb < no, f"{fb:.4f} < {no:.4f}")

    for name, M in (("wide", mat), ("tall", Mat(synth_W(200, m, rng), ctx, ("t",)))):
        P, s = M.spectrum()
        A0, BT = M.balanced(24)
        L = cholesky(Hd, lower=True)
        sv = np.linalg.svd(M.W @ L, compute_uv=False)
        check(f"truncation identity, {name}", np.allclose(A0 @ BT, P[:, :24] @ (P[:, :24].T @ M.W))
              and np.allclose(s[:len(sv)], sv[:len(s)]) and np.allclose(A0.T @ A0, np.diag(s[:24]), atol=1e-8 * s[0])
              and np.allclose(BT @ Hd @ BT.T, np.diag(s[:24]), atol=1e-8 * s[0]))
        check(f"truncation error is the singular tail, {name}",
              np.isclose(M.errors(A0 @ BT)["E_hd"], np.sum(sv[24:] ** 2) / np.sum(sv ** 2)))
    e = mat.errors(0.5 * W + 0.1)
    D = 0.5 * W - 0.1
    direct = [np.trace(D @ H @ D.T) / np.trace(W @ H @ W.T) for H in (Hd, H_fit, H_eval)]
    check("errors() is the definition", np.allclose([e["E_hd"], e["E_fit"], e["E_eval"]], direct))
    ok = True
    for noise in (0.1, 1.0, 5.0):
        Q = W + noise * rng.standard_normal(W.shape)
        s = row_rescale(np.sum(mat.WH * Q, 1), np.sum((Q @ Hd) * Q, 1))
        ok &= mat.errors(s[:, None] * Q)["E_hd"] <= mat.errors(Q)["E_hd"]
    check("RS never increases E on Hd", ok)
    M = rng.standard_normal((60, 60))
    u, _, vt = np.linalg.svd(M)
    check("polar factor", np.allclose(polar(M), u @ vt, atol=1e-7))

    # Low rank plus noise, correlated H: every arm.
    n, m = 192, 240
    ctx = GroupCtx(*synth_group(m, rng), (0, "arms"))
    W = rng.standard_normal((n, 60)) @ rng.standard_normal((60, m)) / np.sqrt(60) + 0.3 * rng.standard_normal((n, m))
    mat = Mat(W, ctx, ("arms",))
    res = {}
    run_matrix(mat, 0.75, 0, set(), lambda x: res.__setitem__((x["arm"], x.get("round")), x))
    for k, x in res.items():
        print("     ", k, f"r={x['rank']} fit={x['E_fit']:.4f} eval={x['E_eval']:.4f}")
    check("every E is finite and in (0, 1.5)", len(res) == 17 and all(
        np.isfinite(x[k]) and 0 < x[k] < 1.5 for x in res.values() for k in ("E_fit", "E_eval")))
    check("floor_rb <= floor_rt", res["floor_rb", None]["E_fit"] <= res["floor_rt", None]["E_fit"])
    r = res["floor_rb", None]["rank"]
    A0, BT = mat.balanced(r)
    R = random_orthogonal(r, rng)
    A, B = A0 @ R, BT.T @ R
    naive = mat.errors((sgn(A) * np.abs(A).mean(1, keepdims=True)) @ (sgn(B) * np.abs(B).mean(1, keepdims=True)).T
                       / np.abs(A).mean())["E_fit"]
    # The naive product has an arbitrary global scale: grant it the best one.
    Q = sgn(A) * np.abs(A).mean(1, keepdims=True) @ (sgn(B) * np.abs(B).mean(1, keepdims=True)).T
    naive = min(naive, mat.errors(Q * np.sum(mat.WH * Q) / np.sum((Q @ ctx.Hd) * Q))["E_fit"])
    for k in (("bin_admm_rb", None), ("bin_gptq_rb", 1), ("bin_gptq_rb", 2)):
        check(f"{k} beats the naive sign", res[k]["E_fit"] < naive, f"{res[k]['E_fit']:.4f} < {naive:.4f}")
        check(f"{k} refit helps", res[k]["E_fit"] <= res[k]["E_fit_before_refit"] + 1e-3)
    po = res["bin_polish_rb", None]
    check("the sign descent never increases E", np.all(np.diff(po["trace"]) < 1e-6), str(np.round(po["trace"], 4)))
    print("selftest passed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    p.add_argument("--out")
    p.add_argument("--cache")
    p.add_argument("--budgets", default="0.75,1.0,0.55")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--admm-iters", type=int, default=ADMM_ITERS)
    p.add_argument("--only", help="for example L13_q,L0_down")
    p.add_argument("--summarize", metavar="RESULTS")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--make-synthetic", metavar="DIR")
    p.add_argument("--synthetic-scale", type=int, default=4, help="divisor of the real shapes")
    p.add_argument("--synthetic-types", help="for example down")
    args = p.parse_args()
    if args.selftest:
        selftest()
    elif args.make_synthetic:
        make_synthetic(args.make_synthetic, args.synthetic_scale, args.synthetic_types, args.seed)
    elif args.summarize:
        summarize(args.summarize)
    elif args.data and args.out:
        run(args)
    else:
        p.error("give --data and --out, or --summarize, --selftest, --make-synthetic")


if __name__ == "__main__":
    main()
