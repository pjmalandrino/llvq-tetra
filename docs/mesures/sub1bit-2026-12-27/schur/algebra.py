"""The criterion on Gram matrices. C = Z^T Z over every candidate column, R = Z^T Y, YY = |Y|^2 (weighted sums).
Candidate c of neuron i is column c * k + i. cols(sel) are the columns in use. lam is added to the diagonal of C."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

DEG = 1e-10      # z^T M z at or under DEG * z^T z: the candidate is in the span of the others, G = 0


def cols(sel):
    return sel * len(sel) + np.arange(len(sel))


def fit(C, R, sel, lam):
    """(W, inverse of the used Gram + lam I): W = argmin |Y - Z W|^2 + lam |W|^2, neurons x outputs."""
    c = cols(sel); A = C[np.ix_(c, c)] + lam * np.eye(len(c))
    f = cho_factor(A, lower=True); P = cho_solve(f, np.eye(len(c)))
    return cho_solve(f, R[c]), (P + P.T) / 2


def loss(C, R, YY, sel, W):
    c = cols(sel)
    return float(YY - 2 * np.sum(W * R[c]) + np.sum((C[np.ix_(c, c)] @ W) * W))


def gains(C, R, sel, P, Rc, i, lam):
    """G of the candidates of neuron i given the others (neuron i itself is out of M), with the pieces of the update."""
    k = len(sel); q = len(C) // k; cand = np.arange(q) * k + i; c = cols(sel)
    g = C[np.ix_(c, cand)].copy(); g[i] = 0
    p = P[:, i]; V = P @ g - np.outer(p, (p @ g) / p[i]); V[i] = 0          # P without neuron i, times g
    zz = C[cand, cand] + lam; s = zz - np.einsum("ij,ij->j", g, V)
    num = R[cand] - V.T @ Rc                                               # V[i] = 0: row i of Rc does not enter
    G = np.where(s > DEG * zz, np.einsum("ij,ij->i", num, num) / np.maximum(s, 1e-300), 0.0)
    return G, V, s, num


def sweep(C, R, sel, lam, refresh=200):
    """One pass over the neurons, index ascending; ties to the lower damping. Returns (selection, greatest drift of P)."""
    sel = sel.copy(); k = len(sel); _, P = fit(C, R, sel, lam); Rc = R[cols(sel)].copy(); n, drift = 0, 0.0
    for i in range(k):
        G, V, s, _ = gains(C, R, sel, P, Rc, i, lam); c = int(np.argmax(G))
        if c == sel[i]:
            continue
        p = P[:, i].copy(); P -= np.outer(p, p / p[i]); P[i] = 0; P[:, i] = 0
        v = V[:, c].copy(); v[i] = -1; P += np.outer(v, v / s[c])
        sel[i] = c; Rc[i] = R[c * k + i]; n += 1
        if n % refresh == 0:
            Q = fit(C, R, sel, lam)[1]; drift = max(drift, float(np.abs(P - Q).max() / np.abs(Q).max())); P = Q
    return sel, drift


def switches(C, R, sel, to, lam, Ch, Rh):
    """From the state sel, each neuron with to != sel switched alone to its candidate `to`, down refitted on (C, R):
    [(i, change of the fit loss, change of the held-out loss)]. The held-out change is by Gram (Ch, Rh)."""
    k = len(sel); c = cols(sel); W, P = fit(C, R, sel, lam); Rc = R[c]; Chc = Ch[np.ix_(c, c)]; out = []
    S = Rh - Ch[:, c] @ W                       # Z_held^T (held residual), every candidate column
    for i in np.flatnonzero(to != sel):
        G, V, s, num = gains(C, R, sel, P, Rc, i, lam); t, z = int(to[i]), int(to[i]) * k + i
        p = P[:, i]; a = W[i] / p[i]             # W without i = W - p a^T
        v = V[:, t]; b = num[t] / s[t]           # new W = W - p a^T - v b^T on the others, b on the new column
        # new residual = E + (Z p) a^T + (Z v - z) b^T
        Sa = p @ S[c]; Sb = v @ S[c] - S[z]
        Cp = Chc @ p; Cv = Chc @ v; gz = Ch[c, z]
        d = 2 * (Sa @ a + Sb @ b) + (p @ Cp) * (a @ a) + (v @ Cv - 2 * v @ gz + Ch[z, z]) * (b @ b) \
            + 2 * (p @ Cv - p @ gz) * (a @ b)
        out.append((int(i), float(G[sel[i]] - G[t]), float(d)))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0); k, q, T, m = 12, 3, 80, 7
    mix = rng.standard_normal((k, k)); base = rng.standard_normal((T, k)) @ mix
    Z = np.hstack([base + .3 * rng.standard_normal((T, k)) for _ in range(q)]); Y = base @ rng.standard_normal((k, m)) + rng.standard_normal((T, m))
    Zh = np.hstack([base[:40] + .3 * rng.standard_normal((40, k)) for _ in range(q)]); Yh = Y[:40] + rng.standard_normal((40, m))
    C, R, YY, Ch, Rh, YH = Z.T @ Z, Z.T @ Y, (Y ** 2).sum(), Zh.T @ Zh, Zh.T @ Yh, (Yh ** 2).sum()
    sel = rng.integers(0, q, k); worst = {}
    up = lambda n, e: worst.__setitem__(n, max(worst.get(n, 0), float(e)))
    for lam in (0.0, 0.7):
        def J(cs):                               # by projector (lam 0) or by the augmented least squares
            A = np.vstack([Z[:, cs], np.sqrt(lam) * np.eye(len(cs))]); B = np.vstack([Y, np.zeros((len(cs), m))])
            return ((B - A @ np.linalg.lstsq(A, B, rcond=None)[0]) ** 2).sum()
        W, P = fit(C, R, sel, lam); c = cols(sel)
        for i in range(k):
            G = gains(C, R, sel, P, R[c], i, lam)[0]; rest = np.delete(c, i)
            if lam == 0:                          # G by its definition, M from the other neurons only
                A = Z[:, rest]; M = np.eye(T) - A @ np.linalg.pinv(A)
                for t in range(q):
                    z = Z[:, t * k + i]; up("G against the projector", abs((((z @ M) @ Y) ** 2).sum() / (z @ M @ z) / G[t] - 1))
            for t in range(q):
                up("G against J(others) - J(others + candidate)", abs((J(rest) - J(np.append(rest, t * k + i))) / G[t] - 1))
                s2 = sel.copy(); s2[i] = t
                up("swap: G difference against J difference", abs((J(c) - J(cols(s2))) - (G[t] - G[sel[i]])) / J(c))
        to = (sel + 1) % q
        for i, df, dh in switches(C, R, sel, to, lam, Ch, Rh):
            s2 = sel.copy(); s2[i] = to[i]; W2 = fit(C, R, s2, lam)[0]
            up("switch, fit loss", abs(J(cols(s2)) - J(c) - df) / J(c))
            up("switch, held-out loss", abs(loss(Ch, Rh, YH, s2, W2) - loss(Ch, Rh, YH, sel, W) - dh) / YH)
            up("held-out loss by Gram against by residual", abs(loss(Ch, Rh, YH, s2, W2) / ((Yh - Zh[:, cols(s2)] @ W2) ** 2).sum() - 1))
        got, _ = sweep(C, R, sel, lam, refresh=10 ** 9); slow = sel.copy()
        for i in range(k):
            js = []
            for t in range(q):
                s2 = slow.copy(); s2[i] = t; js.append(J(cols(s2)))
            slow[i] = int(np.argmin(js))
        assert (got == slow).all(), (got, slow)
        assert J(cols(got)) <= J(c)
    # a dead candidate (zero activations) has G = 0 and is never chosen over a live one
    C2, R2 = C.copy(), R.copy(); C2[0] = 0; C2[:, 0] = 0; R2[0] = 0; s0 = np.ones(k, int); P0 = fit(C2, R2, s0, 0.)[1]
    assert gains(C2, R2, s0, P0, R2[cols(s0)], 0, 0.)[0][0] == 0
    for n, e in worst.items():
        print(f"{n}: worst relative gap {e:.1e}"); assert e < 1e-8
    print("the sweep equals the brute-force sweep (exact refit for every candidate), lam 0 and .7; dead candidate G = 0. PASS")
