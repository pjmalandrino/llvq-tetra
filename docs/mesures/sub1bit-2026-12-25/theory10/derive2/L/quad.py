"""Adaptive Simpson for vector integrands, evaluations reused. numpy only.
A panel holds 5 equally spaced points. Its error is |S(two halves) - S(whole)|, the largest over the error columns: not divided by 15, because the integrand has narrow peaks. The worst panel is split (4 new points) until the summed error is under tol or nmax points are used."""
import numpy as np
def adapt(f, tol, nmax, base=4, a=0., b=1.):
    """f(t) -> 1-D array to integrate (first output) and a payload carried with the same weights. Error columns: all of the first output.
    returns dict(I, J, t, w, X, err, n): X = f at the sorted points t, w = weights, J = weighted payload"""
    V = {}
    def ev(t):
        if t not in V: V[t] = f(t)
        return V[t][0]
    def pan(x, y): p = [x + (y - x) * i / 4 for i in range(5)]; F = [ev(q) for q in p]; h = y - x; s1 = h / 6 * (F[0] + 4 * F[2] + F[4]); s2 = h / 12 * (F[0] + 4 * F[1] + 2 * F[2] + 4 * F[3] + F[4]); return [float(np.abs(s2 - s1).max()), x, y]
    P = [pan(a + (b - a) * i / base, a + (b - a) * (i + 1) / base) for i in range(base)]
    while sum(p[0] for p in P) > tol and len(V) + 4 <= nmax: P.sort(); e, x, y = P.pop(); P += [pan(x, (x + y) / 2), pan((x + y) / 2, y)]
    return finish(V, P)
def finish(V, P):
    w = dict.fromkeys(V, 0.)
    for _, x, y in P:
        for i, c in enumerate((1, 4, 2, 4, 1)): w[x + (y - x) * i / 4] += (y - x) / 12 * c
    t = np.array(sorted(V)); W = np.array([w[q] for q in t]); X = np.stack([V[q][0] for q in t]); return dict(I=W @ X, J=sum(w[q] * V[q][1] for q in t), t=t, w=W, X=X, err=sum(p[0] for p in P), n=len(t), V=V, P=P)
def halve(f, R):
    """every final panel split once more: the resolution control"""
    V = dict(R["V"]); P = []
    for _, x, y in R["P"]:
        for u, v in ((x, (x + y) / 2), ((x + y) / 2, y)):
            for i in range(5):
                q = u + (v - u) * i / 4
                if q not in V: V[q] = f(q)
            P.append([0., u, v])
    return finish(V, P)
if __name__ == "__main__":
    c = .4712; s = .004; f = lambda t: (np.array([np.exp(t), 1 / (np.pi * s * (1 + ((t - c) / s) ** 2))]), t); ex = np.array([np.e - 1, (np.arctan((1 - c) / s) + np.arctan(c / s)) / np.pi])
    for tol, nm in ((.1, 400), (.01, 400), (.001, 400), (.01, 30)): R = adapt(f, tol, nm); H = halve(f, R); print(f"peak of half width {s}: tol {tol}, points {R['n']}, error {np.abs(R['I'] - ex).max():.1e}, estimate {R['err']:.1e}; every panel halved: {H['n']} points, error {np.abs(H['I'] - ex).max():.1e}; payload = first moment of nothing, finite {np.isfinite(R['J'])}")
