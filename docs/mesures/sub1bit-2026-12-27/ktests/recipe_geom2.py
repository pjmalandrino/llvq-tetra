#!/usr/bin/env python3
"""LINES-GEOMETRY after DEVIATION-GEOMETRY-1 (wgptq/): recipe_any.py blocks with --geom ID|ROT|SIGc, MLP only.

    recipe_geom2.py --geom ARM <every argument of `recipe_any.py blocks`>

gate, up and down: each is one coder call (sandbox.Stage.matquant). After it the output becomes W + s e T, e = W_hat - W.
q, k, v and o keep the true coder.
  ID    T = identity.
  ROT   T = Q, the dense random orthogonal matrix of recipe_geom.py (same seed, one per input size).
  SIGc  C = covariance of the call's inputs on the arm's own student stream, read in sandbox's own pass over the same
        tokens as the coder's H (position 0 out wherever the recipe takes it out): C = M - mu mu^T, M the plain second
        moment, mu the token mean; for down, restricted to the kept neurons. U = the fewest top eigenvectors of C whose
        eigenvalues reach half of tr C. u = mu / |mu|. V = orthonormal basis of (I - u u^T) U. T = V V^T, so e' has no
        component on the mean direction and lies in the top covariance directions.
s is one number a call: tr(e' H e'^T) = tr(e H e^T), H the matrix the coder was handed (undamped; for down after the
refit, the loss Hessian; at dose 0 the plain H). Padding columns stay out. Switched on in Recipe._settle (S is found with
the true coder). One line a call in <out>/geom.jsonl. recipe_geom.py is imported, not edited.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    _p = argparse.ArgumentParser(add_help=False)
    _p.add_argument("--threads", type=int, default=4)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(_p.parse_known_args()[0].threads)

sys.path.insert(0, str(HERE))
import recipe_geom as g1  # noqa: E402  (imports recipe_any, then recipe, then sandbox before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402

recipe, sb, neurons = g1.recipe, g1.sb, g1.recipe.neurons
ARMS = ("ID", "ROT", "SIGc")
MLP = ("gate", "up", "down")
HALF = 0.5
STATE = {"arm": None, "calls": 0, "log": None, "moments": {}}
_CACHE = {}


def hessian_with_mean(self, chunks):
    """sandbox.Sandbox._hessian with the same result; also keeps the token mean and the plain moment, by input size."""
    h, n, s = None, 0, None
    for x in chunks:
        x = x.reshape(-1, x.shape[-1])
        if h is None:
            h = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64)
            s = torch.zeros(x.shape[1], dtype=torch.float64)
        h += (x.T @ x).cpu()
        s += x.sum(0).cpu().double()
        n += len(x)
    h /= n
    out = ((h + h.T) / 2).numpy()
    STATE["moments"][out.shape[0]] = (out, (s / n).numpy())
    return out


def covariance(name, m):
    """(C, mu) of the inputs of this call, on its real inputs. gate and up read 1,024 inputs, down the kept neurons."""
    t = name.split(".")[1]
    M, mu = STATE["moments"][3072 if t == "down" else 1024]
    if t == "down":
        I = neurons.SET["I"]
        M, mu = M[np.ix_(I, I)], mu[I]
    assert len(mu) == m, (name, len(mu), m)
    return M - np.outer(mu, mu), mu


def sigc_basis(name, m):
    C, mu = covariance(name, m)
    key = (name.split(".")[1] == "down", C.shape, float(C.trace()), float(mu @ mu))
    if key not in _CACHE:
        ev, U = np.linalg.eigh((C + C.T) / 2)
        ev, U = ev[::-1], U[:, ::-1]
        c = np.cumsum(ev) / ev.sum()
        k = int(np.searchsorted(c, HALF)) + 1
        u = mu / np.linalg.norm(mu)
        V, sv, _ = np.linalg.svd(U[:, :k] - np.outer(u, u @ U[:, :k]), full_matrices=False)
        V = V[:, sv > 1e-8]
        _CACHE.clear()
        _CACHE[key] = (V, k, float(c[k - 1]), float(np.abs(u @ U[:, :k]).max()))
    return _CACHE[key]


def transform(arm, name, e, H):
    """(e', numbers for the log). e and H on real inputs only, float64."""
    info = {}
    if arm == "ID":
        t = e
    elif arm == "ROT":
        t = e @ g1.rotation(len(H))
    else:
        V, k, share, cos = sigc_basis(name, len(H))
        t = (e @ V) @ V.T
        info = {"k": k, "share": share, "kept_dims": V.shape[1], "max_cos_mean_top": cos}
    a, b = g1.energy(e, H), g1.energy(t, H)
    if not (b > 0 and np.isfinite(b)):
        raise SystemExit(f"geometry {arm} {name}: the transformed error has no distortion ({b})")
    s = float(np.sqrt(a / b))
    out = s * t
    info |= {"m": len(H), "s": s, "dist": a, "dist_new": g1.energy(out, H),
             "fro2_ratio": float((out * out).sum() / (e * e).sum())}
    return out, info


def install(arm):
    plain = sb.Stage.matquant

    def matquant(stage, code, pairs):
        out = {}
        for n, (What, side) in plain(stage, code, pairs).items():
            if n.split(".")[1] not in MLP:
                out[n] = (What, side)
                continue
            W, H = (np.asarray(x, dtype=np.float64) for x in pairs[n])
            Wh = np.asarray(What, dtype=np.float64)
            assert W.shape == Wh.shape, (n, W.shape, Wh.shape)
            m = g1.real_inputs(W, H)
            e, info = transform(arm, n, Wh[:, :m] - W[:, :m], H[:m, :m])
            new = Wh.copy()
            new[:, :m] = W[:, :m] + e
            out[n] = (new.astype(np.float32), side)
            STATE["calls"] += 1
            if STATE["log"]:
                with open(STATE["log"], "a") as f:
                    f.write(json.dumps({"name": n, **info}) + "\n")
        return out
    sb.Stage.matquant = matquant


_settle = recipe.Recipe._settle


def settle(self):
    _settle(self)
    STATE["log"] = str(Path(self.out) / "geom.jsonl")
    install(STATE["arm"])
    self.log(f"geometry: gate, up, down return W + s e T, arm {STATE['arm']}, from here on")


if __name__ == "__main__":
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--geom", choices=ARMS, required=True)
    own, rest = p.parse_known_args(sys.argv[1:])
    STATE["arm"] = own.geom
    sb.Sandbox._hessian = hessian_with_mean
    recipe.Recipe._settle = settle
    g1.recipe_any.main(["blocks", *rest])
    print(f"geometry: {STATE['calls']} coder outputs, arm {STATE['arm']}", flush=True)
