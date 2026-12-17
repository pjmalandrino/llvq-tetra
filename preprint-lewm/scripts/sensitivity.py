"""Leave-one-arm-out refit of the LEWM-C growth model. Post hoc: not in the preregistration.

    python scripts/sensitivity.py

Reads the raw LEWM-C report and refits ln(M(5)/M(1)) = alpha + beta ln M(1) + gamma s
(s = 1 for the scalar arms, one point per arm and seed) with each arm removed in turn.
Prints e^gamma with the classical OLS t 95 % interval. The bootstrap interval of the
full fit is the one in the report; this script does not recompute it.
"""
import json
from math import exp
from pathlib import Path

import numpy as np

REPORT = Path(__file__).resolve().parents[2] / "docs/mesures/lewm-composition-2026-12-15-brut/composition-report.json"
T975 = {12: 2.179, 9: 2.262}  # Student t, 97.5 %, by degrees of freedom


def fit(arms):
    x, s, y = [], [], []
    for v in arms.values():
        for ps in v["per_seed"]:
            x.append(np.log(ps[0]))
            y.append(np.log(ps[4] / ps[0]))
            s.append(1.0 if v["scalar"] else 0.0)
    X = np.column_stack([np.ones(len(x)), x, s])
    y = np.array(y)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    dof = len(y) - 3
    se = np.sqrt(r @ r / dof * np.linalg.inv(X.T @ X)[2, 2])
    t = T975[dof]
    return exp(b[2]), exp(b[2] - t * se), exp(b[2] + t * se)


if __name__ == "__main__":
    rep = json.loads(REPORT.read_text())
    for m in "AD":
        arms = rep["metrics"][m]["arms"]
        full = fit(arms)
        assert abs(full[0] - rep["metrics"][m]["fit"]["exp_gamma"]) < 1e-9
        print(f"{m}  all arms          e^gamma {full[0]:.2f}  t95 [{full[1]:.2f}, {full[2]:.2f}]")
        for drop in arms:
            g = fit({a: v for a, v in arms.items() if a != drop})
            print(f"{m}  without {drop:10s} e^gamma {g[0]:.2f}  t95 [{g[1]:.2f}, {g[2]:.2f}]")
