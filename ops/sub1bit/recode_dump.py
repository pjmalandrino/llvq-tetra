#!/usr/bin/env python3
"""metric_ls.py, unchanged, with every lr:mq coding also written to <out>/factors as its coded factors.

    recode_dump.py [--metric] [--ls-down [--dose]] <any option of sandbox.py>

The stored runs keep only the products. To recode one factor of a product, the other factor must be known
exactly, as coded: this run writes, for every call of the lr:mq compressor, the coded A (n x r, before the
row refit), the coded B (r x m, padding dropped), the row refit s, and the matquant sidecars of both, so that
What = (s * A) @ B. Under --dose `down` is coded three times; global_float.py --mode recode keeps the one whose
product matches the stored matrix. The run itself is metric_ls.py's: same class, same seeds, same order.
"""
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    _t = sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else "4"
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = _t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metric_ls as ml  # noqa: E402
import json  # noqa: E402
import numpy as np  # noqa: E402

sb, fd = ml.sb, ml.sb.fd
SEQ = [0]
DIR = [None]


def c_lr_mq(bpw, arm, bits):
    """sandbox.c_lr_mq, line for line, plus the dump."""
    def run(stage, names):
        Hd, mats, todo = stage.ctx.Hd, {}, {}
        for n in names:
            mat = mats[n] = stage.mat(n)
            r = sb.budget_rank(bpw, bits / fd.BLOCK, mat.n, mat.m, fd.BLOCK)
            _, BT = mat.balanced(r)
            BT = fd.random_orthogonal(r, fd.rng_for(stage.seed, n, "lr", bpw, arm)).T @ BT
            todo[f"{n}.B"] = sb.pad_input(BT, stage.H)
        gotB = stage.matquant(arm, todo)
        todo, side = {}, {}
        for n in names:
            mat = mats[n]
            Bq, sB = gotB.pop(f"{n}.B")
            Bq = Bq[:, : mat.m].astype(np.float64)
            HB = Hd @ Bq.T
            Gz = Bq @ HB
            Gz, C = (Gz + Gz.T) / 2, mat.WH @ Bq.T
            todo[f"{n}.A"] = (fd.spd_solve(Gz, C.T).T, Gz)
            side[n] = (Bq, sB, C)
        gotA = stage.matquant(arm, todo)
        out = {}
        for n in names:
            mat, (Bq, sB, C), (Aq, sA) = mats[n], side[n], gotA[f"{n}.A"]
            Aq = Aq.astype(np.float64)
            before = sb.e_fit(mat.W, Aq @ Bq, stage.H)
            s = sb.refit_rows(C, Aq, todo[f"{n}.A"][1])
            b = [sb.mq_bits(x) for x in (sA, sB)]
            both = {k: b[0][k] + b[1][k] for k in b[0]}
            both["coded_weights"] = mat.n * mat.m
            What = (s[:, None] * Aq) @ Bq
            SEQ[0] += 1
            np.savez(DIR[0] / f"{SEQ[0]:04d}_{n}.npz", A=Aq.astype(np.float32), B=Bq.astype(np.float32), s=s,
                     sideA=json.dumps(sA), sideB=json.dumps(sB), bits=json.dumps(both))
            out[n] = (What, both,
                      {"rank": Bq.shape[0], "padded_cols": -mat.m % fd.BLOCK, "E_fit_before_row_refit": before,
                       "proxy_rel_B": sB["proxy_rel"], "proxy_rel_A": sA["proxy_rel"]})
        return out
    return run


if __name__ == "__main__":
    OWN, REST = ml.parse_own(sys.argv[1:])
    A = sb.parse_args(REST)
    DIR[0] = Path(A.out) / "factors"
    DIR[0].mkdir(parents=True, exist_ok=True)
    sb.c_lr_mq = c_lr_mq
    sb.Sandbox = ml.pick(OWN.metric, OWN.ls_down, OWN.dose)
    sb.run(A)
