"""Rates and control 3 of prereg LEWM-G, from the outputs of `lewm_quant.py`.

    quant_report.py --run tetra=dir_s0,dir_s1,dir_s2 --run leech1c12=... --run gptq2g64=... --run gptq2g192=... \
                    [--binary-sha <sha256>] [--out report.json]

Per run: the manifest (binary sha, held-out tensors checked, matrices equal to their source), the rates of
`rates.json` (trunk b/weight, coded b/weight, whole model b/param), and the median over the 96 matrices of the
Hessian-weighted error `proxy_rel` = tr(ΔW H ΔWᵀ) / tr(W H Wᵀ), as matquant's sidecar writes it.

Control 2: per matrix, the bits of tetra and leech1c12 agree to 1e-4 b/weight, seed by seed.
Control 3: median proxy_rel orders leech1c12 <= tetra < gptq2g192, seed by seed.
Weight-side reference of row A2: the median over matrices of proxy_rel(tetra) / proxy_rel(leech1c12), per seed and
over the pooled seed-by-matrix pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_run(d: Path) -> dict:
    d = Path(d).expanduser()
    man = json.loads((d / "manifest.json").read_text())
    rates = json.loads((d / "rates.json").read_text())
    mats = {m["name"]: m for m in rates["matrices"]}
    return {"dir": str(d), "manifest": man, "rates": rates, "mats": mats}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="arm=dir_s0,dir_s1,dir_s2")
    ap.add_argument("--binary-sha", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    runs = {}
    for spec in args.run:
        arm, dirs = spec.split("=", 1)
        runs[arm] = [load_run(Path(x)) for x in dirs.split(",")]

    rep = {"runs": {}, "rates": {}, "control2": {}, "control3": {}, "weight_ratio_tetra_leech": {}}
    for arm, rs in runs.items():
        for s, r in enumerate(rs):
            m, t = r["manifest"], r["rates"]["totals"]
            prox = np.array([x["proxy_rel"] for x in r["mats"].values()])
            rep["runs"][f"{arm}-s{s}"] = {
                "seed": m["seed"], "binary_sha256": m.get("binary_sha256"),
                "binary_ok": (args.binary_sha is None or m.get("binary_sha256") == args.binary_sha),
                "held_out_checked": m.get("held_out_checked"),
                "trunk_weights_changed": m.get("trunk_weights_changed"),
                "matrices_equal_to_source": m.get("trunk_matrices_equal_to_source"),
                "window_hash": m.get("window_hash"),
                "trunk_bpw": t["trunk_bpw"], "trunk_bpw_coded": t["trunk_bpw_coded"],
                "encoder_bpw": t["by_trunk"]["encoder"]["bpw"], "predictor_bpw": t["by_trunk"]["predictor"]["bpw"],
                "whole_model_bpp": t["whole_model_bpp"], "matrices": len(prox),
                "median_proxy_rel": float(np.median(prox)), "mean_proxy_rel": float(prox.mean()),
                "seconds": m.get("timings_s", {}).get("total"),
            }
        rep["rates"][arm] = {k: [rep["runs"][f"{arm}-s{s}"][k] for s in range(len(rs))]
                             for k in ("trunk_bpw", "trunk_bpw_coded", "encoder_bpw", "predictor_bpw", "whole_model_bpp")}

    if "tetra" in runs and "leech1c12" in runs:
        worst = 0.0
        for rt, rl in zip(runs["tetra"], runs["leech1c12"]):
            assert set(rt["mats"]) == set(rl["mats"])
            for n in rt["mats"]:
                a, b = rt["mats"][n], rl["mats"][n]
                worst = max(worst, abs(a["bits"]["bpw"] - b["bits"]["bpw"]))
        rep["control2"] = {"max_abs_bpw_diff_tetra_leech": worst, "pass": worst <= 1e-4}
        ratios_all = []
        per_seed = []
        for rt, rl in zip(runs["tetra"], runs["leech1c12"]):
            rr = np.array([rt["mats"][n]["proxy_rel"] / rl["mats"][n]["proxy_rel"] for n in sorted(rt["mats"])])
            per_seed.append(float(np.median(rr)))
            ratios_all.append(rr)
        allr = np.concatenate(ratios_all)
        rep["weight_ratio_tetra_leech"] = {
            "median_per_seed": per_seed, "median_pooled": float(np.median(allr)),
            "share_of_matrices_ratio_gt_1": float((allr > 1).mean()),
            "ratio_of_seed_mean_medians": float(
                np.mean([rep["runs"][f"tetra-s{s}"]["median_proxy_rel"] for s in range(len(runs["tetra"]))])
                / np.mean([rep["runs"][f"leech1c12-s{s}"]["median_proxy_rel"] for s in range(len(runs["leech1c12"]))])),
        }
    if {"tetra", "leech1c12", "gptq2g192"} <= set(runs):
        per = []
        for s in range(len(runs["tetra"])):
            ml = rep["runs"][f"leech1c12-s{s}"]["median_proxy_rel"]
            mt = rep["runs"][f"tetra-s{s}"]["median_proxy_rel"]
            mg = rep["runs"][f"gptq2g192-s{s}"]["median_proxy_rel"]
            per.append({"seed": s, "leech1c12": ml, "tetra": mt, "gptq2g192": mg, "order_holds": bool(ml <= mt < mg)})
        names = sorted(runs["tetra"][0]["mats"])
        per_matrix = []
        for s in range(len(runs["tetra"])):
            ok = sum(runs["leech1c12"][s]["mats"][n]["proxy_rel"] <= runs["tetra"][s]["mats"][n]["proxy_rel"]
                     < runs["gptq2g192"][s]["mats"][n]["proxy_rel"] for n in names)
            per_matrix.append(ok)
        rep["control3"] = {"per_seed": per, "pass": all(p["order_holds"] for p in per),
                           "matrices_in_order_per_seed_of_96": per_matrix}

    print(json.dumps({k: rep[k] for k in ("rates", "control2", "control3", "weight_ratio_tetra_leech")}, indent=1))
    for k, v in rep["runs"].items():
        print(f"{k:14s} sha_ok {v['binary_ok']} held {v['held_out_checked']} changed {v['trunk_weights_changed']} "
              f"equal {v['matrices_equal_to_source']} trunk {v['trunk_bpw']:.4f} whole {v['whole_model_bpp']:.4f} "
              f"med proxy {v['median_proxy_rel']:.5f} {v['seconds']:.0f}s")
    if args.out:
        args.out.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
