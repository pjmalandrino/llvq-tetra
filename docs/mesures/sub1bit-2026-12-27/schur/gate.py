"""Gate: the held-out KL of the ID arm's block-stage state, on the CPU, against 1.25807 (the recipe's GPU log). After ktests/swap.py."""
import os, sys, time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[v] = "6"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g4, numpy as np, torch
gt = g4.g1.recipe.ml.gt; sb = g4.sb; torch.set_num_threads(6)
R = Path.home() / "llvq-sub1bit-runs"; U = R / "GEO2ID_Q06_b1.0"
a = gt.parse_args(["--recon", str(U / "recon"), "--out", "unused", "--windows", "512", "--holdout", "16", "--eval-split", "validation"])
ids = sb.split_ids(g4.MODEL, g4.REV, "train", R / "cache"); win = gt.training_windows(ids, a)
teacher = torch.load(next((R / "cache").glob(f"teacher_{g4.REV[:12]}_wt2train_c2048_s512_n512_seed0_mps.pt")))
m = g4.load(U); head = m.embed_tokens.weight.detach(); t0 = time.time()
with torch.no_grad():
    k = [gt.kl_grad(gt.hidden(m, win[i]), teacher[i].float(), head, False)[0] for i in range(496, 512)]
x = float(np.mean(k)); print(f"gate: held-out KL {x:.5f}, recipe 1.25807, gap {x - 1.25807:+.5f}, {'PASS' if abs(x - 1.25807) < 1e-4 else 'FAIL'}, {time.time() - t0:.0f} s")
