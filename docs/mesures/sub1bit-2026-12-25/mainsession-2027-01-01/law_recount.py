"""Independent recount of the law agent's arm table (s32/law/REPORT.md section 1): S1-predicted gain of each built arm against HAND,
from prices/s1.csv and the arm tables, against the realised F KL gain. Own code; stored arrays only."""
import numpy as np, json, csv, os
S = os.path.expanduser("~/llvq-sub1bit-runs/autoquant/sub1/")
P = {}
for r in csv.DictReader(open(S + "prices/s1.csv")): P[(int(r["block"]), r["group"], r["level"].split("/")[0])] = float(r["kl"])
H = {"qk": "336", "vo": "480", "mlp": "1464"}
T = {"S2": "prices/alloc_S2.json", "S3": "prices/alloc_S3.json", "S1": "prices/alloc_S1.json", "X": "prices/alloc_X.json", "S3ROB": "s3x/s3rob/S3_ROBUST.json",
     "S2vo": "s3x/pilot/tables/S2vo.json", "PAIRvo": "s3x/pilot/tables/PAIRvo.json", "S1R": "s32/law/table_S1R.json"}
E = {"S2": "build/eval/S2_s0.npz", "S3": "build/eval/S3_s0.npz", "X": "build/eval/X_s0.npz", "S3ROB": "build/eval/S3ROB_s0.npz", "S2vo": "s3x/pilot/eval/S2vo.npz", "PAIRvo": "s3x/pilot/eval/PAIRvo.npz"}
h = np.load(S + "build/eval/HAND_s0.npz")["F_kl"].mean()
pred, real = {}, {}
for n, p in T.items():
    t = json.load(open(S + p)); g = 0.0
    for b, r in enumerate(t):
        for k, key in (("qk", "q"), ("vo", "c"), ("mlp", "n")): g += P[(b, k, H[k])] - P[(b, k, str(r[key]))]
    pred[n] = g
    if n in E: real[n] = h - np.load(S + E[n])["F_kl"].mean()
    print(f"{n:7s} S1-predicted gain {g:+.4f}" + (f"  realised F {real[n]:+.4f}  ratio {real[n]/g:.2f}" if n in real else "  (not built)"))
a = np.array([pred[n] for n in real]); b = np.array([real[n] for n in real]); s = (a @ b) / (a @ a)
print(f"one scale {s:.3f}, rms left {np.sqrt(np.mean((b - s*a)**2)):.4f} over {len(b)} arms")
for n in ("S1", "S1R", "S3ROB"): print(f"{n}: F KL read through that scale {h - s*pred[n]:.4f}")
