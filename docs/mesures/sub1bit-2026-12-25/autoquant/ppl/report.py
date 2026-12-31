"""Accounting (integers) and tables, CPU only. Reads per_window.npz, allocations.json, gates.json; writes table.json and prints markdown."""
import sys, json, csv; from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/autoquant")
import numpy as np, account as A; from harness import RR, AQ
P = AQ / "ppl"; Z = dict(np.load(P / "per_window.npz")); Y = json.loads((P / "allocations.json").read_text()); BODY = A.NPAR - A.EMB - A.NORMS; assert BODY == 440401920
D = json.loads((AQ / "d/run0/DECISIONS.json").read_text())["alloc"] | json.loads((AQ / "d/run0/HAND.json").read_text())
by = {n: A.total([int(v > 0) for v in y]) for n, y in Y.items()}; assert all(by[n] == D[n]["bytes"] for n in Y if n in D); by["original"] = 2 * A.NPAR
for s in (0, 1):
    r = json.loads((RR / f"N9_channels_s{s}/blocks/result.json").read_text())["matrices_detail"]; b = sum(x["bits"]["total"] for x in r); assert b % 8 == 0 and abs(b / BODY - .97001895) < 1e-7; by[f"N9/s{s}"] = b // 8 + A.FIXED
    print("N9 bits", s, b, "of which stored first-position vectors", sum(x["bits"]["total"] for x in r if x["type"] == "first"))
B = np.random.default_rng(7).integers(0, 20, (20000, 20)); rows = []; mean9 = (Z["N9|N9/s0"] + Z["N9|N9/s1"]) / 2
def boot(d): q = d[B].mean(1); return [float(d.mean()), *map(float, np.quantile(q, (.025, .975)))]
for n in ["original", "N9/s0", "N9/s1"] + sorted(Y, key=lambda n: by[n]):
    z = Z["N9|" + n]; u = z.mean(0); body = (8 * (by[n] - A.FIXED) / BODY) if n != "original" else 16.; r = dict(name=n, bytes=by[n], MB=by[n] / 1e6, bparam=A.bparam(by[n]), body=body, ppl=float(np.exp(u[2])), kl=float(u[0]), top1=float(100 * u[1]), dnat=boot(z[:, 2] - mean9[:, 2]), dkl=boot(z[:, 0] - mean9[:, 0]), worse=int((z[:, 2] > mean9[:, 2]).sum())); rows.append(r)
    print(f"| {n} | {r['MB']:.1f} | {r['bparam']:.3f} | {body:.3f} | {r['ppl']:.2f} | {r['kl']:.4f} | {r['top1']:.2f} | {r['dnat'][0]:+.4f} [{r['dnat'][1]:+.4f}, {r['dnat'][2]:+.4f}] | {r['worse']}/20 | dkl {r['dkl'][0]:+.4f} [{r['dkl'][1]:+.4f}, {r['dkl'][2]:+.4f}]")
print("\nPILOT"); T = {r["name"]: r for r in csv.DictReader(open(AQ / "d/run0/table.csv"))}; pil = []
for n in Z:
    if n.startswith("PILOT|"): u = Z[n].mean(0); k = n[6:]; pil.append(dict(name=k, kl=float(u[0]), top1=float(100 * u[1]), ppl=float(np.exp(u[2])))); print(f"| {k} | {by[k]/1e6:.1f} | {A.bparam(by[k]):.3f} | {u[0]:.4f} | {100*u[1]:.2f} | {np.exp(u[2]):.2f} | table.csv " + (f"{float(T[k]['kl']):.4f} {float(T[k]['top1']):.2f} {float(T[k]['ppl']):.2f}" if k in T else "none"))
print("table.csv, the other rows:"); [print(f"| {n} | {by[n]/1e6:.1f} | {A.bparam(by[n]):.3f} | {float(T[n]['kl']):.4f} | {float(T[n]['top1']):.2f} | {float(T[n]['ppl']):.2f} |") for n in sorted(Y, key=lambda n: by[n]) if n in T]
m = [json.loads((P / 'gates.json').read_text())]; print(); [print(f"| {k} | {g['want']:.6f} | {g['got']:.6f} | {g['rel_gap']:+.1e} | {g['tol']:.0e} | {'PASS' if g['ok'] else 'FAIL'} |") for k, g in m[0].items()]
(P / "table.json").write_text(json.dumps(dict(rows=rows, pilot=pil), indent=1))
