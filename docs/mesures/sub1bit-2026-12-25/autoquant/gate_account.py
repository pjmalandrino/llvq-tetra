from harness import *; import account as A, re
s = (AQ / "log/rtbits_int.txt").read_text(); I = {k: int(v) for k, v in re.findall(r"(\w+) (\d+)", next(l for l in s.splitlines() if l.startswith("INTEGER")))}
x = np.array([1 if t in ("v", "o") else 0 for _, t in MATS])          # the content of the FILE under test (its own records), not an optimizer input
f = readq.Bin(str(Path.home() / "q06b-tetra-2026-11-07/v2/qwen3-0p6b-sealed.bin")); inv = {v: k for k, v in PT.items()}
xf = np.zeros(M, int)
for n, r in f.rec.items(): p = n.split("."); l = int(p[2]); t = inv[".".join(p[3:5])]; assert (r["d_out"], r["d_in"]) == SHAPE[t]; xf[MI[(l, t)]] = 1 if r["kind"] == 2 else 0
assert len(f.rec) == M and (x == xf).all()
mine = A.total(xf) - A.FIXED; assert I["kernel_bits_f16tail"] % 8 == 0
print("projections: mine", mine, "B, rtbits", I["kernel_bits_f16tail"] // 8, "B"); assert mine == I["kernel_bits_f16tail"] // 8
b = 0                                                                   # and the arrays really stored in the file, record by record
for n, r in f.rec.items():
    if r["kind"] == 2: b += r["packed"].nbytes + r["scales"].nbytes + r["biases"].nbytes
    else: b += r["codes"].nbytes + 2 * r["tail"].size + 4 * r["row_scales"].size
print("projections: counted on the file's arrays (tail at f16, row scales at f32)", b, "B"); assert b == mine
assert (I["carried_embed"], I["carried_params"] - I["carried_embed"]) == (A.EMB, A.NORMS)
tot = A.total(xf); print("whole model", tot, "B,", round(A.bparam(tot), 4), "b/param (rtbits prints 3.0990)"); assert f"{A.bparam(tot):.4f}" == "3.0990"
def show(cat):
    al = A.allowed(cat); lo = np.where(al, A.BYTES, 1 << 60).min(1).sum() + A.FIXED; hi = np.where(al, A.BYTES, 0).max(1).sum() + A.FIXED; print(cat, "min", lo, "max", hi, "range", hi - lo); return int(lo), int(hi)
R_ = {c: show(c) for c in ("free", "prod")}; H = tot
B = dict(free=dict(low=R_["free"][0] + (R_["free"][1] - R_["free"][0]) // 10, mid=H, high=R_["free"][0] + (R_["free"][1] - R_["free"][0]) // 2), prod=dict(low=R_["prod"][0] + (R_["prod"][1] - R_["prod"][0]) * 15 // 100, mid=H, high=R_["prod"][0] + (R_["prod"][1] - R_["prod"][0]) * 7 // 10))
for c in B:
    for k, v in B[c].items(): print(c, k, v, "B", round(A.bparam(v), 4), "b/param, share of range", round((v - R_[c][0]) / (R_[c][1] - R_[c][0]), 3)); assert R_[c][0] < v < R_[c][1]
(AQ / "budgets.json").write_text(json.dumps(dict(budgets=B, ranges=R_, tolerance=.001), indent=1)); print("GATE accountant PASS", date())
