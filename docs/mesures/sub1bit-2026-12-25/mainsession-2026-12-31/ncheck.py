"""Why do N/tan.npz and P/one.npz differ window by window on real DIRECT (same panels, same 16 windows)?"""
import numpy as np, json
N = "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/N/"; P = "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P/"
tan, one = np.load(N + "tan.npz", allow_pickle=True), np.load(P + "one.npz", allow_pickle=True)
print({k: tan[k].shape for k in tan.files}); print([str(x) for x in tan["ids"]], [str(x) for x in one["ids"]])
ids = [str(x) for x in one["ids"]]; o = [list(map(str, tan["ids"])).index(n) for n in ids]
T = np.einsum("p,anpwc->awc", one["sign"], one["Y"]) / 4          # panels x windows x cols
t = tan["O"].mean((1, 3))[o]                                         # panels x windows x cols
a, b = t[..., 2], T[..., 0]
print("lots equal:", json.load(open(N + "lot.json")) == json.load(open(P + "lot.json")) if True else None)
for i, n in enumerate(ids):
    d = a[i] - b[i]; print(n, "mean N %.3f P %.3f | gap rms %.3f max %.3f | corr %.4f | sorted-values gap max %.3f" % (1e3 * a[i].mean(), 1e3 * b[i].mean(), 1e3 * np.sqrt((d ** 2).mean()), 1e3 * np.abs(d).max(), np.corrcoef(a[i], b[i])[0, 1], 1e3 * np.abs(np.sort(a[i]) - np.sort(b[i])).max()))
d = a - b; print("all: gap rms %.3f over rms %.3f ; worst window per panel:" % (1e3 * np.sqrt((d ** 2).mean()), 1e3 * np.sqrt((b ** 2).mean())), np.abs(d).argmax(1), "| gap by window (rms over panels, 1e-3):", np.round(1e3 * np.sqrt((d ** 2).mean(0)), 2))
