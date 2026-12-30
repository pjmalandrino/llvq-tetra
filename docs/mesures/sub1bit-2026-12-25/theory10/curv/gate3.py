"""pre-seal diagnostic of the weight path (main session's condition 2): NOISE quadruplet q17s (groups 22 and 32 are attention), FIT window 0."""
from curv import *
load_anchor("A"); X = torch.from_numpy(lot("FIT")).to(DEV); p = [p for p in PAN["panels"] if p["id"] == "q17s"][0]; q = p["q"]; tm = dict.fromkeys(p["alloc"]["ab"], 0) | {q[x]: 1 for x in "abcd"}; c = clean_pass(X[:1]); res = {}
for path in "wo":
    for h in (1 / 64, 1 / 32):
        o = []
        for j in range(33):
            u = j / 32; S = [(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]; f = stream(c, tm, [pt(q, u + h * x, u + h * y) for x, y in S], path)[:, 0]
            o.append(split(c, 0, f[0], (f[1] + f[2] - f[3] - f[4]) / (4 * h), (f[1] - f[2] + f[3] - f[4]) / (4 * h), (f[1] - f[2] - f[3] + f[4]) / (4 * h * h)))
        res[path, h] = o = np.array(o); say(f"diagonal u = v = j/32, path {path}, stencil 1/{round(1 / h)}\n  g ", o[:, 4].round(4).tolist(), "\n  GN", o[:, 0].round(4).tolist(), "\n  NL", o[:, 1].round(4).tolist())
    a, b = res[path, 1 / 64], res[path, 1 / 32]; say(path, "two stencils agree: rms gap GN, NL", np.sqrt(((a - b)[:, :2] ** 2).mean(0)).round(5).tolist(), "rms size", np.sqrt((a[:, :2] ** 2).mean(0)).round(5).tolist(), "rms jump between neighbours", np.sqrt((np.diff(a[:, :2], axis=0) ** 2).mean(0)).round(5).tolist())
say("group: |out(t) - orig| / |orig| on the clean stream at t = .1 .25 .5 .75 1 on the weight path; slope at 0 against the full jump e: |slope|/|e|, cosine")
for k in (22, 32, 9, 37):
    H = c["H"][k]; o = raw(org, k, H)[:, 1:]; e = raw(cod, k, H)[:, 1:] - o; sl = (raw_t(k, H, .01)[:, 1:] - raw_t(k, H, -.01)[:, 1:]) / .02
    say(" ", k, [round(float((raw_t(k, H, t)[:, 1:] - o).norm() / o.norm()), 3) for t in (.1, .25, .5, .75, 1)], "slope/jump", round(float(sl.norm() / e.norm()), 3), "cos", round(float((sl * e).sum() / sl.norm() / e.norm()), 3))
rel = lambda a, b: round(float((a - b).norm() / a.norm()), 3)
for k in (22, 32, 10, 44):
    l = k // 2; W = {t: (org.layers[l].get_submodule(PATHS[t]).weight.data, cod.layers[l].get_submodule(PATHS[t]).weight.data) for t in ("q", "k", "v", "o")}; hd = lambda w: w.view(16, 128, 1024); r_ = 16 // 8
    ov = [torch.einsum("adh,hde->hae", w_o.view(1024, 16, 128).permute(0, 2, 1), w_v.view(8, 128, 1024).repeat_interleave(r_, 0)) for w_o, w_v in zip(W["o"], W["v"])]; qk = [torch.einsum("hda,hde->hae", hd(w_q), w_k.view(8, 128, 1024).repeat_interleave(r_, 0)) for w_q, w_k in zip(W["q"], W["k"])]
    say("  attention", k, "relative error by matrix", {t: rel(*W[t]) for t in W}, "of the products a head: o v", rel(*ov), "q'k", rel(*qk))
say("DONE")
