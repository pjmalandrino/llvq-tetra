"""AFTER the pilot, not sealed, train text only (SELECT, 8 windows): why are the S3 prices of blocks 0 to 2 far too large?
For one matrix raised from Tetra (t = 0) to int4 (t = 1) at the clean-map model: KL change at t = .01, .1, .5, 1, with the change at position 0 kept or removed, and the slope both ways."""
import sys; sys.argv = ["x", "dev", "0"]
from bench import *
net = Net(DEV); O = load_options(0, DEV, ("r",)); Am = [a.to(DEV) for a in torch.load(D_ / "run0/maps.pt")]; X = lot("SELECT")[:8]; W0 = [{t: O["T"][l][t] for t in TY} for l in range(NL)]
def run(x, H, lp, m, t, keep0, grad=False):
    h = H[0]; l0, ty = MATS[m]; k0 = 2 * l0 + (ty in ("gate", "up", "down"))
    for k in range(2 * NL):
        l = k // 2
        with torch.no_grad():
            c0 = net.group(k, H[k], W0[l])
            if k == k0:
                d = net.group(k, H[k], {**W0[l], ty: O["r"][l][ty]}) - c0
                if not keep0: d[:, 0] = 0
        dG = net.group(k, h, net.W[l]) - (H[k + 1] - H[k]); y = c0 + dG + lost(dG, Am[k]); h = h + (y + t * d if k == k0 else y)
    return net.read(h, lp, x)[:, 0]
ms = [MI[a] for a in ((0, "o"), (0, "up"), (1, "gate"), (1, "down"), (2, "down"), (1, "o"), (0, "v"), (4, "v"), (7, "o"), (12, "down"), (20, "gate"))]; R = {}
for i, x in batches(X, 2):
    with torch.no_grad(): H, lp = clean(net, x); b = run(x, H, lp, ms[0], 0., True)
    for m in ms:
        for keep in (True, False):
            t = torch.zeros((), device=DEV, requires_grad=True); s = torch.autograd.grad(run(x, H, lp, m, t, keep).sum(), t)[0].item() / len(x)
            with torch.no_grad(): R.setdefault((m, keep), []).append([s] + [float((run(x, H, lp, m, q, keep) - b).mean()) for q in (.01, .1, .5, 1.)])
with torch.no_grad():
    base = measure(net, X, [W0])[0, :, 0]; me = {m: float((measure(net, X, [[{**w, **({MATS[m][1]: O["r"][l][MATS[m][1]]} if l == MATS[m][0] else {})} for l, w in enumerate(W0)]])[0, :, 0] - base).mean()) for m in ms}
print("| matrix | position 0 | slope | step .01, times 100 | step .1, times 10 | step .5, times 2 | full step | measured, assembled |\n|---|---|---|---|---|---|---|---|")
for (m, keep), v in R.items(): s, a, b_, c, d = np.mean(v, 0); print(f"| {MATS[m][1]}{MATS[m][0]} | {'kept' if keep else 'removed'} | {s:+.4f} | {100*a:+.4f} | {10*b_:+.4f} | {2*c:+.4f} | {d:+.4f} | {me[m]:+.4f} |")
print(date())
