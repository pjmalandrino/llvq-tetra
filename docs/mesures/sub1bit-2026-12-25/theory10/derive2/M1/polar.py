"""POST HOC on saved toy arrays. No new forward. Pooled over tokens. gain_tensor.npy: original net, x = transported OUTPUT F_i of block i. z_i = R(x + Jx), zD = R J x, so XX = <|z_i|^2> - 2T + <|zD|^2>, XF = T - FF, rho = -XF/FF.
square.npy: coders at the centre node, x = transported ERROR E_j: sq = g FE, al = g XE, al2 = FF, EE."""
import numpy as np
R = np.load("gain_tensor.npy", allow_pickle=True).item(); prs = R["trained"][0]["prs"]; ix = [(t, i, j) for t, (i, j) in enumerate(prs) if i > 0]
q = lambda v: "median %+.2f [q10 %+.2f, q90 %+.2f] >1: %.2f  <0: %.2f  n %d" % (np.median(v), *np.quantile(v, [.1, .9]), np.mean(v > 1), np.mean(v < 0), len(v))
print("[A] ORIGINAL net, rho = -<x,Jx>/|Jx|^2, metric G")
for st, L in R.items():
    r = np.array([[1 - n["TD"][i, t] / n["nD"][t] for t, i, j in ix] for n in L]); FF = np.array([[n["nD"][t] for t, i, j in ix] for n in L]); T = np.array([[n["TD"][i, t] for t, i, j in ix] for n in L]); Z = np.array([[n["nz"][i] for t, i, j in ix] for n in L]); XX = Z - 2 * T + FF; c = (T - FF) / np.sqrt(XX * FF); s = np.sqrt(FF / XX); I = np.array([i for t, i, j in ix]); J = np.array([j for t, i, j in ix])
    pol = np.abs(.5 * (Z - XX + FF) - T).max() / np.abs(T).max(); m = np.median(r, 1); print(f"\n{st}: {q(r.ravel())} | net medians [{m.min():+.2f}, {m.max():+.2f}] | pooled -sum XF / sum FF {-(T - FF).sum() / FF.sum():+.2f} | cos(x, Jx) median {np.median(c):+.3f}, rms {np.sqrt((c**2).mean()):.3f} | |Jx|/|x| median {np.median(s):.2f} q10 {np.quantile(s,.1):.2f} q90 {np.quantile(s,.9):.2f} | polar gap {pol:.0e}")
    for d in range(1, 8): print("   distance", d, q(r[:, J - I == d].ravel()))
    for a, x in ((1, "attention"), (0, "MLP")):
        for b, y in ((1, "attention"), (0, "MLP")): k = (I % 2 == a) & (J % 2 == b); print(f"   up {x:9} down {y:9}", q(r[:, k].ravel()), f"| |Jx|/|x| {np.median(s[:, k]):.2f} cos {np.median(c[:, k]):+.3f}")
    k = I > 2; print("   without upstream block 0:", q(r[:, k].ravel())); print("   upstream block 0 only   :", q(r[:, ~k].ravel()))
rows = list(np.load("square.npy", allow_pickle=True))
print("\n[B] CODERS, node of the coded model. rhoE = -XE/FE (sign rule: UP_lin < 0 iff XE + FE < 0). a_eff = -FE/FF, share of FF lost on the relevant direction")
for st in ("init", "trained"):
    for kd in ("sign", "lowrank", "mask", "proj", "noise", "xsign", "xlowrank"):
        Z = [r for r in rows if r["st"] == st and r["kind"] == kd]; sq, al, up = [np.array([r[c][0] for r in Z]) for c in ("sq", "al", "up")]; ff = np.array([r["al2"][0] for r in Z]) * .5; r = -al / sq
        t = np.array([x["pair"][1] % 2 for x in Z]); print(f"{st:8}{kd:9} rhoE {q(r)} | a_eff median {np.median(-sq/ff):+.2f} [q10 {np.quantile(-sq/ff,.1):+.2f}, q90 {np.quantile(-sq/ff,.9):+.2f}] | sign(sq+al) = sign(UP) {np.mean(np.sign(sq+al)==np.sign(up)):.2f} UP<0 {np.mean(up<0):.2f} | sum al / sum sq {al.sum()/sq.sum():+.2f} | down attn: rhoE med {np.median(r[t==0]):+.2f} >1 {np.mean(r[t==0]>1):.2f}; MLP {np.median(r[t==1]):+.2f} >1 {np.mean(r[t==1]>1):.2f}")
