"""Experiment 1: the exact two-way cut NL = FIXED + DIRECT on 24 new quadruplets and 16 new train windows. Imports frozen.py and curv.py unchanged. Runs under the GPU lock, through run_p.sh, after the seal.
usage: cut24.py gate | real | map | step
Same convention as frozen.py: output gate, .5 b/w container, 2 x 2 Gauss nodes, step h = .2, FULL (5 points) and T (4 points); FIXED = <q-p, Z_T>, DIRECT = <q-p, Z - Z_T>, q at the FULL node. 'step' repeats 'real' at h = .1 on 4 panels.
The four corners give the whole contrast C and the closure GN + NL - C. Arrays: O panels x nodes x windows x positions x (GN, NL, FIXED); K panels x corners x windows (KL, order 11, 10, 01, 00: C = 0 - 1 - 2 + 3)."""
import sys, time
sys.path.insert(0, "/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P"); from pcommon import *
sys.path.insert(0, str(TH / "frozen"))
if __name__ == "__main__": check_seal()                                                               # before any model is loaded
import frozen, curv as _cv; from frozen import *
OUT = PD; _cv.TOP = PD; QD = json.loads((PD / "quads.json").read_text()); Q24 = QD["quads"]; H01 = QD["h01"]; NW = 16; HH = .2; UV4 = [(1, 1), (1, 0), (0, 1), (0, 0)]
def ctx_ok(p): assert not set(p["T"]) & set(p["q"].values()) and 0 not in p["T"] and min(p["q"].values()) >= 1
def cut(P, h):
    """nodes x B x NPOS x (GN, NL, FIXED)"""
    out = np.zeros((4, P.B, NPOS, 3))
    for i, (u, v) in enumerate(NODES):
        f, Z, (fu, fv), _ = node_split(P, u, v, h, modes=("T",))
        for w in range(P.B): d, qq = weight(P.c, w, f); out[i, w] = np.stack([covp(qq, fu[w] @ E.T, fv[w] @ E.T), inner(d, Z["full"], w), inner(d, Z["T"], w)], -1)
    return out
def corner(P):
    f = P.run([pt(P.q, *x) for x in UV4], "full"); return np.array([[float((P.c["lp"][w].exp() * (P.c["lp"][w] - (f[i, w] @ E.T).log_softmax(-1))).sum(-1).mean()) for w in range(P.B)] for i in range(4)])
def con(K): return K[0] - K[1] - K[2] + K[3]
# frozen/log/gates3.log, q17h, 4 FIT windows, h = .2, 1e-3 nat: (NL, DIRECT) a window. Reproducing them checks the container, the maps and the code together, on train windows
REF = dict(real=[(6.561, -1.159), (.764, 2.168), (2.626, 9.138), (7.098, 8.987)], map=[(2.581, .487), (-13.551, -7.5), (7.63, 8.4), (4.101, 4.51)])
def ref_C():
    """C of q17h on the first 4 FIT windows, stored by interact.py (stage noise, row 3 of q16s, q16h, q17s, q17h)"""
    k = np.load(IT / "noise-A.npz")["kl"][3, :, :4]; return k[0] - k[1] - k[2] + k[3]
def gate(c, id_="q17h", ref=REF):
    """returns named gaps, nat"""
    p = PP[id_]; q, T_ = p["q"], ctx(p); G = {}
    for kd in ("real", "map"):
        t0 = time.perf_counter(); P = Panel(c, q, T_, kd); o = cut(P, HH); m = o.mean(2).mean(0); C = con(corner(P)); dt = time.perf_counter() - t0
        G[f"{kd}: NL, DIRECT against the reference"] = np.abs(np.stack([m[:, 1], m[:, 1] - m[:, 2]], 1) - np.array(ref[kd]) * 1e-3).max()
        q2 = q | {"b": q["c"], "c": q["b"]}; K2 = con(corner(Panel(c, q2, T_, kd))); say(kd, f"{dt:.1f} s; GN, NL, FIXED (1e-3)", (1e3 * m).round(3).tolist(), "C (1e-3)", (1e3 * C).round(3).tolist(), f"closure rms {1e3 * np.sqrt(((m[:, 0] + m[:, 1] - C) ** 2).mean()):.3f}; mutant, b and c exchanged, closure rms {1e3 * np.sqrt(((m[:, 0] + m[:, 1] - K2) ** 2).mean()):.3f}")
        if kd == "real" and "C" in ref: G["real: C against interact/noise-A.npz"] = np.abs(C - ref["C"]).max()                                # the closure GN + NL - C is a quadrature error, not an identity: reported, never a gate
    for k, v in G.items(): say("gate", k, f"{v:.2e}")
    return G
def stage(st, X, A, panels, h=HH):
    kd = "map" if st == "map" else "real"; W = len(X); O = np.full((len(panels), 4, W, NPOS, 3), np.nan); K = np.full((len(panels), 4, W), np.nan); i0 = 0; pn = OUT / f"{st}.partial.npz"; t0 = time.perf_counter()
    if pn.exists(): z = np.load(pn); i0, O, K = int(z["done"]), z["O"], z["K"]; say("resumed at window", i0)
    for i in range(i0, W, BS):
        c = clean_pass(X[i:i + BS]); c = with_maps(c, A) if kd == "map" else c
        for pi, p in enumerate(panels):
            ctx_ok(p); P = Panel(c, p["q"], p["T"], kd); O[pi, :, i:i + BS] = cut(P, h)
            if st != "step": K[pi, :, i:i + BS] = corner(P)
            say(st, p["id"], "windows", i + BS, round(time.perf_counter() - t0), "s")
        del c, P; empty(); np.savez(pn, done=i + BS, O=O, K=K)
    np.savez(OUT / f"{st}.npz", ids=[p["id"] for p in panels], O=O, K=K, h=h); pn.unlink(); clock(f"{st}.npz written {sha(OUT / f'{st}.npz')[:16]}, {time.perf_counter() - t0:.0f} s"); say("DONE", st)
def main(st):
    if st != "gate": assert not (OUT / f"{st}.npz").exists() and (OUT / "cut24.pass").read_text() == sha(PD / "cut24.py")
    load_anchor("A"); A = torch.load(IT / "maps-A.pt")["A"].to(DEV); clock(f"cut24 {st} opened")
    if st == "gate":
        G = gate(with_maps(clean_pass(windows("FIT", 4)), A), ref=REF | {"C": ref_C()}); bad = [k for k, v in G.items() if v > 1e-5]; say("GATE", "FAIL" if bad else "PASS", bad); assert not bad; (OUT / "cut24.pass").write_text(sha(PD / "cut24.py")); return
    X = torch.from_numpy(read_lot(sb.grid(ids("train"), 2048), PD / "lot.json", NW)).to(DEV); stage(st, X, A, [p for p in Q24 if p["id"] in H01] if st == "step" else Q24, .1 if st == "step" else HH)
if __name__ == "__main__": main(sys.argv[1])
