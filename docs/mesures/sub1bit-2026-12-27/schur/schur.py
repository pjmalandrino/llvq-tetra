#!/usr/bin/env python3
"""Stage 1 of wgptq/LINES-SCHUR.md. CPU, no training.   schur.py check <blocks>   |   schur.py run

Streams as in the recipe (sandbox, sink): student = the saved ID state, teacher = the original model with the stored first
position (constants recomputed), block by block, train windows only. See PREDICT-S.md for every pinned choice.
`check` computes only the state's own numbers (selection A and the recipe's solve against its log): no comparison.
"""
import json, os, sys, time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
TH = 6
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = str(TH)
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import recipe_damp as dp, g4, algebra as al  # noqa: E402
import numpy as np, torch  # noqa: E402
sb, sink = g4.sb, g4.sink; torch.set_num_threads(TH)
R0 = Path.home() / "llvq-sub1bit-runs"; U = R0 / "GEO2ID_Q06_b1.0"
S, FIT, HOLD, FRESH, DAMPS = 3, 60, 4, 16, (.01, 1., 10.)
OUT = HERE / "blocks"; TMP = HERE / "tmp"


def grams(Z, r, w, C, R):
    """Adds w Z^T Z and w Z^T r, float64 products."""
    Z = Z.double(); C += w * (Z.T @ Z); R += w * (Z.T @ r.double()); return w * float(r.double().square().sum())


def recipe_refit(C, R, sel, D0, held):
    """metric_ls._solve on the used columns: ridge around D0 chosen on the recipe's four holdout windows. (W, base, low, ridge)"""
    c = al.cols(sel); Ck = C[np.ix_(c, c)]; ev, V = np.linalg.eigh(Ck); G = V.T @ (R[c] - Ck @ D0)
    cost = lambda W: sum(q * float((z[:, c] @ torch.from_numpy(W).float() - r).square().sum()) for z, r, q in held)
    base = low = cost(D0); best, ridge = D0, None
    for e in range(-8, 2):
        W = D0 + V @ (G / (np.maximum(ev, 0) + 10. ** e * ev.sum() / 3072)[:, None]); x = cost(W)
        if x < low: best, ridge, low = W, 10. ** e, x
    return best, base, low, ridge


@torch.no_grad()
def main(check):
    say = lambda s: print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)
    ids = sb.split_ids(g4.MODEL, g4.REV, "train", R0 / "cache"); grid = sb.grid(ids, 2048)
    perm = np.random.default_rng(0).permutation(len(grid)); idx = json.loads((U / "result.json").read_text())["calib_window_indices"]
    assert list(perm[:64]) == idx
    win = torch.from_numpy(grid[perm[:FIT + HOLD + FRESH]]).long(); N = len(win)
    m, o = g4.load(U), g4.load(); D0s = [b.mlp.down_proj.weight.detach().double().numpy().copy() for b in o.layers]
    W0 = [{t: getattr(b.mlp, f"{t}_proj").weight.detach().numpy().copy() for t in ("gate", "up")} for b in o.layers]
    x = o.embed_tokens(win); pe = o.rotary_emb(x[:1], torch.arange(2048)[None])
    fids = np.random.default_rng([0, 2]).choice(ids, 2048); f = o.embed_tokens(torch.from_numpy(fids)[:, None]); nf = 2048 - 204
    pe1 = o.rotary_emb(f[:1], torch.zeros(1, 1, dtype=torch.long)); cons = sink.constants(o, fids, pe1)
    for L, b in enumerate(o.layers):
        if L >= S - 1:
            k, v, h, _ = cons[L]; b.sink = sink.Store(k if L >= S else None, v if L >= S else None, h); sink.install(b)
    xs, xt, fs, ft = x.clone(), x.clone(), f, f
    TMP.mkdir(exist_ok=True)
    if not (TMP / "matquant").exists(): (TMP / "matquant").write_bytes((HERE / "matquant_pinned").read_bytes()); (TMP / "matquant").chmod(0o755)
    OUT.mkdir(exist_ok=True); last = max(check) if check else 27
    for L in range(last + 1):
        t0 = time.time(); bs, bo = m.layers[L], o.layers[L]; got = {}; first = L < S - 1; todo = not check or L in check
        h1 = bs.post_attention_layernorm.register_forward_hook(lambda _m, a, y: got.update(mid=a[0], u=y))
        u, r = torch.empty(N, 2048, 1024), torch.empty(N, 2047, 1024); drift = np.zeros(2)
        for i in range(N):
            y = bo(xt[i:i + 1], attention_mask=None, position_embeddings=pe)
            z = bs(xs[i:i + 1], attention_mask=None, position_embeddings=pe)
            s = y[0, 1:].square().sum(-1, keepdim=True).rsqrt(); u[i] = got["u"][0]; r[i] = (y[0, 1:] - got["mid"][0, 1:]) * s
            if i < 64: drift += float((z - y).square().sum()), float(y.square().sum())
            u_s = s if i == 0 else torch.cat([u_s, s]); xs[i], xt[i] = z[0], y[0]
        if first:
            fy = bo(ft, attention_mask=None, position_embeddings=pe1); z = bs(fs, attention_mask=None, position_embeddings=pe1)
            fu, fr = got["u"][:, 0].clone(), fy[:, 0] - got["mid"][:, 0]; fs, ft = z, fy
        h1.remove(); say(f"block {L} streams {time.time() - t0:.0f} s, drift {drift[0] / drift[1]:.4f}")
        if not todo: continue
        g = {t: getattr(bs.mlp, f"{t}_proj").weight.detach().numpy() for t in ("gate", "up", "down")}
        I = np.flatnonzero(np.abs(g["up"]).sum(1) > 0); k = len(I); assert k == 1482 and (np.abs(g["down"]).sum(0) > 0).sum() == k
        # candidates: the state's own code, then the coder at damping 1 and 10, on H of the 64 calibration windows
        H = np.zeros((1024, 1024))
        for i in range(64): q = u[i] if first else u[i, 1:]; H += (q.T @ q).double().numpy()
        H /= 64 * (2048 if first else 2047); H = (H + H.T) / 2
        cand, dist, same = {t: [g[t][I]] for t in ("gate", "up")}, {}, {}
        for d in DAMPS if check else DAMPS:
            if check and d != .01: continue
            st = sb.Stage({}, H, (0, f"L{L}", "gate"), TMP, TH, 0)
            for t in ("gate", "up"):
                w, h = sb.pad_input(W0[L][t][I], H); w = w.astype(np.float64)
                c = st.matquant("tetra", {f"L{L}.{t}.K": (w, dp.shifted(w, h, d))})[f"L{L}.{t}.K"][0][:, :1024]
                if d == .01: same[t] = float((np.abs(c - cand[t][0]).max(1) < 1e-6).mean())
                else: cand[t].append(c)
        for t in ("gate", "up"):
            e = [(c - W0[L][t][I]).astype(np.float64) for c in cand[t]]; dist[t] = [float(((a @ H) * a).sum()) for a in e]; dist[t] = [a / dist[t][0] for a in dist[t]]
        say(f"block {L} coder {time.time() - t0:.0f} s; rows of my .01 call equal to the state's: gate {same['gate']:.3f} up {same['up']:.3f}; distortion over .01 {dist}")
        Gc, Uc = (torch.from_numpy(np.concatenate(cand[t])) for t in ("gate", "up")); act = bs.mlp.act_fn; q = len(cand["up"])
        zed = lambda u: act(u @ Gc.T) * (u @ Uc.T); us = u_s.view(N, 2047, 1)
        new = lambda: (torch.zeros(q * k, q * k, dtype=torch.float64), torch.zeros(q * k, 1024, dtype=torch.float64))
        # z0: the original neuron on the same stream; X = weighted sum of z z0, for selection P
        G0, U0 = (torch.from_numpy(W0[L][t][I]) for t in ("gate", "up")); zed0 = lambda u: act(u @ G0.T) * (u @ U0.T)
        C, R = new(); YY = 0.; X = torch.zeros(q, k, dtype=torch.float64); Z0 = torch.zeros(k, dtype=torch.float64)
        def cross(z, z0, w):
            z, z0 = z.double().view(len(z), q, k), z0.double(); X.add_(w * torch.einsum("tqk,tk->qk", z, z0)); Z0.add_(w * z0.square().sum(0))
        for i in range(FIT):
            z = zed(u[i, 1:]) * us[i]; w = 1 / (FIT * 2047); YY += grams(z, r[i], w, C, R); cross(z, zed0(u[i, 1:]) * us[i], w)
        hold = [(zed(u[i, 1:]) * us[i], r[i], 1 / (HOLD * 2047)) for i in range(FIT, FIT + HOLD)]
        fresh = [(zed(u[i, 1:]) * us[i], r[i], 1 / (FRESH * 2047)) for i in range(FIT + HOLD, N)]
        if first:
            zf = zed(fu); e2 = lambda a: 1 / float(fy[a].double().square().sum())
            YY += grams(zf[:nf], fr[:nf], e2(slice(None, nf)), C, R); cross(zf[:nf], zed0(fu[:nf]), e2(slice(None, nf))); hf = (zf[nf:], fr[nf:], e2(slice(nf, None)))
            hold.append(hf)
        C, R = C.numpy(), R.numpy(); C = (C + C.T) / 2
        A = np.zeros(k, int); D0 = D0s[L][:, I].T; Dn = g["down"][:, I].T.astype(np.float64)
        say(f"block {L} Gram {time.time() - t0:.0f} s")
        if check:
            _, base, low, ridge = recipe_refit(C, R, A, D0, hold); say(f"block {L} CHECK recipe solve held-out loss {base:.5f} -> {low:.5f}, ridge {ridge}"); continue
        Ch, Rh = new(); YH = sum(grams(z, y, w, Ch, Rh) for z, y, w in fresh); Ch, Rh = Ch.numpy(), Rh.numpy(); Ch = (Ch + Ch.T) / 2
        # blocks 0 and 1: the held-out loss of the lines has the recipe's second term, the one-token states
        CH, RH, YHH = Ch, Rh, YH
        if first: a, b = new(); y2 = grams(*hf, a, b); a = a.numpy(); CH, RH, YHH = Ch + (a + a.T) / 2, Rh + b.numpy(), YH + y2
        ca = np.arange(k); mean = float(np.trace(C[:k, :k]) / 3072); lam0 = 1e-9 * mean
        t1 = time.time(); Ssel, dr = al.sweep(C, R, A, lam0); Rsel, dr2 = al.sweep(C, R, A, .1 * mean)
        zz = np.diag(C).reshape(q, k); cos2 = np.where(zz > 0, X.numpy() ** 2 / np.maximum(zz * Z0.numpy(), 1e-300), 0.); Psel = cos2.argmax(0)
        sels = {"A": A, "S": Ssel, "D1": A + 1, "D10": A + 2, "Sr": Rsel, "P": Psel, "R": np.random.default_rng([0, L, 5]).integers(0, 3, k)}
        say(f"block {L} sweeps {time.time() - t1:.0f} s, drift of the inverse {dr:.1e} {dr2:.1e}")
        row = {"L": L, "k": k, "same01": same, "dist": dist, "drift_stream": drift[0] / drift[1], "YY_cal": YY, "YY_held": YHH, "arms": {},
               "cond": float(np.linalg.cond(C[:k, :k])), "sweep_drift": dr, "damage": al.loss(CH, RH, YHH, A, D0), "damage_cal": al.loss(C, R, YY, A, D0), "cos2": np.median(cos2, 1).tolist()}
        direct = lambda c, W: [float((z[:, c] @ torch.from_numpy(W).float() - y).square().sum()) / 2047 for z, y, _ in fresh]
        for n, s in sels.items():
            c = al.cols(s); W = al.fit(C, R, s, lam0)[0]; Wr, base, low, ridge = recipe_refit(C, R, s, D0, hold)
            wl, wr, wn = direct(c, W), direct(c, Wr), direct(c, Dn)
            v = {"counts": np.bincount(s, minlength=3).tolist(), "cal": al.loss(C, R, YY, s, W), "held": al.loss(CH, RH, YHH, s, W), "held_windows": float(np.mean(wl)),
                 "cal_recipe": al.loss(C, R, YY, s, Wr), "held_recipe": al.loss(CH, RH, YHH, s, Wr), "ridge": ridge, "hold_low": low, "hold_base": base,
                 "cal_before": al.loss(C, R, YY, s, Dn), "held_before": al.loss(CH, RH, YHH, s, Dn), "by_window": wl, "by_window_recipe": wr, "by_window_before": wn}
            assert abs(al.loss(Ch, Rh, YH, s, W) / np.mean(wl) - 1) < 1e-3, (L, n)
            row["arms"][n] = v
        sw = al.switches(C, R, A, Ssel, lam0, CH, RH); row["switch"] = sw
        # the fast switch against a full refit, three neurons
        for j in sw[:: max(1, len(sw) // 3)][:3]:
            s2 = A.copy(); s2[j[0]] = Ssel[j[0]]; W = al.fit(C, R, s2, lam0)[0]; full = al.loss(CH, RH, YHH, s2, W) - row["arms"]["A"]["held"]
            assert abs(full - j[2]) < 1e-3 * abs(j[2]) + 1e-10, (L, j, full)
        row["sel"] = Ssel.tolist(); row["sel_ridge"] = Rsel.tolist(); row["sel_P"] = Psel.tolist(); row["neurons"] = I.tolist(); row["seconds"] = time.time() - t0
        json.dump(row, open(OUT / f"b{L:02d}.json", "w"))
        a = row["arms"]; say(f"block {L} differ {(Ssel != 0).mean():.3f}; held-out A {a['A']['held']:.5f} S {a['S']['held']:.5f} D1 {a['D1']['held']:.5f} D10 {a['D10']['held']:.5f} "
                             f"Sr {a['Sr']['held']:.5f} P {a['P']['held']:.5f} R {a['R']['held']:.5f}; S3 {np.mean([j[2] < 0 for j in sw]):.3f} of {len(sw)}; {time.time() - t0:.0f} s")
    say("done")


if __name__ == "__main__":
    main([int(b) for b in sys.argv[2].split(",")] if sys.argv[1] == "check" else None)
