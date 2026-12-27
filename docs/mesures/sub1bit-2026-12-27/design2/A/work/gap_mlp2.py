"""Single-group arms for the MLP of one block, read exactly as the map reads them (carto.Map.read: KL through the original
tail on the map's 16 train windows, E on the same windows). CPU, 2 threads.

gap_mlp.py <block> <arm>[,<arm>...] [steps]
arms:  neurons       the map's container (energy subset, gate/up kept rows Tetra48 under H, down refit then Tetra48), + float twin
       obs           same, greedy OBS subset from work/mlp<L>.npz, + float twin
       orac          float oracle: energy subset, gate, up, down of the kept neurons trained in floats on the block's own
                     weighted output error (Adam), then coded the container's way (+ float row)
       wf<m>         variable precision across neurons at equal bits: k' neurons kept, the m of largest energy get a second
                     Tetra48 layer on the residual of their three vectors
       wfd<m>        same, residual on `down` columns only
Rows go to work/gap/<tag>/map.csv with the map's columns."""
import os
import sys
import math
import time
import numpy as np
import torch
from lib import ct, sb, RUNS

L = int(sys.argv[1])
ARMS = sys.argv[2].split(",")
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 800
WORK = RUNS / "design2/A/work"
KEEP = ct.KEEP


class Gap(ct.Map):
    def mlp(self, L, S, Ys, V, Yv, final, want):
        a, block = self.a, self.model.layers[L]
        W0 = {t: block.get_submodule(ct.ch.PATHS[t]).weight.cpu().double().numpy() for t in ("gate", "up", "down")}
        Y, H, e = [], 0, 0
        for h, y in zip(S, Ys):
            mid = h + block.self_attn(hidden_states=block.input_layernorm(h), attention_mask=None, position_embeddings=self.pe)[0]
            x = block.post_attention_layernorm(mid)[0]
            s = y[0].square().sum(-1, keepdim=True).rsqrt()
            H = H + x.T @ x / len(x)
            e = e + (self.last_input(block, "mlp", x, {}) * s)[1:].square().mean(0)
            Y.append((x, y[0] - mid[0], s))
        H = ct.mt.sym(H.cpu().double() / len(S)).numpy()
        e = e.cpu().double().numpy() * np.square(W0["down"]).sum(0)
        order = np.argsort(-e, kind="stable")
        plan, cap, idx, tot = ct.mlp_plan(a, *W0["down"].shape)
        k = dict((n, kk) for n, _, kk in plan)["neurons"]
        self.say(f"block {L}: k {k}, cap {cap}")
        cod, built, gu = ct.Coder(a, self.tmp, L), {}, {t: W0[t] for t in ("gate", "up")}

        def neurons(I, kind, gu_w=None, down0=None):
            t0, coded = time.perf_counter(), kind == "coded"
            I = np.sort(I)
            new, b1 = cod.neurons(gu_w or gu, H, coded, 0, I)
            base = W0 if down0 is None else (W0 | {"down": down0})
            C, D = self.moments(L, Y, base, new, "mlp")
            down, b2 = cod.neurons({"down": D}, C, coded, 0, I)
            bits = b1 + b2 + (idx - 12) * len(I)
            return new | down, bits, time.perf_counter() - t0

        for arm in ARMS:
            if arm in ("neurons", "obs"):
                I = order[:k] if arm == "neurons" else np.load(WORK / f"mlp{L}.npz")["obs"][:k]
                for kind in ("float", "coded"):
                    w, bits, sec = neurons(I, kind)
                    assert bits <= cap, (arm, bits, cap)
                    built[arm, kind] = (w, bits, {"rank": 0, "kept": k}, sec)
            elif arm == "orac":
                I = np.sort(order[:k])
                w0, bits0, _ = neurons(I, "float")
                w0 = {t: (v.numpy() if torch.is_tensor(v) else v) for t, v in w0.items()}
                g, u, d = self.train(Y, I, w0, L)
                gu2 = {"gate": W0["gate"].copy(), "up": W0["up"].copy()}
                gu2["gate"][I], gu2["up"][I] = g, u
                dd = W0["down"].copy(); dd[:, I] = d
                wf = {"gate": np.zeros_like(W0["gate"]), "up": np.zeros_like(W0["up"]), "down": np.zeros_like(W0["down"])}
                wf["gate"][I], wf["up"][I], wf["down"][:, I] = g, u, d
                built["orac", "float"] = (wf, bits0, {"rank": 0, "kept": k}, 0.0)
                w, bits, sec = neurons(I, "coded", gu2, dd)
                built["orac", "coded"] = (w, bits, {"rank": 0, "kept": k}, sec)
            elif arm in ("mix", "mix3", "mixd7"):
                # DBW-like widths per matrix: gate, up kept rows with the 35-bit word (1.458 b), down with the 48-bit word
                n_in, n_out = W0["gate"].shape[1], W0["down"].shape[0]
                gw, gname = {"mix": (35, "tetrak7"), "mix3": (23, "tetrak3"), "mixd7": (35, "tetrak7")}[arm]
                dw, dname = (35, "tetrak7") if arm == "mixd7" else (48, "tetra")
                est = lambda kk: (2 * (kk * ct.up24(n_in) * gw + 16 * kk + 32) + n_out * ct.up24(kk) * dw + 16 * n_out
                                  + 32 + 12 * kk + (idx - 12) * kk)
                kk = k
                while est(kk + 24) <= cap:
                    kk += 24
                I = np.sort(order[:kk]); t0 = time.perf_counter(); new, b1 = {}, 0
                for t in ("gate", "up"):
                    Wt = np.zeros_like(W0[t]); s_ = cod.stage({t: W0[t][I]}, H, True)
                    q, side = s_.matquant(gname, {f"L{L}.{t}": sb.pad_input(W0[t][I], H)})[f"L{L}.{t}"]
                    Wt[I] = q[:, :n_in]; new[t] = Wt; b1 += sb.mq_bits(side)["total"]
                C, D = self.moments(L, Y, W0, new, "mlp")
                if dname == "tetra":
                    down, b2 = cod.neurons({"down": D}, C, True, 0, I)
                else:
                    Dk = np.zeros_like(D); CI = C[np.ix_(I, I)]; s_ = cod.stage({"down": D[:, I]}, CI, True)
                    q, side = s_.matquant(dname, {f"L{L}.down": sb.pad_input(D[:, I], CI)})[f"L{L}.down"]
                    Dk[:, I] = q[:, : len(I)]; down = {"down": Dk}; b2 = sb.mq_bits(side)["total"] + 12 * kk
                bits = b1 + b2 + (idx - 12) * kk
                self.say(f"{arm}: {kk} kept, {bits} bits of {cap} (estimate {est(kk)})")
                assert bits <= cap * 1.002, (bits, cap)
                built[arm, "coded"] = (new | down, bits, {"rank": 0, "kept": kk}, time.perf_counter() - t0)
            elif arm.startswith("wf"):
                only_down = arm.startswith("wfd")
                spec = arm[3:] if only_down else arm[2:]
                resf = lambda m: ((0 if only_down else 2 * (m * ct.up24(W0["gate"].shape[1]) * 48 + 16 * m + 32))
                                  + W0["down"].shape[0] * ct.up24(m) * 48 + 16 * W0["down"].shape[0] + 32)
                kk = k
                m = kk if spec == "all" else int(spec)
                while tot(0, kk) + resf(m) > cap:
                    kk -= 24
                    m = kk if spec == "all" else m
                I, T = np.sort(order[:kk]), np.sort(order[:m])
                t0 = time.perf_counter()
                new, b1 = cod.neurons(gu, H, True, 0, I)
                new = {t: (v.numpy() if torch.is_tensor(v) else v).copy() for t, v in new.items()}
                if not only_down:
                    for t in ("gate", "up"):
                        R = (W0[t] - new[t])[T]
                        s_ = cod.stage({t: R}, H, True)
                        q, side = s_.matquant(KEEP[0], {f"L{L}.{t}": sb.pad_input(R, H)})[f"L{L}.{t}"]
                        new[t][T] += q[:, : R.shape[1]]
                        b1 += sb.mq_bits(side)["total"]
                C, D = self.moments(L, Y, W0, new, "mlp")
                down, b2 = cod.neurons({"down": D}, C, True, 0, I)
                dn = (down["down"].numpy() if torch.is_tensor(down["down"]) else down["down"]).copy()
                Rd = (D - dn)[:, T]
                CT = C[np.ix_(T, T)]
                s_ = cod.stage({"down": Rd}, CT, True)
                q, side = s_.matquant(KEEP[0], {f"L{L}.down": sb.pad_input(Rd, CT)})[f"L{L}.down"]
                dn[:, T] += q[:, : len(T)]
                bits = b1 + b2 + sb.mq_bits(side)["total"] + (idx - 12) * kk
                assert bits <= cap, (arm, bits, cap)
                self.say(f"{arm}: {kk} kept, {m} refined, {bits} bits of {cap}")
                built[arm, "coded"] = (new | {"down": dn}, bits, {"rank": m, "kept": kk}, time.perf_counter() - t0)
        self.read(L, "mlp", V, Yv, final, built)

    def train(self, Y, I, w0, L):
        """Adam on gate, up, down of the kept neurons; loss: sum s^2 |y_hat - y|^2 / sum s^2 |y|^2 over all positions.
        The last two fit windows are held out to watch the fit."""
        g = torch.tensor(w0["gate"][I], dtype=torch.float32)
        u = torch.tensor(w0["up"][I], dtype=torch.float32)
        d = torch.tensor(w0["down"][:, I], dtype=torch.float32)
        ps = [p.requires_grad_(True) for p in (g, u, d)]
        X = torch.cat([x for x, _, _ in Y[:-2]]); T = torch.cat([y for _, y, _ in Y[:-2]]); Sw = torch.cat([s for _, _, s in Y[:-2]])
        Xh = torch.cat([x for x, _, _ in Y[-2:]]); Th = torch.cat([y for _, y, _ in Y[-2:]]); Sh = torch.cat([s for _, _, s in Y[-2:]])
        Ptr = float((T * Sw).square().sum(-1).mean()); Ph = float((Th * Sh).square().sum(-1).mean())
        f = lambda X_, g_, u_, d_: (torch.nn.functional.silu(X_ @ g_.T) * (X_ @ u_.T)) @ d_.T
        opt = torch.optim.Adam(ps, lr=float(os.environ.get("LR", "5e-5")))
        best = (held_ := None)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / STEPS)))
        gen = torch.Generator().manual_seed(L)

        def held():
            with torch.no_grad():
                return float(sum(((f(Xh[i:i + 4096], g, u, d) - Th[i:i + 4096]) * Sh[i:i + 4096]).square().sum(-1).sum()
                                 for i in range(0, len(Xh), 4096)) / len(Xh)) / Ph
        h0 = held()
        t0 = time.perf_counter()
        for step in range(STEPS):
            b = torch.randint(0, len(X), (4096,), generator=gen)
            with torch.enable_grad():
                loss = ((f(X[b], g, u, d) - T[b]) * Sw[b]).square().sum(-1).mean() / Ptr
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if step % 100 == 99 or step == STEPS - 1:
                hv = held()
                self.say(f"orac step {step + 1}: train {float(loss):.4f}, held-out {hv:.4f} (start {h0:.4f}), {time.perf_counter() - t0:.0f} s")
                if os.environ.get("EARLY") and (best is None or hv < best[0]):
                    best = (hv, g.detach().clone(), u.detach().clone(), d.detach().clone())
        if os.environ.get("EARLY") and best is not None:
            if best[0] >= h0:
                self.say("orac: no step beat the start on the held-out windows; the start is kept")
                return (np.asarray(w0["gate"][I]), np.asarray(w0["up"][I]), np.asarray(w0["down"][:, I]))
            self.say(f"orac: best held-out {best[0]:.4f} kept")
            g, u, d = best[1:]
        return (g.detach().double().numpy(), u.detach().double().numpy(), d.detach().double().numpy())


import os, json
_conf = json.load(open(RUNS / ("carto/Qwen3-1.7B-Base@ea980cb0/run.json" if os.environ.get("MODEL") == "q17" else
                              "carto/Qwen3-0.6B-Base@da87bfb6/run.json")))
a = ct.parse_args(["--model", _conf["model"], "--revision", _conf["revision"],
                   "--out", str(WORK / "gap"), "--tag", f"{os.environ.get('MODEL', '')}mlp{L}-{'-'.join(ARMS)}{os.environ.get('TAG', '')}", "--device", "cpu", "--threads", "2",
                   "--blocks", str(L), "--groups", "mlp", "--candidates", "neurons",
                   "--calib", os.environ.get("CALIB", "32")])
torch.set_num_threads(2)
g = Gap(a)
try:
    g.run()
finally:
    import shutil
    shutil.rmtree(g.tmp, ignore_errors=True)
