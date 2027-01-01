"""Single-group arms for the attention of one block, read as the map reads them. CPU, 2 threads.
gap_attn.py <block> [steps]
arms: product (the map's container: q, k, v, o rank products, 44-bit words, derived metric, o refit), its float twin,
      and orac: the float twin's four products (same ranks) trained jointly in floats on the attention's own weighted
      output error (Adam on the factors), read in floats and then coded the container's way.
Also prints the output-rank bound: share of the attention output (weighted as E) outside its best rank-r subspace,
r = rank of o."""
import os
import sys
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from lib import ct, sb, RUNS
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

L = int(sys.argv[1])
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
WORK = RUNS / "design2/A/work"


class Gap(ct.Map):
    def attn(self, L, S, Ys, V, Yv, final, want):
        a, block, hs = self.a, self.model.layers[L], self.heads
        att = block.self_attn
        W0 = {t: block.get_submodule(ct.ch.PATHS[t]).weight.cpu().double().numpy() for t in "qkvo"}
        A, d, G, _ = ct.mt.MetricBox.metrics(type("Box", (), dict(seed=a.seed, L=L, device=torch.device(a.device), pe=self.pe,
                                                                   student=torch.cat(S), teacher_out=torch.cat(Ys))), block)
        ev, U = torch.linalg.eigh(G)
        Mh, Mi = (U * ev.sqrt()[:, None]) @ U.mT, (U / ev.sqrt()[:, None]) @ U.mT
        w = {t: np.sqrt(d[t] / d[t].mean())[:, None] for t in "qk"}
        coded_v = torch.einsum("gij,gjb->gib", Mh, torch.from_numpy(W0["v"]).view(hs.nk, hs.hd, -1)).reshape(hs.shape["v"]).numpy()
        W1 = W0 | {"o": torch.einsum("aghi,gij->aghj", torch.from_numpy(W0["o"]).view(-1, hs.nk, hs.rep, hs.hd), Mi)
                   .reshape(hs.shape["o"]).numpy()}
        items = {"q": w["q"] * W0["q"], "k": w["k"] * W0["k"], "v": coded_v}
        Y = []
        for h in S:
            x = block.input_layernorm(h)[0]
            y = att(hidden_states=x[None], attention_mask=None, position_embeddings=self.pe)[0][0]
            s = (h[0] + y).square().sum(-1, keepdim=True).rsqrt()
            Y.append((x, y, s))
        # output-rank bound (fit windows): weighted PCA of the attention output
        Cy = sum(((y * s).double().T @ (y * s).double()) for _, y, s in Y)
        ev_y = torch.linalg.eigvalsh(Cy).flip(0).numpy()
        r_o = ct.product_bits(a.bpw, *hs.shape["o"])[0]
        self.say(f"block {L} attn: output-rank bound, share outside rank {r_o}: {ev_y[r_o:].sum() / ev_y.sum():.4f}; "
                 f"rank 492 {ev_y[492:].sum() / ev_y.sum():.4f}")
        cod, built = ct.Coder(a, self.tmp, L), {}

        def product(kind, src):
            t0, coded, new, bits = time.perf_counter(), kind == "coded", {}, 0
            for t in "qkv":
                got, b = cod.product({t: src[t]}, A[t], coded, t)
                new[t], bits = got[t] / w.get(t, 1.0), bits + b
            C, O = self.moments(L, Y, W1, new, "attn")
            got, b = cod.product({"o": O}, C, coded)
            return new | got, bits + b, time.perf_counter() - t0
        info = {"rank": "/".join(str(ct.product_bits(a.bpw, *hs.shape[t])[0]) for t in "qkvo"), "kept": 0}
        wfl, bits, sec = product("float", items)
        built["product", "float"] = (wfl, bits, info, sec)
        wc, bits, sec = product("coded", items)
        built["product", "coded"] = (wc, bits, info, sec)
        # oracle: factors of the float twin, trained jointly
        ranks = {t: ct.product_bits(a.bpw, *hs.shape[t])[0] for t in "qkvo"}
        fac = {}
        for t in "qkvo":
            Wt = torch.as_tensor(np.asarray(wfl[t].numpy() if torch.is_tensor(wfl[t]) else wfl[t]), dtype=torch.float64)
            Uu, sv, Vh = torch.linalg.svd(Wt, full_matrices=False)
            r = ranks[t]
            fac[t] = [(Uu[:, :r] * sv[:r].sqrt()).float().requires_grad_(True), (sv[:r].sqrt()[:, None] * Vh[:r]).float().requires_grad_(True)]
        ps = [p for v in fac.values() for p in v]
        nh, nk, hd = hs.nh, hs.nk, hs.hd

        def fwd(x, f):
            T = len(x)
            Wq, Wk, Wv, Wo = (f[t][0] @ f[t][1] for t in "qkvo")
            q = att.q_norm((x @ Wq.T).view(1, T, nh, hd)).transpose(1, 2)
            k = att.k_norm((x @ Wk.T).view(1, T, nk, hd)).transpose(1, 2)
            v = (x @ Wv.T).view(1, T, nk, hd).transpose(1, 2)
            cos, sin = self.pe
            q, k = apply_rotary_pos_emb(q, k, cos[:, :T], sin[:, :T])
            k, v = k.repeat_interleave(nh // nk, 1), v.repeat_interleave(nh // nk, 1)
            z = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(T, nh * hd)
            return z @ Wo.T
        opt = torch.optim.Adam(ps, lr=float(os.environ.get('LR', '2e-6')))
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / STEPS)))
        P = [float((y * s).square().sum(-1).mean()) for _, y, s in Y]

        def held():
            with torch.no_grad():
                return sum(float(((fwd(x, fac) - y) * s).square().sum(-1).mean()) / p for (x, y, s), p in zip(Y[-2:], P[-2:])) / 2
        h0, t0 = held(), time.perf_counter()
        best = (h0, {t: (fac[t][0] @ fac[t][1]).detach().double().numpy() for t in "qkvo"})
        gen = np.random.default_rng(L)
        for step in range(STEPS):
            i = int(gen.integers(0, len(Y) - 2))
            x, y, s = Y[i]
            with torch.enable_grad():
                loss = ((fwd(x, fac) - y) * s).square().sum(-1).mean() / P[i]
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            if step % 50 == 49 or step == STEPS - 1:
                hv = held()
                self.say(f"orac step {step + 1}: train {float(loss):.4f}, held-out {hv:.4f} (start {h0:.4f}), {time.perf_counter() - t0:.0f} s")
                if hv < best[0]:
                    best = (hv, {t: (fac[t][0] @ fac[t][1]).detach().double().numpy() for t in "qkvo"})
        orac = best[1]
        self.say(f"orac: held-out {best[0]:.4f} kept (start {h0:.4f})")
        built["orac", "float"] = (dict(orac), bits, info, 0.0)
        # coded: q, k, v of the oracle coded as the container does (same metric scaling), o refit then coded
        # the float twin's v and o already live in the gauge of the derived metric: no second transform
        src = {"q": w["q"] * orac["q"], "k": w["k"] * orac["k"], "v": orac["v"]}
        W1o = W1 | {"o": orac["o"]}
        t1, new, b = time.perf_counter(), {}, 0
        for t in "qkv":
            got, bb = cod.product({t: src[t]}, A[t], True, t)
            new[t], b = got[t] / w.get(t, 1.0), b + bb
        C, O = self.moments(L, Y, W1o, new, "attn")
        got, bb = cod.product({"o": O}, C, True)
        built["orac", "coded"] = (new | got, b + bb, info, time.perf_counter() - t1)
        self.read(L, "attn", V, Yv, final, built)


import json
_conf = json.load(open(RUNS / ("carto/Qwen3-1.7B-Base@ea980cb0/run.json" if os.environ.get("MODEL") == "q17" else
                              "carto/Qwen3-0.6B-Base@da87bfb6/run.json")))
a = ct.parse_args(["--model", _conf["model"], "--revision", _conf["revision"],
                   "--out", str(WORK / "gap"), "--tag", f"{os.environ.get('MODEL', '')}attn{L}{os.environ.get('TAG', '')}", "--device", "cpu", "--threads", "2",
                   "--blocks", str(L), "--groups", "attn", "--candidates", "product"])
torch.set_num_threads(2)
g = Gap(a)
try:
    g.run()
finally:
    import shutil
    shutil.rmtree(g.tmp, ignore_errors=True)
