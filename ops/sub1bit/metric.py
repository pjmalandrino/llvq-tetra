#!/usr/bin/env python3
"""sandbox.py with q, k, v coded under the metric their error has at the output of the block. Exploratory.

    metric.py [--check L] <any option of sandbox.py, --train comp>

Today a matrix is coded under H = mean x x^T of its inputs. Here, on the stream the block really receives, with
its weights as they stand, and with y_t the original block's output at token t:

  q, k   One backward pass a window from u_t / rms(y_t), u white, gives the cotangent g_s of the projection's output
         at token s. Input metric mean |g_s|^2 x_s x_s^T. Output metric diag(d), d_i = mean g_si^2.
  v      Attention held fixed, the error is sum_h O_h dV z_h, z_h = sum_s a_h,ts x_s the attended input. Input metric
         sum_h |O_h|^2 mean z_h z_h^T / rms(y_t)^2. Output metric, one block a value head, G = sum_h tr(Z_h) O_h^T O_h
         over the query heads it serves. Terms between two query heads are dropped.

Output side: with G = M^T M the coder sees M W under the input metric alone. For q and k, M is diagonal and M^-1 folds
into the row scale already stored. For v, the coded matrix STAYS M V and o becomes o M^-1 before it is trained and
coded, which leaves the function of the block unchanged: no bit, no change for a decoder. M is scaled so that the
Frobenius norm of o is kept, because o is still to be trained at a fixed learning rate.

Conditioning, no constant of our own: d is a mean over few effective tokens, n = (sum w)^2 / sum w^2 with w_s = |g_s|^2,
so for a Gaussian cotangent its relative sampling variance is 2 / n. d is shrunk toward its mean by the share of its
variance that this noise explains. G has no sampling noise and is used as it is; its condition number is logged. The
1 % damping of the input metric is the one factor_duel.py and matquant apply to every matrix.

--refit: o and down enter the stream linearly, so before each is coded it is replaced by the exact minimiser of the
loss the stage trains (token loss of positions 1.. plus --firsts-weight times the one-token loss), plus lam |P - P_now|^2.
For down the target is the block's original output, for o the original state after attention. lam is the one of ten
values, a decade apart from 1e-8 to 1e1 times the mean diagonal, whose fit on the training windows has the lowest token
loss on the --holdout windows; "no refit" competes too.

--stream-weight: the block loss becomes sum_t w_t |e_t|^2 / sum_t w_t |y_t|^2 over every token, position 0 like any other,
with w_t = |d log p(label) / d y_t|^2 on the original model, the labels drawn from its own predictions: the isotropic part
of the Fisher metric of the logits at that depth. One forward and one backward pass a window, once, for all blocks.

`gauge_NN.npz` in <out>/gauge keeps M of v, only to read the error of v in the original basis.
"""
import argparse
import os
import sys
import time
from pathlib import Path


def parse_own(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", type=int, help="block to code in the original model, untrained: gauge and KL, then exit")
    p.add_argument("--refit", action="store_true", help="closed-form refit of o and of down just before each is coded")
    p.add_argument("--stream-weight", action="store_true", help="weight every token of the block loss by the squared "
                   "logit gradient at the block output of the original model; wants no --firsts")
    return p.parse_known_args(argv)


if __name__ == "__main__":
    OWN, REST = parse_own(sys.argv[1:])
    os.environ["HF_HUB_OFFLINE"] = "1"
    _t = REST[REST.index("--threads") + 1] if "--threads" in REST else "4"
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = _t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandbox as sb  # noqa: E402  (first: it imports factor_duel before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb  # noqa: E402

fd = sb.fd


def sym(A):
    return (A + A.transpose(-1, -2)) / 2


def shrink(d, w, w2):
    """d shrunk toward its mean by the share of its variance that sampling explains; and that share."""
    noise = 2 * w2 / w ** 2                      # relative variance of a mean of n Gaussian squares
    var = np.var(d)
    lam = min(1.0, noise / (1 + noise) * np.mean(d ** 2) / var) if var > 0 else 1.0
    return (1 - lam) * d + lam * d.mean(), lam


class Fake:
    def __init__(self, w):
        self.weight = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))


class MetricBox(sb.Sandbox):
    refit = stream = False
    weight = None             # (blocks, windows, tokens)
    mid = mid1 = None         # original state after attention, windows and one-token sequences

    @torch.no_grad()
    def step_train(self):
        if self.stream and self.weight is None:
            self._stream_weights()
        if self.refit:
            block = self.model.layers[self.L]
            att = lambda x, pe: x + block.self_attn(hidden_states=block.input_layernorm(x), attention_mask=None,
                                                    position_embeddings=pe)[0]
            self.mid = torch.cat([att(x[None], self.pe) for x in self.teacher])
            self.mid1 = att(self.firsts["xt"], self.pe1) if self.firsts else None
        return super().step_train()

    def _stream_weights(self):
        t0, model, head = time.perf_counter(), self.model, self.model.embed_tokens.weight.detach()
        rng = torch.Generator().manual_seed(int(fd.rng_for(self.seed, "labels").integers(2 ** 62)))
        N, T, _ = self.teacher.shape
        self.weight = torch.zeros(len(model.layers), N, T, device=self.device)
        for p in model.parameters():
            p.requires_grad_(False)
        for i in range(N):
            with torch.enable_grad():
                x, ys = self.teacher[i:i + 1].clone().requires_grad_(True), []
                for b in model.layers:
                    x = b(x, attention_mask=None, position_embeddings=self.pe)
                    ys.append(x)
                h = model.norm(x)[0]
            g = torch.empty_like(h)
            for s in range(0, T, 128):      # d log p(label) / d h = head[label] - sum p head
                p = torch.softmax(h[s:s + 128].detach() @ head.T, -1)
                g[s:s + 128] = head[torch.multinomial(p.cpu(), 1, generator=rng)[:, 0].to(self.device)] - p @ head
            for L, q in enumerate(torch.autograd.grad(h, ys, g)):
                self.weight[L, i] = q[0].square().sum(-1)
        self.clock.add("stream weights", t0)
        share = self.weight[:, :, 0].mean(1) / self.weight.mean((1, 2))
        self.log(f"stream weights in {time.perf_counter() - t0:.0f} s; first token against the mean token, absolute error, "
                 "by block: " + " ".join(f"{x:.2f}" for x in share))

    def _weighted(self, block, i):
        e = (block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)[0] - self.teacher_out[i]).square().sum(-1)
        return (e * self.weight[self.L, i]).sum()

    def _train(self, block, name, weights, scales, steps, order, held, shown):
        if not self.stream:
            return super()._train(block, name, weights, scales, steps, order, held, shown)
        a, row, w = self.train, {"phase": name, "steps": steps, "float_matrices": len(weights)}, self.weight[self.L]
        den = sum(float((w[i] * self.teacher_out[i].square().sum(-1)).sum()) for i in range(len(w))) / len(w)
        score = lambda: float(np.mean([float(self._weighted(block, i)) for i in held])) / den
        t0 = time.perf_counter()
        row["held_before"], row["weighted_before"] = self._loss(block, held), score()
        self.clock.add("losses", t0)
        t0 = time.perf_counter()
        params = weights + scales
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam([{"params": g, "lr": lr} for g, lr in ((weights, a.lr_w), (scales, a.lr_s)) if g])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + np.cos(np.pi * t / max(steps, 1))))
        for _ in range(steps):
            with torch.enable_grad():
                (self._weighted(block, next(order)) / den).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        for p in params:
            p.requires_grad_(False)
        row["seconds_per_step"] = round(self.clock.add("train", t0) / max(steps, 1), 3)
        t0 = time.perf_counter()
        row["held_after"], row["weighted_after"] = self._loss(block, held), score()
        self.clock.add("losses", t0)
        self.phases[-1].append(row)
        self.log(f"block {self.L} phase {name}: held out all {row['held_before'][0]} -> {row['held_after'][0]}, without the "
                 f"first {row['held_before'][1]} -> {row['held_after'][1]}, weighted {row['weighted_before']:.5f} -> "
                 f"{row['weighted_after']:.5f}, {row['seconds_per_step']:.2f} s a step")

    def _pairs(self, block, mod, x, pe, want):
        """(input of mod, what mod should output so that the stream equals `want`), flat over tokens."""
        got = {}
        class Stop(Exception):
            pass
        def pre(_m, args):
            got["z"] = args[0]
        def after(_m, _args, o):      # the stream the output of mod is added to
            got["o"] = o
        hs = [mod.register_forward_pre_hook(pre), mod.register_forward_hook(after)]
        if mod is block.self_attn.o_proj:
            def stop(_m, args):
                got["s"] = args[0]
                raise Stop
            hs.append(block.post_attention_layernorm.register_forward_pre_hook(stop))
        try:
            got["s"] = block(x, attention_mask=None, position_embeddings=pe)
        except Stop:
            pass
        finally:
            for h in hs:
                h.remove()
        return got["z"], want - (got["s"] - got["o"])

    def _refit(self, L, t, mod):
        t0, block, a = time.perf_counter(), self.model.layers[L], self.train
        want, want1 = (self.mid, self.mid1) if t == "o" else (self.teacher_out, self.firsts and self.firsts["yt"])
        N, T, m = len(self.student), self.student.shape[1], mod.in_features
        fit = N - a.holdout
        W = mod.weight.detach().cpu().double()
        G, R, held = torch.zeros(m, m, dtype=torch.float64), torch.zeros_like(W), []
        for i in range(N):
            z, r = self._pairs(block, mod, self.student[i:i + 1], self.pe, want[i:i + 1])
            if self.stream:
                s = (self.weight[L, i] / self.weight[L, i].sum()).sqrt()[:, None] * T ** 0.5
                z, r = z[0] * s, r[0] * s
            else:
                s = want[i, 1:].square().sum(-1, keepdim=True).rsqrt()
                z, r = z[0, 1:] * s, r[0, 1:] * s
            if i < fit:
                G += (z.T @ z).cpu().double() / (fit * len(z))
                R += (r.T @ z).cpu().double() / (fit * len(z))
            else:
                held.append((z, r))
        if self.firsts:
            n = self.firsts["fit"]
            z, r = self._pairs(block, mod, self.firsts["xs"][:n], self.pe1, want1[:n])
            c = a.firsts_weight / float(want1[:n].square().sum())
            G += c * (z[:, 0].T @ z[:, 0]).cpu().double()
            R += c * (r[:, 0].T @ z[:, 0]).cpu().double()
        ev, U = torch.linalg.eigh(sym(G))
        D = (R - W @ G) @ U
        cost = lambda P: float(np.mean([float((z @ P.float().to(z.device).T - r).square().sum(1).mean()) for z, r in held]))
        best, lam, base = W, None, cost(W)
        low = base
        for e in range(-8, 2):
            x = 10.0 ** e * float(ev.mean())
            P = W + (D / (ev.clamp_min(0) + x)) @ U.T
            c = cost(P)
            if c < low:
                best, lam, low = P, 10.0 ** e, c
        mod.weight.copy_(best.float())
        self.clock.add("refit", t0)
        self.phases[-1].append({"phase": f"refit {t}", "held_before": base, "held_after": low, "lam": lam})
        self.log(f"block {L} refit {t}: held-out {base:.5f} -> {low:.5f}, ridge {lam} of the mean diagonal, "
                 f"{time.perf_counter() - t0:.1f} s")

    def metrics(self, block):
        """({q, k, v: input metric}, {q, k: d}, G of v, log line) on the student stream."""
        att, cfg = block.self_attn, block.self_attn.config
        nh, nk, hd = cfg.num_attention_heads, cfg.num_key_value_heads, att.head_dim
        N, T, m = self.student.shape
        rng = torch.Generator().manual_seed(int(fd.rng_for(self.seed, self.L, "cotangent").integers(2 ** 62)))
        A = {t: torch.zeros(m, m, dtype=torch.float64) for t in "qkv"}
        d = {t: 0.0 for t in "qk"}
        w, w2, w0 = ({t: 0.0 for t in "qk"} for _ in range(3))
        O = att.o_proj.weight.detach().cpu().view(m, nh, hd)
        gram, power = torch.einsum("ahi,ahj->hij", O, O).double(), torch.zeros(nh, dtype=torch.float64)
        amp = gram.diagonal(dim1=1, dim2=2).sum(1).sqrt().float()[:, None, None].to(self.device)
        out, handles = {}, []

        def catch(t):
            def hook(_m, args, o):
                out[t] = (args[0].detach()[0], o.detach().requires_grad_(True))
                return out[t][1]
            return hook

        for t in "qk":
            handles.append(block.get_submodule(sb.ch.PATHS[t]).register_forward_hook(catch(t)))
        mask = torch.ones(T, T, dtype=torch.bool, device=self.device).triu(1)
        for i in range(N):
            rms = self.teacher_out[i].square().mean(-1, keepdim=True).sqrt()
            with torch.enable_grad():
                y = block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)
                g = torch.autograd.grad((y[0] * (torch.randn(T, m, generator=rng).to(self.device) / rms)).sum(), [out[t][1] for t in "qk"])
            for t, gt in zip("qk", g):
                e = gt[0].square()
                s = e.sum(1)
                A[t] += ((out[t][0] * s[:, None]).T @ out[t][0]).cpu()
                d[t] = d[t] + e.cpu().double().sum(0).numpy()
                w[t] += float(s.cpu().double().sum())
                w2[t] += float(s.cpu().double().square().sum())
                w0[t] += float(s[0])
            x = out["q"][0]
            q = att.q_norm(out["q"][1].detach().view(1, T, nh, hd)).transpose(1, 2)
            k = att.k_norm(out["k"][1].detach().view(1, T, nk, hd)).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *self.pe)
            a = (q[0] @ k[0].repeat_interleave(nh // nk, 0).transpose(1, 2) * att.scaling).masked_fill_(mask, -torch.inf)
            z = (a.softmax(-1) @ x).div_(rms)
            power += z.square().sum((1, 2)).cpu().double()
            z = (z * amp).view(-1, m)
            A["v"] += (z.T @ z).cpu()
        for h in handles:
            h.remove()
        G = (gram * power[:, None, None]).view(nk, nh // nk, hd, hd).sum(1)
        note = []
        for t in "qk":
            d[t], lam = shrink(d[t], w[t], w2[t])
            note.append(f"{t} first token {w0[t] / w[t]:.3f} of the weight, {w[t] ** 2 / w2[t]:.0f} effective tokens, "
                        f"shrinkage {lam:.3f}")
        return {t: sym(M).numpy() / (N * T) for t, M in A.items()}, d, sym(G), "; ".join(note)

    def _compress(self, L, mods, stage_types, H):
        if self.refit and tuple(stage_types) in (("o",), ("down",)):
            self._refit(L, stage_types[0], mods[stage_types[0]])
        if tuple(stage_types) != sb.STAGES[0]:
            return super()._compress(L, mods, stage_types, H)
        t0 = time.perf_counter()
        A, d, G, note = self.metrics(self.model.layers[L])
        self.clock.add("metric", t0)
        ev, U = torch.linalg.eigh(G)
        assert ev.min() > 0
        M, Mi = (U * ev.sqrt()[:, None]) @ U.mT, (U / ev.sqrt()[:, None]) @ U.mT
        nk, hd = G.shape[:2]
        o = mods["o"].weight
        n_rep = o.shape[1] // (nk * hd)
        new = torch.einsum("aghi,gij->aghj", o.cpu().double().view(-1, nk, n_rep, hd), Mi).reshape(o.shape)
        c = float(new.norm() / o.cpu().double().norm())      # o M^-1 / c keeps the norm of o; then v is c M V
        M, Mi, new = M * c, Mi / c, new / c
        W = {t: mods[t].weight.detach().cpu().double() for t in stage_types}
        root = {t: np.sqrt(d[t] / d[t].mean()) for t in "qk"}
        coded = {"v": torch.einsum("gij,gjb->gib", M, W["v"].view(nk, hd, -1)).reshape(W["v"].shape).numpy()}
        coded |= {t: root[t][:, None] * W[t].numpy() for t in "qk"}
        recon = {}
        for t in stage_types:
            S = A[t] * (np.trace(H) / np.trace(A[t]))
            X = super()._compress(L, {t: Fake(coded[t])}, (t,), S)[t].double()
            if t == "v":
                recon[t] = X.float()
                back = torch.einsum("gij,gjb->gib", Mi, X.view(nk, hd, -1)).reshape(X.shape).numpy()
            else:
                back = X.numpy() / root[t][:, None]
                recon[t] = torch.from_numpy(back.astype(np.float32))
            self.rows[-1]["E_plain"] = sb.e_fit(W[t], back, H)
        o.copy_(new.float())
        (self.out / "gauge").mkdir(exist_ok=True)
        np.savez(self.out / "gauge" / f"gauge_{L:02d}.npz", M=M.numpy())
        cond = float((ev[:, -1] / ev[:, 0]).max())
        self.log(f"block {L} metric: {note}; v output metric condition {cond:.0f} at most; E under plain H "
                 + " ".join(f"{r['type']} {r['E_plain']:.4f}" for r in self.rows[-3:]) + f"; {self.clock['metric']:.0f} s so far")
        return recon


@torch.no_grad()
def check(L, a):
    """Block L of the original model: the gauge alone leaves the block unchanged; KL of coded q, k, v, both metrics."""
    import global_tune as gt
    torch.set_num_threads(a.threads)
    cache = Path(a.cache)
    rev = sb.local_revision(a.model)
    w = sb.grid(sb.split_ids(a.model, rev, "train", cache), a.seq_len)
    w = w[np.random.default_rng(a.seed).permutation(len(w))[: a.calib]]
    val = sb.grid(sb.split_ids(a.model, rev, "validation", cache), 1024)[:12:4]
    model = sb.ch.load_model(a.model, rev)
    for p in model.parameters():
        p.requires_grad_(False)
    head, ref = model.embed_tokens.weight, [gt.hidden(model, x) for x in val]
    block = model.layers[L]
    keep = {k: p.clone() for k, p in block.named_parameters()}
    for cls in (sb.Sandbox, MetricBox):
        box = cls(model, a.spec, a.out, a.seed, threads=a.threads, train=a)
        box.start(w)
        for b in model.layers[:L]:
            box.student = box.forward_block(b, box.student)
        box.L, box.teacher_out = L, box.forward_block(block, box.student)
        mods = {t: block.get_submodule(p) for t, p in sb.ch.PATHS.items()}
        H = box._hessian(box._inputs_of(block, mods["q"]))
        before = keep["self_attn.v_proj.weight"]
        for t, x in box._compress(L, mods, sb.STAGES[0], H).items():
            mods[t].weight.copy_(x)
        kl = [gt.kl_grad(gt.hidden(model, x), h, head, False)[0] for x, h in zip(val, ref)]
        print(f"{cls.__name__}: KL of block {L} with q, k, v coded {np.mean(kl):.5f} {np.round(kl, 4)}, clock {box.clock}")
        if cls is MetricBox:
            M = torch.from_numpy(np.load(box.out / "gauge" / f"gauge_{L:02d}.npz")["M"])
            for t in "qk":
                mods[t].weight.copy_(keep[f"self_attn.{t}_proj.weight"])
            mods["v"].weight.copy_(torch.einsum("gij,gjb->gib", M, before.double().view(len(M), M.shape[1], -1)).reshape(before.shape))
            y = box.forward_block(block, box.student[:2])
            print(f"gauge alone, uncoded: block output moves by {float((y - box.teacher_out[:2]).norm() / box.teacher_out[:2].norm()):.1e}, "
                  f"without the first token {float((y - box.teacher_out[:2])[:, 1:].norm() / box.teacher_out[:2, 1:].norm()):.1e}")
        for k, p in block.named_parameters():
            p.copy_(keep[k])


if __name__ == "__main__":
    a = sb.parse_args(REST)
    if OWN.check is not None:
        check(OWN.check, a)
    else:
        if a.train != "comp" or a.load_recon:
            raise SystemExit("metric.py wants --train comp and no --load-recon")
        if OWN.stream_weight and a.firsts:
            raise SystemExit("--stream-weight replaces --firsts")
        MetricBox.refit, MetricBox.stream = OWN.refit, OWN.stream_weight
        sb.Sandbox = MetricBox
        sb.run(a)
