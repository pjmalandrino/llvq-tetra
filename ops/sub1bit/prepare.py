#!/usr/bin/env python3
"""Preparation BEFORE coding: train each projection as a product A B^T in full precision against the
original block, pull the factors toward what the real coder returns for them, lower their rank on the
way, and only then code. Exploratory; everything after the preparation is sandbox.py's own path.

    prepare.py --prep {off,control,prox,rank,both} [--prep-*] <any option of sandbox.py>

    off       sandbox.py --train comp, untouched (the baseline)
    control   factors at the budget rank, trained --prep-steps steps, no pull, no rank reduction
    prox      the same steps, with the pull
    rank      the same steps from --rank-start times the budget rank, reduced in --rank-drops drops
    both      prox and rank

One block, after sandbox's `0 float` phase:
  1. the seven matrices become A B^T by the activation-weighted fit of `lr:<bpw>:mq:<arm>`;
  2. --prep-steps steps on all of them at once, on the loss of `Sandbox._train` (windows and --firsts).
     Pull: every --prep-refresh steps the real matquant codes B, then A refitted on the coded B, as
     c_lr_mq does; its output Z is the target. After each Adam step w += mu_t (Z - w), the proximal step
     of a quadratic penalty, with mu_t = --prox-max * ((t + 1) / steps)^--prox-power. No dual variable.
     Rank: a drop refits the current product at the lower rank under the current Hessian (its weakest
     components in the activation-weighted singular basis go) and draws a new random gauge;
  3. sandbox's four stages: code the CURRENT factors with the same coder, then compensate. A matrix not
     yet coded stays a product and its factors train in place of the dense weight.

Three models are read: the original, the prepared one (<out>/recon_prepared, every block in its uncoded
factors at the budget rank) and the coded one. In the normal run a block is prepared on the stream of the
CODED blocks before it; --prep-only advances the stream through prepared blocks instead.

The final rank, word and side information are those of the spec, so the bits are the baseline's.
B is stored with the padding columns of the coder: they meet no input and get no gradient, but a
re-coding needs them (the coder rotates its input axis, so a cut row is no longer on its code).

The parts are known: penalty toward a refreshed projection (ProxQuant, BinaryRelax, the ADMM of
NanoQuant, arXiv 2602.06694, for binary factors), and gradual rank reduction.
"""
import argparse
import os
import sys
import time
from pathlib import Path


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prep", choices=("off", "control", "prox", "rank", "both"), required=True)
    p.add_argument("--prep-steps", type=int, default=64)
    p.add_argument("--prep-refresh", type=int, default=8, help="steps between two calls of the coder")
    p.add_argument("--prep-lr", type=float, default=3e-3, help="Adam rate relative to the rms of each factor")
    p.add_argument("--prox-max", type=float, default=0.3)
    p.add_argument("--prox-power", type=float, default=2.0)
    p.add_argument("--rank-start", type=float, default=1.5)
    p.add_argument("--rank-drops", type=int, default=3)
    p.add_argument("--rank-end", type=float, default=0.5, help="the last drop, as a fraction of --prep-steps")
    p.add_argument("--prep-only", action="store_true", help="never code: every block stays prepared, and the "
                   "student stream goes through the prepared blocks")
    p.add_argument("--probe", action="store_true", help="re-code the coder's own output once a block, and log it")
    return p.parse_known_args(argv)


if __name__ == "__main__":
    PREP, REST = parse()
    for _i, _v in enumerate(REST):
        if _v == "--threads":
            for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
                os.environ[_k] = REST[_i + 1]
    for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(_k, "4")
    os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandbox as sb  # noqa: E402  (first: it imports factor_duel before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

fd, ch, TYPES, STAGES = sb.fd, sb.ch, sb.TYPES, sb.STAGES


class Factored(torch.nn.Module):
    """y = (ca a)(cb b[:, :m]) x. ca and cb put both parameters at one rms, so that an Adam rate `lr_w`
    is a relative rate `lr_rel`. a (n, r) and b (r, m + pad) are the trained tensors."""

    def __init__(self, A, B, m, rms):
        super().__init__()
        self.m, self.rms = m, rms
        self.set(A, B)

    def set(self, A, B):
        self.ca = float(np.sqrt(np.mean(np.square(A)))) / self.rms
        self.cb = float(np.sqrt(np.mean(np.square(B[:, : self.m])))) / self.rms
        self.a = torch.from_numpy((A / self.ca).astype(np.float32))
        self.b = torch.from_numpy((B / self.cb).astype(np.float32))

    def factors(self):
        return self.a.numpy().astype(np.float64) * self.ca, self.b.numpy().astype(np.float64) * self.cb

    def product(self):
        A, B = self.factors()
        return A @ B[:, : self.m]

    def forward(self, x):
        return F.linear(F.linear(x, self.b[:, : self.m]), self.a) * (self.ca * self.cb)


def pad_hessian(H, width):
    Hp = np.zeros((width, width))
    m = len(H)
    Hp[:m, :m] = H
    Hp[range(m, width), range(m, width)] = 1e-9 * np.mean(np.diag(H))   # as sandbox.pad_input
    return Hp


def rel2(X, Z):
    return float(np.sum(np.square(X - Z)) / np.sum(np.square(X)))


class PrepBox(sb.Sandbox):
    prep = None

    # ---- the coder on given factors

    def code(self, facs, Hs):
        """{t: (A, B padded)} -> {t: (Za, Zb padded, bits, info)}; c_lr_mq from its first coding on, with
        the target A B in place of W. Za carries the refitted row scales."""
        st = sb.Stage({}, None, None, self.tmp, self.threads, self.seed)
        gotB = st.matquant(self.arm, {f"{t}.B": (B, pad_hessian(Hs[t], B.shape[1])) for t, (_, B) in facs.items()})
        todo, keep = {}, {}
        for t, (A, B) in facs.items():
            Zb, sB = gotB.pop(f"{t}.B")
            Zb, m = Zb.astype(np.float64), len(Hs[t])
            Hd = fd.damped(Hs[t], fd.DAMP)
            HB = Hd @ Zb[:, :m].T
            Gz = Zb[:, :m] @ HB
            Gz, C = (Gz + Gz.T) / 2, A @ (B[:, :m] @ HB)
            todo[f"{t}.A"] = (fd.spd_solve(Gz, C.T).T, Gz)
            keep[t] = (Zb, sB, C)
        gotA = st.matquant(self.arm, todo)
        out = {}
        for t, (Zb, sB, C) in keep.items():
            Aq, sA = gotA[f"{t}.A"]
            Aq = Aq.astype(np.float64)
            s = sb.refit_rows(C, Aq, todo[f"{t}.A"][1])
            b = [sb.mq_bits(x) for x in (sA, sB)]
            bits = {k: b[0][k] + b[1][k] for k in b[0]}
            bits["coded_weights"] = len(Aq) * len(Hs[t])
            out[t] = (s[:, None] * Aq, Zb, bits,
                      {"rank": len(Zb), "proxy_rel_B": sB["proxy_rel"], "proxy_rel_A": sA["proxy_rel"]})
        return out

    def _hessians(self, block, cur):
        """The four stage Hessians on the student stream, one pass through the block as it stands."""
        seen, acc = {}, {}
        hooks = [cur[s[0]].register_forward_pre_hook(lambda _m, x, s=s: seen.__setitem__(s, x[0])) for s in STAGES]
        for i in range(len(self.student)):
            block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)
            for s, x in seen.items():
                x = x.reshape(-1, x.shape[-1])
                acc[s] = acc.get(s, 0) + (x.T @ x).double()
        for h in hooks:
            h.remove()
        tok = self.student.shape[0] * self.student.shape[1]
        Hs = {s: ((h + h.T) / 2 / tok).numpy() for s, h in acc.items()}
        return {t: Hs[s] for s in STAGES for t in s}

    def _fit(self, W, H, r, key):
        """The activation-weighted rank-r fit in a random orthogonal gauge, B padded."""
        A, B = fd.Mat(W, fd.GroupCtx(H, H, key), key).balanced(r)
        R = fd.random_orthogonal(r, fd.rng_for(*key))
        return A @ R, np.hstack([R.T @ B, np.zeros((r, -B.shape[1] % fd.BLOCK))])

    # ---- the preparation of one block

    def _step_loss(self, block, i):
        """The training loss of Sandbox._train."""
        a, want = self.train, self.teacher_out[i:i + 1]
        y = block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)
        if self.firsts:
            f, pick = self.firsts, next(self.firsts["order"])
            return ((y - want).square().mean(-1) / want.square().mean(-1))[:, 1:].mean() + a.firsts_weight * \
                F.mse_loss(self.block_firsts(block, f["xs"][pick]), f["yt"][pick]) / f["yt"][pick].square().mean()
        loss = 0
        if a.loss != "token":
            loss = F.mse_loss(y, want) / self.y2
        if a.loss != "mean":
            loss = loss + ((y - want).square().mean(-1) / want.square().mean(-1)).mean()
        return loss

    def _prepare(self, block, mods, parents, norms, order, held, shown):
        o, a, L = self.prep, self.train, self.L
        prox, shrink = o.prep in ("prox", "both"), o.prep in ("rank", "both")
        t0 = time.perf_counter()
        Hs = self._hessians(block, mods)
        self.clock.add("capture", t0)
        t0, cur, plan = time.perf_counter(), {}, {}
        for t in TYPES:
            W = mods[t].weight.numpy()
            r = sb.budget_rank(self.bpw, self.word / fd.BLOCK, *W.shape, fd.BLOCK)
            top = min(int(round(o.rank_start * r / fd.BLOCK)) * fd.BLOCK, min(W.shape)) if shrink else r
            plan[t] = [int(round((top + (r - top) * k / o.rank_drops) / fd.BLOCK)) * fd.BLOCK
                       for k in range(o.rank_drops + 1)]
            plan[t][-1] = r
            cur[t] = Factored(*self._fit(W, Hs[t], plan[t][0], (self.seed, f"L{L}.{t}", "prep", 0)),
                              W.shape[1], a.lr_w / o.prep_lr)
            setattr(parents[t], f"{t}_proj", cur[t])
        self.clock.add("prep factorize", t0)
        n, drops = o.prep_steps, {}
        if shrink:
            drops = {round(n * o.rank_end * k / o.rank_drops): k for k in range(1, o.rank_drops + 1)}
        params = lambda: [p for f in cur.values() for p in (f.a, f.b)]

        def adam():
            opt = torch.optim.Adam([{"params": params(), "lr": a.lr_w}, {"params": norms, "lr": a.lr_s}])
            for p in params() + norms:
                p.requires_grad_(True)
            return opt

        row = {"phase": f"prep {o.prep}", "steps": n, "float_matrices": len(cur), "ranks": plan, "refreshes": []}
        note = lambda k: row.update({f"train_{k}": self._loss(block, shown), f"held_{k}": self._loss(block, held),
                                     f"firsts_{k}": self._loss_firsts(block) if self.firsts else None})
        note("before")
        opt, Z, seen = adam(), None, []
        for t in range(n):
            if t in drops:
                t0 = time.perf_counter()
                for p in params() + norms:
                    p.requires_grad_(False)
                Hs = self._hessians(block, cur)
                for ty, f in cur.items():
                    if plan[ty][drops[t]] < f.b.shape[0]:
                        f.set(*self._fit(f.product(), Hs[ty], plan[ty][drops[t]],
                                         (self.seed, f"L{L}.{ty}", "prep", drops[t])))
                opt, Z = adam(), None
                self.clock.add("prep factorize", t0)
            if prox and (Z is None or t % o.prep_refresh == 0):
                t0 = time.perf_counter()
                with torch.no_grad():
                    Hs = self._hessians(block, cur)
                fac = {ty: tuple(p.detach().numpy().astype(np.float64) * c for p, c in ((f.a, f.ca), (f.b, f.cb)))
                       for ty, f in cur.items()}
                got = self.code(fac, Hs)
                if o.probe and t == 0:
                    again = self.code({ty: g[:2] for ty, g in got.items()}, Hs)
                    row["recode"] = {ty: [rel2(got[ty][0], again[ty][0]), rel2(got[ty][1], again[ty][1]), sb.e_fit(
                        got[ty][0] @ got[ty][1][:, :cur[ty].m], again[ty][0] @ again[ty][1][:, :cur[ty].m], Hs[ty])]
                        for ty in got}
                    self.log(f"block {L} re-coding a coded product, |dA|^2, |dB|^2, E: " +
                             ", ".join(f"{ty} {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" for ty, v in row["recode"].items()))
                far = {ty: [round(v, 5) for v in (rel2(fac[ty][0], g[0]), rel2(fac[ty][1], g[1]), sb.e_fit(
                    fac[ty][0] @ fac[ty][1][:, :cur[ty].m], g[0] @ g[1][:, :cur[ty].m], Hs[ty]))]
                    for ty, g in got.items()}
                row["refreshes"].append({"step": t, "far_A_B_E": far,
                                         "loss": round(float(np.mean(seen[-o.prep_refresh:])), 5) if seen else None})
                Z = {ty: (torch.from_numpy((g[0] / cur[ty].ca).astype(np.float32)),
                          torch.from_numpy((g[1] / cur[ty].cb).astype(np.float32))) for ty, g in got.items()}
                self.clock.add("prep coder", t0)
            t0 = time.perf_counter()
            for g, lr in zip(opt.param_groups, (a.lr_w, a.lr_s)):
                g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * t / n))
            with torch.enable_grad():
                loss = self._step_loss(block, next(order))
                loss.backward()
            seen.append(float(loss))
            opt.step()
            opt.zero_grad(set_to_none=True)
            if prox:
                mu = o.prox_max * ((t + 1) / n) ** o.prox_power
                for ty, f in cur.items():
                    f.a.lerp_(Z[ty][0], mu)
                    f.b.lerp_(Z[ty][1], mu)
            self.clock.add("prep train", t0)
        for p in params() + norms:
            p.requires_grad_(False)
        note("after")
        row["loss_every_8"] = [round(float(np.mean(seen[i:i + 8])), 5) for i in range(0, n, 8)]
        self.phases[-1].append(row)
        self.log(f"block {L} {row['phase']}: {n} steps, held out without the first {row['held_before'][1]:.5f} -> "
                 f"{row['held_after'][1]:.5f}, train {row['train_before'][1]:.5f} -> {row['train_after'][1]:.5f}, "
                 f"firsts held out {row['firsts_before'] and row['firsts_before'][1]} -> "
                 f"{row['firsts_after'] and row['firsts_after'][1]}, loss {row['loss_every_8']}")
        for f in row["refreshes"]:
            self.log(f"    step {f['step']:3d} loss {f['loss']} coder moves (A, B, product under H) " + ", ".join(
                f"{ty} {v[0]:.3f} {v[1]:.3f} {v[2]:.4f}" for ty, v in f["far_A_B_E"].items()))
        return cur

    # ---- sandbox.step_train with the preparation between `0 float` and the first coding

    @torch.no_grad()
    def step_train(self):
        if self.prep.prep == "off":
            return super().step_train()
        a, L, block = self.train, self.L, self.model.layers[self.L]
        mods = {t: block.get_submodule(p) for t, p in ch.PATHS.items()}
        parents = {t: (block.self_attn if t in "qkvo" else block.mlp) for t in TYPES}
        norms = [block.input_layernorm.weight, block.post_attention_layernorm.weight]
        for p in block.parameters():
            p.requires_grad_(False)
        W0 = {t: mods[t].weight.numpy().copy() for t in TYPES}
        N, t0 = len(self.student), time.perf_counter()
        held, fit = list(range(N - a.holdout, N)), list(range(N - a.holdout))
        shown = fit[: a.loss_windows or a.holdout or len(fit)]
        rng = fd.rng_for(self.seed, L, "train")

        def cycle():
            while True:
                yield from (int(i) for i in rng.permutation(fit))

        order = cycle()
        self.teacher_out = self.forward_block(block, self.teacher)
        if self.firsts:
            f = self.firsts
            f["yt"] = self.block_firsts(block, f["xt"])
            f["entering"] = float((f["xs"] - f["xt"])[f["fit"]:].square().sum() / f["xt"][f["fit"]:].square().sum())
            pick, size = fd.rng_for(self.seed, L, "firsts"), min(a.firsts_batch, f["fit"])

            def batches():
                while True:
                    p = torch.from_numpy(pick.permutation(f["fit"]))
                    yield from (p[b:b + size] for b in range(0, f["fit"] - size + 1, size))

            f["order"] = batches()
        self.y2 = float(np.mean([float(y.square().mean()) for y in self.teacher_out]))
        self.clock.add("teacher", t0)
        self.phases.append([])
        if self.student is not self.teacher:
            self._train(block, "0 float", [mods[t].weight for t in TYPES], norms, a.steps0, order, held, shown)
        cur = self._prepare(block, mods, parents, norms, order, held, shown)
        prepared = {k: p.detach().clone() for k, p in block.named_parameters()}     # the norms; Factored has none
        prepared.update({f"{ch.PATHS[t]}.weight": torch.from_numpy(cur[t].product().astype(np.float32)) for t in TYPES})
        d = self.out / "recon_prepared"
        d.mkdir(exist_ok=True)
        sb.save_file({f"layers.{L}.{k}": p.contiguous() for k, p in prepared.items()},
                     str(d / f"block_{L:02d}.safetensors"))

        coded, scales, first_row = {}, [], len(self.rows)

        def coder(stage, names):
            ts = [n.split(".")[1] for n in names]
            return {f"L{L}.{t}": (Za @ Zb[:, :len(stage.H)], bits,
                                  dict(info, E_vs_original=sb.e_fit(W0[t], Za @ Zb[:, :len(stage.H)], stage.H)))
                    for t, (Za, Zb, bits, info) in self.code({t: cur[t].factors() for t in ts},
                                                            {t: stage.H for t in ts}).items()}

        self.fn = dict.fromkeys(self.fn, coder)
        for types in () if self.prep.prep_only else STAGES:
            t0 = time.perf_counter()
            H = self._hessian(self._inputs_of(block, cur[types[0]]))
            self.clock.add("capture", t0)
            for t in types:       # what _compress reads: E_fit is then the move of the coding step itself
                mods[t].weight.copy_(torch.from_numpy(cur[t].product().astype(np.float32)))
            recon = self._compress(L, mods, types, H)
            s2 = torch.ones(H.shape[0])
            for t in types:
                coded[t] = sb.ScaledLinear(recon[t], s2)
                scales.append(coded[t].s1)
                setattr(parents[t], f"{t}_proj", coded[t])
            scales.append(s2)
            free = [p for t in TYPES if t not in coded for p in (cur[t].a, cur[t].b)]
            self._train(block, "+".join(types), free, scales + norms, a.steps, order, held, shown)
        for t in TYPES:
            mods[t].weight.copy_(coded[t].fold() if coded else prepared[f"{ch.PATHS[t]}.weight"])
            setattr(parents[t], f"{t}_proj", mods[t])
        for row in self.rows[first_row:]:
            sb.charge_scales(row)
        t0 = time.perf_counter()
        if self.student is self.teacher:
            self.student = self.student.clone()
        for i in range(N):
            self.student[i:i + 1] = block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)
        if self.firsts:
            f = self.firsts
            f["xs"], f["xt"], f["yt"] = self.block_firsts(block, f["xs"]), f["yt"], None
            leaving = float((f["xs"] - f["xt"])[f["fit"]:].square().sum() / f["xt"][f["fit"]:].square().sum())
            self.phases[-1].append({"phase": "firsts stream, held out", "entering": f["entering"], "leaving": leaving})
            self.log(f"block {L} first-position stream, held out: entering {f['entering']:.5f}, leaving {leaving:.5f}")
        self.clock.add("capture", t0)
        drift = sum(float((x - y).square().sum()) for x, y in zip(self.student, self.teacher_out)) \
            / (self.y2 * self.student.numel())
        if self.save_recon:
            d = self.out / "recon"
            d.mkdir(exist_ok=True)
            sb.save_file({f"layers.{L}.{k}": p.detach().contiguous() for k, p in block.named_parameters()},
                         str(d / f"block_{L:02d}.safetensors"))
        self.teacher, self.teacher_out = self.teacher_out, None
        self.L += 1
        self.log(f"block {L} done: |student - teacher|^2 / |teacher|^2 {drift:.4f}, "
                 f"clock {sb.json.dumps({k: round(v, 1) for k, v in self.clock.items()})}, "
                 f"peak RSS {fd.rss_gb():.2f} GB")
        return drift


def main(o, rest):
    a = sb.parse_args(rest)
    spec = a.spec.split(":")
    if spec[0] != "*=lr" or spec[2] != "mq" or len(spec) != 5 or a.spec_blocks or a.train != "comp":
        raise SystemExit('want --train comp and one --spec "*=lr:<bpw>:mq:<arm>:<bits a block>", no --spec-blocks')
    if not a.holdout:
        raise SystemExit("--holdout must be at least 1")
    PrepBox.prep, PrepBox.bpw, PrepBox.arm, PrepBox.word = o, float(spec[1]), spec[3], float(spec[4])
    a.prep = vars(o)      # result.json stores the arguments
    sb.Sandbox = PrepBox
    plain = sb.perplexity

    def three_points(model, windows, log, label):
        """After the coded model, the same windows on the prepared one: every block that was processed
        takes its uncoded prepared factors and norms back."""
        got = plain(model, windows, log, label)
        d = Path(a.out) / "recon_prepared"
        if label == "compressed" and o.prep != "off" and not o.prep_only:
            n = sb.load_recon(model, d)
            ev = dict(plain(model, windows, log, "prepared"), loaded_tensors=n)
            (Path(a.out) / "prepared.json").write_text(sb.json.dumps(ev, indent=1) + "\n")
            log(f"prepared, uncoded: perplexity {ev['ppl']:.6f} on {ev['windows']} windows, {n} tensors loaded")
        return got

    sb.perplexity = three_points
    sb.run(a)


if __name__ == "__main__":
    main(PREP, REST)
